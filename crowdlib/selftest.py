"""Unit tests for the density-map code. Run with: python -m crowdlib.selftest (or call run())."""
import numpy as np

from .density import adaptive_sigmas, clean_points, clip_points, render_density, sum_pool


def run():
    # 1. single point in the middle -> mass exactly 1, peak at the point
    D = render_density(100, 120, np.array([[60.0, 50.0]]), np.array([4.0]))
    assert abs(D.sum() - 1) < 1e-5, D.sum()
    assert np.unravel_index(D.argmax(), D.shape) == (50, 60)
    # 2. point on the corner -> truncated kernel renormalised, mass still 1
    D = render_density(100, 120, np.array([[0.0, 0.0]]), np.array([10.0]))
    assert abs(D.sum() - 1) < 1e-5, D.sum()
    # 3. many random points, mixed sigmas -> sum equals count
    rng = np.random.default_rng(0)
    pts = rng.uniform([0, 0], [639, 479], size=(500, 2))
    sig = rng.uniform(1, 25, size=500)
    D = render_density(480, 640, pts, sig)
    assert abs(D.sum() - 500) < 1e-2, D.sum()
    # 4. sum-pooling by 8 preserves mass, also for sizes not divisible by 8
    D2 = render_density(477, 635, pts.clip(0, 470), sig)
    P = sum_pool(D2, 8)
    assert P.shape == (60, 80), P.shape
    assert abs(P.sum() - D2.sum()) < 1e-2
    # 5. clipping: out-of-bounds points move inside and are reported
    c, moved, dmax = clip_points(np.array([[-3.0, 5.0], [10.0, 10.0], [130.0, 50.0]]), h=100, w=120)
    assert moved == 2 and abs(dmax - 11.0) < 1e-9 and (c[:, 0] <= 119).all() and (c[:, 1] <= 99).all()
    # 6. adaptive sigma: evenly spaced grid with spacing 10 -> mean 3-NN distance ~10 -> sigma ~3
    g = np.stack(np.meshgrid(np.arange(0, 200, 10.0), np.arange(0, 200, 10.0)), -1).reshape(-1, 2)
    s = adaptive_sigmas(g, k=3, beta=0.3)
    inner = s[(g[:, 0] > 0) & (g[:, 0] < 190) & (g[:, 1] > 0) & (g[:, 1] < 190)]
    assert np.allclose(inner, 3.0), inner[:5]
    # 7. edge cases
    assert adaptive_sigmas(np.zeros((0, 2))).shape == (0,)
    assert adaptive_sigmas(np.array([[5.0, 5.0]]))[0] == 15.0
    assert render_density(10, 10, np.zeros((0, 2)), np.zeros(0)).sum() == 0
    # 8. clean_points: near-boundary points clipped, far-away annotation errors dropped
    kept, st = clean_points(np.array([[-3.0, 5.0], [10.0, 10.0], [125.0, 50.0], [3700.0, 40.0]]), h=100, w=120, tol=10.0)
    assert len(kept) == 3 and st["clipped"] == 2 and st["dropped"] == 1, st
    assert (kept[:, 0] >= 0).all() and (kept[:, 0] <= 119).all()
    assert st["dropped_dist_px"] == [3581.0], st
    print("crowdlib self-test: all 8 checks passed")


def run_loss_model_tests():
    """Functional tests for losses and models (CPU, about 1 minute)."""
    import torch
    from .losses import DMCountLoss, L2Loss, discrete_map
    from .models import LiteDense, CSRNet, ECA, count_params

    # L1. discrete map: counts preserved, edge points land in the last cell
    pts = [torch.tensor([[511.6, 0.2], [3.0, 3.0], [7.9, 7.9]])]
    gd = discrete_map(pts, 512, 8)
    assert gd.sum() == 3 and gd[0, 0, 0, 63] == 1 and gd[0, 0, 0, 0] == 1 and gd[0, 0, 1, 1] == 1, gd.nonzero()
    # L2. DM-Count drives a free density map to the right count and onto the heads (toy, 128x128 crop)
    torch.manual_seed(0)
    heads = torch.rand(25, 2) * 120 + 4
    param = torch.nn.Parameter(torch.full((1, 1, 16, 16), 0.05))
    crit = DMCountLoss(crop=128, stride=8)
    opt = torch.optim.Adam([param], lr=0.01)
    for _ in range(400):
        pred = torch.relu(param)
        loss, _ = crit(pred, {"points": [heads]})
        opt.zero_grad(); loss.backward(); opt.step()
    pred = torch.relu(param).detach()[0, 0]
    near = torch.zeros(16, 16, dtype=torch.bool)
    for x, y in heads:
        cx, cy = int(x // 8), int(y // 8)
        near[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2] = True
    frac_near = float(pred[near].sum() / pred.sum())
    assert abs(float(pred.sum()) - 25) < 1.0, float(pred.sum())
    assert frac_near > 0.7, frac_near
    # L2b. fast windowed OT solver equals the reference port of the official loop (gradients, OT objective)
    from .losses import OTLoss, OTLossLocal
    g0 = torch.Generator().manual_seed(3)
    pts_b = [torch.rand(n, 2, generator=g0) * 511 for n in (400, 0, 1, 1500)]
    pr = torch.relu(torch.randn(4, 1, 64, 64, generator=g0) * 0.05 + 0.02)
    res = []
    for cls in (OTLoss, OTLossLocal):
        p_ = pr.clone().requires_grad_()
        nd = p_ / (p_.view(4, -1).sum(1).view(4, 1, 1, 1) + 1e-6)
        l_, wd_, obj_ = cls(512, 8, 10.0, 100)(nd, p_, [q.clone() for q in pts_b])
        l_.backward()
        res.append((p_.grad.clone(), wd_, float(obj_)))
    gd_ = float((res[0][0] - res[1][0]).abs().max()) / float(res[0][0].abs().max())
    assert gd_ < 1e-4 and abs(res[0][1] - res[1][1]) < 1e-4 * res[0][1] and abs(res[0][2] - res[1][2]) < 1e-3 * abs(res[0][2])
    # L3. L2 loss is zero at the target and positive elsewhere
    tgt = torch.rand(2, 1, 8, 8)
    assert L2Loss()(tgt, {"density": tgt})[0] == 0 and L2Loss()(tgt + 0.1, {"density": tgt})[0] > 0
    # M1. model shapes: stride-8 output, non-negative, for sizes that are and are not multiples of 16
    for m in (LiteDense(pretrained=False), LiteDense(pretrained=False, context=False),
              LiteDense(pretrained=False, eca=True), CSRNet(pretrained=False)):
        m.eval()
        for h, w in ((512, 512), (592, 872), (360, 640)):
            with torch.no_grad():
                y = m(torch.randn(1, 3, h, w))
            assert y.shape == (1, 1, h // 8, w // 8), (type(m).__name__, h, w, y.shape)
            assert (y >= 0).all()
    # M2. ablation (1,1,1) has exactly the same parameter count as (1,2,3); ECA adds only a few weights
    p123 = count_params(LiteDense(pretrained=False, dilations=(1, 2, 3)))
    p111 = count_params(LiteDense(pretrained=False, dilations=(1, 1, 1)))
    peca = count_params(LiteDense(pretrained=False, eca=True))
    assert p123 == p111 and 0 < peca - p123 < 16, (p123, p111, peca)
    assert ECA(96).k == 3
    print(f"loss/model tests: all 7 checks passed (toy DM-Count: count {float(pred.sum()):.2f}/25, "
          f"{frac_near * 100:.0f}% of mass within one cell of a head)")


if __name__ == "__main__":
    run()
    run_loss_model_tests()
