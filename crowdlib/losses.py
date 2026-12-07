"""Training losses.

L2Loss  : pixel-wise squared error between predicted and ground-truth density maps (CSRNet's objective),
          summed over pixels and averaged over the batch.
DMCount : Distribution Matching loss (Wang, Liu, Samaras & Hoai, NeurIPS 2020):
          L = L_count + w_ot * L_OT + w_tv * L_TV, trained on head points directly (no Gaussian smoothing).

The DM-Count code below is a port of the official implementation
  https://github.com/cvlab-stonybrook/DM-Count  (MIT License, Copyright (c) 2020 CVLab@StonyBrook)
  commit cc5f2132e0d1328909f31b6d665b8e0b15c30467, files losses/ot_loss.py, losses/bregman_pytorch.py,
  train_helper.py (loss composition) and datasets/crowd.py (gen_discrete_map).
Numerics, defaults and loss composition are kept identical (reg=10, 100 Sinkhorn iterations, stopThr=1e-9,
eval_freq=10, M_EPS=1e-16, w_ot=0.1, w_tv=0.01, unnormalised pixel coordinates). Changes: (1) the model's
normalised density is computed inside the loss, (2) the discrete ground-truth map is built from the points on the
fly, (3) everything is forced to float32 so the loss is safe under mixed-precision training.
"""
import math

import torch
import torch.nn as nn

M_EPS = 1e-16


def sinkhorn_knopp(a, b, C, reg=10.0, maxIter=100, stopThr=1e-9, eval_freq=10):
    """Entropic OT by Sinkhorn-Knopp matrix scaling (port of DM-Count bregman_pytorch.sinkhorn_knopp, log=True).

    a: (na,) target weights, b: (nb,) source weights, C: (na, nb) cost. Returns (P, log) with log['beta'].
    """
    device = a.device
    na, nb = C.shape
    assert na >= 1 and nb >= 1 and na == a.shape[0] and nb == b.shape[0] and reg > 0
    assert a.min() >= 0.0 and b.min() >= 0.0
    log = {"err": []}
    u = torch.ones(na, dtype=a.dtype, device=device) / na
    v = torch.ones(nb, dtype=b.dtype, device=device) / nb
    K = torch.exp(C / -reg)
    it, err = 1, 1.0
    while err > stopThr and it <= maxIter:
        upre, vpre = u, v
        KTu = torch.matmul(u, K)
        v = torch.div(b, KTu + M_EPS)
        Kv = torch.matmul(K, v)
        u = torch.div(a, Kv + M_EPS)
        if torch.isnan(u).any() or torch.isnan(v).any() or torch.isinf(u).any() or torch.isinf(v).any():
            u, v = upre, vpre
            log["numerical_warning_at"] = it
            break
        if it % eval_freq == 0:
            b_hat = torch.matmul(u, K) * v
            err = (b - b_hat).pow(2).sum().item()
            log["err"].append(err)
        it += 1
    log["u"], log["v"] = u, v
    log["alpha"] = reg * torch.log(u + M_EPS)
    log["beta"] = reg * torch.log(v + M_EPS)
    P = u.reshape(-1, 1) * K * v.reshape(1, -1)
    return P, log


class OTLoss(nn.Module):
    """Port of DM-Count OT_Loss for square crops of size c_size and output stride `stride`."""

    def __init__(self, c_size, stride, reg=10.0, num_of_iter_in_ot=100, norm_cood=False):
        super().__init__()
        assert c_size % stride == 0
        self.c_size, self.reg, self.iters, self.norm_cood = c_size, reg, num_of_iter_in_ot, norm_cood
        cood = torch.arange(0, c_size, step=stride, dtype=torch.float32) + stride / 2
        cood = cood.unsqueeze(0)
        if norm_cood:
            cood = cood / c_size * 2 - 1
        self.register_buffer("cood", cood, persistent=False)
        self.output_size = cood.size(1)

    def forward(self, normed_density, unnormed_density, points):
        B = normed_density.size(0)
        assert len(points) == B and normed_density.size(2) == self.output_size == normed_density.size(3)
        device = normed_density.device
        loss = torch.zeros(1, device=device)
        ot_obj_values = torch.zeros(1, device=device)
        wd = 0.0
        S = self.output_size
        for idx, im_points in enumerate(points):
            if len(im_points) == 0:
                continue
            if self.norm_cood:
                im_points = im_points / self.c_size * 2 - 1
            x = im_points[:, 0].unsqueeze(1)
            y = im_points[:, 1].unsqueeze(1)
            x_dis = -2 * torch.matmul(x, self.cood) + x * x + self.cood * self.cood
            y_dis = -2 * torch.matmul(y, self.cood) + y * y + self.cood * self.cood
            dis = (y_dis.unsqueeze(2) + x_dis.unsqueeze(1)).view(len(im_points), -1)
            source_prob = normed_density[idx][0].reshape(-1).detach()
            target_prob = torch.ones(len(im_points), device=device) / len(im_points)
            P, log = sinkhorn_knopp(target_prob, source_prob, dis, self.reg, maxIter=self.iters)
            beta = log["beta"]
            ot_obj_values = ot_obj_values + torch.sum(normed_density[idx] * beta.view(1, S, S))
            source_density = unnormed_density[idx][0].reshape(-1).detach()
            source_count = source_density.sum()
            im_grad_1 = source_count / (source_count * source_count + 1e-8) * beta
            im_grad_2 = (source_density * beta).sum() / (source_count * source_count + 1e-8)
            im_grad = (im_grad_1 - im_grad_2).detach().view(1, S, S)
            loss = loss + torch.sum(unnormed_density[idx] * im_grad)
            wd += torch.sum(dis * P).item()
        return loss, wd, ot_obj_values


class OTLossLocal(OTLoss):
    """Exact, fast equivalent of OTLoss for unnormalised coordinates.

    With cost C = squared pixel distance and reg = 10, K = exp(-C/reg) underflows to exactly 0 in float32 once
    C/reg > ~103.97, i.e. for cells farther than sqrt(104*reg) ~ 32.2 px from a head. So each head row of K has
    non-zero entries only in a small window of cells around it. This class stores only that window (all
    non-zero entries are kept; a self-check verifies none fall outside), solves every image of the batch at once
    with segment sums, and applies the official per-image rules without host synchronisation:
      * u starts at 1/n_i, v at 1/M (as official);
      * an update producing NaN/inf leaves that image's previous u, v and stops it (official: revert + break);
      * every eval_freq iterations the constraint error is computed; an image stops once err <= stopThr.
    Results equal OTLoss up to floating-point summation order (verified against the official code).
    """

    UNDERFLOW = 104.0   # float32 exp(-x) == 0 for x > ~103.97

    def __init__(self, *args, stopThr=1e-9, eval_freq=10, **kw):
        super().__init__(*args, **kw)
        assert not self.norm_cood, "OTLossLocal supports unnormalised coordinates (the DM-Count default) only"
        self.stopThr, self.eval_freq = stopThr, eval_freq
        stride = float(self.cood[0, 1] - self.cood[0, 0])
        self.stride = stride
        d_max = math.sqrt(self.UNDERFLOW * self.reg)
        self.W = int(math.ceil((d_max + stride / 2) / stride)) + 1

    def forward(self, normed_density, unnormed_density, points):
        B = normed_density.size(0)
        S = self.output_size
        M = S * S
        assert len(points) == B and normed_density.size(2) == S == normed_density.size(3)
        device = normed_density.device
        idx = [i for i, p in enumerate(points) if len(p) > 0]
        if not idx:
            z = torch.zeros(1, device=device)
            return z, 0.0, z.clone()
        Bp = len(idx)
        P = torch.cat([points[i].to(device).float() for i in idx])                         # (Nt, 2)
        n_i = torch.tensor([len(points[i]) for i in idx], device=device)
        g = torch.repeat_interleave(torch.arange(Bp, device=device), n_i)                   # image id per head
        Nt = P.size(0)
        offs = torch.arange(-self.W, self.W + 1, device=device)
        cx = (P[:, 0] // self.stride).long().clamp(0, S - 1).unsqueeze(1) + offs             # (Nt, w)
        cy = (P[:, 1] // self.stride).long().clamp(0, S - 1).unsqueeze(1) + offs
        vx, vy = (cx >= 0) & (cx < S), (cy >= 0) & (cy < S)
        c = self.cood.view(-1)
        gx, gy = c[cx.clamp(0, S - 1)], c[cy.clamp(0, S - 1)]
        x, y = P[:, 0:1], P[:, 1:2]
        x_dis = -2 * x * gx + x * x + gx * gx                                               # official formula
        y_dis = -2 * y * gy + y * y + gy * gy
        dis = (y_dis.unsqueeze(2) + x_dis.unsqueeze(1)).reshape(Nt, -1)                     # (Nt, L)
        valid = (vy.unsqueeze(2) & vx.unsqueeze(1)).reshape(Nt, -1)
        K = torch.exp(dis / -self.reg) * valid
        cell = (cy.clamp(0, S - 1).unsqueeze(2) * S + cx.clamp(0, S - 1).unsqueeze(1)).reshape(Nt, -1)
        gidx = (g.unsqueeze(1) * M + cell).reshape(-1)                                       # index into (Bp*M)

        # self-check: the nearest cell just outside the window must already be exactly 0 in float32
        edge = (self.W * self.stride - self.stride / 2) ** 2
        assert math.exp(-edge / self.reg) == 0.0 or edge / self.reg > self.UNDERFLOW, "window too small"

        a = (1.0 / n_i.float())[g]                                                          # (Nt,)
        b = normed_density[idx].reshape(Bp, M).detach().float()
        u = a.clone()
        v = torch.full((Bp, M), 1.0 / M, device=device)
        active = torch.ones(Bp, dtype=torch.bool, device=device)

        def KTu_of(uu):
            return torch.zeros(Bp * M, device=device).index_add_(0, gidx, (uu.unsqueeze(1) * K).reshape(-1)).view(Bp, M)

        for it in range(1, self.iters + 1):
            v_new = b / (KTu_of(u) + M_EPS)
            Kv = (K * v_new.reshape(-1)[gidx].view(Nt, -1)).sum(1)
            u_new = a / (Kv + M_EPS)
            bad_u = torch.zeros(Bp, device=device).index_add_(0, g, (~torch.isfinite(u_new)).float()) > 0
            bad = bad_u | (~torch.isfinite(v_new)).any(1)
            upd = active & ~bad
            u = torch.where(upd[g], u_new, u)
            v = torch.where(upd.unsqueeze(1), v_new, v)
            active = active & ~bad
            if it % self.eval_freq == 0:
                err = (b - KTu_of(u) * v).pow(2).sum(1)
                active = active & (err > self.stopThr)
                if it % (5 * self.eval_freq) == 0 and not bool(active.any()):
                    break
        beta = self.reg * torch.log(v + M_EPS)
        nd = normed_density[idx].reshape(Bp, M)
        ud = unnormed_density[idx].reshape(Bp, M)
        ot_obj_values = torch.sum(nd * beta).view(1)
        src = ud.detach()
        cnt = src.sum(1, keepdim=True)
        im_grad = (cnt / (cnt * cnt + 1e-8) * beta - (src * beta).sum(1, keepdim=True) / (cnt * cnt + 1e-8)).detach()
        loss = torch.sum(ud * im_grad).view(1)
        wd = float((u.unsqueeze(1) * K * dis * v.reshape(-1)[gidx].view(Nt, -1)).sum())
        return loss, wd, ot_obj_values


class OTLossBatched(OTLoss):
    """Same computation as OTLoss, solved for all images of a batch at once without GPU-CPU synchronisation.

    The official loop checks for NaN/inf on every Sinkhorn iteration and reads the stopping error every 10
    iterations, which forces ~400 host synchronisations per image. Here every image keeps its own state and the
    official per-image rules are applied with masks:
      * u starts at 1/n_i on real points and 0 on padding rows (padding never contributes to K^T u),
      * if an update produces NaN/inf, that image keeps its previous u, v and stops (official: revert + break),
      * every eval_freq iterations the constraint error is computed and an image stops once err <= stopThr.
    Results match OTLoss up to floating-point summation order (verified in selftest / Stage 7).
    """

    def __init__(self, *args, stopThr=1e-9, eval_freq=10, **kw):
        super().__init__(*args, **kw)
        self.stopThr, self.eval_freq = stopThr, eval_freq

    def forward(self, normed_density, unnormed_density, points):
        B = normed_density.size(0)
        S = self.output_size
        assert len(points) == B and normed_density.size(2) == S == normed_density.size(3)
        device = normed_density.device
        idx = [i for i, p in enumerate(points) if len(p) > 0]
        if not idx:
            z = torch.zeros(1, device=device)
            return z, 0.0, z.clone()
        n = torch.tensor([len(points[i]) for i in idx], device=device, dtype=torch.float32)
        Bp, N, M = len(idx), int(n.max()), S * S
        pts = torch.zeros(Bp, N, 2, device=device)
        mask = torch.zeros(Bp, N, dtype=torch.bool, device=device)
        for j, i in enumerate(idx):
            p = points[i].to(device).float()
            if self.norm_cood:
                p = p / self.c_size * 2 - 1
            pts[j, :len(p)] = p
            mask[j, :len(p)] = True
        c = self.cood.view(1, 1, S)
        x, y = pts[..., 0:1], pts[..., 1:2]                                   # (Bp, N, 1)
        x_dis = -2 * x * c + x * x + c * c                                      # (Bp, N, S)
        y_dis = -2 * y * c + y * y + c * c
        dis = (y_dis.unsqueeze(3) + x_dis.unsqueeze(2)).view(Bp, N, M)
        dis = torch.where(mask.unsqueeze(2), dis, torch.zeros_like(dis))
        a = mask.float() / n.view(Bp, 1)                                        # target weights, 0 on padding
        b = normed_density[idx].reshape(Bp, M).detach().float()                 # source weights
        K = torch.exp(dis / -self.reg)
        u = a.clone()                                                           # = 1/n_i on real rows, 0 on padding
        v = torch.full((Bp, M), 1.0 / M, device=device)
        active = torch.ones(Bp, dtype=torch.bool, device=device)
        for it in range(1, self.iters + 1):
            v_new = b / (torch.bmm(u.unsqueeze(1), K).squeeze(1) + M_EPS)
            u_new = a / (torch.bmm(K, v_new.unsqueeze(2)).squeeze(2) + M_EPS)
            bad = (~torch.isfinite(u_new)).any(1) | (~torch.isfinite(v_new)).any(1)
            upd = (active & ~bad).view(Bp, 1)
            u = torch.where(upd, u_new, u)
            v = torch.where(upd, v_new, v)
            active = active & ~bad
            if it % self.eval_freq == 0:
                b_hat = torch.bmm(u.unsqueeze(1), K).squeeze(1) * v
                err = (b - b_hat).pow(2).sum(1)
                active = active & (err > self.stopThr)
                if it % (5 * self.eval_freq) == 0 and not bool(active.any()):   # at most 2 syncs per batch
                    break
        beta = self.reg * torch.log(v + M_EPS)                                  # (Bp, M)
        nd = normed_density[idx].reshape(Bp, M)
        ud = unnormed_density[idx].reshape(Bp, M)
        ot_obj_values = torch.sum(nd * beta).view(1)
        src = ud.detach()
        cnt = src.sum(1, keepdim=True)
        im_grad = (cnt / (cnt * cnt + 1e-8) * beta - (src * beta).sum(1, keepdim=True) / (cnt * cnt + 1e-8)).detach()
        loss = torch.sum(ud * im_grad).view(1)
        wd = float(torch.einsum("bn,bnm,bm->", u, K * dis, v))
        return loss, wd, ot_obj_values


def discrete_map(points_list, size, stride):
    """Head counts per output cell (port of DM-Count gen_discrete_map + stride sum-pooling). Returns (B,1,S,S)."""
    S = size // stride
    out = torch.zeros(len(points_list), 1, S, S)
    for i, p in enumerate(points_list):
        if len(p) == 0:
            continue
        q = torch.round(p.float().cpu()).long()
        px = torch.clamp(q[:, 0], max=size - 1) // stride
        py = torch.clamp(q[:, 1], max=size - 1) // stride
        out[i, 0].view(-1).scatter_add_(0, py * S + px, torch.ones(len(p)))
    return out


class DMCountLoss(nn.Module):
    def __init__(self, crop=512, stride=8, wot=0.1, wtv=0.01, reg=10.0, iters=100, norm_cood=False, solver="local"):
        super().__init__()
        self.crop, self.stride, self.wot, self.wtv = crop, stride, wot, wtv
        cls = {"local": OTLossLocal, "batched": OTLossBatched, "reference": OTLoss}[solver]
        self.ot = cls(crop, stride, reg, iters, norm_cood)

    def forward(self, pred, batch):
        pred = pred.float()
        device = pred.device
        points = [p.to(device).float() for p in batch["points"]]
        B = pred.size(0)
        gd_count = torch.tensor([float(len(p)) for p in points], device=device)
        mu_sum = pred.view(B, -1).sum(1).view(B, 1, 1, 1)
        normed = pred / (mu_sum + 1e-6)
        ot_loss, wd, ot_obj = self.ot(normed, pred, points)
        ot_loss = ot_loss * self.wot
        count_loss = torch.abs(pred.view(B, -1).sum(1) - gd_count).mean()
        gd = discrete_map(batch["points"], self.crop, self.stride).to(device)
        gd_normed = gd / (gd_count.view(B, 1, 1, 1) + 1e-6)
        tv_loss = (torch.abs(normed - gd_normed).sum(dim=(1, 2, 3)) * gd_count).mean() * self.wtv
        total = ot_loss.squeeze() + count_loss + tv_loss
        return total, {"ot": ot_loss.item(), "count": count_loss.item(), "tv": tv_loss.item(), "wd": float(wd)}


class L2Loss(nn.Module):
    def forward(self, pred, batch):
        target = batch["density"].to(pred.device).float()
        loss = ((pred.float() - target) ** 2).sum() / pred.size(0)
        return loss, {"l2": loss.item()}


def build_loss(name, crop=512, stride=8, **kw):
    if name == "l2":
        return L2Loss()
    if name == "dmcount":
        return DMCountLoss(crop=crop, stride=stride, **kw)
    raise ValueError(f"unknown loss {name!r}")
