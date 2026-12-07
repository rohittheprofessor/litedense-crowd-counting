"""Models. Each model maps a normalised RGB image (B,3,H,W) to a non-negative density map (B,1,H/8,W/8).

CSRNet (Li, Zhang & Chen, CVPR 2018): front-end = first 10 conv layers of VGG-16 (3 max-pools, output
stride 8), ImageNet-pretrained weights from torchvision (VGG16_Weights.IMAGENET1K_V1); back-end = six 3x3
convolutions with dilation 2 (512,512,512,256,128,64) and a 1x1 output layer, initialised N(0, 0.01).
Output non-negativity: ReLU (needed by point-supervised losses; applied identically to all losses), with the
output-layer bias initialised to +0.01 so the ReLU is active at the start of training.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class CSRNet(nn.Module):
    FRONT_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
    BACK_CFG = [512, 512, 512, 256, 128, 64]

    def __init__(self, pretrained=True, out_act="relu", out_bias_init=0.01):
        super().__init__()
        self.frontend = self._make(self.FRONT_CFG, 3, dilation=1)
        self.backend = self._make(self.BACK_CFG, 512, dilation=2)
        self.output = nn.Conv2d(64, 1, kernel_size=1)
        self.out_act = nn.ReLU() if out_act == "relu" else nn.Identity()
        for m in list(self.backend.modules()) + [self.output]:
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        # Small positive output bias: with N(0, 0.01) weights the pre-ReLU output is ~0 and can be <= 0 everywhere,
        # which makes the final ReLU block all gradients ("dead output"). Starting at +0.01 per cell keeps it active.
        nn.init.constant_(self.output.bias, out_bias_init)
        self.pretrained_source = None
        if pretrained:
            self._load_vgg16()

    @staticmethod
    def _make(cfg, in_ch, dilation):
        layers = []
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(2, 2))
            else:
                layers += [nn.Conv2d(in_ch, v, 3, padding=dilation, dilation=dilation), nn.ReLU(inplace=True)]
                in_ch = v
        return nn.Sequential(*layers)

    def _load_vgg16(self):
        w = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        vgg = torchvision.models.vgg16(weights=w)
        src = [m for m in vgg.features if isinstance(m, nn.Conv2d)][:10]
        dst = [m for m in self.frontend if isinstance(m, nn.Conv2d)]
        assert len(src) == len(dst) == 10
        for s, d in zip(src, dst):
            d.weight.data.copy_(s.weight.data); d.bias.data.copy_(s.bias.data)
        self.pretrained_source = f"torchvision {w} (first 10 conv layers of VGG-16)"

    def forward(self, x):
        return self.out_act(self.output(self.backend(self.frontend(x))))


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=1, dilation=1, groups=1):
        pad = dilation * (k // 2)
        super().__init__(nn.Conv2d(cin, cout, k, padding=pad, dilation=dilation, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ContextModule(nn.Module):
    """Parallel depthwise 3x3 branches at the given dilations, fused by one pointwise conv, with a residual.

    A cheap analogue of CSRNet's dilated back-end: it enlarges the receptive field (dilations 1,2,3 on a stride-8 map
    cover up to 7x7 cells = 56x56 input pixels per layer) at a small fraction of the cost of dense 512-channel convs.
    """

    def __init__(self, ch, dilations=(1, 2, 3)):
        super().__init__()
        self.dilations = tuple(dilations)
        self.branches = nn.ModuleList([ConvBNReLU(ch, ch, 3, dilation=d, groups=ch) for d in self.dilations])
        self.fuse = ConvBNReLU(ch * len(self.dilations), ch, 1)

    def forward(self, x):
        return x + self.fuse(torch.cat([b(x) for b in self.branches], dim=1))


class ECA(nn.Module):
    """Efficient Channel Attention (Wang et al., CVPR 2020) with the adaptive kernel size from the paper."""

    def __init__(self, ch, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log2(ch) + b) / gamma))
        k = t if t % 2 else t + 1
        self.k = k
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean(dim=(2, 3)).unsqueeze(1)                 # (B, 1, C)
        y = torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)   # (B, C, 1, 1)
        return x * y


class LiteDense(nn.Module):
    """Proposed lightweight density estimator.

    Encoder : MobileNetV3-Large (torchvision MobileNet_V3_Large_Weights.IMAGENET1K_V1), truncated after the
              stride-16 stage (features[:13]); stride-8 (40 ch) and stride-16 (112 ch) features are taken.
    Fusion  : 1x1 conv projections to `width` channels, stride-16 branch bilinearly upsampled and added (one
              top-down step, no multi-stage decoder).
    Context : optional ContextModule (ablation switch) and optional ECA attention (ablation switch).
    Head    : 3x3 conv (width -> 64) + ReLU + 1x1 conv -> 1 + ReLU. Output stride 8.
    """

    def __init__(self, pretrained=True, width=96, context=True, dilations=(1, 2, 3), eca=False, out_bias_init=0.01):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        feats = torchvision.models.mobilenet_v3_large(weights=w).features
        self.stage8 = feats[:7]      # output stride 8, 40 channels
        self.stage16 = feats[7:13]   # output stride 16, 112 channels
        self.pretrained_source = f"torchvision {w} (features[:13])" if pretrained else None
        self.lat8 = ConvBNReLU(40, width, 1)
        self.lat16 = ConvBNReLU(112, width, 1)
        self.context = ContextModule(width, dilations) if context else nn.Identity()
        self.eca = ECA(width) if eca else nn.Identity()
        self.head = nn.Sequential(nn.Conv2d(width, 64, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(64, 1, 1), nn.ReLU())
        for m in self.head.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)
        nn.init.constant_(self.head[2].bias, out_bias_init)

    def forward(self, x):
        c8 = self.stage8(x)
        c16 = self.stage16(c8)
        y = self.lat8(c8) + F.interpolate(self.lat16(c16), size=c8.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.eca(self.context(y)))


def build_model(name, **kw):
    if name == "csrnet":
        return CSRNet(**kw)
    if name == "litedense":
        return LiteDense(**kw)
    raise ValueError(f"unknown model {name!r}")


def complexity(model, h, w, device="cpu"):
    """(parameters, GMACs) for one (1,3,h,w) input. fvcore counts one fused multiply-add as one 'flop', i.e. MACs."""
    from fvcore.nn import FlopCountAnalysis
    was_training = model.training
    model.eval()
    x = torch.zeros(1, 3, h, w, device=device)
    with torch.no_grad():
        fca = FlopCountAnalysis(model, x)
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        macs = fca.total()
    model.train(was_training)
    return count_params(model), macs / 1e9
