"""The U-Net: a convolutional network that labels every pixel using its neighbourhood.

Shape of the "U"::

    input (14 features) ─ enc 32 ──────────────────────────────── dec 32 ─ 1x1 conv ─ cloud logit
                            └ pool ─ enc 64 ──────────────── dec 64 ┘
                                       └ pool ─ enc 128 ─ dec 128 ┘
                                                 └ pool ─ bottleneck 256 ┘

- **Encoder** (left side): convolutions look at 3x3 neighbourhoods; each pooling step halves the
  image, so deeper layers "see" wider areas (context: is this pixel at the edge of a big cloud?).
- **Decoder** (right side): upsamples back to full resolution.
- **Skip connections** (horizontal lines): copy the fine details of each encoder level to the
  decoder, so the output keeps sharp cloud edges.

The network is fully convolutional: trained on 64x64 crops, it runs on whole 188x366 images
(padded to a multiple of 2**depth).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions, each followed by batch normalisation and ReLU."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_channels: int, base_channels: int = 32, depth: int = 3) -> None:
        super().__init__()
        self.depth = depth
        widths = [base_channels * 2**i for i in range(depth + 1)]  # e.g. 32, 64, 128, 256
        self.encoders = nn.ModuleList()
        c = in_channels
        for w in widths[:-1]:
            self.encoders.append(ConvBlock(c, w))
            c = w
        self.bottleneck = ConvBlock(widths[-2], widths[-1])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for w_low, w in zip(reversed(widths[1:]), reversed(widths[:-1]), strict=True):
            self.ups.append(nn.ConvTranspose2d(w_low, w, 2, stride=2))
            self.decoders.append(ConvBlock(2 * w, w))  # 2*w: upsampled + skip connection
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, features, H, W) -> cloud logits (batch, H, W). H, W divisible by 2**depth."""
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x).squeeze(1)


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, ignore: int = 255) -> torch.Tensor:
    """Binary cross-entropy over labelled pixels only (``ignore`` = no Cloud Mask label)."""
    ok = labels != ignore
    if not ok.any():
        return logits.sum() * 0.0  # keeps the graph valid for an all-ignored batch
    return F.binary_cross_entropy_with_logits(logits[ok], labels[ok].float())


@torch.no_grad()
def predict_proba(
    model: UNet, features: torch.Tensor, batch_size: int = 16, amp: bool = True
) -> torch.Tensor:
    """Cloud probability for whole images (t, features, H, W) -> (t, H, W), any H and W.

    Images are padded (reflect) to a multiple of 2**depth, run in batches, then cropped back.
    """
    model.eval()
    device = next(model.parameters()).device
    m = 2**model.depth
    _, _, h, w = features.shape
    ph, pw = (-h) % m, (-w) % m
    out = []
    for i in range(0, features.shape[0], batch_size):
        x = features[i : i + batch_size].to(device, dtype=torch.float32)
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        out.append(torch.sigmoid(logits.float())[:, :h, :w].cpu())
    return torch.cat(out)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
