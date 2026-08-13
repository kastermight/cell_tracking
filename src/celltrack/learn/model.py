"""A scalable 3D U-Net that regresses a cell-center heatmap.

Default (base=16, depth=3) is the light model that trains on a 15 GB T4.
Increase ``base`` (channel width) and/or ``depth`` (down/up levels) to scale up
on larger GPUs (A100/H100). GroupNorm keeps it batch-size-robust; sigmoid output
in [0, 1].
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.ReLU(inplace=True),
        nn.Conv3d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(min(8, cout), cout),
        nn.ReLU(inplace=True),
    )


class UNet3D(nn.Module):
    """Configurable 3D U-Net.

    Parameters
    ----------
    in_ch : input channels (1 for grayscale volumes).
    base  : channel width of the first encoder level; doubles each level.
    depth : number of down/up levels (default 3 == the original light model).
    """

    def __init__(self, in_ch: int = 1, base: int = 16, depth: int = 3):
        super().__init__()
        self.depth = depth
        self.pool = nn.MaxPool3d(2)

        # Encoder blocks: channels base, base*2, ..., base*2^(depth-1)
        enc_channels = [in_ch] + [base * (2 ** i) for i in range(depth)]
        self.encoders = nn.ModuleList(
            _block(enc_channels[i], enc_channels[i + 1]) for i in range(depth)
        )

        # Bottleneck: base*2^depth
        bott_c = base * (2 ** depth)
        self.bott = _block(base * (2 ** (depth - 1)), bott_c)

        # Decoder: upsample then fuse with matching encoder skip.
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        prev = bott_c
        for i in reversed(range(depth)):
            skip_c = base * (2 ** i)
            self.ups.append(nn.ConvTranspose3d(prev, skip_c, 2, stride=2))
            self.decoders.append(_block(skip_c * 2, skip_c))
            prev = skip_c

        self.head = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        skips = []
        h = x
        for enc in self.encoders:
            h = enc(h)
            skips.append(h)
            h = self.pool(h)
        h = self.bott(h)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            h = up(h)
            h = dec(torch.cat([h, skip], dim=1))
        return torch.sigmoid(self.head(h))


def remap_legacy_state_dict(sd: dict, depth: int = 3) -> dict:
    """Remap old (enc1/enc2/enc3/up3/dec3...) checkpoints to the new module names.

    The original fixed 3-level model named layers enc1..enc3, bott, up3/dec3,
    up2/dec2, up1/dec1, head. The scalable model uses encoders.{i}, decoders.{j},
    ups.{j}. This lets pre-refactor checkpoints (e.g. unet_dim.pt) load.
    """
    if not any(k.startswith("enc1.") for k in sd):
        return sd  # already new-style
    enc_map = {f"enc{i+1}.": f"encoders.{i}." for i in range(depth)}
    # Decoders/ups were named by level index counting down (up3->first, etc.).
    dec_map = {}
    for j, level in enumerate(reversed(range(depth))):  # j=0 -> level depth-1
        dec_map[f"up{level+1}."] = f"ups.{j}."
        dec_map[f"dec{level+1}."] = f"decoders.{j}."
    out = {}
    for k, v in sd.items():
        nk = k
        for old, new in {**enc_map, **dec_map}.items():
            if k.startswith(old):
                nk = new + k[len(old):]
                break
        out[nk] = v
    return out
