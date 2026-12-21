from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Fusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(
        self, features_a: torch.Tensor, features_b: torch.Tensor
    ) -> torch.Tensor:
        return self.block(
            torch.cat([features_a, features_b, torch.abs(features_a - features_b)], 1)
        )


class SiameseUNet(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32):
        super().__init__()
        c1, c2, c3, c4 = (base_channels * m for m in (1, 2, 4, 8))

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(c4, c4 * 2)

        self.fuse1 = Fusion(c1)
        self.fuse2 = Fusion(c2)
        self.fuse3 = Fusion(c3)
        self.fuse4 = Fusion(c4)

        self.up4 = nn.ConvTranspose2d(c4 * 2, c4, 2, 2)
        self.dec4 = DoubleConv(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, 2, 2)
        self.dec3 = DoubleConv(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, 2)
        self.dec2 = DoubleConv(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, 2)
        self.dec1 = DoubleConv(c1 * 2, c1)

        self.head = nn.Conv2d(c1, 1, 1)

    def _encode(self, x: torch.Tensor):
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        f4 = self.enc4(self.pool(f3))
        return f1, f2, f3, f4

    def forward(self, image_a: torch.Tensor, image_b: torch.Tensor) -> torch.Tensor:
        a1, a2, a3, a4 = self._encode(image_a)
        b1, b2, b3, b4 = self._encode(image_b)

        f1 = self.fuse1(a1, b1)
        f2 = self.fuse2(a2, b2)
        f3 = self.fuse3(a3, b3)
        f4 = self.fuse4(a4, b4)

        x = self.bottleneck(self.pool(f4))

        x = self.dec4(torch.cat([self.up4(x), f4], dim=1))
        x = self.dec3(torch.cat([self.up3(x), f3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), f2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), f1], dim=1))
        return self.head(x)
