"""U-Net encoder-decoder architecture for 128x128 face restoration."""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two consecutive (Conv2d -> BatchNorm2d -> ReLU) blocks."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class UNet(nn.Module):
    """Five-stage U-Net with skip connections for image-to-image face restoration.

    Args:
        in_channels: Number of input image channels (default: 3 for RGB).
        out_channels: Number of output image channels (default: 3 for RGB).
        base_channels: Channel width at the top encoder stage (default: 64).
        use_sigmoid: If True, constrain outputs to [0, 1] with a Sigmoid layer.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 64,
        use_sigmoid: bool = True,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        c5 = base_channels * 16

        # Encoder
        self.dconv_down1 = DoubleConv(in_channels, c1)
        self.dconv_down2 = DoubleConv(c1, c2)
        self.dconv_down3 = DoubleConv(c2, c3)
        self.dconv_down4 = DoubleConv(c3, c4)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.dconv_bottleneck = DoubleConv(c4, c5)

        # Decoder
        self.up_trans1 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dconv_up1 = DoubleConv(c4 * 2, c4)

        self.up_trans2 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dconv_up2 = DoubleConv(c3 * 2, c3)

        self.up_trans3 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dconv_up3 = DoubleConv(c2 * 2, c2)

        self.up_trans4 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dconv_up4 = DoubleConv(c1 * 2, c1)

        # Output projection
        self.out = nn.Conv2d(c1, out_channels, kernel_size=1)
        self.activation = nn.Sigmoid() if use_sigmoid else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        conv4 = self.dconv_down4(x)
        x = self.maxpool(conv4)

        x = self.dconv_bottleneck(x)

        x = self.up_trans1(x)
        x = self.dconv_up1(torch.cat([x, conv4], dim=1))

        x = self.up_trans2(x)
        x = self.dconv_up2(torch.cat([x, conv3], dim=1))

        x = self.up_trans3(x)
        x = self.dconv_up3(torch.cat([x, conv2], dim=1))

        x = self.up_trans4(x)
        x = self.dconv_up4(torch.cat([x, conv1], dim=1))

        return self.activation(self.out(x))

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
