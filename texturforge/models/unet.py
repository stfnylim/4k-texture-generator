"""FiLM-conditioned U-Net for diffuse-to-PBR map prediction."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

try:
    from .film import apply_film
except ImportError:  # pragma: no cover - supports direct script execution.
    from film import apply_film


class DownBlock(nn.Module):
    """A stride-2 convolutional encoder block."""

    def __init__(self, in_channels: int, out_channels: int, use_batchnorm: bool = True) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)]
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Encode an input feature map."""
        return self.net(x)


class ResidualBlock(nn.Module):
    """A two-convolution residual block for the bottleneck."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        """Apply residual refinement."""
        return self.activation(x + self.net(x))


class UpBlock(nn.Module):
    """A stride-2 transposed convolution decoder block with FiLM modulation."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
        """Upsample and apply FiLM after batch normalization."""
        x = self.conv(x)
        x = self.norm(x)
        x = apply_film(x, gamma, beta)
        return self.activation(x)


class FiLMUNet(nn.Module):
    """U-Net that predicts normal, roughness, displacement, and AO from diffuse input."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 6,
        encoder_channels: Sequence[int] = (64, 128, 256, 512),
        num_residual_blocks: int = 2,
    ) -> None:
        super().__init__()
        if len(encoder_channels) != 4:
            raise ValueError("The default TexturForge U-Net expects exactly four encoder channel values.")
        enc = list(encoder_channels)
        self.encoder_channels = enc
        self.down_blocks = nn.ModuleList(
            [
                DownBlock(in_channels, enc[0], use_batchnorm=False),
                DownBlock(enc[0], enc[1]),
                DownBlock(enc[1], enc[2]),
                DownBlock(enc[2], enc[3]),
            ]
        )
        self.bottleneck = nn.Sequential(*[ResidualBlock(enc[-1]) for _ in range(num_residual_blocks)])
        self.decoder_channels = [enc[2], enc[1], enc[0], enc[0]]
        decoder_inputs = [enc[3], enc[2] + enc[2], enc[1] + enc[1], enc[0] + enc[0]]
        self.up_blocks = nn.ModuleList(
            [UpBlock(in_ch, out_ch) for in_ch, out_ch in zip(decoder_inputs, self.decoder_channels, strict=True)]
        )
        self.final = nn.Sequential(nn.Conv2d(enc[0], out_channels, 1), nn.Tanh())

    def forward(self, x: Tensor, film_params: list[tuple[Tensor, Tensor]] | Tensor) -> Tensor:
        """Run a forward pass with either FiLM parameter tuples or a raw embedding-compatible tensor."""
        if not isinstance(film_params, list):
            raise TypeError("FiLMUNet.forward expects precomputed FiLM parameter tuples from FiLMConditioner.")
        if len(film_params) != len(self.up_blocks):
            raise ValueError(f"Expected {len(self.up_blocks)} FiLM parameter sets, got {len(film_params)}")
        features: list[Tensor] = []
        h = x
        for block in self.down_blocks:
            h = block(h)
            features.append(h)
        h = self.bottleneck(h)
        skip_features = [features[2], features[1], features[0], None]
        for index, block in enumerate(self.up_blocks):
            gamma, beta = film_params[index]
            h = block(h, gamma, beta)
            skip = skip_features[index]
            if skip is not None:
                if h.shape[-2:] != skip.shape[-2:]:
                    h = torch.nn.functional.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
                h = torch.cat([h, skip], dim=1)
        return self.final(h)


def build_unet_from_config(config: dict[str, object]) -> FiLMUNet:
    """Construct a FiLMUNet from a config dictionary."""
    encoder_channels = config.get("encoder_channels", [64, 128, 256, 512])
    residual_blocks = int(config.get("num_residual_blocks", 2))
    if not isinstance(encoder_channels, Sequence):
        raise TypeError("encoder_channels must be a sequence of integers")
    return FiLMUNet(encoder_channels=[int(channel) for channel in encoder_channels], num_residual_blocks=residual_blocks)
