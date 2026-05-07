"""Loss functions for TexturForge training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torchvision import models


@dataclass
class MapLossBreakdown:
    """Per-map L1 losses for logging."""

    normal: float
    roughness: float
    displacement: float
    ao: float


class WeightedPBRL1Loss(nn.Module):
    """Per-map weighted L1 loss for 6-channel PBR predictions."""

    def __init__(self, map_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)) -> None:
        super().__init__()
        self.map_weights = map_weights
        self.l1 = nn.L1Loss()
        self.last_breakdown = MapLossBreakdown(0.0, 0.0, 0.0, 0.0)

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute weighted L1 across normal, roughness, displacement, and AO."""
        normal_loss = self.l1(prediction[:, 0:3], target[:, 0:3])
        roughness_loss = self.l1(prediction[:, 3:4], target[:, 3:4])
        displacement_loss = self.l1(prediction[:, 4:5], target[:, 4:5])
        ao_loss = self.l1(prediction[:, 5:6], target[:, 5:6])
        self.last_breakdown = MapLossBreakdown(
            float(normal_loss.detach().cpu()),
            float(roughness_loss.detach().cpu()),
            float(displacement_loss.detach().cpu()),
            float(ao_loss.detach().cpu()),
        )
        weights = self.map_weights
        return (
            weights[0] * normal_loss
            + weights[1] * roughness_loss
            + weights[2] * displacement_loss
            + weights[3] * ao_loss
        )


def normal_detail_loss(prediction: Tensor, target: Tensor) -> Tensor:
    """Match normal-map spatial gradients so neutral normals cannot satisfy the loss."""
    pred_normal = prediction[:, 0:3]
    target_normal = target[:, 0:3]
    pred_dx = pred_normal[:, :, :, 1:] - pred_normal[:, :, :, :-1]
    target_dx = target_normal[:, :, :, 1:] - target_normal[:, :, :, :-1]
    pred_dy = pred_normal[:, :, 1:, :] - pred_normal[:, :, :-1, :]
    target_dy = target_normal[:, :, 1:, :] - target_normal[:, :, :-1, :]
    return torch.nn.functional.l1_loss(pred_dx, target_dx) + torch.nn.functional.l1_loss(pred_dy, target_dy)


class VGGFeatureExtractor(nn.Module):
    """Frozen VGG-16 feature extractor for relu1_2, relu2_2, and relu3_3."""

    def __init__(self) -> None:
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1
        vgg = models.vgg16(weights=weights).features.eval()
        for parameter in vgg.parameters():
            parameter.requires_grad_(False)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(*[vgg[i] for i in range(4)]),
                nn.Sequential(*[vgg[i] for i in range(4, 9)]),
                nn.Sequential(*[vgg[i] for i in range(9, 16)]),
            ]
        )
        mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def normalize(self, image: Tensor) -> Tensor:
        """Convert [-1, 1] RGB tensors to ImageNet-normalized [0, 1] tensors."""
        image = (image + 1.0) * 0.5
        return (image - self.mean) / self.std

    def forward(self, image: Tensor) -> list[Tensor]:
        """Extract frozen VGG features."""
        h = self.normalize(image)
        outputs: list[Tensor] = []
        for block in self.blocks:
            h = block(h)
            outputs.append(h)
        return outputs


class PerceptualLoss(nn.Module):
    """VGG perceptual loss applied to normal map RGB channels only."""

    def __init__(self) -> None:
        super().__init__()
        self.extractor = VGGFeatureExtractor()
        self.l1 = nn.L1Loss()

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute feature-space L1 loss for predicted and target normals."""
        pred_features = self.extractor(prediction[:, 0:3])
        target_features = self.extractor(target[:, 0:3])
        loss = prediction.new_tensor(0.0)
        for pred, tgt in zip(pred_features, target_features, strict=True):
            loss = loss + self.l1(pred, tgt)
        return loss / len(pred_features)


class PatchGANDiscriminator(nn.Module):
    """70x70 PatchGAN discriminator for optional future adversarial training."""

    def __init__(self, input_channels: int = 9) -> None:
        super().__init__()

        def block(in_channels: int, out_channels: int, normalize: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(input_channels, 64, normalize=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1),
        )

    def forward(self, diffuse: Tensor, pbr: Tensor) -> Tensor:
        """Discriminate concatenated diffuse input and generated/target PBR maps."""
        return self.net(torch.cat([diffuse, pbr], dim=1))


def lsgan_loss(prediction: Tensor, target_is_real: bool) -> Tensor:
    """Compute least-squares GAN loss."""
    target = torch.ones_like(prediction) if target_is_real else torch.zeros_like(prediction)
    return torch.mean((prediction - target) ** 2)
