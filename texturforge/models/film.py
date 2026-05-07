"""FiLM text conditioning using a frozen CLIP text encoder."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import torch
from torch import Tensor, nn
from transformers import CLIPTextModel, CLIPTokenizer


LOG = logging.getLogger(__name__)


class FiLMConditioner(nn.Module):
    """Encode captions with frozen CLIP and produce FiLM parameters per decoder block."""

    def __init__(
        self,
        block_channels: list[int],
        clip_model_name: str = "openai/clip-vit-large-patch14",
        device: str | torch.device = "cuda",
        embedding_dim: int = 768,
    ) -> None:
        super().__init__()
        self.block_channels = block_channels
        self.clip_model_name = clip_model_name
        self.embedding_dim = embedding_dim
        self.tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
        self.text_encoder = CLIPTextModel.from_pretrained(clip_model_name, torch_dtype=torch.float16)
        self.text_encoder.eval()
        self.text_encoder.requires_grad_(False)
        self.text_encoder.to(device)
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_dim, 256),
                    nn.ReLU(inplace=True),
                    nn.Linear(256, 2 * channels),
                )
                for channels in block_channels
            ]
        )
        self.embedding_cache: dict[str, Tensor] = {}

    @property
    def clip_device(self) -> torch.device:
        """Return the device that hosts the CLIP text encoder."""
        return next(self.text_encoder.parameters()).device

    def tokenize(self, captions: list[str] | str) -> dict[str, Tensor]:
        """Tokenize captions for the CLIP text encoder."""
        if isinstance(captions, str):
            captions = [captions]
        tokens = self.tokenizer(captions, padding=True, truncation=True, return_tensors="pt")
        return {key: value.to(self.clip_device) for key, value in tokens.items()}

    @torch.no_grad()
    def encode_captions(self, captions: list[str] | str) -> Tensor:
        """Encode captions to pooled CLIP embeddings in float32."""
        tokens = self.tokenize(captions)
        with torch.amp.autocast("cuda", enabled=self.clip_device.type == "cuda", dtype=torch.float16):
            output = self.text_encoder(**tokens)
            pooled = output.pooler_output
        return pooled.float()

    @torch.no_grad()
    def precompute(self, captions: Iterable[str], device: str | torch.device | None = None) -> dict[str, Tensor]:
        """Precompute and cache CLIP embeddings for unique captions."""
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        unique = sorted({caption or "" for caption in captions})
        for caption in unique:
            if caption not in self.embedding_cache:
                embedding = self.encode_captions(caption).squeeze(0).to(target_device)
                self.embedding_cache[caption] = embedding
        return self.embedding_cache

    def cached_embedding(self, captions: list[str], device: str | torch.device) -> Tensor:
        """Return a batch of cached embeddings, encoding missing captions on demand."""
        target_device = torch.device(device)
        missing = [caption for caption in captions if caption not in self.embedding_cache]
        if missing:
            self.precompute(missing, target_device)
        return torch.stack([self.embedding_cache[caption or ""].to(target_device) for caption in captions], dim=0)

    def film_parameters(self, embedding: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Project text embeddings to per-block gamma and beta tensors."""
        params: list[tuple[Tensor, Tensor]] = []
        embedding = embedding.float()
        for mlp in self.mlps:
            gamma_beta = mlp(embedding)
            gamma, beta = gamma_beta.chunk(2, dim=1)
            params.append((gamma[..., None, None], beta[..., None, None]))
        return params

    def forward(self, embedding: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Return FiLM parameters from a batch of text embeddings."""
        return self.film_parameters(embedding)


def apply_film(features: Tensor, gamma: Tensor, beta: Tensor) -> Tensor:
    """Apply FiLM modulation after normalization."""
    return (1.0 + gamma) * features + beta
