"""Patch dataset and dataloader helpers for PBR texture training."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from transformers import CLIPTokenizer


CORE_MAPS = ("diffuse", "normal", "roughness", "displacement", "ao")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read metadata JSONL records."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
    return records


def image_to_tensor(path: Path, mode: str) -> Tensor:
    """Load an image and normalize it to a [-1, 1] CHW tensor."""
    with Image.open(path) as image:
        image = image.convert(mode)
        array = np.asarray(image).astype(np.float32)
    if array.ndim == 2:
        array = array[..., None]
    tensor = torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1.0
    return tensor.contiguous()


def apply_spatial_augmentation(diffuse: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Apply aligned random flips/rotations and correct normal channels."""
    if random.random() < 0.5:
        diffuse = torch.flip(diffuse, dims=(2,))
        target = torch.flip(target, dims=(2,))
        target[0] = -target[0]
    if random.random() < 0.5:
        diffuse = torch.flip(diffuse, dims=(1,))
        target = torch.flip(target, dims=(1,))
        target[1] = -target[1]
    if random.random() < 0.5:
        rotation = random.choice([90, 180, 270])
        if rotation == 90:
            diffuse = torch.rot90(diffuse, k=-1, dims=(1, 2))
            target = torch.rot90(target, k=-1, dims=(1, 2))
            old_x = target[0].clone()
            old_y = target[1].clone()
            target[0] = -old_y
            target[1] = old_x
        elif rotation == 180:
            diffuse = torch.rot90(diffuse, k=2, dims=(1, 2))
            target = torch.rot90(target, k=2, dims=(1, 2))
            target[0] = -target[0]
            target[1] = -target[1]
        else:
            diffuse = torch.rot90(diffuse, k=1, dims=(1, 2))
            target = torch.rot90(target, k=1, dims=(1, 2))
            old_x = target[0].clone()
            old_y = target[1].clone()
            target[0] = old_y
            target[1] = -old_x
    return diffuse.contiguous(), target.contiguous()


class PBRPatchDataset(Dataset[dict[str, Any]]):
    """Load aligned diffuse/PBR patch sets from TexturForge metadata.jsonl."""

    def __init__(
        self,
        metadata: Path,
        patches_dir: Path,
        augment: bool = False,
        clip_model_name: str = "openai/clip-vit-large-patch14",
        tokenizer: CLIPTokenizer | None = None,
        return_tokens: bool = True,
    ) -> None:
        self.metadata_path = metadata
        self.patches_dir = patches_dir
        self.records = read_jsonl(metadata)
        self.augment = augment
        self.tokenizer = tokenizer or CLIPTokenizer.from_pretrained(clip_model_name)
        self.return_tokens = return_tokens

    def __len__(self) -> int:
        """Return the number of patch sets."""
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one patch set and return tensors plus caption metadata."""
        record = self.records[index]
        diffuse = image_to_tensor(self.patches_dir / record["diffuse"], "RGB")
        normal = image_to_tensor(self.patches_dir / record["normal"], "RGB")
        roughness = image_to_tensor(self.patches_dir / record["roughness"], "L")
        displacement = image_to_tensor(self.patches_dir / record["displacement"], "L")
        ao = image_to_tensor(self.patches_dir / record["ao"], "L")
        target = torch.cat([normal, roughness, displacement, ao], dim=0)
        if self.augment:
            diffuse, target = apply_spatial_augmentation(diffuse, target)
        caption = str(record.get("caption") or record.get("material_id") or "")
        item: dict[str, Any] = {
            "diffuse": diffuse,
            "target": target,
            "caption": caption,
            "material_id": record.get("material_id", ""),
            "patch_id": record.get("patch_id", ""),
        }
        if self.return_tokens:
            tokens = self.tokenizer(caption, padding="max_length", truncation=True, return_tensors="pt")
            item["input_ids"] = tokens["input_ids"].squeeze(0)
            item["attention_mask"] = tokens["attention_mask"].squeeze(0)
        return item


def split_indices_by_material(records: list[dict[str, Any]], train_ratio: float = 0.9, seed: int = 42) -> tuple[list[int], list[int]]:
    """Split patch indices by material_id so material patches never cross splits."""
    material_to_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        material_to_indices[str(record.get("material_id", index))].append(index)
    material_ids = sorted(material_to_indices)
    rng = random.Random(seed)
    rng.shuffle(material_ids)
    split_at = max(1, int(len(material_ids) * train_ratio)) if len(material_ids) > 1 else len(material_ids)
    train_materials = set(material_ids[:split_at])
    train_indices: list[int] = []
    val_indices: list[int] = []
    for material_id, indices in material_to_indices.items():
        if material_id in train_materials:
            train_indices.extend(indices)
        else:
            val_indices.extend(indices)
    if not val_indices and train_indices:
        val_indices = train_indices[-min(len(train_indices), 8) :]
        train_indices = train_indices[: -len(val_indices)] or val_indices
    return train_indices, val_indices


def create_dataloaders(
    metadata: Path,
    patches_dir: Path,
    batch_size: int = 16,
    train_ratio: float = 0.9,
    seed: int = 42,
    num_workers: int = 4,
    clip_model_name: str = "openai/clip-vit-large-patch14",
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], PBRPatchDataset]:
    """Create train/validation dataloaders with a material-level split."""
    tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
    train_dataset = PBRPatchDataset(metadata, patches_dir, augment=True, clip_model_name=clip_model_name, tokenizer=tokenizer, return_tokens=False)
    eval_dataset = PBRPatchDataset(metadata, patches_dir, augment=False, clip_model_name=clip_model_name, tokenizer=tokenizer, return_tokens=False)
    train_indices, val_indices = split_indices_by_material(train_dataset.records, train_ratio, seed)
    persistent = num_workers > 0
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        Subset(eval_dataset, val_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    return train_loader, val_loader, train_dataset
