"""Train the FiLM-conditioned diffuse-to-PBR pix2pix model."""

from __future__ import annotations

import argparse
import json
import logging
import random
import textwrap
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw, ImageFont
from torch import Tensor
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision.utils import make_grid
from tqdm import tqdm

try:
    from models.film import FiLMConditioner
    from models.losses import PerceptualLoss, WeightedPBRL1Loss, normal_detail_loss
    from models.unet import FiLMUNet
    from training.dataset import create_dataloaders, seed_everything
except ImportError:  # pragma: no cover - package import fallback.
    from ..models.film import FiLMConditioner
    from ..models.losses import PerceptualLoss, WeightedPBRL1Loss, normal_detail_loss
    from ..models.unet import FiLMUNet
    from .dataset import create_dataloaders, seed_everything


LOG = logging.getLogger(__name__)


def tensor_to_preview(tensor: Tensor) -> Tensor:
    """Convert [-1, 1] tensors to [0, 1] preview tensors."""
    return torch.clamp((tensor.detach().cpu() + 1.0) * 0.5, 0.0, 1.0)


def scalar_to_rgb(tensor: Tensor) -> Tensor:
    """Repeat a single-channel map as RGB for grid visualization."""
    return tensor.repeat(1, 3, 1, 1)


def load_grid_font(size: int) -> ImageFont.ImageFont:
    """Load a readable font for validation grids."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def tensor_grid_to_image(grid: Tensor) -> Image.Image:
    """Convert a CHW grid tensor in [0, 1] to a PIL RGB image."""
    image_tensor = torch.clamp(grid.detach().cpu(), 0.0, 1.0)
    array = image_tensor.mul(255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def draw_centered_multiline(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    center_x: int,
    top: int,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
) -> None:
    """Draw centered multiline text."""
    y = top
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font)
        width = box[2] - box[0]
        draw.text((center_x - width // 2, y), line, font=font, fill=fill)
        y += box[3] - box[1] + 3


def save_annotated_sample_grid(
    rows: Tensor,
    captions: list[str],
    output_path: Path,
    row_labels: list[str],
    ncols: int = 4,
    padding: int = 2,
) -> None:
    """Save a validation grid annotated with captions and row labels."""
    grid = make_grid(rows, nrow=ncols, padding=padding)
    grid_image = tensor_grid_to_image(grid)
    tile_width = int(rows.shape[-1])
    tile_height = int(rows.shape[-2])
    top_strip = 64
    left_strip = 150
    canvas = Image.new("RGB", (grid_image.width + left_strip, grid_image.height + top_strip), (25, 25, 28))
    canvas.paste(grid_image, (left_strip, top_strip))
    draw = ImageDraw.Draw(canvas)
    caption_font = load_grid_font(15)
    label_font = load_grid_font(14)
    title_font = load_grid_font(13)
    draw.text((12, 10), "caption", font=title_font, fill=(185, 185, 190))
    for col, caption in enumerate(captions[:ncols]):
        x0 = left_strip + padding + col * (tile_width + padding)
        center_x = x0 + tile_width // 2
        wrapped = textwrap.wrap(caption or "(no caption)", width=24, max_lines=2, placeholder="...")
        draw_centered_multiline(draw, wrapped, center_x, 10, caption_font, (235, 235, 240))
    for row, label in enumerate(row_labels):
        y0 = top_strip + padding + row * (tile_height + padding)
        box = draw.textbbox((0, 0), label, font=label_font)
        text_height = box[3] - box[1]
        draw.text((12, y0 + tile_height // 2 - text_height // 2), label, font=label_font, fill=(220, 220, 225))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def select_diverse_validation_batch(
    val_loader: torch.utils.data.DataLoader[dict[str, Any]],
    sample_count: int = 4,
    seed: int = 0,
) -> tuple[Tensor, Tensor, list[str]]:
    """Select validation samples from distinct caption groups when possible."""
    dataset = val_loader.dataset
    if hasattr(dataset, "dataset") and hasattr(dataset, "indices"):
        base_dataset = dataset.dataset
        subset_indices = list(dataset.indices)
        records = getattr(base_dataset, "records", None)
        if records and subset_indices:
            rng = random.Random(seed)
            caption_to_positions: dict[str, list[int]] = {}
            for local_position, record_index in enumerate(subset_indices):
                record = records[int(record_index)]
                material_id = str(record.get("material_id") or "")
                caption = str(record.get("caption") or material_id or local_position)
                key = caption.strip().lower() or material_id or str(local_position)
                caption_to_positions.setdefault(key, []).append(local_position)
            keys = sorted(caption_to_positions)
            rng.shuffle(keys)
            selected_positions = [rng.choice(caption_to_positions[key]) for key in keys[:sample_count]]
            if len(selected_positions) < sample_count:
                stride = max(1, len(subset_indices) // sample_count)
                for position in range(0, len(subset_indices), stride):
                    if position not in selected_positions:
                        selected_positions.append(position)
                    if len(selected_positions) >= sample_count:
                        break
            items = [dataset[position] for position in selected_positions[:sample_count]]
            diffuse = torch.stack([item["diffuse"] for item in items], dim=0)
            target = torch.stack([item["target"] for item in items], dim=0)
            captions = [str(item.get("caption") or item.get("material_id") or "") for item in items]
            return diffuse, target, captions
    batch = next(iter(val_loader))
    return batch["diffuse"][:sample_count], batch["target"][:sample_count], list(batch["caption"][:sample_count])


@torch.no_grad()
def save_sample_grid(
    unet: FiLMUNet,
    film: FiLMConditioner,
    val_loader: torch.utils.data.DataLoader[dict[str, Any]],
    device: torch.device,
    output_path: Path,
    sample_seed: int = 0,
) -> None:
    """Save a validation comparison grid for four patches."""
    unet.eval()
    diffuse_cpu, target_cpu, captions = select_diverse_validation_batch(val_loader, sample_count=4, seed=sample_seed)
    diffuse = diffuse_cpu.to(device)
    target = target_cpu.to(device)
    embeddings = film.cached_embedding(captions, device)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        prediction = unet(diffuse, film(embeddings))
    panels = [
        tensor_to_preview(diffuse),
        tensor_to_preview(prediction[:, 0:3]),
        tensor_to_preview(target[:, 0:3]),
        scalar_to_rgb(tensor_to_preview(prediction[:, 3:4])),
        scalar_to_rgb(tensor_to_preview(target[:, 3:4])),
        scalar_to_rgb(tensor_to_preview(prediction[:, 4:5])),
        scalar_to_rgb(tensor_to_preview(target[:, 4:5])),
    ]
    rows = torch.cat(panels, dim=0)
    row_labels = [
        "input diffuse",
        "pred normal",
        "target normal",
        "pred roughness",
        "target roughness",
        "pred displacement",
        "target displacement",
    ]
    save_annotated_sample_grid(rows, captions, output_path, row_labels)


def validate(
    unet: FiLMUNet,
    film: FiLMConditioner,
    loader: torch.utils.data.DataLoader[dict[str, Any]],
    l1_loss: WeightedPBRL1Loss,
    perceptual_loss: PerceptualLoss,
    perceptual_weight: float,
    normal_detail_weight: float,
    device: torch.device,
    max_batches: int = 0,
) -> dict[str, float]:
    """Run validation and return averaged losses."""
    unet.eval()
    totals = {"total": 0.0, "l1": 0.0, "perceptual": 0.0, "normal_detail": 0.0}
    batches = 0
    with torch.no_grad():
        for batch in loader:
            diffuse = batch["diffuse"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            captions = list(batch["caption"])
            embeddings = film.cached_embedding(captions, device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                prediction = unet(diffuse, film(embeddings))
                l1 = l1_loss(prediction, target)
                perceptual = perceptual_loss(prediction, target)
                detail = normal_detail_loss(prediction, target)
                total = l1 + perceptual_weight * perceptual + normal_detail_weight * detail
            totals["total"] += float(total.detach().cpu())
            totals["l1"] += float(l1.detach().cpu())
            totals["perceptual"] += float(perceptual.detach().cpu())
            totals["normal_detail"] += float(detail.detach().cpu())
            batches += 1
            if max_batches and batches >= max_batches:
                break
    return {key: value / max(1, batches) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    unet: FiLMUNet,
    film: FiLMConditioner,
    optimizer: Adam,
    scheduler: CosineAnnealingLR,
    epoch: int,
    best_val_loss: float,
    config: dict[str, Any],
) -> None:
    """Save a training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "unet": unet.state_dict(),
            "film_mlps": film.mlps.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "config": config,
        },
        path,
    )


def load_checkpoint(
    checkpoint: Path,
    unet: FiLMUNet,
    film: FiLMConditioner,
    optimizer: Adam | None = None,
    scheduler: CosineAnnealingLR | None = None,
    device: torch.device | None = None,
) -> tuple[int, float, dict[str, Any]]:
    """Load a checkpoint and return next epoch plus best validation loss."""
    payload = torch.load(checkpoint, map_location=device or "cpu", weights_only=False)
    unet.load_state_dict(payload["unet"])
    if "film_mlps" in payload:
        film.mlps.load_state_dict(payload["film_mlps"])
    if optimizer and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler and "scheduler" in payload:
        scheduler.load_state_dict(payload["scheduler"])
    return int(payload.get("epoch", 0)) + 1, float(payload.get("best_val_loss", float("inf"))), dict(payload.get("config") or {})


def objective_changed(old_config: dict[str, Any], args: argparse.Namespace) -> bool:
    """Return true when resumed checkpoint used a different loss objective."""
    if not old_config:
        return False
    old_map_weights = str(old_config.get("map_weights", ""))
    current_map_weights = str(args.map_weights)
    old_detail_weight = float(old_config.get("normal_detail_weight", 0.0))
    return old_map_weights != current_map_weights or old_detail_weight != float(args.normal_detail_weight)


def train_pix2pix(args: argparse.Namespace) -> Path:
    """Train the pix2pix model from parsed CLI arguments."""
    seed_everything(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s: %(message)s",
        handlers=[logging.FileHandler(output_dir / "training.log", encoding="utf-8"), logging.StreamHandler()],
    )
    map_weights = tuple(float(value) for value in args.map_weights.split(","))
    if len(map_weights) != 4:
        raise ValueError("--map-weights must contain four comma-separated values")
    config = vars(args).copy()
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    train_loader, val_loader, dataset = create_dataloaders(
        Path(args.metadata),
        Path(args.patches_dir),
        batch_size=args.batch_size,
        seed=args.seed,
        clip_model_name=args.clip_model,
    )
    captions = [str(record.get("caption") or record.get("material_id") or "") for record in dataset.records]
    film = FiLMConditioner([256, 128, 64, 64], args.clip_model, device=device).to(device)
    film.precompute(captions, device)
    unet = FiLMUNet(encoder_channels=args.encoder_channels).to(device)
    l1_loss = WeightedPBRL1Loss(map_weights).to(device)
    perceptual_loss = PerceptualLoss().to(device).eval()
    optimizer = Adam(list(unet.parameters()) + list(film.mlps.parameters()), lr=args.lr, betas=(0.5, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    start_epoch = 1
    best_val = float("inf")
    if args.resume:
        start_epoch, best_val, checkpoint_config = load_checkpoint(Path(args.resume), unet, film, optimizer, scheduler, device)
        if objective_changed(checkpoint_config, args):
            LOG.info("Resetting best validation loss because loss weights changed after resume.")
            best_val = float("inf")
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(output_dir / "tensorboard")
    for epoch in range(start_epoch, args.epochs + 1):
        unet.train()
        running = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for step, batch in enumerate(progress, start=1):
            diffuse = batch["diffuse"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            captions_batch = list(batch["caption"])
            embeddings = film.cached_embedding(captions_batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
                prediction = unet(diffuse, film(embeddings))
                l1 = l1_loss(prediction, target) * args.l1_weight
                perceptual = perceptual_loss(prediction, target)
                normal_detail = normal_detail_loss(prediction, target)
                total = l1 + args.perceptual_weight * perceptual + args.normal_detail_weight * normal_detail
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(unet.parameters()) + list(film.mlps.parameters()), args.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            running += float(total.detach().cpu())
            if step % 50 == 0:
                breakdown = l1_loss.last_breakdown
                LOG.info(
                    "epoch=%d step=%d total=%.5f l1=%.5f perceptual=%.5f normal_detail=%.5f normal=%.5f roughness=%.5f displacement=%.5f ao=%.5f",
                    epoch,
                    step,
                    float(total.detach().cpu()),
                    float(l1.detach().cpu()),
                    float(perceptual.detach().cpu()),
                    float(normal_detail.detach().cpu()),
                    breakdown.normal,
                    breakdown.roughness,
                    breakdown.displacement,
                    breakdown.ao,
                )
            progress.set_postfix(loss=f"{running / step:.4f}")
            if args.max_train_batches and step >= args.max_train_batches:
                LOG.info("Stopping epoch early after --max-train-batches=%d", args.max_train_batches)
                break
        scheduler.step()
        metrics = validate(unet, film, val_loader, l1_loss, perceptual_loss, args.perceptual_weight, args.normal_detail_weight, device, args.max_val_batches)
        LOG.info(
            "validation epoch=%d total=%.5f l1=%.5f perceptual=%.5f normal_detail=%.5f",
            epoch,
            metrics["total"],
            metrics["l1"],
            metrics["perceptual"],
            metrics["normal_detail"],
        )
        save_sample_grid(unet, film, val_loader, device, output_dir / "samples" / f"epoch_{epoch:04d}.png", sample_seed=args.seed + epoch)
        if writer:
            writer.add_scalar("loss/train", running / max(1, len(train_loader)), epoch)
            writer.add_scalar("loss/val_total", metrics["total"], epoch)
            writer.add_scalar("loss/val_l1", metrics["l1"], epoch)
            writer.add_scalar("loss/val_perceptual", metrics["perceptual"], epoch)
        if metrics["total"] < best_val:
            best_val = metrics["total"]
            save_checkpoint(output_dir / "checkpoints" / "best.pt", unet, film, optimizer, scheduler, epoch, best_val, config)
        save_checkpoint(output_dir / "checkpoints" / "last.pt", unet, film, optimizer, scheduler, epoch, best_val, config)
        save_checkpoint(output_dir / "checkpoints" / f"epoch_{epoch:04d}.pt", unet, film, optimizer, scheduler, epoch, best_val, config)
    if writer:
        writer.close()
    return output_dir / "checkpoints" / "best.pt"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the pix2pix training parser."""
    parser = argparse.ArgumentParser(description="Train TexturForge diffuse-to-PBR pix2pix model.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--patches-dir", required=True)
    parser.add_argument("--output-dir", "--output", dest="output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--l1-weight", type=float, default=1.0)
    parser.add_argument("--perceptual-weight", type=float, default=0.1)
    parser.add_argument("--normal-detail-weight", type=float, default=1.0)
    parser.add_argument("--map-weights", default="3.0,1.0,1.0,1.0")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Compatibility option; all epochs are always saved.")
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--encoder-channels", type=lambda value: [int(v) for v in value.split(",")], default=[64, 128, 256, 512])
    parser.add_argument("--device")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug option: stop each epoch after N train batches.")
    parser.add_argument("--max-val-batches", type=int, default=0, help="Debug option: stop validation after N batches.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run pix2pix training from CLI arguments."""
    args = build_arg_parser().parse_args(argv)
    train_pix2pix(args)


if __name__ == "__main__":
    main()
