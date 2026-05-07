"""Train a Stable Diffusion 1.5 LoRA for text-to-diffuse texture patches."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.optimization import get_cosine_schedule_with_warmup
from PIL import Image
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import make_grid, save_image
from tqdm import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

try:
    from training.dataset import read_jsonl, seed_everything
except ImportError:  # pragma: no cover - package import fallback.
    from .dataset import read_jsonl, seed_everything


LOG = logging.getLogger(__name__)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapper for a frozen linear projection."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: int = 32) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.lora_down = nn.Linear(base.in_features, rank, bias=False)
        self.lora_up = nn.Linear(rank, base.out_features, bias=False)
        self.lora_down.to(device=base.weight.device, dtype=torch.float32)
        self.lora_up.to(device=base.weight.device, dtype=torch.float32)
        nn.init.normal_(self.lora_down.weight, std=1.0 / rank)
        nn.init.zeros_(self.lora_up.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply base projection plus LoRA residual."""
        base_output = self.base(x)
        residual = self.lora_up(self.lora_down(x.float())) * self.scaling
        return base_output + residual.to(dtype=base_output.dtype)


class DiffusePatchDataset(Dataset[dict[str, Tensor | str]]):
    """Load diffuse-only patches and captions for SD LoRA training."""

    def __init__(self, metadata: Path, patches_dir: Path, tokenizer: CLIPTokenizer) -> None:
        self.records = read_jsonl(metadata)
        self.patches_dir = patches_dir
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        """Return number of diffuse patches."""
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        """Load one diffuse image and caption."""
        record = self.records[index]
        with Image.open(self.patches_dir / record["diffuse"]) as image:
            image = image.convert("RGB")
            image = apply_diffuse_augmentation(image)
            array = np.asarray(image).astype(np.float32)
        pixel_values = torch.from_numpy(array).permute(2, 0, 1) / 127.5 - 1.0
        caption = str(record.get("caption") or record.get("material_id") or "")
        tokens = self.tokenizer(caption, padding="max_length", truncation=True, return_tensors="pt")
        return {
            "pixel_values": pixel_values.contiguous(),
            "input_ids": tokens["input_ids"].squeeze(0),
            "attention_mask": tokens["attention_mask"].squeeze(0),
            "caption": caption,
        }


def apply_diffuse_augmentation(image: Image.Image) -> Image.Image:
    """Apply random flips and 90-degree rotations to diffuse-only images."""
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if random.random() < 0.5:
        image = image.rotate(random.choice([90, 180, 270]), expand=False)
    return image


def parent_and_child(root: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    """Return parent module and child attribute name for a dotted module path."""
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)) else getattr(parent, part)
    return parent, parts[-1]


def set_child(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    """Replace a child module by attribute or sequential index."""
    if child_name.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(child_name)] = module
    else:
        setattr(parent, child_name, module)


def inject_lora(unet: UNet2DConditionModel, rank: int, alpha: int, target_modules: list[str]) -> list[str]:
    """Inject LoRA wrappers into target attention projection modules."""
    replaced: list[str] = []
    for name, module in list(unet.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(target) for target in target_modules):
            continue
        parent, child_name = parent_and_child(unet, name)
        set_child(parent, child_name, LoRALinear(module, rank, alpha))
        replaced.append(name)
    if not replaced:
        raise RuntimeError("No SD U-Net attention projections matched LoRA target modules.")
    return replaced


def lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    """Return trainable LoRA parameters from a module tree."""
    return [parameter for name, parameter in module.named_parameters() if "lora_" in name and parameter.requires_grad]


def extract_lora_state(module: nn.Module) -> dict[str, Tensor]:
    """Extract only LoRA weights for safetensors checkpointing."""
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items() if "lora_" in name}


def load_lora_state(module: nn.Module, path: Path) -> None:
    """Load LoRA weights into an injected U-Net."""
    state = load_file(str(path))
    module.load_state_dict(state, strict=False)


def save_lora_checkpoint(
    unet: UNet2DConditionModel,
    output_dir: Path,
    epoch: int,
    average_loss: float,
    best_loss: float,
    is_best: bool = False,
) -> None:
    """Save LoRA weights plus lightweight training metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    state = extract_lora_state(unet)
    epoch_path = output_dir / f"epoch_{epoch:04d}.safetensors"
    save_file(state, str(epoch_path))
    save_file(state, str(output_dir / "last.safetensors"))
    if is_best:
        save_file(state, str(output_dir / "best.safetensors"))
    metadata = {
        "epoch": epoch,
        "average_loss": average_loss,
        "best_loss": best_loss,
        "last_checkpoint": str(epoch_path),
        "best_checkpoint": str(output_dir / "best.safetensors"),
    }
    (output_dir / "training_state.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def save_lora_training_state(
    unet: UNet2DConditionModel,
    optimizer: Any,
    scheduler: Any,
    args: argparse.Namespace,
    output_dir: Path,
    epoch: int,
    average_loss: float,
    best_loss: float,
) -> None:
    """Save a resumable LoRA training state with optimizer and scheduler data."""
    payload = {
        "epoch": epoch,
        "average_loss": average_loss,
        "best_loss": best_loss,
        "lora_state": extract_lora_state(unet),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "config": vars(args),
    }
    state_path = output_dir / f"training_state_epoch_{epoch:04d}.pt"
    torch.save(payload, state_path)
    torch.save(payload, output_dir / "last_training_state.pt")


@torch.no_grad()
def save_validation_grid(
    unet: UNet2DConditionModel,
    args: argparse.Namespace,
    output_path: Path,
    device: torch.device,
    prompts: list[str],
) -> None:
    """Generate and save a grid of validation diffuse samples."""
    pipe = StableDiffusionPipeline.from_pretrained(
        args.sd_model,
        unet=unet,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    images = pipe(prompts, num_inference_steps=25, guidance_scale=7.5).images
    tensors = []
    for image in images:
        array = np.asarray(image.resize((256, 256))).astype(np.float32) / 255.0
        tensors.append(torch.from_numpy(array).permute(2, 0, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(make_grid(torch.stack(tensors), nrow=4), output_path)
    del pipe


def train_lora(args: argparse.Namespace) -> Path:
    """Train SD 1.5 LoRA weights from diffuse patches and captions."""
    seed_everything(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")
    accelerator = Accelerator(mixed_precision="fp16" if torch.cuda.is_available() else "no")
    device = accelerator.device
    tokenizer = CLIPTokenizer.from_pretrained(args.sd_model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.sd_model, subfolder="text_encoder", torch_dtype=torch.float16)
    vae = AutoencoderKL.from_pretrained(args.sd_model, subfolder="vae", torch_dtype=torch.float16)
    unet = UNet2DConditionModel.from_pretrained(args.sd_model, subfolder="unet", torch_dtype=torch.float16)
    noise_scheduler = DDPMScheduler.from_pretrained(args.sd_model, subfolder="scheduler")
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    replaced = inject_lora(unet, args.lora_rank, args.lora_rank, ["to_q", "to_k", "to_v", "to_out.0"])
    LOG.info("Injected LoRA into %d modules", len(replaced))
    start_epoch = 1
    best_loss = float("inf")
    resume_optimizer_state = None
    resume_scheduler_state = None
    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.suffix.lower() == ".pt":
            payload = torch.load(resume_path, map_location="cpu", weights_only=False)
            unet.load_state_dict(payload.get("lora_state", {}), strict=False)
            start_epoch = int(payload.get("epoch", 0)) + 1
            best_loss = float(payload.get("best_loss", float("inf")))
            resume_optimizer_state = payload.get("optimizer")
            resume_scheduler_state = payload.get("scheduler")
        else:
            load_lora_state(unet, resume_path)
    dataset = DiffusePatchDataset(Path(args.metadata), Path(args.patches_dir), tokenizer)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=torch.cuda.is_available())
    optimizer = AdamW(lora_parameters(unet), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = args.max_train_batches or math.ceil(len(dataset) / args.batch_size)
    total_steps = args.epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=500, num_training_steps=total_steps)
    unet, optimizer, dataloader, scheduler = accelerator.prepare(unet, optimizer, dataloader, scheduler)
    if resume_optimizer_state:
        optimizer.load_state_dict(resume_optimizer_state)
    if resume_scheduler_state:
        scheduler.load_state_dict(resume_scheduler_state)
    vae.to(device)
    text_encoder.to(device)
    fixed_prompts = [
        "red brick wall",
        "mossy granite rock",
        "dry cracked mud",
        "green grass",
        "rusty metal plate",
        "white marble",
        "wood planks",
        "concrete pavement",
    ]
    for epoch in range(start_epoch, args.epochs + 1):
        unet.train()
        epoch_loss = 0.0
        progress = tqdm(dataloader, desc=f"LoRA epoch {epoch}/{args.epochs}", disable=not accelerator.is_local_main_process)
        for step, batch in enumerate(progress, start=1):
            pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
            input_ids = batch["input_ids"].to(device)
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample() * vae.config.scaling_factor
                encoder_hidden_states = text_encoder(input_ids)[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            with accelerator.accumulate(unet):
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")
            if args.max_train_batches and step >= args.max_train_batches:
                LOG.info("Stopping epoch early after --max-train-batches=%d", args.max_train_batches)
                break
        average_loss = epoch_loss / max(1, min(len(dataloader), steps_per_epoch))
        if accelerator.is_main_process:
            LOG.info("epoch=%d loss=%.6f", epoch, average_loss)
            unwrapped = accelerator.unwrap_model(unet)
            is_best = average_loss < best_loss
            if average_loss < best_loss:
                best_loss = average_loss
            save_lora_checkpoint(unwrapped, output_dir, epoch, average_loss, best_loss, is_best)
            save_lora_training_state(unwrapped, optimizer, scheduler, args, output_dir, epoch, average_loss, best_loss)
            if epoch % max(1, args.sample_every) == 0:
                save_validation_grid(unwrapped, args, output_dir / "samples" / f"epoch_{epoch:04d}.png", device, fixed_prompts)
    accelerator.wait_for_everyone()
    return output_dir / "best.safetensors"


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the LoRA training parser."""
    parser = argparse.ArgumentParser(description="Train TexturForge SD 1.5 LoRA.")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--patches-dir", required=True)
    parser.add_argument("--output-dir", "--output", dest="output_dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Compatibility option; all epochs are always saved.")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--sd-model", default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug option: stop each epoch after N train batches.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run LoRA training from CLI arguments."""
    args = build_arg_parser().parse_args(argv)
    train_lora(args)


if __name__ == "__main__":
    main()
