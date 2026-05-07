"""End-to-end TexturForge text-to-PBR generation pipeline."""

from __future__ import annotations

import argparse
import binascii
import logging
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from safetensors.torch import load_file

try:
    from inference.tiled_inference import tiled_inference
    from models.film import FiLMConditioner
    from models.unet import FiLMUNet
    from training.train_lora import inject_lora
except ImportError:  # pragma: no cover - package import fallback.
    from .tiled_inference import tiled_inference
    from ..models.film import FiLMConditioner
    from ..models.unet import FiLMUNet
    from ..training.train_lora import inject_lora


LOG = logging.getLogger(__name__)
ProgressCallback = Callable[[str, float], None]


def slugify(text: str) -> str:
    """Create a filesystem-safe prompt slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return slug[:80] or "texture"


def to_uint8(array: np.ndarray) -> np.ndarray:
    """Convert float [-1, 1] or [0, 1] image data to uint8."""
    if array.dtype == np.uint8:
        return array
    if array.min() < 0:
        array = (array + 1.0) * 0.5
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def to_uint16(array: np.ndarray) -> np.ndarray:
    """Convert float [-1, 1] or [0, 1] image data to uint16."""
    if array.min() < 0:
        array = (array + 1.0) * 0.5
    return np.clip(array * 65535.0, 0, 65535).astype(np.uint16)


def save_png16(path: Path, array: np.ndarray) -> None:
    """Save grayscale or RGB uint16 data as a standards-compliant 16-bit PNG."""
    data = np.asarray(array)
    if data.dtype != np.uint16:
        data = to_uint16(data)
    if data.ndim == 2:
        color_type = 0
        channels = 1
    elif data.ndim == 3 and data.shape[2] == 3:
        color_type = 2
        channels = 3
    else:
        raise ValueError("save_png16 expects HxW grayscale or HxWx3 RGB arrays.")
    height, width = data.shape[:2]
    big_endian = data.astype(">u2", copy=False)
    row_bytes = width * channels * 2
    raw = b"".join(b"\x00" + big_endian.reshape(height, row_bytes)[row].tobytes() for row in range(height))

    def chunk(name: bytes, payload: bytes) -> bytes:
        crc = binascii.crc32(name + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + name + payload + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 16, color_type, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def make_seamless_image(image: Image.Image, blend_fraction: float = 0.125) -> Image.Image:
    """Blend opposite edges of a diffuse image so repeated UVs are less visible."""
    array = np.asarray(image.convert("RGB")).astype(np.float32) / 255.0
    height, width = array.shape[:2]
    blend_x = max(1, int(width * blend_fraction))
    blend_y = max(1, int(height * blend_fraction))
    result = array.copy()
    if blend_x * 2 < width:
        left = result[:, :blend_x].copy()
        right = result[:, -blend_x:].copy()
        ramp = np.linspace(0.0, 1.0, blend_x, dtype=np.float32)[None, :, None]
        result[:, :blend_x] = left * ramp + right * (1.0 - ramp)
        result[:, -blend_x:] = right * (1.0 - ramp) + left * ramp
    if blend_y * 2 < height:
        top = result[:blend_y].copy()
        bottom = result[-blend_y:].copy()
        ramp_y = np.linspace(0.0, 1.0, blend_y, dtype=np.float32)[:, None, None]
        result[:blend_y] = top * ramp_y + bottom * (1.0 - ramp_y)
        result[-blend_y:] = bottom * (1.0 - ramp_y) + top * ramp_y
    return Image.fromarray(np.clip(result * 255.0, 0, 255).astype(np.uint8))


class TexturForgePipeline:
    """Generate diffuse, normal, roughness, displacement, and AO maps from text prompts."""

    def __init__(
        self,
        lora_path: Path | None = None,
        pix2pix_path: Path | None = None,
        device: str | torch.device | None = None,
        sd_model: str = "runwayml/stable-diffusion-v1-5",
        clip_model: str = "openai/clip-vit-large-patch14",
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sd_model = sd_model
        self.clip_model = clip_model
        self.sd_pipe: StableDiffusionPipeline | None = None
        self.unet: FiLMUNet | None = None
        self.film: FiLMConditioner | None = None
        if lora_path or pix2pix_path:
            self.load_models(lora_path, pix2pix_path)

    def load_models(self, lora_path: Path | None = None, pix2pix_path: Path | None = None) -> None:
        """Load or reload the SD LoRA and pix2pix PBR model."""
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.sd_pipe = StableDiffusionPipeline.from_pretrained(
            self.sd_model,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)
        if lora_path:
            self._load_lora(Path(lora_path))
        self.film = FiLMConditioner([256, 128, 64, 64], self.clip_model, device=self.device).to(self.device)
        self.unet = FiLMUNet().to(self.device)
        if pix2pix_path:
            payload = torch.load(pix2pix_path, map_location=self.device)
            self.unet.load_state_dict(payload.get("unet", payload))
            if isinstance(payload, dict) and "film_mlps" in payload:
                self.film.mlps.load_state_dict(payload["film_mlps"])
        self.unet.eval()
        self.film.eval()

    def _load_lora(self, lora_path: Path) -> None:
        """Load TexturForge custom LoRA safetensors or native diffusers LoRA weights."""
        if self.sd_pipe is None:
            raise RuntimeError("Stable Diffusion pipeline must be loaded before LoRA weights.")
        try:
            state = load_file(str(lora_path))
            if any("lora_down" in key or "lora_up" in key for key in state):
                inject_lora(self.sd_pipe.unet, rank=32, alpha=32, target_modules=["to_q", "to_k", "to_v", "to_out.0"])
                self.sd_pipe.unet.load_state_dict(state, strict=False)
            else:
                self.sd_pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)
        except Exception:
            LOG.info("Falling back to diffusers LoRA loader for %s", lora_path)
            self.sd_pipe.load_lora_weights(str(lora_path.parent), weight_name=lora_path.name)

    def generate_diffuse(
        self,
        prompt: str,
        seed: int,
        guidance_scale: float,
        num_inference_steps: int,
    ) -> Image.Image:
        """Generate a 256x256 diffuse texture with SD 1.5 + LoRA."""
        if self.sd_pipe is None:
            self.load_models()
        assert self.sd_pipe is not None
        generator = torch.Generator(device=self.device).manual_seed(seed)
        image = self.sd_pipe(
            prompt,
            width=256,
            height=256,
            guidance_scale=guidance_scale,
            num_inference_steps=num_inference_steps,
            generator=generator,
        ).images[0]
        return image.convert("RGB")

    def upscale_diffuse(self, diffuse: Image.Image, resolution: int, upscaler: str = "lanczos") -> Image.Image:
        """Upscale diffuse texture to the requested target resolution."""
        if upscaler == "lanczos":
            return diffuse.resize((resolution, resolution), Image.Resampling.LANCZOS)
        if upscaler == "realesrgan":
            try:
                from realesrgan import RealESRGAN

                model = RealESRGAN(self.device, scale=4)
                model.load_weights("RealESRGAN_x4.pth", download=True)
                image = diffuse
                while image.width < resolution:
                    image = model.predict(image)
                return image.resize((resolution, resolution), Image.Resampling.LANCZOS)
            except Exception as exc:  # noqa: BLE001 - fallback keeps pipeline usable.
                LOG.warning("Real-ESRGAN unavailable (%s); using Lanczos.", exc)
                return diffuse.resize((resolution, resolution), Image.Resampling.LANCZOS)
        raise ValueError(f"Unsupported upscaler: {upscaler}")

    @torch.no_grad()
    def generate_pbr(
        self,
        prompt: str,
        diffuse: Image.Image,
        overlap: int = 128,
        tile_size: int = 512,
        tile_batch_size: int = 4,
        seamless: bool = False,
    ) -> dict[str, np.ndarray]:
        """Generate PBR maps from an upscaled diffuse texture."""
        if self.unet is None or self.film is None:
            self.load_models()
        assert self.unet is not None and self.film is not None
        embedding = self.film.encode_captions(prompt).to(self.device)

        def model(tile_batch: torch.Tensor, embedding_batch: torch.Tensor | None = None) -> torch.Tensor:
            film_params = self.film(embedding_batch if embedding_batch is not None else embedding.expand(tile_batch.shape[0], -1))
            return self.unet(tile_batch, film_params)

        result = tiled_inference(
            diffuse,
            model,
            embedding,
            overlap=overlap,
            tile_size=tile_size,
            tile_batch_size=tile_batch_size,
            seamless=seamless,
            device=self.device,
        )
        return {
            "diffuse": np.asarray(diffuse.convert("RGB")),
            "normal": result[..., 0:3],
            "roughness": result[..., 3],
            "displacement": result[..., 4],
            "ao": result[..., 5],
        }

    def generate(
        self,
        prompt: str,
        resolution: int = 4096,
        seed: int = 42,
        guidance_scale: float = 7.5,
        num_inference_steps: int = 25,
        seamless: bool = False,
        upscaler: str = "lanczos",
        overlap: int = 128,
        tile_size: int = 512,
        tile_batch_size: int = 4,
        output: Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, np.ndarray]:
        """Run the full text-to-PBR pipeline and optionally save maps to disk."""
        callback = progress_callback or (lambda _step, _progress: None)
        callback("Generating diffuse", 0.05)
        diffuse = self.generate_diffuse(prompt, seed, guidance_scale, num_inference_steps)
        if seamless:
            diffuse = make_seamless_image(diffuse)
        callback("Upscaling diffuse", 0.35)
        upscaled = self.upscale_diffuse(diffuse, resolution, upscaler)
        callback("Generating PBR maps", 0.55)
        maps = self.generate_pbr(prompt, upscaled, overlap=overlap, tile_size=tile_size, tile_batch_size=tile_batch_size, seamless=seamless)
        callback("Saving maps", 0.9)
        if output:
            self.save_maps(prompt, maps, Path(output))
        callback("Complete", 1.0)
        return maps

    def save_maps(self, prompt: str, maps: dict[str, np.ndarray], output_dir: Path) -> dict[str, Path]:
        """Save generated maps to disk using TexturForge precision conventions."""
        output_dir.mkdir(parents=True, exist_ok=True)
        slug = slugify(prompt)
        paths: dict[str, Path] = {}
        diffuse_path = output_dir / f"{slug}_diffuse.png"
        Image.fromarray(to_uint8(maps["diffuse"])).save(diffuse_path)
        paths["diffuse"] = diffuse_path
        normal_path = output_dir / f"{slug}_normal.png"
        save_png16(normal_path, maps["normal"])
        paths["normal"] = normal_path
        displacement_path = output_dir / f"{slug}_displacement.png"
        save_png16(displacement_path, maps["displacement"])
        paths["displacement"] = displacement_path
        for map_type in ("roughness", "ao"):
            path = output_dir / f"{slug}_{map_type}.png"
            Image.fromarray(to_uint8(maps[map_type])).save(path)
            paths[map_type] = path
        return paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the headless generation parser."""
    parser = argparse.ArgumentParser(description="Generate PBR textures from text.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--resolution", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=25)
    parser.add_argument("--seamless", action="store_true")
    parser.add_argument("--upscaler", choices=["lanczos", "realesrgan"], default="lanczos")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--tile-overlap", type=int, default=128)
    parser.add_argument("--tile-batch-size", type=int, default=4)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--pix2pix", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--device")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run headless generation from CLI arguments."""
    args = build_arg_parser().parse_args(argv)
    pipeline = TexturForgePipeline(args.lora, args.pix2pix, args.device)
    pipeline.generate(
        args.prompt,
        args.resolution,
        args.seed,
        args.guidance_scale,
        args.num_inference_steps,
        args.seamless,
        args.upscaler,
        args.tile_overlap,
        args.tile_size,
        args.tile_batch_size,
        output=args.output,
    )


if __name__ == "__main__":
    main()
