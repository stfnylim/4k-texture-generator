"""Spatially aligned patch generation for complete PBR material sets."""

from __future__ import annotations

import argparse
import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm


LOG = logging.getLogger(__name__)
CORE_MAPS = ("diffuse", "normal", "roughness", "displacement", "ao")
PATCH_SIZE = 256


def load_training_manifest(path: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Load a training manifest and return its texture root plus material entries."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return path.parent, payload
    root = Path(payload.get("root", path.parent))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    return root, list(payload.get("materials", []))


def maybe_downscale(image: Image.Image, downscale_to: int) -> Image.Image:
    """Downscale an image in memory when it exceeds the working resolution."""
    if max(image.size) <= downscale_to:
        return image
    scale = downscale_to / float(max(image.size))
    new_size = (max(1, int(round(image.width * scale))), max(1, int(round(image.height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def scalar_image(image: Image.Image) -> Image.Image:
    """Convert scalar maps to grayscale, preserving identical-channel data compactly."""
    if image.mode == "L":
        return image
    arr = np.asarray(image.convert("RGB"))
    if np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]):
        return Image.fromarray(arr[..., 0], mode="L")
    return image.convert("L")


def save_patch(image: Image.Image, path: Path, map_type: str) -> None:
    """Save one 256x256 patch using the required JPEG mode and quality."""
    path.parent.mkdir(parents=True, exist_ok=True)
    output = image.convert("RGB") if map_type in {"diffuse", "normal"} else scalar_image(image)
    output.save(path, quality=95)


def patch_positions(width: int, height: int, patch_size: int = PATCH_SIZE) -> list[tuple[int, int, str, int, int]]:
    """Return non-overlapping grid crop coordinates."""
    cols = width // patch_size
    rows = height // patch_size
    return [(col * patch_size, row * patch_size, "grid", row, col) for row in range(rows) for col in range(cols)]


def process_material(
    material: dict[str, Any],
    texture_root: str,
    output_dir: str,
    downscale_to: int,
    random_crops: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate all aligned patches for one material."""
    root = Path(texture_root)
    output = Path(output_dir)
    material_id = str(material["material_id"])
    rng = random.Random(f"{seed}:{material_id}")
    images: dict[str, Image.Image] = {}
    for map_type in CORE_MAPS:
        path = root / material["maps"][map_type]
        with Image.open(path) as image:
            loaded = image.convert("RGB" if map_type in {"diffuse", "normal"} else "L")
            loaded.load()
            images[map_type] = maybe_downscale(loaded, downscale_to)
    width, height = images["diffuse"].size
    for map_type, image in images.items():
        if image.size != (width, height):
            images[map_type] = image.resize((width, height), Image.Resampling.LANCZOS)
    positions = patch_positions(width, height)
    for index in range(random_crops):
        if width < PATCH_SIZE or height < PATCH_SIZE:
            break
        x = rng.randint(0, width - PATCH_SIZE)
        y = rng.randint(0, height - PATCH_SIZE)
        positions.append((x, y, "random", index, 0))
    entries: list[dict[str, Any]] = []
    material_out = output / material_id
    for x, y, crop_type, row, col in positions:
        patch_name = f"{crop_type}_{row:02d}_{col:02d}" if crop_type == "grid" else f"random_{row:03d}"
        patch_id = f"{material_id}_{patch_name}"
        paths: dict[str, str] = {}
        for map_type, image in images.items():
            patch = image.crop((x, y, x + PATCH_SIZE, y + PATCH_SIZE))
            patch_path = material_out / f"{patch_name}_{map_type}.jpg"
            save_patch(patch, patch_path, map_type)
            paths[map_type] = str(patch_path.relative_to(output))
        entries.append(
            {
                "patch_id": patch_id,
                "material_id": material_id,
                "source": material.get("source", "unknown"),
                "source_resolution": material.get("resolution", f"{width}x{height}"),
                "working_resolution": f"{width}x{height}",
                "crop_type": crop_type,
                "crop_coords": {"x": x, "y": y, "w": PATCH_SIZE, "h": PATCH_SIZE},
                "diffuse": paths["diffuse"],
                "normal": paths["normal"],
                "roughness": paths["roughness"],
                "displacement": paths["displacement"],
                "ao": paths["ao"],
                "caption": "",
            }
        )
    return entries, {"material_id": material_id, "patch_count": len(entries), "working_resolution": f"{width}x{height}"}


def dry_run_report(materials: list[dict[str, Any]], texture_root: Path, downscale_to: int, random_crops: int) -> dict[str, Any]:
    """Estimate patch count and disk usage without writing files."""
    total_patches = 0
    per_material: list[dict[str, Any]] = []
    for material in materials:
        diffuse = texture_root / material["maps"]["diffuse"]
        with Image.open(diffuse) as image:
            width, height = maybe_downscale(image, downscale_to).size
        grid_count = (width // PATCH_SIZE) * (height // PATCH_SIZE)
        patch_count = grid_count + random_crops
        total_patches += patch_count
        per_material.append({"material_id": material["material_id"], "patch_count": patch_count, "working_resolution": f"{width}x{height}"})
    estimated_bytes = int(total_patches * 5 * PATCH_SIZE * PATCH_SIZE * 1.2)
    return {"materials": len(materials), "patches": total_patches, "estimated_bytes": estimated_bytes, "per_material": per_material}


def generate_patches(
    manifest: Path,
    output_dir: Path,
    downscale_to: int = 2048,
    random_crops: int = 0,
    workers: int = 4,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate aligned 256x256 patch sets from a training manifest."""
    texture_root, materials = load_training_manifest(manifest)
    output_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        report = dry_run_report(materials, texture_root, downscale_to, random_crops)
        print(f"Materials: {report['materials']}")
        print(f"Expected patches: {report['patches']}")
        print(f"Estimated disk usage: {report['estimated_bytes'] / (1024 ** 2):.1f} MiB")
        return report
    metadata_path = output_dir / "metadata.jsonl"
    summaries: list[dict[str, Any]] = []
    with metadata_path.open("w", encoding="utf-8") as handle:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    process_material,
                    material,
                    str(texture_root),
                    str(output_dir),
                    downscale_to,
                    random_crops,
                    seed,
                )
                for material in materials
            ]
            for future in tqdm(as_completed(futures), total=len(futures), desc="Generate patches", unit="material"):
                entries, summary = future.result()
                summaries.append(summary)
                for entry in entries:
                    handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return {"materials": len(materials), "patches": sum(item["patch_count"] for item in summaries), "metadata": str(metadata_path)}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the patch generation parser."""
    parser = argparse.ArgumentParser(description="Generate aligned PBR training patches.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--downscale-to", type=int, default=2048)
    parser.add_argument("--random-crops", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run patch generation from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    result = generate_patches(
        args.manifest,
        args.output,
        args.downscale_to,
        args.random_crops,
        args.workers,
        args.dry_run,
        args.seed,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "per_material"}, indent=2))


if __name__ == "__main__":
    main()
