"""Normalize staged CC0 texture downloads into canonical TexturForge material folders."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

try:
    from .profile import classify_map_type
except ImportError:  # pragma: no cover - supports direct script execution.
    from profile import classify_map_type


LOG = logging.getLogger(__name__)
CORE_MAPS = ("diffuse", "normal", "roughness", "displacement", "ao")
EXTRA_MAPS = ("metallic",)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def load_download_sources(staging_dir: Path) -> dict[str, str]:
    """Load material source names from a sibling download manifest when present."""
    manifest_path = staging_dir.parent / "download_manifest.json"
    if not manifest_path.exists():
        return {}
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - normalization can continue without sources.
        LOG.warning("Could not read %s: %s", manifest_path, exc)
        return {}
    return {str(item.get("material_id")): str(item.get("source", "unknown")) for item in payload}


def discover_material_maps(material_dir: Path) -> dict[str, Path]:
    """Find the best candidate file for each canonical map type in a staged material."""
    maps: dict[str, Path] = {}
    for path in material_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        map_type = classify_map_type(path.name)
        if map_type not in set(CORE_MAPS) | set(EXTRA_MAPS):
            continue
        existing = maps.get(map_type)
        if existing is None or path.stat().st_size > existing.stat().st_size:
            if existing:
                LOG.warning("Duplicate %s map for %s, keeping larger %s", map_type, material_dir.name, path.name)
            maps[map_type] = path
    return maps


def open_valid_image(path: Path) -> Image.Image:
    """Open and fully load an image, applying EXIF orientation if present."""
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)
    image.load()
    return image


def normalize_image(image: Image.Image, map_type: str, target_size: tuple[int, int]) -> Image.Image:
    """Convert, resize, and prepare one map for canonical output."""
    mode = "RGB" if map_type in {"diffuse", "normal"} else "L"
    converted = image.convert(mode)
    if converted.size != target_size:
        converted = converted.resize(target_size, Image.Resampling.LANCZOS)
    return converted


def normalize_material(
    material_dir: Path,
    output_dir: Path,
    source: str = "unknown",
    target_resolution: int = 4096,
) -> dict[str, Any]:
    """Normalize one staged material directory to canonical filenames."""
    material_id = material_dir.name
    report: dict[str, Any] = {
        "material_id": material_id,
        "source": source,
        "status": "pending",
        "missing_maps": [],
        "warnings": [],
        "outputs": {},
    }
    maps = discover_material_maps(material_dir)
    missing = [map_type for map_type in CORE_MAPS if map_type not in maps]
    if missing:
        report["status"] = "skipped_missing_core_maps"
        report["missing_maps"] = missing
        return report
    loaded: dict[str, Image.Image] = {}
    try:
        for map_type in list(CORE_MAPS) + [m for m in EXTRA_MAPS if m in maps]:
            image = open_valid_image(maps[map_type])
            if image.width != image.height:
                report["status"] = "skipped_non_square"
                report["warnings"].append(f"{map_type} is non-square: {image.width}x{image.height}")
                return report
            loaded[map_type] = image
    except Exception as exc:  # noqa: BLE001 - report corrupt images per material.
        report["status"] = "skipped_corrupt"
        report["warnings"].append(str(exc))
        return report
    core_sizes = {map_type: loaded[map_type].size for map_type in CORE_MAPS}
    if len(set(core_sizes.values())) > 1:
        report["warnings"].append(f"resolution_mismatch: {core_sizes}")
    target_size = (target_resolution, target_resolution)
    material_out = output_dir / material_id
    material_out.mkdir(parents=True, exist_ok=True)
    for map_type, image in loaded.items():
        normalized = normalize_image(image, map_type, target_size)
        output_path = material_out / f"{material_id}_{map_type}.jpg"
        normalized.save(output_path, quality=95)
        report["outputs"][map_type] = str(output_path.relative_to(output_dir))
    metadata = {"material_id": material_id, "source": source, "resolution": f"{target_resolution}x{target_resolution}"}
    (material_out / "material_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report["status"] = "normalized"
    return report


def normalize_dataset(staging_dir: Path, output_dir: Path, target_resolution: int = 4096) -> dict[str, Any]:
    """Normalize all staged material directories and write a report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = load_download_sources(staging_dir)
    material_dirs = [path for path in staging_dir.iterdir() if path.is_dir()]
    reports = [
        normalize_material(path, output_dir, sources.get(path.name, "unknown"), target_resolution)
        for path in sorted(material_dirs)
    ]
    summary = {
        "total": len(reports),
        "normalized": sum(1 for item in reports if item["status"] == "normalized"),
        "skipped": sum(1 for item in reports if item["status"] != "normalized"),
    }
    payload = {"staging_dir": str(staging_dir), "output_dir": str(output_dir), "summary": summary, "materials": reports}
    (output_dir / "normalization_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def copy_if_normalized(source: Path, destination: Path) -> None:
    """Copy a normalized directory tree if caller requests a separate output."""
    if source.resolve() == destination.resolve():
        return
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(source, destination)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the normalization command line parser."""
    parser = argparse.ArgumentParser(description="Normalize staged texture material folders.")
    parser.add_argument("--staging", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-resolution", type=int, default=4096)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run normalization from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    report = normalize_dataset(args.staging, args.output, args.target_resolution)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
