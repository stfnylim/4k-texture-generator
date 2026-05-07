"""Dataset profiling and map-type classification utilities."""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image


LOG = logging.getLogger(__name__)

MAP_KEYWORDS: dict[str, str] = {
    "diffuse": "diffuse",
    "diff": "diffuse",
    "albedo": "diffuse",
    "basecolor": "diffuse",
    "base": "diffuse",
    "col": "diffuse",
    "color": "diffuse",
    "normal": "normal",
    "nrm": "normal",
    "nor": "normal",
    "roughness": "roughness",
    "rough": "roughness",
    "rgh": "roughness",
    "metallic": "metallic",
    "metalness": "metallic",
    "mtl": "metallic",
    "metal": "metallic",
    "displacement": "displacement",
    "disp": "displacement",
    "height": "displacement",
    "bump": "displacement",
    "ao": "ao",
    "ambient": "ao",
    "ambientocclusion": "ao",
    "occlusion": "ao",
    "opacity": "opacity",
    "alpha": "opacity",
    "emissive": "emissive",
    "emission": "emissive",
    "specular": "specular",
    "spec": "specular",
    "gloss": "glossiness",
    "glossiness": "glossiness",
    "reflection": "reflection",
    "reflect": "reflection",
    "refl": "reflection",
    "render": "render",
    "preview": "render",
}


def split_name_tokens(stem: str) -> list[str]:
    """Split a texture filename stem into normalized right-scannable tokens."""
    separated = re.sub(r"([a-z])([A-Z])", r"\1_\2", stem)
    separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", separated)
    tokens = [t.lower() for t in re.split(r"[^A-Za-z0-9]+", separated) if t]
    joined_tokens: list[str] = []
    for index, token in enumerate(tokens):
        joined_tokens.append(token)
        if index + 1 < len(tokens):
            joined_tokens.append(f"{token}{tokens[index + 1]}")
    return joined_tokens


def classify_map_type(filename: str) -> str | None:
    """Classify a texture map type by scanning filename tokens from right to left."""
    stem = Path(filename).stem
    tokens = split_name_tokens(stem)
    for token in reversed(tokens):
        if token in MAP_KEYWORDS:
            return MAP_KEYWORDS[token]
    return None


def find_map_token(filename: str) -> tuple[str | None, int | None, list[str]]:
    """Return the map type, token index, and split tokens for a filename stem."""
    stem = Path(filename).stem
    separated = re.sub(r"([a-z])([A-Z])", r"\1_\2", stem)
    separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", separated)
    tokens = [t for t in re.split(r"[^A-Za-z0-9]+", separated) if t]
    lower_tokens = [t.lower() for t in tokens]
    for index in range(len(lower_tokens) - 1, -1, -1):
        token = lower_tokens[index]
        if token in MAP_KEYWORDS:
            return MAP_KEYWORDS[token], index, tokens
        if index + 1 < len(lower_tokens):
            compound = f"{token}{lower_tokens[index + 1]}"
            if compound in MAP_KEYWORDS:
                return MAP_KEYWORDS[compound], index, tokens
    return None, None, tokens


def image_bit_depth(image: Image.Image) -> int:
    """Estimate bit depth per channel from a Pillow image mode."""
    if image.mode in {"I;16", "I;16B", "I;16L"}:
        return 16
    if image.mode in {"I", "F"}:
        return 32
    return 8


def profile_file(path: Path, root: Path) -> dict[str, Any]:
    """Collect metadata for one image file."""
    metadata: dict[str, Any] = {
        "path": str(path.relative_to(root)),
        "size": path.stat().st_size,
        "map_type": classify_map_type(path.name) or "unknown",
        "resolution": None,
        "format": None,
        "channels": None,
        "bit_depth": None,
        "valid": False,
        "error": None,
    }
    try:
        with Image.open(path) as image:
            metadata.update(
                {
                    "resolution": f"{image.width}x{image.height}",
                    "format": image.format,
                    "channels": len(image.getbands()),
                    "bit_depth": image_bit_depth(image),
                    "valid": True,
                }
            )
    except Exception as exc:  # noqa: BLE001 - profiling should report all image errors.
        metadata["error"] = str(exc)
    return metadata


def profile_dataset(root: Path, output: Path | None = None) -> dict[str, Any]:
    """Walk a dataset directory and write file metadata plus aggregate histograms."""
    image_exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".exr", ".bmp"}
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in image_exts]
    records = [profile_file(path, root) for path in files]
    summary: dict[str, Any] = {
        "file_count": len(records),
        "total_bytes": sum(int(record["size"]) for record in records),
        "map_type_histogram": dict(Counter(str(r["map_type"]) for r in records)),
        "resolution_histogram": dict(Counter(str(r["resolution"]) for r in records if r["resolution"])),
        "format_distribution": dict(Counter(str(r["format"]) for r in records if r["format"])),
        "size_by_category": {},
    }
    category_bytes: dict[str, int] = defaultdict(int)
    for record in records:
        category_bytes[str(record["map_type"])] += int(record["size"])
    summary["size_by_category"] = dict(category_bytes)
    profile = {"root": str(root), "files": records, "summary": summary}
    output_path = output or root / "dataset_profile.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def print_summary(profile: dict[str, Any]) -> None:
    """Print a compact terminal summary for a dataset profile."""
    summary = profile["summary"]
    print(f"Files: {summary['file_count']}")
    print(f"Total size: {summary['total_bytes'] / (1024 ** 3):.2f} GiB")
    print("Map types:")
    for key, value in sorted(summary["map_type_histogram"].items()):
        print(f"  {key}: {value}")
    print("Resolutions:")
    for key, value in sorted(summary["resolution_histogram"].items()):
        print(f"  {key}: {value}")
    print("Formats:")
    for key, value in sorted(summary["format_distribution"].items()):
        print(f"  {key}: {value}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command line parser for profiling."""
    parser = argparse.ArgumentParser(description="Profile a texture dataset.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run dataset profiling from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    profile = profile_dataset(args.root, args.output)
    print_summary(profile)


if __name__ == "__main__":
    main()
