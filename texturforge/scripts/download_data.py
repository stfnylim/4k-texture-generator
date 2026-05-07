"""Download CC0 PBR textures from AmbientCG and Poly Haven."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import yaml

try:
    from data.download import download_dataset
    from data.normalize import normalize_dataset
except ImportError:  # pragma: no cover - package import fallback.
    from ..data.download import download_dataset
    from ..data.normalize import normalize_dataset


def load_default_config() -> dict[str, Any]:
    """Load the default YAML configuration."""
    config_path = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the data download parser."""
    config = load_default_config()
    data_root = Path(config["data"].get("data_root", "D:/TexturForgeData"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=data_root / "cc0")
    parser.add_argument("--sources", default=",".join(config["data"]["sources"]))
    parser.add_argument("--max-materials", type=int)
    parser.add_argument("--workers", type=int, default=int(config["data"]["download_workers"]))
    parser.add_argument("--rate-limit", type=float, default=float(config["data"]["rate_limit"]))
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--merge-manifest", action="store_true")
    parser.add_argument("--from-manifest", action="store_true")
    parser.add_argument("--skip-normalize", action="store_true")
    parser.add_argument("--target-resolution", type=int, default=4096)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Download and optionally normalize CC0 texture data."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    sources = [source.strip().lower() for source in args.sources.split(",") if source.strip()]
    materials = download_dataset(
        args.output,
        sources,
        args.max_materials,
        args.workers,
        args.rate_limit,
        args.discover_only,
        args.merge_manifest,
        args.from_manifest,
    )
    if args.discover_only or args.skip_normalize:
        return
    print(f"Normalizing downloaded data to {args.output / 'normalized'}")
    normalize_dataset(args.output / "staging", args.output / "normalized", args.target_resolution)
    print(f"Downloaded and normalized {len(materials)} discovered materials.")


if __name__ == "__main__":
    main()
