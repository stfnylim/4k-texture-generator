"""Run full data prep: profile -> group -> augment -> caption."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

try:
    from data.augment import generate_patches
    from data.caption import write_review_csv
    from data.group_materials import group_materials, print_report
    from data.profile import print_summary, profile_dataset
except ImportError:  # pragma: no cover
    from ..data.augment import generate_patches
    from ..data.caption import write_review_csv
    from ..data.group_materials import group_materials, print_report
    from ..data.profile import print_summary, profile_dataset


def load_default_config() -> dict[str, Any]:
    """Load the default YAML configuration."""
    config_path = Path(__file__).resolve().parents[1] / "config" / "default_config.yaml"
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the dataset preparation parser."""
    config = load_default_config()
    data_root = Path(config["data"].get("data_root", "D:/TexturForgeData"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=data_root / "cc0" / "normalized")
    parser.add_argument("--output", type=Path, default=data_root / "training")
    parser.add_argument("--downscale-to", type=int, default=int(config["data"]["working_resolution"]))
    parser.add_argument("--random-crops", type=int, default=int(config["data"]["random_crops"]))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=int(config["seed"]))
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run profiling, grouping, patch generation, and caption CSV generation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    profile = profile_dataset(args.root, args.output / "dataset_profile.json")
    print_summary(profile)
    groups = group_materials(args.root, args.output)
    print_report(groups)
    manifest = args.output / "training_manifest.json"
    result = generate_patches(manifest, args.output, args.downscale_to, args.random_crops, args.workers, args.dry_run, args.seed)
    print(json.dumps(result, indent=2))
    if not args.dry_run:
        caption_report = write_review_csv(args.output / "metadata.jsonl", args.output / "caption_review.csv")
        print(json.dumps(caption_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
