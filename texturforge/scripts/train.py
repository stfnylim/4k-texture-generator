"""Train either the pix2pix or LoRA model."""

from __future__ import annotations

import argparse

try:
    from training.train_lora import build_arg_parser as build_lora_parser
    from training.train_lora import train_lora
    from training.train_pix2pix import build_arg_parser as build_pix2pix_parser
    from training.train_pix2pix import train_pix2pix
except ImportError:  # pragma: no cover
    from ..training.train_lora import build_arg_parser as build_lora_parser
    from ..training.train_lora import train_lora
    from ..training.train_pix2pix import build_arg_parser as build_pix2pix_parser
    from ..training.train_pix2pix import train_pix2pix


def build_arg_parser() -> argparse.ArgumentParser:
    """Build a delegating parser for training modes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pix2pix", "lora"], required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Delegate training to the selected mode-specific trainer."""
    initial, remaining = build_arg_parser().parse_known_args(argv)
    if initial.mode == "pix2pix":
        args = build_pix2pix_parser().parse_args(remaining)
        train_pix2pix(args)
    else:
        args = build_lora_parser().parse_args(remaining)
        train_lora(args)


if __name__ == "__main__":
    main()
