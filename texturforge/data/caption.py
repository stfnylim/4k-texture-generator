"""Caption generation and review-CSV application for PBR patch metadata."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


LOG = logging.getLogger(__name__)
STOP_TOKENS = {"pbr", "seamless", "4k", "8k", "2k", "gl", "jpg", "png"}


def parse_caption(material_id: str) -> str:
    """Parse a human-reviewable caption from a material identifier."""
    name = re.sub(r"([a-z])([A-Z])", r"\1_\2", material_id)
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([A-Za-z])(\d)", r"\1_\2", name)
    name = re.sub(r"(\d)([A-Za-z])", r"\1_\2", name)
    tokens = [token.lower() for token in re.split(r"[_\-\s]+", name) if token]
    filtered = [token for token in tokens if not token.isdigit() and token not in STOP_TOKENS]
    return " ".join(filtered).strip()


def read_metadata(path: Path) -> list[dict[str, Any]]:
    """Read JSONL patch metadata."""
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}: {exc}") from exc
    return records


def write_review_csv(metadata_path: Path, csv_path: Path) -> dict[str, Any]:
    """Write a UTF-8-SIG caption review CSV without touching metadata."""
    records = read_metadata(metadata_path)
    grouped: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    for record in records:
        material_id = str(record["material_id"])
        counts[material_id] += 1
        grouped.setdefault(
            material_id,
            {
                "material_id": material_id,
                "source": record.get("source", "unknown"),
                "auto_caption": parse_caption(material_id),
            },
        )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["material_id", "source", "auto_caption", "final_caption", "patch_count"])
        writer.writeheader()
        for material_id in sorted(grouped):
            row = grouped[material_id]
            writer.writerow(
                {
                    "material_id": material_id,
                    "source": row["source"],
                    "auto_caption": row["auto_caption"],
                    "final_caption": row["auto_caption"],
                    "patch_count": counts[material_id],
                }
            )
    suspicious = [caption for caption in (parse_caption(mid) for mid in grouped) if len(caption.split()) <= 1]
    samples = {mid: parse_caption(mid) for mid in list(sorted(grouped))[:10]}
    return {"total_materials": len(grouped), "sample_captions": samples, "suspiciously_short": suspicious[:50], "csv": str(csv_path)}


def load_caption_csv(csv_path: Path) -> dict[str, str]:
    """Load reviewed final captions from CSV."""
    captions: dict[str, str] = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"material_id", "final_caption"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Review CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            material_id = str(row["material_id"]).strip()
            final_caption = str(row.get("final_caption") or row.get("auto_caption") or "").strip()
            if material_id:
                captions[material_id] = final_caption
    return captions


def apply_review_csv(metadata_path: Path, csv_path: Path) -> dict[str, Any]:
    """Apply reviewed captions to metadata.jsonl after making a .bak backup."""
    records = read_metadata(metadata_path)
    captions = load_caption_csv(csv_path)
    backup_path = metadata_path.with_suffix(metadata_path.suffix + ".bak")
    shutil.copy2(metadata_path, backup_path)
    applied = 0
    missing: defaultdict[str, int] = defaultdict(int)
    with metadata_path.open("w", encoding="utf-8") as handle:
        for record in records:
            material_id = str(record["material_id"])
            caption = captions.get(material_id)
            if caption is None:
                missing[material_id] += 1
            else:
                record["caption"] = caption
                applied += 1
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"records": len(records), "captions_applied": applied, "missing_materials": dict(missing), "backup": str(backup_path)}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the caption command line parser."""
    parser = argparse.ArgumentParser(description="Create or apply material caption review CSVs.")
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--apply-csv", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run caption generation or CSV application from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.apply_csv:
        result = apply_review_csv(args.metadata, args.apply_csv)
    else:
        review_csv = args.review_csv or args.metadata.with_name("caption_review.csv")
        result = write_review_csv(args.metadata, review_csv)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
