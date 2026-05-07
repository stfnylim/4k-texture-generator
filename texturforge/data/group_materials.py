"""Group texture files into trainable PBR materials."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

try:
    from .profile import find_map_token
except ImportError:  # pragma: no cover - supports direct script execution.
    from profile import find_map_token


LOG = logging.getLogger(__name__)
CORE_MAPS = ("diffuse", "normal", "roughness", "displacement", "ao")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def extract_material_and_type(path: Path) -> tuple[str | None, str | None]:
    """Extract material_id and canonical map type from a texture filename."""
    map_type, token_index, tokens = find_map_token(path.name)
    if map_type is None or token_index is None:
        return None, None
    material_tokens = tokens[:token_index]
    material_id = "_".join(material_tokens).strip("_") or path.parent.name
    return material_id, map_type


def read_material_source(material_dir: Path) -> str:
    """Read source metadata from a normalized material folder when available."""
    metadata_path = material_dir / "material_metadata.json"
    if metadata_path.exists():
        try:
            return str(json.loads(metadata_path.read_text(encoding="utf-8")).get("source", "unknown"))
        except Exception as exc:  # noqa: BLE001 - source is optional.
            LOG.debug("Could not read %s: %s", metadata_path, exc)
    return "unknown"


def validate_map(path: Path, map_type: str) -> dict[str, Any]:
    """Validate one texture map with Pillow."""
    result: dict[str, Any] = {
        "path": str(path),
        "valid": False,
        "resolution": None,
        "channels": None,
        "size": path.stat().st_size if path.exists() else 0,
        "error": None,
    }
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            result["resolution"] = [image.width, image.height]
            result["channels"] = len(image.getbands())
            if image.width < 256 or image.height < 256:
                result["error"] = "resolution below 256x256"
            elif image.width != image.height:
                result["error"] = "texture is not square"
            elif map_type in {"roughness", "displacement", "ao"} and len(image.getbands()) not in {1, 3, 4}:
                result["error"] = f"unexpected channel count {len(image.getbands())}"
            elif map_type in {"diffuse", "normal"} and len(image.getbands()) < 3:
                result["error"] = f"{map_type} must have at least 3 channels"
            else:
                result["valid"] = True
    except Exception as exc:  # noqa: BLE001 - corrupt file details are part of report.
        result["error"] = str(exc)
    return result


def group_materials(root: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Group texture files, validate complete materials, and write manifests."""
    output_dir = output_dir or root
    output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        material_id, map_type = extract_material_and_type(path)
        if not material_id or not map_type:
            continue
        entry = grouped.setdefault(
            material_id,
            {"material_id": material_id, "source": read_material_source(path.parent), "maps": {}, "warnings": []},
        )
        maps = entry["maps"]
        if map_type in maps:
            old_path = root / maps[map_type]["relative_path"]
            if path.stat().st_size <= old_path.stat().st_size:
                warning = f"Duplicate {map_type} for {material_id}: skipped {path}"
                entry["warnings"].append(warning)
                warnings.append(warning)
                continue
            warning = f"Duplicate {map_type} for {material_id}: kept larger {path}"
            entry["warnings"].append(warning)
            warnings.append(warning)
        validation = validate_map(path, map_type)
        validation["relative_path"] = str(path.relative_to(root))
        maps[map_type] = validation
    training_manifest: list[dict[str, Any]] = []
    status_counter: Counter[str] = Counter()
    map_counter: Counter[str] = Counter()
    source_counter: dict[str, Counter[str]] = defaultdict(Counter)
    for material_id, entry in grouped.items():
        maps = entry["maps"]
        for map_type in maps:
            map_counter[map_type] += 1
        has_diffuse = "diffuse" in maps and bool(maps["diffuse"]["valid"])
        has_all_core = all(map_type in maps and maps[map_type]["valid"] for map_type in CORE_MAPS)
        if has_all_core:
            resolutions = {tuple(maps[map_type]["resolution"]) for map_type in CORE_MAPS}
            if len(resolutions) > 1:
                entry["warnings"].append(f"resolution mismatch: {sorted(resolutions)}")
            status = "complete"
            resolution = max(resolutions, key=lambda size: size[0] * size[1])
            training_manifest.append(
                {
                    "material_id": material_id,
                    "source": entry["source"],
                    "maps": {map_type: maps[map_type]["relative_path"] for map_type in CORE_MAPS},
                    "resolution": f"{resolution[0]}x{resolution[1]}",
                }
            )
        elif has_diffuse:
            status = "trainable_diffuse_only"
        else:
            status = "incomplete"
        entry["status"] = status
        status_counter[status] += 1
        source_counter[str(entry["source"])][status] += 1
    groups_payload = {
        "root": str(root),
        "materials": grouped,
        "warnings": warnings,
        "summary": {
            "total_materials": len(grouped),
            "status_counts": dict(status_counter),
            "map_type_distribution": dict(map_counter),
            "per_source": {source: dict(counter) for source, counter in source_counter.items()},
        },
    }
    manifest_payload = {"root": str(root), "materials": training_manifest}
    (output_dir / "material_groups.json").write_text(json.dumps(groups_payload, indent=2), encoding="utf-8")
    (output_dir / "training_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    return groups_payload


def print_report(payload: dict[str, Any]) -> None:
    """Print a grouping and training readiness report."""
    summary = payload["summary"]
    print(f"Materials: {summary['total_materials']}")
    print("Status:")
    for key, value in sorted(summary["status_counts"].items()):
        print(f"  {key}: {value}")
    print("Map distribution:")
    for key, value in sorted(summary["map_type_distribution"].items()):
        print(f"  {key}: {value}")
    print("Per source:")
    for source, counts in sorted(summary["per_source"].items()):
        print(f"  {source}: {counts}")


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the grouping command line parser."""
    parser = argparse.ArgumentParser(description="Group and validate PBR texture maps.")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run grouping from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    payload = group_materials(args.root, args.output)
    print_report(payload)


if __name__ == "__main__":
    main()
