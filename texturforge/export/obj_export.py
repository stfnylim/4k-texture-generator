"""OBJ + MTL exporter for TexturForge materials."""

from __future__ import annotations

import math
import shutil
from pathlib import Path


def safe_name(name: str) -> str:
    """Return a filesystem and scene friendly material name."""
    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in name).strip("_") or "TexturForgeMaterial"


def prepare_export_dir(material_name: str, maps: dict[str, Path], output_dir: Path) -> tuple[Path, dict[str, Path]]:
    """Create export folders and copy texture maps into a textures subdirectory."""
    export_dir = output_dir / safe_name(material_name)
    texture_dir = export_dir / "textures"
    texture_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Path] = {}
    for map_type, path in maps.items():
        source = Path(path)
        destination = texture_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        copied[map_type] = destination
    return export_dir, copied


def generate_uv_sphere(lat_segments: int = 32, lon_segments: int = 64, radius: float = 5.0) -> tuple[list[tuple[float, float, float]], list[tuple[float, float]], list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """Generate positions, UVs, normals, and triangle indices for a UV sphere."""
    positions: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    normals: list[tuple[float, float, float]] = []
    for lat in range(lat_segments + 1):
        theta = math.pi * lat / lat_segments
        sin_theta = math.sin(theta)
        cos_theta = math.cos(theta)
        for lon in range(lon_segments + 1):
            phi = 2.0 * math.pi * lon / lon_segments
            sin_phi = math.sin(phi)
            cos_phi = math.cos(phi)
            nx = sin_theta * cos_phi
            ny = cos_theta
            nz = sin_theta * sin_phi
            positions.append((radius * nx, radius * ny, radius * nz))
            normals.append((nx, ny, nz))
            uvs.append((lon / lon_segments, 1.0 - lat / lat_segments))
    indices: list[tuple[int, int, int]] = []
    stride = lon_segments + 1
    for lat in range(lat_segments):
        for lon in range(lon_segments):
            a = lat * stride + lon
            b = a + stride
            c = b + 1
            d = a + 1
            indices.append((a, b, d))
            indices.append((d, b, c))
    return positions, uvs, normals, indices


def export(material_name: str, maps: dict[str, Path], output_dir: Path, **kwargs: object) -> Path:
    """Export a generated material as OBJ + MTL with a UV sphere."""
    name = safe_name(material_name)
    export_dir, copied = prepare_export_dir(name, maps, output_dir)
    obj_path = export_dir / f"{name}.obj"
    mtl_path = export_dir / f"{name}.mtl"
    uv_repeat = float(kwargs.get("uv_repeat", 4.0))
    positions, uvs, normals, indices = generate_uv_sphere()
    with mtl_path.open("w", encoding="utf-8") as handle:
        handle.write(f"newmtl {name}\n")
        handle.write("Ka 1.000 1.000 1.000\nKd 1.000 1.000 1.000\nKs 0.040 0.040 0.040\n")
        if "diffuse" in copied:
            handle.write(f"map_Kd textures/{copied['diffuse'].name}\n")
        if "normal" in copied:
            handle.write(f"map_Bump textures/{copied['normal'].name}\n")
        if "roughness" in copied:
            handle.write(f"map_Ns textures/{copied['roughness'].name}\n")
        if "displacement" in copied:
            handle.write(f"disp textures/{copied['displacement'].name}\n")
        if "ao" in copied:
            handle.write(f"map_Ka textures/{copied['ao'].name}\n")
    with obj_path.open("w", encoding="utf-8") as handle:
        handle.write(f"mtllib {mtl_path.name}\nusemtl {name}\n")
        for x, y, z in positions:
            handle.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, v in uvs:
            handle.write(f"vt {u * uv_repeat:.6f} {v * uv_repeat:.6f}\n")
        for x, y, z in normals:
            handle.write(f"vn {x:.6f} {y:.6f} {z:.6f}\n")
        for a, b, c in indices:
            a1, b1, c1 = a + 1, b + 1, c + 1
            handle.write(f"f {a1}/{a1}/{a1} {b1}/{b1}/{b1} {c1}/{c1}/{c1}\n")
    return obj_path
