"""glTF Binary exporter for TexturForge materials."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image
from pygltflib import (
    ARRAY_BUFFER,
    ELEMENT_ARRAY_BUFFER,
    FLOAT,
    GLTF2,
    SCALAR,
    UNSIGNED_INT,
    VEC2,
    VEC3,
    Accessor,
    Asset,
    Buffer,
    BufferView,
    Image as GLTFImage,
    Material,
    Mesh,
    Node,
    NormalMaterialTexture,
    OcclusionTextureInfo,
    PbrMetallicRoughness,
    Primitive,
    Scene,
    Texture,
    TextureInfo,
)

try:
    from .obj_export import generate_uv_sphere, prepare_export_dir, safe_name
except ImportError:  # pragma: no cover
    from obj_export import generate_uv_sphere, prepare_export_dir, safe_name


def image_data_uri(path: Path) -> str:
    """Return an image as a base64 data URI for glTF embedding."""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"


def save_metallic_roughness(roughness_path: Path, output_path: Path) -> Path:
    """Pack metallic=0 and roughness into a glTF metallic-roughness texture."""
    with Image.open(roughness_path) as image:
        roughness = np.asarray(image.convert("L"), dtype=np.uint8)
    packed = np.zeros((*roughness.shape, 3), dtype=np.uint8)
    packed[..., 0] = 255
    packed[..., 1] = roughness
    packed[..., 2] = 0
    Image.fromarray(packed, mode="RGB").save(output_path, quality=95)
    return output_path


def save_gltf_normal(normal_path: Path, output_path: Path, flip_green: bool = False) -> Path:
    """Copy or convert an OpenGL normal map for glTF tangent-space usage."""
    with Image.open(normal_path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    if flip_green:
        array[..., 1] = 255 - array[..., 1]
    Image.fromarray(array, mode="RGB").save(output_path)
    return output_path


def build_mesh_buffers(uv_repeat: float = 4.0) -> tuple[bytes, list[BufferView], list[Accessor]]:
    """Build binary buffer bytes, buffer views, and accessors for a UV sphere."""
    positions, uvs, normals, indices = generate_uv_sphere(32, 64, 5.0)
    pos = np.asarray(positions, dtype=np.float32)
    nrm = np.asarray(normals, dtype=np.float32)
    uv = np.asarray([(u * uv_repeat, v * uv_repeat) for u, v in uvs], dtype=np.float32)
    idx = np.asarray([vertex for tri in indices for vertex in tri], dtype=np.uint32)
    chunks = [pos.tobytes(), nrm.tobytes(), uv.tobytes(), idx.tobytes()]
    offsets: list[int] = []
    cursor = 0
    for chunk in chunks:
        offsets.append(cursor)
        cursor += len(chunk)
        cursor += (4 - cursor % 4) % 4
    buffer = bytearray(cursor)
    for chunk, offset in zip(chunks, offsets, strict=True):
        buffer[offset : offset + len(chunk)] = chunk
    views = [
        BufferView(buffer=0, byteOffset=offsets[0], byteLength=len(chunks[0]), target=ARRAY_BUFFER),
        BufferView(buffer=0, byteOffset=offsets[1], byteLength=len(chunks[1]), target=ARRAY_BUFFER),
        BufferView(buffer=0, byteOffset=offsets[2], byteLength=len(chunks[2]), target=ARRAY_BUFFER),
        BufferView(buffer=0, byteOffset=offsets[3], byteLength=len(chunks[3]), target=ELEMENT_ARRAY_BUFFER),
    ]
    accessors = [
        Accessor(bufferView=0, componentType=FLOAT, count=len(pos), type=VEC3, min=pos.min(axis=0).tolist(), max=pos.max(axis=0).tolist()),
        Accessor(bufferView=1, componentType=FLOAT, count=len(nrm), type=VEC3),
        Accessor(bufferView=2, componentType=FLOAT, count=len(uv), type=VEC2),
        Accessor(bufferView=3, componentType=UNSIGNED_INT, count=len(idx), type=SCALAR),
    ]
    return bytes(buffer), views, accessors


def export(material_name: str, maps: dict[str, Path], output_dir: Path, **kwargs: object) -> Path:
    """Export a generated material as a GLB with embedded textures and sphere mesh."""
    name = safe_name(material_name)
    uv_repeat = float(kwargs.get("uv_repeat", 4.0))
    flip_green = bool(kwargs.get("flip_green", False))
    export_dir, copied = prepare_export_dir(name, maps, output_dir)
    glb_path = export_dir / f"{name}.glb"
    mr_path = save_metallic_roughness(copied["roughness"], export_dir / "textures" / f"{name}_metallic_roughness.jpg")
    normal_path = save_gltf_normal(copied["normal"], export_dir / "textures" / f"{name}_gltf_normal.png", flip_green)
    image_paths = [copied["diffuse"], normal_path, mr_path, copied["ao"]]
    images = [GLTFImage(uri=image_data_uri(path), name=path.stem) for path in image_paths]
    textures = [Texture(source=index) for index in range(len(images))]
    material = Material(
        name=name,
        pbrMetallicRoughness=PbrMetallicRoughness(
            baseColorTexture=TextureInfo(index=0),
            metallicRoughnessTexture=TextureInfo(index=2),
            metallicFactor=0.0,
            roughnessFactor=1.0,
        ),
        normalTexture=NormalMaterialTexture(index=1),
        occlusionTexture=OcclusionTextureInfo(index=3),
    )
    mesh_binary, views, accessors = build_mesh_buffers(uv_repeat)
    primitive = Primitive(attributes={"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, indices=3, material=0)
    gltf = GLTF2(
        asset=Asset(version="2.0", generator="TexturForge"),
        buffers=[Buffer(byteLength=len(mesh_binary), uri="data:application/octet-stream;base64," + base64.b64encode(mesh_binary).decode("ascii"))],
        bufferViews=views,
        accessors=accessors,
        images=images,
        textures=textures,
        materials=[material],
        meshes=[Mesh(primitives=[primitive], name=f"{name}_sphere")],
        nodes=[Node(mesh=0, name=f"{name}_preview")],
        scenes=[Scene(nodes=[0])],
        scene=0,
    )
    gltf.save_binary(str(glb_path))
    return glb_path
