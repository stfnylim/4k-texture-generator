"""USD ASCII exporter for TexturForge materials."""

from __future__ import annotations

from pathlib import Path

try:
    from .obj_export import generate_uv_sphere, prepare_export_dir, safe_name
except ImportError:  # pragma: no cover
    from obj_export import generate_uv_sphere, prepare_export_dir, safe_name


def tuple_list(values: list[tuple[float, ...]], precision: int = 6) -> str:
    """Format a tuple list for USDA arrays."""
    return ", ".join("(" + ", ".join(f"{component:.{precision}f}" for component in value) + ")" for value in values)


def int_list(values: list[int]) -> str:
    """Format an integer list for USDA arrays."""
    return ", ".join(str(value) for value in values)


def export(material_name: str, maps: dict[str, Path], output_dir: Path, **kwargs: object) -> Path:
    """Export a material as USDA ASCII with UsdPreviewSurface and inline sphere mesh."""
    name = safe_name(material_name)
    uv_repeat = float(kwargs.get("uv_repeat", 4.0))
    export_dir, copied = prepare_export_dir(name, maps, output_dir)
    usd_path = export_dir / f"{name}.usda"
    positions, uvs, normals, indices = generate_uv_sphere(32, 64, 5.0)
    flattened_indices = [vertex for tri in indices for vertex in tri]
    face_counts = [3] * len(indices)
    texture_inputs = {
        "diffuse": "diffuseColor",
        "normal": "normal",
        "roughness": "roughness",
        "displacement": "displacement",
        "ao": "occlusion",
    }
    shader_defs = []
    for map_type, input_name in texture_inputs.items():
        if map_type not in copied:
            continue
        shader_defs.append(
            f"""
        def Shader "{map_type}Texture"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @./textures/{copied[map_type].name}@
            token inputs:sourceColorSpace = "{"sRGB" if map_type == "diffuse" else "raw"}"
            float2 inputs:st.connect = </Root/Looks/{name}/stReader.outputs:result>
            {"float3" if map_type in {"diffuse", "normal"} else "float"} outputs:rgb
            float outputs:r
        }}"""
        )
    connections = []
    for map_type, input_name in texture_inputs.items():
        if map_type not in copied:
            continue
        output = "rgb" if map_type in {"diffuse", "normal"} else "r"
        type_name = "color3f" if map_type in {"diffuse", "normal"} else "float"
        connections.append(f"            {type_name} inputs:{input_name}.connect = </Root/Looks/{name}/{map_type}Texture.outputs:{output}>")
    contents = f"""#usda 1.0
(
    defaultPrim = "Root"
)

def Xform "Root"
{{
    def Mesh "Sphere"
    {{
        int[] faceVertexCounts = [{int_list(face_counts)}]
        int[] faceVertexIndices = [{int_list(flattened_indices)}]
        point3f[] points = [{tuple_list(positions)}]
        normal3f[] normals = [{tuple_list(normals)}] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [{tuple_list([(u * uv_repeat, v * uv_repeat) for u, v in uvs])}] (
            interpolation = "vertex"
        )
        rel material:binding = </Root/Looks/{name}>
    }}

    def Scope "Looks"
    {{
        def Material "{name}"
        {{
            token outputs:surface.connect = </Root/Looks/{name}/PreviewSurface.outputs:surface>
            def Shader "stReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}
            def Shader "PreviewSurface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                token outputs:surface
{chr(10).join(connections)}
            }}
{''.join(shader_defs)}
        }}
    }}
}}
"""
    usd_path.write_text(contents, encoding="utf-8")
    if kwargs.get("binary", False):
        try:
            from pxr import Sdf, Usd

            stage = Usd.Stage.Open(str(usd_path))
            binary_path = export_dir / f"{name}.usdc"
            stage.GetRootLayer().Export(str(binary_path), args={"format": "usdc"})
            return binary_path
        except Exception:
            return usd_path
    return usd_path
