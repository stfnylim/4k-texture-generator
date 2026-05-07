"""Maya ASCII exporter for TexturForge materials."""

from __future__ import annotations

from pathlib import Path

try:
    from .obj_export import prepare_export_dir, safe_name
except ImportError:  # pragma: no cover
    from obj_export import prepare_export_dir, safe_name


def file_node(name: str, texture_path: str, color_space: str = "sRGB", uv_repeat: float = 4.0) -> str:
    """Return Maya ASCII for a file node and its texture placement node."""
    return f"""
createNode file -n "{name}";
    setAttr ".ftn" -type "string" "{texture_path}";
    setAttr ".cs" -type "string" "{color_space}";
createNode place2dTexture -n "{name}_place2d";
    setAttr "{name}_place2d.repeatU" {uv_repeat:.6f};
    setAttr "{name}_place2d.repeatV" {uv_repeat:.6f};
connectAttr "{name}_place2d.outUV" "{name}.uvCoord";
connectAttr "{name}_place2d.outUvFilterSize" "{name}.uvFilterSize";
"""


def arnold_network(material_name: str, copied: dict[str, Path], uv_repeat: float = 4.0) -> str:
    """Build an Arnold aiStandardSurface shader network in Maya ASCII."""
    diffuse = f"./textures/{copied['diffuse'].name}"
    normal = f"./textures/{copied['normal'].name}"
    roughness = f"./textures/{copied['roughness'].name}"
    displacement = f"./textures/{copied['displacement'].name}"
    ao = f"./textures/{copied['ao'].name}"
    return f"""
createNode aiStandardSurface -n "{material_name}_aiStandardSurface";
createNode shadingEngine -n "{material_name}SG";
connectAttr "{material_name}_aiStandardSurface.outColor" "{material_name}SG.surfaceShader";
{file_node(f"{material_name}_diffuse_file", diffuse, "sRGB", uv_repeat)}
{file_node(f"{material_name}_normal_file", normal, "Raw", uv_repeat)}
{file_node(f"{material_name}_roughness_file", roughness, "Raw", uv_repeat)}
{file_node(f"{material_name}_displacement_file", displacement, "Raw", uv_repeat)}
{file_node(f"{material_name}_ao_file", ao, "Raw", uv_repeat)}
createNode aiNormalMap -n "{material_name}_normalMap";
createNode multiplyDivide -n "{material_name}_aoMultiply";
createNode displacementShader -n "{material_name}_displacementShader";
connectAttr "{material_name}_diffuse_file.outColor" "{material_name}_aoMultiply.input1";
connectAttr "{material_name}_ao_file.outColor" "{material_name}_aoMultiply.input2";
connectAttr "{material_name}_aoMultiply.output" "{material_name}_aiStandardSurface.baseColor";
connectAttr "{material_name}_normal_file.outColor" "{material_name}_normalMap.input";
connectAttr "{material_name}_normalMap.outValue" "{material_name}_aiStandardSurface.normalCamera";
connectAttr "{material_name}_roughness_file.outAlpha" "{material_name}_aiStandardSurface.specularRoughness";
connectAttr "{material_name}_displacement_file.outAlpha" "{material_name}_displacementShader.displacement";
connectAttr "{material_name}_displacementShader.displacement" "{material_name}SG.displacementShader";
"""


def lambert_network(material_name: str, copied: dict[str, Path], uv_repeat: float = 4.0) -> str:
    """Build a Lambert fallback shader network in Maya ASCII."""
    diffuse = f"./textures/{copied['diffuse'].name}"
    normal = f"./textures/{copied['normal'].name}"
    return f"""
createNode lambert -n "{material_name}_lambert";
createNode shadingEngine -n "{material_name}SG";
connectAttr "{material_name}_lambert.outColor" "{material_name}SG.surfaceShader";
{file_node(f"{material_name}_diffuse_file", diffuse, "sRGB", uv_repeat)}
{file_node(f"{material_name}_normal_file", normal, "Raw", uv_repeat)}
createNode bump2d -n "{material_name}_bump2d";
setAttr "{material_name}_bump2d.bumpInterp" 1;
connectAttr "{material_name}_diffuse_file.outColor" "{material_name}_lambert.color";
connectAttr "{material_name}_normal_file.outAlpha" "{material_name}_bump2d.bumpValue";
connectAttr "{material_name}_bump2d.outNormal" "{material_name}_lambert.normalCamera";
"""


def export(material_name: str, maps: dict[str, Path], output_dir: Path, **kwargs: object) -> Path:
    """Export a material as Maya ASCII with Arnold or Lambert shader setup."""
    renderer = str(kwargs.get("renderer", "arnold")).lower()
    uv_repeat = float(kwargs.get("uv_repeat", 4.0))
    name = safe_name(material_name)
    export_dir, copied = prepare_export_dir(name, maps, output_dir)
    maya_path = export_dir / f"{name}_{renderer}.ma"
    network = arnold_network(name, copied, uv_repeat) if renderer == "arnold" else lambert_network(name, copied, uv_repeat)
    contents = f"""//Maya ASCII 2022 scene
requires maya "2022";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "{name}_sphere";
createNode mesh -n "{name}_sphereShape" -p "{name}_sphere";
createNode polySphere -n "{name}_polySphere";
    setAttr ".r" 5;
    setAttr ".sx" 32;
    setAttr ".sy" 32;
connectAttr "{name}_polySphere.output" "{name}_sphereShape.inMesh";
{network}
sets -e -forceElement "{name}SG" "{name}_sphereShape";
"""
    maya_path.write_text(contents, encoding="utf-8")
    return maya_path
