"""Main Dear ImGui + OpenGL TexturForge application."""

from __future__ import annotations

import argparse
import json
import queue
import random
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import glfw
import imgui
import numpy as np
from imgui.integrations.glfw import GlfwRenderer
from OpenGL.GL import *
from PIL import Image

try:
    from export import gltf_export, maya_export, obj_export, usd_export
    from gui.renderer import PBRRenderer
    from gui.widgets import file_dialog, image_with_zoom, tooltip
    from inference.pipeline import TexturForgePipeline, save_png16, slugify, to_uint16, to_uint8
except ImportError:  # pragma: no cover - package import fallback.
    from ..export import gltf_export, maya_export, obj_export, usd_export
    from .renderer import PBRRenderer
    from .widgets import file_dialog, image_with_zoom, tooltip
    from ..inference.pipeline import TexturForgePipeline, save_png16, slugify, to_uint16, to_uint8


RESOLUTIONS = ["256", "512", "1024", "2048", "4096"]
UPSCALERS = ["lanczos", "realesrgan"]
DEVICES = ["cuda", "cpu"]
GEOMETRIES = ["Sphere", "Cube", "Plane", "Cylinder"]
EXPORT_FORMATS = ["Maya (.ma) - Arnold", "Maya (.ma) - Lambert", "USD (.usda)", "glTF (.glb)", "OBJ + MTL", "All Formats"]
TEXTURE_FORMATS = ["PNG 8-bit", "PNG 16-bit", "EXR 32-bit"]
MAP_TYPES = ["diffuse", "normal", "roughness", "displacement", "ao"]


@dataclass
class GenerationState:
    """Mutable GUI generation settings and progress state."""

    prompt: str = "wet mossy granite"
    resolution_index: int = 4
    seed: int = 42
    diffusion_steps: int = 25
    guidance_scale: float = 7.5
    tile_overlap: int = 128
    tile_size: int = 512
    seamless: bool = True
    upscaler_index: int = 0
    lora_path: str = ""
    pix2pix_path: str = ""
    device_index: int = 0
    generating: bool = False
    progress: float = 0.0
    progress_step: str = "Idle"
    material_name: str = "texturforge_material"
    export_format_index: int = 3
    texture_format_index: int = 0
    status: str = ""


@dataclass
class TexturePreview:
    """OpenGL texture and histogram cache for one map preview."""

    texture_id: int = 0
    histogram: list[float] = field(default_factory=list)
    resolution: str = ""
    value_range: str = ""
    channels: int = 0


class TexturForgeApp:
    """Dear ImGui application controller for TexturForge."""

    def __init__(self, lora_path: Path | None = None, pix2pix_path: Path | None = None, width: int = 1600, height: int = 900) -> None:
        self.state = GenerationState()
        if lora_path:
            self.state.lora_path = str(lora_path)
        if pix2pix_path:
            self.state.pix2pix_path = str(pix2pix_path)
        self.window_width = width
        self.window_height = height
        self.window: Any = None
        self.impl: GlfwRenderer | None = None
        self.renderer: PBRRenderer | None = None
        self.pipeline: TexturForgePipeline | None = None
        self.result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.maps: dict[str, np.ndarray] = {}
        self.preview_textures: dict[str, TexturePreview] = {}
        self.history: list[dict[str, Any]] = []
        self.last_frame = time.perf_counter()
        self.fps = 0.0

    def initialize(self) -> None:
        """Initialize GLFW, OpenGL, ImGui, and renderer resources."""
        if not glfw.init():
            raise RuntimeError("Failed to initialize GLFW.")
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.RESIZABLE, glfw.TRUE)
        self.window = glfw.create_window(self.window_width, self.window_height, "TexturForge", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Failed to create TexturForge window.")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)
        imgui.create_context()
        imgui.style_colors_dark()
        self.impl = GlfwRenderer(self.window)
        self.renderer = PBRRenderer(width=900, height=700)
        self.load_models()

    def load_models(self) -> None:
        """Load or reload model checkpoints from GUI state."""
        device = DEVICES[self.state.device_index]
        lora = Path(self.state.lora_path) if self.state.lora_path else None
        pix2pix = Path(self.state.pix2pix_path) if self.state.pix2pix_path else None
        try:
            self.pipeline = TexturForgePipeline(lora, pix2pix, device)
            self.state.status = "Models loaded"
        except Exception as exc:  # noqa: BLE001 - GUI should report the issue and stay open.
            self.pipeline = TexturForgePipeline(device=device)
            self.state.status = f"Model load deferred: {exc}"

    def run(self) -> None:
        """Run the main GUI loop."""
        self.initialize()
        assert self.window is not None and self.impl is not None
        while not glfw.window_should_close(self.window):
            now = time.perf_counter()
            dt = max(1e-6, now - self.last_frame)
            self.last_frame = now
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            glfw.poll_events()
            self.impl.process_inputs()
            imgui.new_frame()
            self.poll_results()
            self.draw()
            glClearColor(0.02, 0.02, 0.025, 1.0)
            glClear(GL_COLOR_BUFFER_BIT)
            imgui.render()
            self.impl.render(imgui.get_draw_data())
            glfw.swap_buffers(self.window)
        self.shutdown()

    def shutdown(self) -> None:
        """Shutdown ImGui and GLFW resources."""
        if self.impl:
            self.impl.shutdown()
        glfw.terminate()

    def draw(self) -> None:
        """Draw all application panels."""
        viewport = imgui.get_main_viewport()
        imgui.set_next_window_position(viewport.work_pos.x, viewport.work_pos.y)
        imgui.set_next_window_size(viewport.work_size.x, viewport.work_size.y)
        flags = imgui.WINDOW_NO_TITLE_BAR | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_MOVE | imgui.WINDOW_NO_COLLAPSE
        imgui.begin("TexturForgeRoot", flags=flags)
        height = imgui.get_content_region_available()[1]
        self.draw_left_panel(350, height - 72)
        imgui.same_line()
        self.draw_viewport_panel(max(300, imgui.get_content_region_available()[0] - 310), height - 72)
        imgui.same_line()
        self.draw_right_panel(300, height - 72)
        self.draw_bottom_bar()
        imgui.end()

    def draw_left_panel(self, width: int, height: float) -> None:
        """Draw generation controls."""
        imgui.begin_child("left_panel", width, height, border=True)
        changed, self.state.prompt = imgui.input_text("Prompt", self.state.prompt, 256)
        if changed:
            self.state.material_name = slugify(self.state.prompt)
        _, self.state.resolution_index = imgui.combo("Resolution", self.state.resolution_index, RESOLUTIONS)
        _, self.state.seed = imgui.input_int("Seed", self.state.seed)
        imgui.same_line()
        if imgui.button("Randomize"):
            self.state.seed = random.randint(0, 2**31 - 1)
        if self.state.generating:
            imgui.progress_bar(self.state.progress, -1, 0, f"{self.state.progress_step} {self.state.progress * 100:.0f}%")
        if not self.state.generating and imgui.button("Generate", width=-1, height=36):
            self.start_generation()
        if imgui.collapsing_header("Inference Settings", flags=imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            _, self.state.diffusion_steps = imgui.slider_int("Diffusion steps", self.state.diffusion_steps, 10, 50)
            _, self.state.guidance_scale = imgui.slider_float("Guidance", self.state.guidance_scale, 1.0, 20.0)
            _, self.state.tile_size = imgui.slider_int("Tile size", self.state.tile_size, 256, 1024)
            _, self.state.tile_overlap = imgui.slider_int("Tile overlap", self.state.tile_overlap, 32, 256)
            _, self.state.seamless = imgui.checkbox("Seamless", self.state.seamless)
            _, self.state.upscaler_index = imgui.combo("Upscaler", self.state.upscaler_index, UPSCALERS)
        if imgui.collapsing_header("Model Paths")[0]:
            _, self.state.lora_path = imgui.input_text("LoRA", self.state.lora_path, 512)
            imgui.same_line()
            if imgui.button("Browse##lora"):
                chosen = file_dialog("Choose LoRA checkpoint", "*.safetensors")
                if chosen:
                    self.state.lora_path = chosen
            _, self.state.pix2pix_path = imgui.input_text("Pix2Pix", self.state.pix2pix_path, 512)
            imgui.same_line()
            if imgui.button("Browse##pix2pix"):
                chosen = file_dialog("Choose pix2pix checkpoint", "*.pt")
                if chosen:
                    self.state.pix2pix_path = chosen
            _, self.state.device_index = imgui.combo("Device", self.state.device_index, DEVICES)
            if imgui.button("Load Models", width=-1):
                self.load_models()
        imgui.separator()
        imgui.text("History")
        imgui.begin_child("history", 0, 180, border=True)
        for index, item in enumerate(reversed(self.history[-30:])):
            label = f"{item['timestamp']}  {item['prompt'][:34]}"
            if imgui.selectable(label, False)[0]:
                self.maps = item["maps"]
                self.upload_previews()
                if self.renderer:
                    self.renderer.update_textures(self.maps)
        imgui.end_child()
        if self.state.status:
            imgui.text_wrapped(self.state.status)
        imgui.end_child()

    def draw_viewport_panel(self, width: float, height: float) -> None:
        """Draw the central OpenGL viewport."""
        imgui.begin_child("viewport_panel", width, height, border=True)
        assert self.renderer is not None
        _, self.renderer.wireframe = imgui.checkbox("Wire", self.renderer.wireframe)
        imgui.same_line()
        _, self.renderer.use_normal_map = imgui.checkbox("Normal", self.renderer.use_normal_map)
        imgui.same_line()
        _, self.renderer.use_displacement = imgui.checkbox("Displacement", self.renderer.use_displacement)
        imgui.same_line()
        _, self.renderer.use_ao = imgui.checkbox("AO", self.renderer.use_ao)
        imgui.same_line()
        if imgui.button("Reset"):
            self.renderer.camera.reset()
        _, geometry_index = imgui.combo("Geometry", GEOMETRIES.index(self.renderer.geometry), GEOMETRIES)
        self.renderer.geometry = GEOMETRIES[geometry_index]
        _, self.renderer.uv_repeat = imgui.slider_float("UV repeat", self.renderer.uv_repeat, 1.0, 16.0)
        imgui.text(f"FPS {self.fps:.1f}")
        available = imgui.get_content_region_available()
        viewport_w = max(1, int(available[0]))
        viewport_h = max(1, int(available[1]))
        texture_id = self.renderer.render(viewport_w, viewport_h)
        imgui.image(texture_id, viewport_w, viewport_h, uv0=(0, 1), uv1=(1, 0))
        if imgui.is_item_hovered():
            io = imgui.get_io()
            if imgui.is_mouse_dragging(0):
                self.renderer.camera.orbit(io.mouse_delta.x, io.mouse_delta.y)
            if imgui.is_mouse_dragging(1):
                self.renderer.camera.zoom(io.mouse_delta.y * 0.05)
            if imgui.is_mouse_dragging(2):
                self.renderer.camera.pan(io.mouse_delta.x, io.mouse_delta.y)
            if io.mouse_wheel:
                self.renderer.camera.zoom(-io.mouse_wheel)
        imgui.end_child()

    def draw_right_panel(self, width: int, height: float) -> None:
        """Draw map previews and histograms."""
        imgui.begin_child("right_panel", width, height, border=True)
        for map_type in MAP_TYPES:
            imgui.text(map_type.capitalize())
            preview = self.preview_textures.get(map_type)
            if preview and preview.texture_id:
                image_with_zoom(preview.texture_id, (128, 128), (512, 512))
                tooltip(f"{preview.resolution}\nrange {preview.value_range}\nchannels {preview.channels}")
                if map_type == "normal":
                    imgui.same_line()
                    for channel in ["R", "G", "B"]:
                        imgui.button(f"{channel}##{channel}_{map_type}", width=24, height=24)
                        if channel != "B":
                            imgui.same_line()
                if preview.histogram:
                    imgui.plot_histogram(f"##hist_{map_type}", preview.histogram, graph_size=(128, 32))
            else:
                imgui.dummy(128, 128)
            imgui.separator()
        imgui.end_child()

    def draw_bottom_bar(self) -> None:
        """Draw export controls."""
        imgui.separator()
        _, self.state.export_format_index = imgui.combo("Export", self.state.export_format_index, EXPORT_FORMATS)
        imgui.same_line()
        _, self.state.texture_format_index = imgui.combo("Texture", self.state.texture_format_index, TEXTURE_FORMATS)
        imgui.same_line()
        _, self.state.material_name = imgui.input_text("Material", self.state.material_name, 128)
        imgui.same_line()
        if imgui.button("Export", width=120):
            self.export_current()

    def start_generation(self) -> None:
        """Start generation in a background thread."""
        if self.state.generating:
            return
        self.state.generating = True
        self.state.progress = 0.0
        self.state.progress_step = "Queued"
        thread = threading.Thread(target=self.generation_worker, daemon=True)
        thread.start()

    def generation_worker(self) -> None:
        """Background worker that runs inference and posts results to the GUI queue."""
        try:
            if self.pipeline is None:
                self.load_models()
            assert self.pipeline is not None

            def callback(step: str, progress: float) -> None:
                self.result_queue.put(("progress", (step, progress)))

            maps = self.pipeline.generate(
                self.state.prompt,
                resolution=int(RESOLUTIONS[self.state.resolution_index]),
                seed=self.state.seed,
                guidance_scale=self.state.guidance_scale,
                num_inference_steps=self.state.diffusion_steps,
                seamless=self.state.seamless,
                upscaler=UPSCALERS[self.state.upscaler_index],
                overlap=self.state.tile_overlap,
                tile_size=self.state.tile_size,
                output=None,
                progress_callback=callback,
            )
            self.result_queue.put(("result", maps))
        except Exception as exc:  # noqa: BLE001 - thread reports actionable error to GUI.
            self.result_queue.put(("error", str(exc)))

    def poll_results(self) -> None:
        """Poll background generation queue."""
        while True:
            try:
                kind, payload = self.result_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self.state.progress_step, self.state.progress = payload
            elif kind == "result":
                self.maps = payload
                self.state.generating = False
                self.state.progress = 1.0
                self.state.progress_step = "Complete"
                self.state.material_name = slugify(self.state.prompt)
                self.upload_previews()
                if self.renderer:
                    self.renderer.update_textures(self.maps)
                self.history.append({"prompt": self.state.prompt, "timestamp": time.strftime("%H:%M:%S"), "maps": self.maps})
            elif kind == "error":
                self.state.generating = False
                self.state.status = f"Generation failed: {payload}"

    def upload_previews(self) -> None:
        """Upload preview thumbnails and compute metadata/histograms."""
        for map_type, array in self.maps.items():
            data = preview_array(array)
            texture_id = self.preview_textures.get(map_type, TexturePreview()).texture_id or glGenTextures(1)
            glBindTexture(GL_TEXTURE_2D, texture_id)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, data.shape[1], data.shape[0], 0, GL_RGB, GL_UNSIGNED_BYTE, data)
            values = np.asarray(array)
            hist, _ = np.histogram(values, bins=32, range=(values.min(), values.max() if values.max() > values.min() else values.min() + 1))
            hist_values = (hist / max(1, hist.max())).astype(np.float32).tolist()
            channels = values.shape[2] if values.ndim == 3 else 1
            self.preview_textures[map_type] = TexturePreview(
                texture_id=int(texture_id),
                histogram=hist_values,
                resolution=f"{values.shape[1]}x{values.shape[0]}",
                value_range=f"{float(values.min()):.3f}..{float(values.max()):.3f}",
                channels=channels,
            )
        glBindTexture(GL_TEXTURE_2D, 0)

    def save_current_maps(self, directory: Path) -> dict[str, Path]:
        """Save current maps to disk for export."""
        directory.mkdir(parents=True, exist_ok=True)
        name = slugify(self.state.material_name or self.state.prompt)
        paths: dict[str, Path] = {}
        for map_type, array in self.maps.items():
            path = directory / f"{name}_{map_type}.png"
            if map_type in {"normal", "displacement"} and self.state.texture_format_index == 1:
                save_png16(path, array)
            else:
                Image.fromarray(to_uint8(array)).save(path)
            paths[map_type] = path
        return paths

    def export_current(self) -> None:
        """Export current generated maps in the selected format."""
        if not self.maps:
            self.state.status = "Generate or load maps before exporting."
            return
        chosen = file_dialog("Choose export directory", directory=True)
        if not chosen:
            return
        output_dir = Path(chosen)
        texture_source = Path(tempfile.mkdtemp(prefix="texturforge_export_"))
        maps = self.save_current_maps(texture_source)
        material = self.state.material_name or slugify(self.state.prompt)
        choice = EXPORT_FORMATS[self.state.export_format_index]
        try:
            paths: list[Path] = []
            kwargs = {"uv_repeat": self.renderer.uv_repeat if self.renderer else 4.0}
            if choice in {"Maya (.ma) - Arnold", "All Formats"}:
                paths.append(maya_export.export(material, maps, output_dir, renderer="arnold", **kwargs))
            if choice in {"Maya (.ma) - Lambert", "All Formats"}:
                paths.append(maya_export.export(material, maps, output_dir, renderer="lambert", **kwargs))
            if choice in {"USD (.usda)", "All Formats"}:
                paths.append(usd_export.export(material, maps, output_dir, **kwargs))
            if choice in {"glTF (.glb)", "All Formats"}:
                paths.append(gltf_export.export(material, maps, output_dir, **kwargs))
            if choice in {"OBJ + MTL", "All Formats"}:
                paths.append(obj_export.export(material, maps, output_dir, **kwargs))
            self.state.status = "Exported to: " + ", ".join(str(path) for path in paths)
        except Exception as exc:  # noqa: BLE001
            self.state.status = f"Export failed: {exc}"


def preview_array(array: np.ndarray) -> np.ndarray:
    """Convert a generated map to an RGB uint8 preview array."""
    values = np.asarray(array)
    if values.dtype.kind == "f":
        values = (values + 1.0) * 0.5 if values.min() < 0 else values
        values = np.clip(values * 255.0, 0, 255).astype(np.uint8)
    elif values.dtype != np.uint8:
        values = (values.astype(np.float32) / np.iinfo(values.dtype).max * 255.0).astype(np.uint8)
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    if values.shape[2] == 1:
        values = np.repeat(values, 3, axis=2)
    if values.shape[2] > 3:
        values = values[..., :3]
    return np.ascontiguousarray(values)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the GUI launcher parser."""
    parser = argparse.ArgumentParser(description="Launch the TexturForge GUI.")
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--pix2pix", type=Path)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the TexturForge GUI."""
    args = build_arg_parser().parse_args(argv)
    app = TexturForgeApp(args.lora, args.pix2pix, args.width, args.height)
    app.run()


if __name__ == "__main__":
    main()
