"""OpenGL PBR renderer used by the TexturForge GUI."""

from __future__ import annotations

import math
import ctypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from OpenGL.GL import *


def perspective(fovy: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Create a right-handed perspective projection matrix."""
    f = 1.0 / math.tan(math.radians(fovy) / 2.0)
    matrix = np.zeros((4, 4), dtype=np.float32)
    matrix[0, 0] = f / aspect
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = -1.0
    matrix[3, 2] = 2.0 * far * near / (near - far)
    return matrix


def normalize(vec: np.ndarray) -> np.ndarray:
    """Normalize a vector with epsilon protection."""
    norm = np.linalg.norm(vec)
    return vec if norm < 1e-8 else vec / norm


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Create a view matrix."""
    f = normalize(target - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    matrix = np.identity(4, dtype=np.float32)
    matrix[0, :3] = s
    matrix[1, :3] = u
    matrix[2, :3] = -f
    matrix[3, 0] = -np.dot(s, eye)
    matrix[3, 1] = -np.dot(u, eye)
    matrix[3, 2] = np.dot(f, eye)
    return matrix


@dataclass
class OrbitCamera:
    """Smooth orbit camera for the PBR preview viewport."""

    azimuth: float = 45.0
    elevation: float = 20.0
    distance: float = 3.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    target_azimuth: float = 45.0
    target_elevation: float = 20.0
    target_distance: float = 3.0

    def orbit(self, dx: float, dy: float) -> None:
        """Orbit camera by mouse deltas."""
        self.target_azimuth += dx * 0.25
        self.target_elevation = float(np.clip(self.target_elevation + dy * 0.25, -89.0, 89.0))

    def zoom(self, dz: float) -> None:
        """Zoom camera distance."""
        self.target_distance = float(np.clip(self.target_distance * (1.0 + dz * 0.1), 0.75, 20.0))

    def pan(self, dx: float, dy: float) -> None:
        """Pan camera target in view space."""
        position = self.get_position()
        forward = normalize(self.target - position)
        right = normalize(np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32)))
        up = normalize(np.cross(right, forward))
        self.target += (-right * dx + up * dy) * 0.005 * self.distance

    def update(self) -> None:
        """Smoothly interpolate camera state toward targets."""
        alpha = 0.15
        self.azimuth += (self.target_azimuth - self.azimuth) * alpha
        self.elevation += (self.target_elevation - self.elevation) * alpha
        self.distance += (self.target_distance - self.distance) * alpha

    def get_position(self) -> np.ndarray:
        """Return current camera world position."""
        az = math.radians(self.azimuth)
        el = math.radians(self.elevation)
        return self.target + np.array(
            [
                self.distance * math.cos(el) * math.sin(az),
                self.distance * math.sin(el),
                self.distance * math.cos(el) * math.cos(az),
            ],
            dtype=np.float32,
        )

    def get_view_matrix(self) -> np.ndarray:
        """Return current view matrix."""
        return look_at(self.get_position(), self.target, np.array([0.0, 1.0, 0.0], dtype=np.float32))

    def reset(self) -> None:
        """Reset camera to the default view."""
        self.target[:] = 0.0
        self.target_azimuth = 45.0
        self.target_elevation = 20.0
        self.target_distance = 3.0


class PBRRenderer:
    """Offscreen OpenGL renderer for realtime PBR material preview."""

    def __init__(self, shader_dir: Path | None = None, width: int = 900, height: int = 700) -> None:
        self.shader_dir = shader_dir or Path(__file__).resolve().parent / "shaders"
        self.width = width
        self.height = height
        self.program = self.compile_program()
        self.fbo = 0
        self.color_texture = 0
        self.depth_buffer = 0
        self.meshes: dict[str, tuple[int, int]] = {}
        self.textures: dict[str, int] = {}
        self.camera = OrbitCamera()
        self.use_normal_map = True
        self.use_displacement = True
        self.use_ao = True
        self.wireframe = False
        self.geometry = "Sphere"
        self.displacement_scale = 0.05
        self.parallax_layers = 32
        self.uv_repeat = 4.0
        self.create_fbo(width, height)
        self.create_meshes()
        self.create_default_textures()

    def compile_shader(self, source: str, shader_type: int) -> int:
        """Compile a GLSL shader and raise on errors."""
        shader = glCreateShader(shader_type)
        glShaderSource(shader, source)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            error = glGetShaderInfoLog(shader).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader compile failed: {error}")
        return shader

    def compile_program(self) -> int:
        """Compile and link the PBR shader program."""
        vertex_source = (self.shader_dir / "pbr_vert.glsl").read_text(encoding="utf-8")
        fragment_source = (self.shader_dir / "pbr_frag.glsl").read_text(encoding="utf-8")
        vertex = self.compile_shader(vertex_source, GL_VERTEX_SHADER)
        fragment = self.compile_shader(fragment_source, GL_FRAGMENT_SHADER)
        program = glCreateProgram()
        glAttachShader(program, vertex)
        glAttachShader(program, fragment)
        glLinkProgram(program)
        glDeleteShader(vertex)
        glDeleteShader(fragment)
        if not glGetProgramiv(program, GL_LINK_STATUS):
            error = glGetProgramInfoLog(program).decode("utf-8", errors="replace")
            raise RuntimeError(f"Shader link failed: {error}")
        return program

    def create_fbo(self, width: int, height: int) -> None:
        """Create or resize the offscreen framebuffer."""
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        if self.fbo:
            glDeleteFramebuffers(1, [self.fbo])
            glDeleteTextures(1, [self.color_texture])
            glDeleteRenderbuffers(1, [self.depth_buffer])
        self.fbo = glGenFramebuffers(1)
        self.color_texture = glGenTextures(1)
        self.depth_buffer = glGenRenderbuffers(1)
        glBindTexture(GL_TEXTURE_2D, self.color_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, self.width, self.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindRenderbuffer(GL_RENDERBUFFER, self.depth_buffer)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, self.width, self.height)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, self.color_texture, 0)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, self.depth_buffer)
        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("PBR renderer framebuffer is incomplete.")
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def upload_mesh(self, name: str, vertices: np.ndarray, indices: np.ndarray) -> None:
        """Upload interleaved mesh vertex data to OpenGL."""
        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        stride = 14 * 4
        for location, size, offset in [(0, 3, 0), (1, 3, 12), (2, 2, 24), (3, 3, 32), (4, 3, 44)]:
            glEnableVertexAttribArray(location)
            glVertexAttribPointer(location, size, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(offset))
        glBindVertexArray(0)
        self.meshes[name] = (vao, int(indices.size))

    def create_meshes(self) -> None:
        """Generate preview geometry meshes."""
        self.upload_mesh("Sphere", *make_sphere_mesh())
        self.upload_mesh("Plane", *make_plane_mesh())
        self.upload_mesh("Cube", *make_cube_mesh())
        self.upload_mesh("Cylinder", *make_cylinder_mesh())

    def create_default_textures(self) -> None:
        """Create neutral placeholder PBR textures."""
        self.update_textures(
            {
                "diffuse": np.full((4, 4, 3), [128, 128, 128], dtype=np.uint8),
                "normal": np.full((4, 4, 3), [128, 128, 255], dtype=np.uint8),
                "roughness": np.full((4, 4), 180, dtype=np.uint8),
                "displacement": np.full((4, 4), 128, dtype=np.uint8),
                "ao": np.full((4, 4), 255, dtype=np.uint8),
            }
        )

    def update_textures(self, maps: dict[str, np.ndarray]) -> None:
        """Upload generated PBR maps to OpenGL textures."""
        specs = {
            "diffuse": (GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE),
            "normal": (GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE),
            "roughness": (GL_R8, GL_RED, GL_UNSIGNED_BYTE),
            "displacement": (GL_R16, GL_RED, GL_UNSIGNED_SHORT),
            "ao": (GL_R8, GL_RED, GL_UNSIGNED_BYTE),
        }
        for map_type, array in maps.items():
            if map_type not in specs:
                continue
            data = texture_array(array, map_type)
            internal, fmt, dtype = specs[map_type]
            texture = self.textures.get(map_type) or glGenTextures(1)
            self.textures[map_type] = texture
            glBindTexture(GL_TEXTURE_2D, texture)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
            height, width = data.shape[:2]
            glTexImage2D(GL_TEXTURE_2D, 0, internal, width, height, 0, fmt, dtype, data)
        glBindTexture(GL_TEXTURE_2D, 0)

    def set_uniforms(self) -> None:
        """Set shader uniforms before drawing."""
        glUseProgram(self.program)
        model = np.identity(4, dtype=np.float32)
        view = self.camera.get_view_matrix()
        proj = perspective(45.0, self.width / max(1, self.height), 0.01, 100.0)
        for name, matrix in [("model", model), ("view", view), ("projection", proj)]:
            loc = glGetUniformLocation(self.program, name)
            glUniformMatrix4fv(loc, 1, GL_FALSE, matrix)
        cam_pos = self.camera.get_position()
        glUniform3f(glGetUniformLocation(self.program, "camPos"), float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        glUniform3f(glGetUniformLocation(self.program, "lightPos"), 2.0, 4.0, 3.0)
        glUniform3f(glGetUniformLocation(self.program, "lightColor"), 300.0, 300.0, 300.0)
        glUniform3f(glGetUniformLocation(self.program, "ambientColor"), 0.03, 0.03, 0.03)
        glUniform1i(glGetUniformLocation(self.program, "useNormalMap"), int(self.use_normal_map))
        glUniform1i(glGetUniformLocation(self.program, "useDisplacement"), int(self.use_displacement))
        glUniform1i(glGetUniformLocation(self.program, "useAO"), int(self.use_ao))
        glUniform1f(glGetUniformLocation(self.program, "displacementScale"), float(self.displacement_scale))
        glUniform1i(glGetUniformLocation(self.program, "parallaxLayers"), int(self.parallax_layers))
        glUniform1f(glGetUniformLocation(self.program, "uvRepeat"), float(self.uv_repeat))
        for unit, map_type in enumerate(["diffuse", "normal", "roughness", "displacement", "ao"]):
            glActiveTexture(GL_TEXTURE0 + unit)
            glBindTexture(GL_TEXTURE_2D, self.textures.get(map_type, 0))
            glUniform1i(glGetUniformLocation(self.program, f"{map_type}Map" if map_type != "diffuse" else "diffuseMap"), unit)
        glUniform1i(glGetUniformLocation(self.program, "normalMap"), 1)
        glUniform1i(glGetUniformLocation(self.program, "roughnessMap"), 2)
        glUniform1i(glGetUniformLocation(self.program, "displacementMap"), 3)
        glUniform1i(glGetUniformLocation(self.program, "aoMap"), 4)

    def render(self, width: int | None = None, height: int | None = None) -> int:
        """Render the current material and return the framebuffer color texture id."""
        if width and height and (width != self.width or height != self.height):
            self.create_fbo(width, height)
        self.camera.update()
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.width, self.height)
        glEnable(GL_DEPTH_TEST)
        glClearColor(0.05, 0.055, 0.06, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        self.set_uniforms()
        vao, count = self.meshes[self.geometry]
        glBindVertexArray(vao)
        glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if self.wireframe else GL_FILL)
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        glBindVertexArray(0)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        return int(self.color_texture)


def texture_array(array: np.ndarray, map_type: str) -> np.ndarray:
    """Convert texture arrays to OpenGL upload dtype/range."""
    data = np.asarray(array)
    if data.dtype.kind == "f":
        data = (data + 1.0) * 0.5 if data.min() < 0.0 else data
        if map_type == "displacement":
            return np.clip(data * 65535.0, 0, 65535).astype(np.uint16)
        return np.clip(data * 255.0, 0, 255).astype(np.uint8)
    if map_type == "displacement" and data.dtype != np.uint16:
        return data.astype(np.uint16) * 257
    return data.astype(np.uint8)


def compute_tangents(vertices: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Compute tangents and bitangents for interleaved position/normal/uv data."""
    tangents = np.zeros((vertices.shape[0], 3), dtype=np.float32)
    bitangents = np.zeros((vertices.shape[0], 3), dtype=np.float32)
    for i in range(0, len(indices), 3):
        i0, i1, i2 = indices[i : i + 3]
        p0, p1, p2 = vertices[i0, 0:3], vertices[i1, 0:3], vertices[i2, 0:3]
        uv0, uv1, uv2 = vertices[i0, 6:8], vertices[i1, 6:8], vertices[i2, 6:8]
        edge1 = p1 - p0
        edge2 = p2 - p0
        delta1 = uv1 - uv0
        delta2 = uv2 - uv0
        denom = delta1[0] * delta2[1] - delta2[0] * delta1[1]
        factor = 1.0 / denom if abs(denom) > 1e-8 else 1.0
        tangent = factor * (delta2[1] * edge1 - delta1[1] * edge2)
        bitangent = factor * (-delta2[0] * edge1 + delta1[0] * edge2)
        for idx in (i0, i1, i2):
            tangents[idx] += tangent
            bitangents[idx] += bitangent
    for index in range(vertices.shape[0]):
        normal = normalize(vertices[index, 3:6])
        tangent = tangents[index]
        tangent = normalize(tangent - normal * np.dot(normal, tangent))
        bitangent = normalize(np.cross(normal, tangent))
        vertices[index, 8:11] = tangent
        vertices[index, 11:14] = bitangent
    return vertices


def make_sphere_mesh(lat_segments: int = 32, lon_segments: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate interleaved UV sphere data."""
    rows: list[list[float]] = []
    indices: list[int] = []
    for lat in range(lat_segments + 1):
        theta = math.pi * lat / lat_segments
        for lon in range(lon_segments + 1):
            phi = 2.0 * math.pi * lon / lon_segments
            nx = math.sin(theta) * math.cos(phi)
            ny = math.cos(theta)
            nz = math.sin(theta) * math.sin(phi)
            rows.append([nx, ny, nz, nx, ny, nz, lon / lon_segments, 1.0 - lat / lat_segments, 1, 0, 0, 0, 1, 0])
    stride = lon_segments + 1
    for lat in range(lat_segments):
        for lon in range(lon_segments):
            a = lat * stride + lon
            b = a + stride
            c = b + 1
            d = a + 1
            indices.extend([a, b, d, d, b, c])
    vertices = np.asarray(rows, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32)
    return compute_tangents(vertices, idx), idx


def make_plane_mesh(subdivisions: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate a subdivided plane mesh."""
    rows: list[list[float]] = []
    indices: list[int] = []
    for y in range(subdivisions + 1):
        for x in range(subdivisions + 1):
            u = x / subdivisions
            v = y / subdivisions
            rows.append([(u - 0.5) * 3.0, 0.0, (v - 0.5) * 3.0, 0, 1, 0, u, v, 1, 0, 0, 0, 0, 1])
    stride = subdivisions + 1
    for y in range(subdivisions):
        for x in range(subdivisions):
            a = y * stride + x
            b = a + stride
            indices.extend([a, b, a + 1, a + 1, b, b + 1])
    vertices = np.asarray(rows, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32)
    return compute_tangents(vertices, idx), idx


def make_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Generate a cube mesh with per-face UVs."""
    positions = [
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
        (1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1),
        (-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1),
        (1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1),
        (-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1),
    ]
    normals = [(0, 0, 1)] * 4 + [(0, 0, -1)] * 4 + [(-1, 0, 0)] * 4 + [(1, 0, 0)] * 4 + [(0, 1, 0)] * 4 + [(0, -1, 0)] * 4
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1)] * 6
    rows = [[*p, *n, *uv, 1, 0, 0, 0, 1, 0] for p, n, uv in zip(positions, normals, uvs, strict=True)]
    indices: list[int] = []
    for face in range(6):
        base = face * 4
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    vertices = np.asarray(rows, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32)
    return compute_tangents(vertices, idx), idx


def make_cylinder_mesh(segments: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Generate a cylinder side mesh."""
    rows: list[list[float]] = []
    indices: list[int] = []
    for y, vy in enumerate([-1.0, 1.0]):
        for seg in range(segments + 1):
            u = seg / segments
            angle = u * 2.0 * math.pi
            nx = math.cos(angle)
            nz = math.sin(angle)
            rows.append([nx, vy, nz, nx, 0, nz, u, float(y), 1, 0, 0, 0, 1, 0])
    for seg in range(segments):
        a = seg
        b = seg + segments + 1
        indices.extend([a, b, a + 1, a + 1, b, b + 1])
    vertices = np.asarray(rows, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32)
    return compute_tangents(vertices, idx), idx
