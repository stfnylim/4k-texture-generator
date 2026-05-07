"""Overlap-blend tiled inference for high-resolution PBR map prediction."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor


ModelCallable = Callable[..., Tensor]


def as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL or NumPy image input to an HWC RGB uint8/float array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.shape[2] > 3:
        array = array[..., :3]
    return array


def tile_positions(width: int, height: int, tile_size: int = 512, overlap: int = 128, seamless: bool = False) -> list[tuple[int, int]]:
    """Generate top-left tile positions covering the full image."""
    stride = max(1, tile_size - overlap)

    def axis_positions(length: int) -> list[int]:
        if length <= tile_size:
            return [0]
        values = list(range(0, max(1, length - tile_size + 1), stride))
        final = length - tile_size
        if values[-1] != final:
            values.append(final)
        if seamless:
            seam_start = length - overlap
            if seam_start not in values:
                values.append(seam_start)
        return values

    return [(x, y) for y in axis_positions(height) for x in axis_positions(width)]


def feather_mask(
    tile_size: int,
    overlap: int,
    x: int,
    y: int,
    width: int,
    height: int,
    seamless: bool = False,
) -> np.ndarray:
    """Create a cosine feathering mask for one tile."""
    mask_x = np.ones(tile_size, dtype=np.float32)
    mask_y = np.ones(tile_size, dtype=np.float32)
    fade = max(1, min(overlap, tile_size // 2))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32))
    has_left = seamless or x > 0
    has_right = seamless or x + tile_size < width
    has_top = seamless or y > 0
    has_bottom = seamless or y + tile_size < height
    if has_left:
        mask_x[:fade] *= ramp
    if has_right:
        mask_x[-fade:] *= ramp[::-1]
    if has_top:
        mask_y[:fade] *= ramp
    if has_bottom:
        mask_y[-fade:] *= ramp[::-1]
    return mask_y[:, None] * mask_x[None, :]


def extract_tile(array: np.ndarray, x: int, y: int, tile_size: int, seamless: bool = False) -> np.ndarray:
    """Extract a tile using reflection padding or wrap-around sampling."""
    height, width = array.shape[:2]
    if seamless:
        ys = np.arange(y, y + tile_size) % height
        xs = np.arange(x, x + tile_size) % width
        return array[np.ix_(ys, xs)]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(width, x + tile_size)
    y1 = min(height, y + tile_size)
    tile = array[y0:y1, x0:x1]
    pad_bottom = tile_size - tile.shape[0]
    pad_right = tile_size - tile.shape[1]
    if pad_bottom > 0 or pad_right > 0:
        tile = np.pad(tile, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="reflect")
    return tile


def wrapped_ranges(start: int, length: int, limit: int) -> list[tuple[int, int, int, int]]:
    """Split a possibly wrapping source interval into src/dst rectangular ranges."""
    ranges: list[tuple[int, int, int, int]] = []
    cursor = 0
    while cursor < length:
        destination = (start + cursor) % limit
        run = min(length - cursor, limit - destination)
        ranges.append((cursor, cursor + run, destination, destination + run))
        cursor += run
    return ranges


def accumulate_wrapped(
    accum: np.ndarray,
    weights: np.ndarray,
    tile_output: np.ndarray,
    mask: np.ndarray,
    x: int,
    y: int,
) -> None:
    """Accumulate a tile into a canvas using wrap-around coordinates."""
    height, width = accum.shape[:2]
    x_ranges = wrapped_ranges(x, tile_output.shape[1], width)
    y_ranges = wrapped_ranges(y, tile_output.shape[0], height)
    for src_y0, src_y1, dst_y0, dst_y1 in y_ranges:
        for src_x0, src_x1, dst_x0, dst_x1 in x_ranges:
            tile_slice = tile_output[src_y0:src_y1, src_x0:src_x1]
            mask_slice = mask[src_y0:src_y1, src_x0:src_x1]
            accum[dst_y0:dst_y1, dst_x0:dst_x1] += tile_slice * mask_slice
            weights[dst_y0:dst_y1, dst_x0:dst_x1] += mask_slice


def tiles_to_tensor(tiles: list[np.ndarray], device: torch.device) -> Tensor:
    """Convert HWC tile arrays to normalized BCHW tensors."""
    batch = np.stack(tiles).astype(np.float32)
    if batch.max() > 1.0:
        batch = batch / 127.5 - 1.0
    else:
        batch = batch * 2.0 - 1.0
    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()
    return tensor.to(device)


def call_model(model: ModelCallable, batch: Tensor, clip_embedding: Tensor | None = None) -> Tensor:
    """Call an arbitrary model interface with optional CLIP embedding."""
    try:
        if clip_embedding is not None:
            return model(batch, clip_embedding)
        return model(batch)
    except TypeError:
        return model(batch)


@torch.no_grad()
def tiled_inference(
    image: Image.Image | np.ndarray,
    model: ModelCallable,
    clip_embedding: Tensor | None = None,
    overlap: int = 128,
    tile_size: int = 512,
    tile_batch_size: int = 4,
    seamless: bool = False,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Run overlap-blended tiled inference and return an HWC 6-channel float array in [-1, 1]."""
    array = as_rgb_array(image)
    height, width = array.shape[:2]
    positions = tile_positions(width, height, tile_size, overlap, seamless)
    target_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    accum = np.zeros((height, width, 6), dtype=np.float32)
    weights = np.zeros((height, width, 1), dtype=np.float32)
    for start in range(0, len(positions), tile_batch_size):
        batch_positions = positions[start : start + tile_batch_size]
        tiles = [extract_tile(array, x, y, tile_size, seamless) for x, y in batch_positions]
        tensor = tiles_to_tensor(tiles, target_device)
        embedding_batch = None
        if clip_embedding is not None:
            embedding = clip_embedding.to(target_device)
            embedding_batch = embedding.expand(tensor.shape[0], *embedding.shape[1:]) if embedding.ndim > 1 else embedding[None].expand(tensor.shape[0], -1)
        with torch.amp.autocast("cuda", enabled=target_device.type == "cuda", dtype=torch.float16):
            output = call_model(model, tensor, embedding_batch)
        output_np = output.detach().float().cpu().permute(0, 2, 3, 1).numpy()
        for tile_output, (x, y) in zip(output_np, batch_positions, strict=True):
            if seamless:
                mask = feather_mask(tile_size, overlap, x, y, width, height, seamless)[..., None]
                accumulate_wrapped(accum, weights, tile_output, mask, x, y)
            else:
                valid_w = min(tile_size, width - x)
                valid_h = min(tile_size, height - y)
                mask = feather_mask(tile_size, overlap, x, y, width, height, seamless)[:valid_h, :valid_w, None]
                accum[y : y + valid_h, x : x + valid_w] += tile_output[:valid_h, :valid_w] * mask
                weights[y : y + valid_h, x : x + valid_w] += mask
    return accum / np.maximum(weights, 1e-6)
