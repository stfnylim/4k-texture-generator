"""Reusable Dear ImGui helper widgets for TexturForge."""

from __future__ import annotations

from pathlib import Path

import imgui


def file_dialog(title: str, filter_pattern: str = "*.*", directory: bool = False) -> str | None:
    """Open a native tkinter file or directory dialog and return the chosen path."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if directory:
            path = filedialog.askdirectory(title=title)
        else:
            path = filedialog.askopenfilename(title=title, filetypes=[("Matching files", filter_pattern), ("All files", "*.*")])
        return path or None
    finally:
        root.destroy()


def tooltip(text: str) -> None:
    """Show a tooltip when the previous item is hovered."""
    if imgui.is_item_hovered():
        imgui.begin_tooltip()
        imgui.text_wrapped(text)
        imgui.end_tooltip()


def help_marker(text: str) -> None:
    """Render a compact help marker with tooltip text."""
    imgui.same_line()
    imgui.text_disabled("(?)")
    tooltip(text)


def image_with_zoom(texture_id: int, size: tuple[int, int], full_image_size: tuple[int, int]) -> None:
    """Show an image thumbnail that opens a zoom popup on click."""
    imgui.image(texture_id, size[0], size[1])
    if imgui.is_item_clicked():
        imgui.open_popup(f"zoom_{texture_id}")
    if imgui.begin_popup_modal(f"zoom_{texture_id}", flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE)[0]:
        width = min(768, full_image_size[0])
        height = max(1, int(width * full_image_size[1] / max(1, full_image_size[0])))
        imgui.image(texture_id, width, height)
        if imgui.button("Close"):
            imgui.close_current_popup()
        imgui.end_popup()
