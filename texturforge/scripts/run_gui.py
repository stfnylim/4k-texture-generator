"""Launch the TexturForge GUI application."""

from __future__ import annotations

try:
    from gui.app import main
except ImportError:  # pragma: no cover
    from ..gui.app import main


if __name__ == "__main__":
    main()
