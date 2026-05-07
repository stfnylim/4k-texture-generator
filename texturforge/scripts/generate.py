"""Generate PBR textures from text prompt in headless mode."""

from __future__ import annotations

try:
    from inference.pipeline import main
except ImportError:  # pragma: no cover
    from ..inference.pipeline import main


if __name__ == "__main__":
    main()
