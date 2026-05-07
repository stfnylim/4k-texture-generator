"""Package metadata for TexturForge."""

from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"


setup(
    name="texturforge",
    version="0.1.0",
    description="Text-prompted CC0 PBR texture generation with training, preview, and export tools.",
    long_description=README.read_text(encoding="utf-8") if README.exists() else "",
    long_description_content_type="text/markdown",
    author="TexturForge contributors",
    license="MIT",
    python_requires=">=3.10",
    packages=find_packages(where="."),
    include_package_data=True,
    package_data={"gui": ["shaders/*.glsl"], "config": ["*.yaml"]},
    install_requires=[
        "torch>=2.0",
        "torchvision>=0.15",
        "diffusers>=0.25",
        "transformers>=4.36",
        "safetensors>=0.4",
        "accelerate>=0.25",
        "Pillow>=10.0",
        "numpy>=1.24",
        "scipy>=1.11",
        "imgui[glfw]>=2.0",
        "PyOpenGL>=3.1.7",
        "PyOpenGL-accelerate>=3.1.7",
        "glfw>=2.6",
        "pygltflib>=1.16",
        "requests>=2.31",
        "tqdm>=4.66",
        "pyyaml>=6.0",
        "tensorboard>=2.15",
        "pandas>=2.1",
    ],
    extras_require={"realesrgan": ["realesrgan>=0.3.0"]},
    entry_points={
        "console_scripts": [
            "texturforge-download=scripts.download_data:main",
            "texturforge-prepare=scripts.prepare_dataset:main",
            "texturforge-train=scripts.train:main",
            "texturforge-generate=scripts.generate:main",
            "texturforge-gui=scripts.run_gui:main",
        ]
    },
)
