# TexturForge

TexturForge is a Python 3.10+ application for generating complete physically based rendering texture sets from text prompts. It combines a Stable Diffusion 1.5 LoRA that creates diffuse texture patches with a FiLM-conditioned U-Net that predicts the rest of the PBR set: normal, roughness, displacement, and ambient occlusion. The included Dear ImGui + OpenGL GUI previews generated materials in real time and exports them to Maya, USD, glTF, and OBJ.

High-resolution PBR inference uses 512px overlap-blended tiles by default, with 128px feathering to reduce visible tile edges. Use `--tile-size 256 --tile-overlap 64` on low-VRAM GPUs.

Training data is restricted to CC0/public-domain sources. The downloader only targets AmbientCG and Poly Haven, both of which provide CC0 texture assets.

## Installation

```powershell
cd texturforge
uv python install 3.10
uv venv --python 3.10
.\.venv\Scripts\Activate.ps1
uv sync
```

CUDA is recommended for training and 4K inference. The GUI requires an OpenGL 4.1 capable driver.
On Windows, the project is configured to resolve `torch` and `torchvision` from the CUDA 12.6 PyTorch wheel index for RTX-class GPUs.

`requirements.txt` is kept for compatibility with older tooling, but `uv` is the intended environment and package manager for this project.

## Quickstart

Download CC0 data:

```powershell
uv run python scripts/download_data.py --output D:\TexturForgeData\cc0 --sources ambientcg,polyhaven
```

Prepare training patches and review captions:

```powershell
uv run python scripts/prepare_dataset.py --root D:\TexturForgeData\cc0\normalized --output D:\TexturForgeData\training --downscale-to 2048
```

Train the diffuse-to-PBR model:

```powershell
uv run python scripts/train.py --mode pix2pix --metadata D:\TexturForgeData\training\metadata.jsonl --patches-dir D:\TexturForgeData\training --output ./checkpoints/pix2pix --epochs 100 --checkpoint-every 1
```

Train the text-to-diffuse LoRA:

```powershell
uv run python scripts/train.py --mode lora --metadata D:\TexturForgeData\training\metadata.jsonl --patches-dir D:\TexturForgeData\training --output ./checkpoints/lora --epochs 50 --checkpoint-every 1
```

Generate textures headlessly:

```powershell
uv run python scripts/generate.py --prompt "wet mossy granite" --resolution 4096 --tile-size 512 --tile-overlap 128 --lora ./checkpoints/lora/best.safetensors --pix2pix ./checkpoints/pix2pix/best.pt --output ./output
```

Launch the GUI:

```powershell
uv run python scripts/run_gui.py --lora ./checkpoints/lora/best.safetensors --pix2pix ./checkpoints/pix2pix/best.pt
```

## Architecture

```text
prompt
  |
  v
Stable Diffusion 1.5 + LoRA  ---->  diffuse 256x256
  |                                      |
  |                                      v
  |                              upsample to target
  |                                      |
  v                                      v
CLIP text embedding  ------------>  FiLM U-Net tiled inference
                                         |
                                         v
              diffuse + normal + roughness + displacement + AO
                                         |
                                         v
                         GUI preview and DCC/game export
```

## Data Pipeline

The data tooling downloads, normalizes, profiles, groups, augments, and captions CC0 texture sets:

```powershell
uv run python scripts/download_data.py --output D:\TexturForgeData\cc0 --discover-only
uv run python scripts/download_data.py --output D:\TexturForgeData\cc0 --max-materials 50
uv run python scripts/download_data.py --output D:\TexturForgeData\cc0 --sources ambientcg --discover-only --merge-manifest
uv run python scripts/download_data.py --output D:\TexturForgeData\cc0 --from-manifest
uv run python scripts/prepare_dataset.py --root D:\TexturForgeData\cc0\normalized --output D:\TexturForgeData\training --dry-run
```

The downloader writes `download_manifest.json`; normalization writes `normalization_report.json`; profiling and grouping write `dataset_profile.json`, `material_groups.json`, and `training_manifest.json`; patching writes `metadata.jsonl`.

## Configuration

Defaults live in `config/default_config.yaml`. CLI flags override the relevant values. Key settings include:

- `data.sources`, `data.download_workers`, `data.working_resolution`, `data.patch_size`
- `model.unet.encoder_channels`, `model.clip_model`, `model.lora.sd_model`
- `training.pix2pix.*` and `training.lora.*`
- `inference.tile_overlap`, `inference.diffusion_steps`, `inference.upscaler`
- `gui.window_width`, `gui.window_height`, `gui.displacement_scale`

## Export Formats

TexturForge exporters share one interface:

```python
export(material_name: str, maps: dict[str, Path], output_dir: Path, **kwargs) -> Path
```

Supported exports:

- Maya ASCII `.ma` with Arnold `aiStandardSurface` or Lambert fallback.
- USD ASCII `.usda` with `UsdPreviewSurface` and an inline UV sphere.
- glTF binary `.glb` using embedded textures and packed metallic-roughness data.
- OBJ + MTL with texture references and generated UV sphere geometry.

## Checkpoint Policy

Training defaults to saving every epoch. Pix2pix writes full-resume checkpoints with model, FiLM MLPs, optimizer, scheduler, epoch, best loss, and config:

- `checkpoints/epoch_0001.pt`, `epoch_0002.pt`, ...
- `checkpoints/last.pt`
- `checkpoints/best.pt`

LoRA training writes every epoch's adapter weights plus rolling pointers:

- `epoch_0001.safetensors`, `epoch_0002.safetensors`, ...
- `last.safetensors`
- `best.safetensors`
- `training_state_epoch_0001.pt`, `training_state_epoch_0002.pt`, ...
- `last_training_state.pt`
- `training_state.json`

Use `last_training_state.pt` to resume LoRA with optimizer and scheduler state intact. Use `last.safetensors` only when you want weights-only recovery.

## License

Code is MIT licensed. Training data downloaded by the included tools must remain CC0/public domain only. Do not mix proprietary texture libraries into datasets trained with this project unless you are certain their licenses permit model training and redistribution.
