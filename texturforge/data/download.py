"""Download CC0 PBR textures from AmbientCG and Poly Haven."""

from __future__ import annotations

import argparse
import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Iterable
from urllib.parse import urlparse

import requests
from requests import Response, Session
from tqdm import tqdm


LOG = logging.getLogger(__name__)
AMBIENTCG_API = "https://ambientcg.com/api/v2/full_json"
POLYHAVEN_ASSETS_API = "https://api.polyhaven.com/assets"
POLYHAVEN_FILES_API = "https://api.polyhaven.com/files/{asset_id}"
CORE_MAPS = ("diffuse", "normal", "roughness", "displacement", "ao")


@dataclass
class DownloadFile:
    """One downloadable file belonging to a material."""

    map_type: str
    url: str
    filename: str
    expected_size: int | None = None
    is_zip: bool = False


@dataclass
class MaterialDownload:
    """A discovered material and all files required to stage it."""

    material_id: str
    source: str
    files: list[DownloadFile] = field(default_factory=list)
    status: str = "pending"
    error: str | None = None


class RateLimiter:
    """Thread-safe per-source request limiter."""

    def __init__(self, requests_per_second: float) -> None:
        self.min_interval = 1.0 / max(requests_per_second, 0.01)
        self._lock = Lock()
        self._last_request = 0.0

    def wait(self) -> None:
        """Block until the next request is permitted."""
        with self._lock:
            now = time.monotonic()
            delay = self.min_interval - (now - self._last_request)
            if delay > 0:
                time.sleep(delay)
            self._last_request = time.monotonic()


def request_json(session: Session, url: str, limiter: RateLimiter, params: dict[str, Any] | None = None) -> Any:
    """Request JSON with retry, backoff, and 429 handling."""
    for attempt in range(3):
        limiter.wait()
        response = session.get(url, params=params, timeout=60)
        if response.status_code == 429:
            retry_after = float(response.headers.get("Retry-After", 2 ** (attempt + 1)))
            LOG.warning("429 from %s, backing off %.1fs", url, retry_after)
            time.sleep(retry_after)
            continue
        try:
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # noqa: BLE001 - log the final actionable failure below.
            if attempt == 2:
                raise RuntimeError(f"Failed to request JSON from {url}: {exc}") from exc
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Failed to request JSON from {url}")


def iter_ambientcg_assets(max_materials: int | None, rate_limit: float) -> list[MaterialDownload]:
    """Discover AmbientCG 4K JPG material zips."""
    session = requests.Session()
    limiter = RateLimiter(rate_limit)
    limit = 100
    offset = 0
    materials: list[MaterialDownload] = []
    while True:
        payload = request_json(
            session,
            AMBIENTCG_API,
            limiter,
            {"type": "Material", "limit": limit, "offset": offset, "include": "downloadData"},
        )
        assets = payload.get("foundAssets") or payload.get("assets") or payload.get("data") or []
        if isinstance(assets, dict):
            assets = list(assets.values())
        if not assets:
            break
        for asset in assets:
            material = ambientcg_material_from_asset(asset)
            if material:
                materials.append(material)
                if max_materials and len(materials) >= max_materials:
                    return materials
        if len(assets) < limit:
            break
        offset += limit
    return materials


def ambientcg_material_from_asset(asset: dict[str, Any]) -> MaterialDownload | None:
    """Extract a single AmbientCG downloadable material from an API asset record."""
    material_id = str(asset.get("assetId") or asset.get("id") or asset.get("assetID") or "").strip()
    if not material_id:
        return None
    candidates: list[dict[str, Any]] = []
    paths = asset.get("downloadFilePaths") or []
    if isinstance(paths, dict):
        for value in paths.values():
            if isinstance(value, str):
                candidates.append({"url": value, "filename": Path(urlparse(value).path).name, "attribute": value})
            elif isinstance(value, Iterable):
                candidates.extend({"url": str(item), "filename": Path(urlparse(str(item)).path).name, "attribute": str(item)} for item in value)
    elif isinstance(paths, list):
        for value in paths:
            if isinstance(value, str):
                candidates.append({"url": value, "filename": Path(urlparse(value).path).name, "attribute": value})
            elif isinstance(value, dict):
                candidates.extend({"url": str(v), "filename": Path(urlparse(str(v)).path).name, "attribute": str(v)} for v in value.values() if isinstance(v, str))
    candidates.extend(ambientcg_nested_downloads(asset.get("downloadFolders") or {}))
    selected = None
    for candidate in candidates:
        search_text = f"{candidate.get('attribute', '')} {candidate.get('filename', '')} {candidate.get('url', '')}".lower()
        if "4k" in search_text and "jpg" in search_text and ".zip" in search_text:
            selected = candidate
            break
    if not selected:
        return None
    url = str(selected["url"])
    filename = str(selected.get("filename") or Path(urlparse(url).path).name or f"{material_id}_4K_JPG.zip")
    return MaterialDownload(
        material_id=material_id,
        source="ambientcg",
        files=[DownloadFile("archive", url, filename, expected_size=selected.get("size"), is_zip=True)],
    )


def ambientcg_nested_downloads(download_folders: Any) -> list[dict[str, Any]]:
    """Extract AmbientCG download entries from the current nested API shape."""
    candidates: list[dict[str, Any]] = []
    folders = download_folders.values() if isinstance(download_folders, dict) else download_folders if isinstance(download_folders, list) else []
    for folder in folders:
        if not isinstance(folder, dict):
            continue
        categories = folder.get("downloadFiletypeCategories", {})
        category_values = categories.values() if isinstance(categories, dict) else categories if isinstance(categories, list) else []
        for category in category_values:
            if not isinstance(category, dict):
                continue
            downloads = category.get("downloads", [])
            for download in downloads if isinstance(downloads, list) else []:
                if not isinstance(download, dict):
                    continue
                url = download.get("fullDownloadPath") or download.get("downloadLink") or download.get("rawLink")
                if not url:
                    continue
                candidates.append(
                    {
                        "url": str(url),
                        "filename": str(download.get("fileName") or Path(urlparse(str(url)).path).name),
                        "attribute": str(download.get("attribute") or ""),
                        "size": int(download["size"]) if download.get("size") else None,
                    }
                )
    return candidates


def iter_polyhaven_assets(max_materials: int | None, rate_limit: float) -> list[MaterialDownload]:
    """Discover Poly Haven 4K texture map files."""
    session = requests.Session()
    limiter = RateLimiter(rate_limit)
    assets_payload = request_json(session, POLYHAVEN_ASSETS_API, limiter, {"t": "textures"})
    asset_ids = list(assets_payload.keys()) if isinstance(assets_payload, dict) else [str(a) for a in assets_payload]
    materials: list[MaterialDownload] = []
    for asset_id in tqdm(asset_ids, desc="Discover Poly Haven", unit="asset"):
        try:
            files_payload = request_json(session, POLYHAVEN_FILES_API.format(asset_id=asset_id), limiter)
            files = polyhaven_files_from_payload(asset_id, files_payload)
            if all(map_type in {f.map_type for f in files} for map_type in CORE_MAPS):
                materials.append(MaterialDownload(asset_id, "polyhaven", files))
                if max_materials and len(materials) >= max_materials:
                    return materials
        except Exception as exc:  # noqa: BLE001 - keep discovery going and report bad assets.
            LOG.warning("Skipping Poly Haven asset %s: %s", asset_id, exc)
    return materials


def polyhaven_files_from_payload(asset_id: str, payload: dict[str, Any]) -> list[DownloadFile]:
    """Extract Poly Haven 4K jpg/png map URLs from the files API payload."""
    aliases = {
        "diffuse": ("Diffuse", "diff", "albedo", "basecolor"),
        "normal": ("nor_gl", "normal", "NormalGL"),
        "roughness": ("Rough", "rough", "roughness"),
        "displacement": ("Displacement", "disp", "height"),
        "ao": ("AO", "ao", "ambientocclusion"),
    }
    files: list[DownloadFile] = []
    for canonical, keys in aliases.items():
        branch = None
        for key in keys:
            if key in payload:
                branch = payload[key]
                break
        if branch is None:
            continue
        url = find_polyhaven_4k_url(branch)
        if not url:
            continue
        suffix = Path(urlparse(url).path).suffix or ".jpg"
        files.append(DownloadFile(canonical, url, f"{asset_id}_{canonical}{suffix}"))
    return files


def find_polyhaven_4k_url(branch: Any) -> str | None:
    """Search a nested Poly Haven file branch for a 4k jpg or png URL."""
    if isinstance(branch, str):
        return branch if branch.lower().startswith("http") else None
    if isinstance(branch, list):
        for item in branch:
            found = find_polyhaven_4k_url(item)
            if found:
                return found
    if not isinstance(branch, dict):
        return None
    for resolution_key in ("4k", "4K", "4096"):
        if resolution_key in branch:
            candidate = choose_format_url(branch[resolution_key])
            if candidate:
                return candidate
    for key, value in branch.items():
        if str(key).lower() in {"jpg", "jpeg", "png"}:
            found = find_polyhaven_4k_url(value)
            if found:
                return found
    for value in branch.values():
        found = find_polyhaven_4k_url(value)
        if found:
            return found
    return None


def choose_format_url(branch: Any) -> str | None:
    """Choose a jpg or png URL from a nested resolution branch."""
    if isinstance(branch, str):
        return branch
    if isinstance(branch, list):
        for item in branch:
            found = choose_format_url(item)
            if found:
                return found
    if isinstance(branch, dict):
        for fmt in ("jpg", "jpeg", "png"):
            if fmt in branch:
                found = choose_format_url(branch[fmt])
                if found:
                    return found
        for key in ("url", "download_url", "href"):
            if isinstance(branch.get(key), str):
                return str(branch[key])
        for value in branch.values():
            found = choose_format_url(value)
            if found:
                return found
    return None


def head_size(session: Session, url: str, limiter: RateLimiter) -> int | None:
    """Return Content-Length for a URL when available."""
    try:
        limiter.wait()
        response = session.head(url, allow_redirects=True, timeout=30)
        if response.status_code == 429:
            time.sleep(float(response.headers.get("Retry-After", "2")))
            limiter.wait()
            response = session.head(url, allow_redirects=True, timeout=30)
        if response.ok and response.headers.get("Content-Length"):
            return int(response.headers["Content-Length"])
    except Exception as exc:  # noqa: BLE001 - size estimates are optional.
        LOG.debug("Could not HEAD %s: %s", url, exc)
    return None


def enrich_expected_sizes(materials: list[MaterialDownload], rate_limit: float) -> None:
    """Populate expected download sizes in-place when servers expose them."""
    sessions = {"ambientcg": requests.Session(), "polyhaven": requests.Session()}
    limiters = {source: RateLimiter(rate_limit) for source in sessions}
    for material in tqdm(materials, desc="Estimate size", unit="file"):
        session = sessions[material.source]
        limiter = limiters[material.source]
        for file in material.files:
            if file.expected_size:
                continue
            file.expected_size = head_size(session, file.url, limiter)


def discover_sources(sources: list[str], max_materials: int | None, rate_limit: float) -> list[MaterialDownload]:
    """Discover materials for the requested source names."""
    materials: list[MaterialDownload] = []
    if "ambientcg" in sources:
        materials.extend(iter_ambientcg_assets(max_materials, rate_limit))
    if "polyhaven" in sources:
        materials.extend(iter_polyhaven_assets(max_materials, rate_limit))
    return materials


def download_file(
    session: Session,
    file: DownloadFile,
    destination: Path,
    limiter: RateLimiter,
    progress: tqdm[Any] | None = None,
) -> Path:
    """Download one file with resume checks and retry/backoff."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and file.expected_size and destination.stat().st_size == file.expected_size:
        return destination
    for attempt in range(3):
        try:
            limiter.wait()
            with session.get(file.url, stream=True, timeout=120) as response:
                if response.status_code == 429:
                    wait = float(response.headers.get("Retry-After", 2 ** (attempt + 1)))
                    time.sleep(wait)
                    continue
                response.raise_for_status()
                total = int(response.headers.get("Content-Length", "0") or 0)
                if destination.exists() and total and destination.stat().st_size == total:
                    return destination
                tmp = destination.with_suffix(destination.suffix + ".part")
                with tmp.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            if progress:
                                progress.update(len(chunk))
                tmp.replace(destination)
                return destination
        except Exception as exc:  # noqa: BLE001 - retry then raise actionable error.
            if attempt == 2:
                raise RuntimeError(f"Failed downloading {file.url}: {exc}") from exc
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Failed downloading {file.url}")


def download_material(material: MaterialDownload, staging_dir: Path, rate_limit: float) -> MaterialDownload:
    """Download and stage one material."""
    session = requests.Session()
    limiter = RateLimiter(rate_limit)
    material_dir = staging_dir / material.material_id
    material_dir.mkdir(parents=True, exist_ok=True)
    try:
        for file in material.files:
            path = download_file(session, file, material_dir / file.filename, limiter)
            if file.is_zip:
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(material_dir)
        material.status = "downloaded"
    except Exception as exc:  # noqa: BLE001 - store error in manifest.
        material.status = "failed"
        material.error = str(exc)
    return material


def materials_to_manifest(materials: list[MaterialDownload]) -> list[dict[str, Any]]:
    """Serialize discovered materials to a JSON-ready manifest."""
    return [
        {
            "material_id": material.material_id,
            "source": material.source,
            "status": material.status,
            "error": material.error,
            "files": [
                {
                    "map_type": file.map_type,
                    "url": file.url,
                    "filename": file.filename,
                    "expected_size": file.expected_size,
                    "is_zip": file.is_zip,
                }
                for file in material.files
            ],
        }
        for material in materials
    ]


def manifest_to_materials(path: Path) -> list[MaterialDownload]:
    """Load an existing JSON manifest into MaterialDownload records."""
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    materials: list[MaterialDownload] = []
    for item in payload:
        files = [
            DownloadFile(
                map_type=str(file.get("map_type", "")),
                url=str(file.get("url", "")),
                filename=str(file.get("filename", "")),
                expected_size=int(file["expected_size"]) if file.get("expected_size") else None,
                is_zip=bool(file.get("is_zip", False)),
            )
            for file in item.get("files", [])
        ]
        materials.append(
            MaterialDownload(
                material_id=str(item.get("material_id", "")),
                source=str(item.get("source", "unknown")),
                files=files,
                status=str(item.get("status", "pending")),
                error=item.get("error"),
            )
        )
    return materials


def merge_materials(existing: list[MaterialDownload], discovered: list[MaterialDownload]) -> list[MaterialDownload]:
    """Merge discovered materials into an existing manifest, replacing matching source/id pairs."""
    merged: dict[tuple[str, str], MaterialDownload] = {
        (material.source, material.material_id): material for material in existing if material.material_id
    }
    for material in discovered:
        merged[(material.source, material.material_id)] = material
    return sorted(merged.values(), key=lambda item: (item.source, item.material_id))


def write_manifest(path: Path, materials: list[MaterialDownload]) -> None:
    """Write the download manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(materials_to_manifest(materials), indent=2), encoding="utf-8")


def download_dataset(
    output: Path,
    sources: list[str],
    max_materials: int | None = None,
    workers: int = 4,
    rate_limit: float = 2.0,
    discover_only: bool = False,
    merge_manifest: bool = False,
    from_manifest: bool = False,
) -> list[MaterialDownload]:
    """Discover and optionally download CC0 materials into a staging directory."""
    output.mkdir(parents=True, exist_ok=True)
    staging_dir = output / "staging"
    manifest_path = output / "download_manifest.json"
    if from_manifest:
        materials = manifest_to_materials(manifest_path)
        if sources:
            materials = [material for material in materials if material.source in sources]
        if max_materials:
            materials = materials[:max_materials]
        if not materials:
            raise RuntimeError(f"No materials found in manifest {manifest_path}")
        print(f"Loaded {len(materials)} materials from {manifest_path}")
    else:
        materials = discover_sources(sources, max_materials, rate_limit)
        enrich_expected_sizes(materials, rate_limit)
    total_size = sum(file.expected_size or 0 for material in materials for file in material.files)
    if not from_manifest:
        print(f"Discovered {len(materials)} materials across {', '.join(sources)}")
    print(f"Estimated download size: {total_size / (1024 ** 3):.2f} GiB")
    if merge_manifest:
        existing = manifest_to_materials(manifest_path)
        materials = merge_materials(existing, materials)
        print(f"Merged manifest now contains {len(materials)} materials.")
    if discover_only:
        write_manifest(manifest_path, materials)
        return materials
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download_material, material, staging_dir, rate_limit) for material in materials]
        with tqdm(total=len(futures), desc="Download materials", unit="material") as bar:
            for future in as_completed(futures):
                completed = future.result()
                for index, material in enumerate(materials):
                    if material.material_id == completed.material_id and material.source == completed.source:
                        materials[index] = completed
                        break
                write_manifest(manifest_path, materials)
                bar.update(1)
    write_manifest(manifest_path, materials)
    return materials


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the downloader command line parser."""
    parser = argparse.ArgumentParser(description="Download CC0 PBR textures.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sources", default="ambientcg,polyhaven")
    parser.add_argument("--max-materials", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rate-limit", type=float, default=2.0)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--merge-manifest", action="store_true")
    parser.add_argument("--from-manifest", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the downloader CLI."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    sources = [source.strip().lower() for source in args.sources.split(",") if source.strip()]
    invalid = sorted(set(sources) - {"ambientcg", "polyhaven"})
    if invalid:
        raise SystemExit(f"Unsupported sources: {', '.join(invalid)}")
    download_dataset(
        args.output,
        sources,
        args.max_materials,
        args.workers,
        args.rate_limit,
        args.discover_only,
        args.merge_manifest,
        args.from_manifest,
    )


if __name__ == "__main__":
    main()
