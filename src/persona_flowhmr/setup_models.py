"""Model checkpoint verification and setup utility (`persona-flowhmr setup`)."""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import stat
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, hf_hub_url, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

from . import __version__
from .paths import (
    FLOWHMR_CFG_PATH,
    FLOWHMR_CKPT_PATH,
    GMR_PATH,
    GNM_HEAD_PATH,
    GNM_OPENXR_HEAD_PATH,
    GNM_TO_OPENXR_PATH,
    J_REGRESSOR_PATH,
    MODELS_DIR,
    MOTION_STATS_PATH,
    SAM3D_CFG_PATH,
    SAM3D_CKPT_PATH,
    SAM3D_DIR,
    SAM3D_FILES,
    SAM3D_MHR_PATH,
    YOLOX_CKPT_PATH,
    bootstrap_runtime,
    is_sam3d_available,
)

_USER_AGENT = f"persona-flowhmr/{__version__}"
_MODELSCOPE_API = "https://modelscope.cn/api/v1/models"
_SAM3D_REPO = "facebook/sam-3d-body-dinov3"

# Google's face networks: the repository, its revision on Hugging Face, the file, its size and its checksum.
# ModelScope has copies of the same files.
_FACE_DOWNLOADS = {
    GMR_PATH: (
        "google/gmr-v4",
        "d035e2875e132e7b82924862c5e05974b041364c",
        "v4_0/tflite/gmr_head/model.tflite",
        1_872_660_656,
        "6ad55f8ce0404940b7ac1da758ec7a663f7b433de20f6d3146c41506ddf7e877",
    ),
    GNM_TO_OPENXR_PATH: (
        "google/gnm-expression-mapper-v4",
        "90363294a9c1d3cefc2e983c6ab9e75ae34d178f",
        "v4_0/tflite/gnm_head_pca_to_openxr/model.tflite",
        2_707_332,
        "3ad858ea7c74dc6f01af3a76f442717d99de555d19616254a2271d0b5df97ea1",
    ),
    GNM_HEAD_PATH: (
        "google/gnm-v4",
        "8d61589a34a9d2edbaf29a36bf280421f3aab632",
        "v4_0/gnm_head.npz",
        53_838_789,
        "89bfb586614cf9baf7afbbe552877d6e96ea9d1877117fb8d01ebca0b0a2fc44",
    ),
    GNM_OPENXR_HEAD_PATH: (
        "google/gnm-v4",
        "8d61589a34a9d2edbaf29a36bf280421f3aab632",
        "v4_0/gnm_openxr_head.npz",
        33_613_623,
        "92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229",
    ),
}


def _file_size(path: Path) -> int | None:
    """Size in bytes if `path` is a regular file, else None (a single `stat` call)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_size if stat.S_ISREG(st.st_mode) else None


def is_face_available() -> bool:
    """Whether Google's face networks are all installed, each in its full size."""
    return all(_file_size(path) == size for path, (_, _, _, size, _) in _FACE_DOWNLOADS.items())


def check_models_status() -> dict[str, Any]:
    """Return presence and byte sizes of all required public and gated model files, and of the optional face ones."""
    public = {
        "yolox_l": YOLOX_CKPT_PATH,
        "flowhmr_ckpt": FLOWHMR_CKPT_PATH,
        "flowhmr_cfg": FLOWHMR_CFG_PATH,
        "motion_stats": MOTION_STATS_PATH,
    }
    sam3d = {"sam3d_ckpt": SAM3D_CKPT_PATH, "sam3d_cfg": SAM3D_CFG_PATH, "sam3d_mhr": SAM3D_MHR_PATH}
    face = {
        "gmr": GMR_PATH,
        "gnm_to_openxr": GNM_TO_OPENXR_PATH,
        "gnm_head": GNM_HEAD_PATH,
        "gnm_openxr_head": GNM_OPENXR_HEAD_PATH,
    }
    items = {}
    for key, path in {**public, "j_regressor": J_REGRESSOR_PATH, **sam3d, **face}.items():
        size = _file_size(path)
        items[key] = {"path": str(path), "exists": size is not None, "size_mb": round((size or 0) / (1024 * 1024), 2)}
    public_ready = all(items[k]["exists"] for k in public)
    sam3d_ready = all(items[k]["exists"] for k in sam3d)
    return {
        "models_dir": str(MODELS_DIR),
        "public_ready": public_ready,
        "sam3d_ready": sam3d_ready,
        "ready_for_live_camera": public_ready and sam3d_ready,
        "face_ready": is_face_available(),
        "files": items,
    }


def _sam3d_repo_files() -> list[str]:
    """Repo-relative paths of the SAM 3D Body files the runtime needs."""
    return [p.relative_to(SAM3D_DIR).as_posix() for p in SAM3D_FILES]


def _modelscope_url(repo: str, rel_path: str) -> str:
    q_path = urllib.parse.quote(rel_path, safe="")
    return f"{_MODELSCOPE_API}/{repo}/repo?Revision=master&FilePath={q_path}"


def _download_verified(url: str, dst: Path, *, size: int, sha256: str) -> None:
    """Stream `url` into a `.part` file, which only becomes `dst` once its size and SHA256 checksum are right."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    site, size_mb = urllib.parse.urlsplit(url).netloc, size / (1024 * 1024)
    print(f"[{site}] Downloading {dst.name} ({size_mb:.2f} MB)...", file=sys.stderr, flush=True)

    hasher = hashlib.sha256()
    downloaded = 0
    t0 = last_log = time.perf_counter()
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as out:
        while chunk := r.read(8 * 1024 * 1024):
            out.write(chunk)
            hasher.update(chunk)
            downloaded += len(chunk)
            now = time.perf_counter()
            if size > 10 * 1024 * 1024 and (now - last_log) >= 2.0:
                done_mb = downloaded / (1024 * 1024)
                print(
                    f"  {dst.name}: {done_mb:.1f}/{size_mb:.1f} MB "
                    f"({downloaded / size * 100.0:.1f}%, {done_mb / max(now - t0, 1e-3):.1f} MB/s)",
                    file=sys.stderr,
                    flush=True,
                )
                last_log = now

    if size > 0 and downloaded != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"Incomplete download for {dst.name}: got {downloaded}, expected {size}")
    actual_sha = hasher.hexdigest().lower()
    if sha256 and actual_sha != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {dst.name}: got {actual_sha}, expected {sha256}")
    part.replace(dst)
    print(f"[{site}] Verified {dst.name} ({size_mb:.2f} MB, sha256 ok)", file=sys.stderr, flush=True)


def _download_sam3d_from_modelscope(dest_dir: Path) -> None:
    """Download `facebook/sam-3d-body-dinov3` from ModelScope with size + SHA256 verification."""
    listing = f"{_MODELSCOPE_API}/{_SAM3D_REPO}/repo/files?Recursive=true"
    req = urllib.request.Request(listing, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    wanted = {*_sam3d_repo_files(), "LICENSE", "README.md", "configuration.json"}
    blobs = [
        f
        for f in payload.get("Data", {}).get("Files", [])
        if f.get("Type") == "blob" and f.get("Path") in wanted
    ]
    if not blobs:
        raise RuntimeError(f"ModelScope file listing returned no matching files for {_SAM3D_REPO}")

    for meta in blobs:
        rel_path = str(meta["Path"])
        size = int(meta.get("Size") or 0)
        dst = dest_dir / rel_path
        if not (dst.is_file() and size > 0 and dst.stat().st_size == size):
            url = _modelscope_url(_SAM3D_REPO, rel_path)
            _download_verified(url, dst, size=size, sha256=str(meta.get("Sha256") or "").lower())


def _sha256(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download_face_models() -> None:
    """Download Google's face networks from Hugging Face, or from ModelScope where that fails.

    Files that are there already stay if they are as they should be.
    """
    for dst, (repo, revision, rel_path, size, sha256) in _FACE_DOWNLOADS.items():
        if dst.is_file() and _sha256(dst) == sha256:
            continue
        errors = []
        for url in (hf_hub_url(repo, rel_path, revision=revision), _modelscope_url(repo, rel_path)):
            try:
                _download_verified(url, dst, size=size, sha256=sha256)
                break
            except (OSError, http.client.HTTPException, RuntimeError) as exc:
                errors.append(f"{urllib.parse.urlsplit(url).netloc}: {exc}")
        else:
            raise RuntimeError(f"Could not download {dst.name} ({'; '.join(errors)})")


def download_missing_models(hf_token: str | None = None, *, face: bool = False) -> dict[str, Any]:
    """Download missing public checkpoints and `facebook/sam-3d-body-dinov3` (ModelScope, or Hugging Face with a token).

    With `face`, also the face networks, which nothing but face tracking needs.
    """
    bootstrap_runtime()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Public YOLOX-L + FlowHMR weights
    if not YOLOX_CKPT_PATH.is_file():
        YOLOX_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(
            "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth",
            str(YOLOX_CKPT_PATH),
        )

    for rel, dst in (
        ("checkpoints/flowhmr_latest/flowhmr_latest.ckpt", FLOWHMR_CKPT_PATH),
        ("checkpoints/flowhmr_latest/config.yml", FLOWHMR_CFG_PATH),
        ("assets/body_models/smpl_neutral_J_regressor.pt", J_REGRESSOR_PATH),
        ("assets/motion_stats.json", MOTION_STATS_PATH),
    ):
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            # Stream the cached file (no multi-GB read into memory) into a `.part` renamed into place, so an
            # interrupted copy never leaves a truncated checkpoint that later runs would accept.
            part = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(hf_hub_download(repo_id="FlowHMR/FlowHMR", filename=rel, token=hf_token), part)
            part.replace(dst)

    # 2. Meta SAM 3D Body (`facebook/sam-3d-body-dinov3`)
    sam_error: str | None = None
    if not is_sam3d_available():
        SAM3D_DIR.mkdir(parents=True, exist_ok=True)
        if not hf_token:
            try:
                _download_sam3d_from_modelscope(SAM3D_DIR)
            except Exception as exc:
                sam_error = f"ModelScope download failed: {exc}"
        else:
            try:
                snapshot_download(
                    repo_id=_SAM3D_REPO,
                    local_dir=str(SAM3D_DIR),
                    allow_patterns=_sam3d_repo_files(),
                    token=hf_token,
                )
            except (GatedRepoError, HfHubHTTPError) as exc:
                try:
                    _download_sam3d_from_modelscope(SAM3D_DIR)
                except Exception as ms_exc:
                    sam_error = f"Hugging Face ({exc}) and ModelScope fallback ({ms_exc}) both failed."

    # 3. Google's GMR and GNM
    if face:
        _download_face_models()

    status = check_models_status()
    status["sam3d_download_error"] = sam_error
    return status
