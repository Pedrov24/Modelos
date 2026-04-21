from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import HfApi


def estimate_model_size_bytes(model_id: str, revision: str | None = None) -> tuple[int | None, str]:
    """Tenta descobrir o tamanho do modelo sem precisar baixa-lo na hora."""
    remote_size = _estimate_remote_model_size_bytes(model_id=model_id, revision=revision)
    if remote_size is not None:
        return remote_size, "hub_metadata"

    local_size = _estimate_local_cached_model_size_bytes(model_id=model_id)
    if local_size is not None:
        return local_size, "local_cache"

    return None, "unavailable"


def _estimate_remote_model_size_bytes(model_id: str, revision: str | None = None) -> int | None:
    """Consulta os metadados do Hub e soma os tamanhos dos arquivos do repositorio."""
    try:
        info = HfApi().model_info(
            repo_id=model_id,
            revision=revision,
            files_metadata=True,
        )
    except Exception:
        return None

    total_size = 0
    for sibling in getattr(info, "siblings", []) or []:
        filename = getattr(sibling, "rfilename", "")
        if filename.endswith(".gitattributes"):
            continue

        size = getattr(sibling, "size", None)
        if size is None:
            lfs = getattr(sibling, "lfs", None) or {}
            size = lfs.get("size")
        if size is not None:
            total_size += int(size)

    return total_size or None


def _estimate_local_cached_model_size_bytes(model_id: str) -> int | None:
    """Como fallback, mede o maior snapshot ja existente no cache local do Hugging Face."""
    cache_root = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path.home() / ".cache" / "huggingface" / "hub",
        )
    )
    repo_dir = cache_root / f"models--{model_id.replace('/', '--')}"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return None

    best_size = 0
    for snapshot in snapshots_dir.iterdir():
        if not snapshot.is_dir():
            continue
        total_size = sum(
            item.stat().st_size
            for item in snapshot.rglob("*")
            if item.is_file()
        )
        best_size = max(best_size, total_size)

    return best_size or None
