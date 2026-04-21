from __future__ import annotations

import os
import platform
import sys
from typing import Any

import psutil
import torch

try:
    import pynvml
except ImportError:  # pragma: no cover - tratado em runtime
    pynvml = None


def collect_environment_snapshot() -> dict[str, Any]:
    """Registra o contexto da maquina para explicar os resultados depois."""
    snapshot: dict[str, Any] = {
        "platform": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 3),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_devices": [],
        "nvml_available": pynvml is not None,
    }

    if torch.cuda.is_available():
        # Guardamos as caracteristicas de cada GPU visivel para comparar execucoes.
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            snapshot["gpu_devices"].append(
                {
                    "index": index,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024**3), 3),
                    "major": props.major,
                    "minor": props.minor,
                }
            )

    return snapshot
