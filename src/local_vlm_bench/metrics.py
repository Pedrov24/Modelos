from __future__ import annotations

import gc
import os
import threading
import time
from dataclasses import dataclass

import psutil
import torch

from .types import StageMetrics

try:
    import pynvml
except ImportError:  # pragma: no cover - depende do ambiente
    pynvml = None


_NVML_INITIALIZED = False
_NVML_INIT_ERROR: str | None = None


def bytes_to_mb(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / (1024**2), 3)


def bytes_to_gb(value: int | None) -> float | None:
    if value is None:
        return None
    return round(value / (1024**3), 4)


def cleanup_memory(full_cuda_cleanup: bool = False) -> None:
    """Tenta liberar RAM/VRAM entre etapas para reduzir interferencia nas medicoes."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if full_cuda_cleanup:
            try:
                torch.cuda.ipc_collect()
            except RuntimeError:
                pass


def initialize_nvml() -> bool:
    global _NVML_INITIALIZED, _NVML_INIT_ERROR
    if _NVML_INITIALIZED:
        return True
    if pynvml is None:
        _NVML_INIT_ERROR = "pynvml nao instalado."
        return False
    try:
        pynvml.nvmlInit()
        _NVML_INITIALIZED = True
        return True
    except Exception as exc:  # pragma: no cover - depende do host
        _NVML_INIT_ERROR = str(exc)
        return False


def resolve_gpu_index() -> int | None:
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.current_device()
    except Exception:
        return 0


def current_process_gpu_memory_bytes(pid: int, gpu_index: int | None) -> int | None:
    """Consulta a NVML para estimar quanta VRAM este processo esta consumindo."""
    if gpu_index is None:
        return None
    if not initialize_nvml():
        return None

    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
    except Exception:
        return None

    total = 0
    found = False
    getter_names = (
        "nvmlDeviceGetComputeRunningProcesses_v3",
        "nvmlDeviceGetComputeRunningProcesses",
        "nvmlDeviceGetGraphicsRunningProcesses_v3",
        "nvmlDeviceGetGraphicsRunningProcesses",
    )
    for getter_name in getter_names:
        getter = getattr(pynvml, getter_name, None)
        if getter is None:
            continue
        try:
            processes = getter(handle)
        except Exception:
            continue
        for process in processes:
            process_pid = int(getattr(process, "pid", -1))
            if process_pid != pid:
                continue
            used = int(getattr(process, "usedGpuMemory", 0))
            if used == getattr(pynvml, "NVML_VALUE_NOT_AVAILABLE", -1):
                continue
            total += used
            found = True
    if not found:
        return None
    return total


@dataclass
class _Sample:
    rss_bytes: int
    vram_bytes: int | None


class PerformanceMonitor:
    """Monitora picos de memoria e tempo durante uma etapa do benchmark."""

    def __init__(self, interval_ms: int = 50, gpu_index: int | None = None):
        self.interval_s = max(interval_ms, 10) / 1000.0
        self.gpu_index = gpu_index
        self.pid = os.getpid()
        self.process = psutil.Process(self.pid)
        self.errors: list[str] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_time = 0.0
        self._start_sample = _Sample(rss_bytes=0, vram_bytes=None)
        self._peak_rss_bytes = 0
        self._peak_vram_bytes: int | None = None

    def _sample_once(self) -> None:
        # Cada amostra captura memoria RAM do processo e VRAM associada a ele.
        rss_bytes = self.process.memory_info().rss
        vram_bytes = current_process_gpu_memory_bytes(self.pid, self.gpu_index)

        self._peak_rss_bytes = max(self._peak_rss_bytes, rss_bytes)
        if vram_bytes is not None:
            if self._peak_vram_bytes is None:
                self._peak_vram_bytes = vram_bytes
            else:
                self._peak_vram_bytes = max(self._peak_vram_bytes, vram_bytes)

    def _run(self) -> None:
        # O monitor roda em thread separada para nao bloquear a carga ou a inferencia.
        while not self._stop_event.is_set():
            try:
                self._sample_once()
            except Exception as exc:  # pragma: no cover - defensivo
                self.errors.append(str(exc))
                break
            time.sleep(self.interval_s)

    def __enter__(self) -> "PerformanceMonitor":
        # O baseline inicial permite calcular o delta de memoria da etapa.
        self._start_time = time.perf_counter()
        start_rss = self.process.memory_info().rss
        start_vram = current_process_gpu_memory_bytes(self.pid, self.gpu_index)
        self._start_sample = _Sample(rss_bytes=start_rss, vram_bytes=start_vram)
        self._peak_rss_bytes = start_rss
        self._peak_vram_bytes = start_vram

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                self.errors.append(str(exc))

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as exc:
                self.errors.append(str(exc))

        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(self.interval_s * 5, 1.0))

    def result(self) -> StageMetrics:
        """Consolida o que foi observado pela thread em um objeto serializavel."""
        elapsed_s = round(time.perf_counter() - self._start_time, 4)
        peak_ram_mb = bytes_to_mb(self._peak_rss_bytes) or 0.0
        delta_ram_mb = bytes_to_mb(self._peak_rss_bytes - self._start_sample.rss_bytes) or 0.0

        peak_vram_mb = bytes_to_mb(self._peak_vram_bytes)
        delta_vram_mb = None
        if self._peak_vram_bytes is not None and self._start_sample.vram_bytes is not None:
            delta_vram_mb = bytes_to_mb(
                max(self._peak_vram_bytes - self._start_sample.vram_bytes, 0)
            )

        torch_peak_allocated_mb = None
        torch_peak_reserved_mb = None
        if torch.cuda.is_available():
            try:
                torch_peak_allocated_mb = bytes_to_mb(torch.cuda.max_memory_allocated())
                torch_peak_reserved_mb = bytes_to_mb(torch.cuda.max_memory_reserved())
            except Exception as exc:
                self.errors.append(str(exc))

        if _NVML_INIT_ERROR and _NVML_INIT_ERROR not in self.errors:
            self.errors.append(_NVML_INIT_ERROR)

        return StageMetrics(
            elapsed_s=elapsed_s,
            peak_ram_mb=peak_ram_mb,
            delta_ram_mb=delta_ram_mb,
            peak_vram_mb=peak_vram_mb,
            delta_vram_mb=delta_vram_mb,
            torch_peak_allocated_mb=torch_peak_allocated_mb,
            torch_peak_reserved_mb=torch_peak_reserved_mb,
            monitor_errors=self.errors.copy(),
        )
