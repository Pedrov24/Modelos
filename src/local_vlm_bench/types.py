from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StageMetrics:
    elapsed_s: float
    peak_ram_mb: float
    delta_ram_mb: float
    peak_vram_mb: float | None
    delta_vram_mb: float | None
    torch_peak_allocated_mb: float | None
    torch_peak_reserved_mb: float | None
    monitor_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkRecord:
    run_id: str
    model_id: str
    runner: str
    image_path: str
    device: str
    cuda_available: bool
    model_size_gb: float | None
    model_size_source: str
    load_time_s: float | None
    image_load_time_s: float | None
    inference_time_s: float | None
    load_peak_vram_mb: float | None
    load_delta_vram_mb: float | None
    inference_peak_vram_mb: float | None
    inference_delta_vram_mb: float | None
    load_peak_ram_mb: float | None
    load_delta_ram_mb: float | None
    inference_peak_ram_mb: float | None
    inference_delta_ram_mb: float | None
    torch_load_peak_allocated_mb: float | None
    torch_load_peak_reserved_mb: float | None
    torch_inference_peak_allocated_mb: float | None
    torch_inference_peak_reserved_mb: float | None
    generated_text: str = ""
    error: str = ""
    success: bool = False
    load_monitor_errors: list[str] = field(default_factory=list)
    inference_monitor_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
