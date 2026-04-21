from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelSpec:
    """Representa um modelo individual a ser avaliado no benchmark."""

    model_id: str
    runner: str
    enabled: bool = True
    dtype: str = "auto"
    placement: str = "single_device"
    trust_remote_code: bool = False
    revision: str | None = None
    prompt: str | None = None
    generation: dict[str, Any] = field(default_factory=dict)
    processor_kwargs: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSettings:
    """Agrupa opcoes globais do lote: imagens, saidas, prompt e monitoramento."""

    image_dir: str = "data/input_images"
    output_dir: str = "outputs/results"
    log_dir: str = "outputs/logs"
    recursive: bool = False
    extensions: list[str] = field(default_factory=lambda: [".jpg", ".jpeg", ".png"])
    prompt: str = (
        "Extraia todo o texto visivel da imagem e descreva os elementos importantes."
    )
    monitor_interval_ms: int = 50
    max_images: int | None = None
    clear_cuda_cache_between_models: bool = True


@dataclass
class AppConfig:
    """Objeto final de configuracao que o restante da aplicacao consome."""

    benchmark: BenchmarkSettings
    generation_defaults: dict[str, Any]
    models: list[ModelSpec]
    config_path: Path


def _ensure_dict(value: Any, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    raise ValueError(f"Campo '{field_name}' deve ser um objeto JSON.")


def load_config(config_path: str | Path) -> AppConfig:
    """Le o JSON, valida os blocos esperados e devolve apenas modelos habilitados."""
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Arquivo de configuracao nao encontrado: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    benchmark_payload = _ensure_dict(payload.get("benchmark"), "benchmark")
    benchmark = BenchmarkSettings(**benchmark_payload)

    generation_defaults = _ensure_dict(
        payload.get("generation_defaults"),
        "generation_defaults",
    )

    model_specs: list[ModelSpec] = []
    for item in payload.get("models", []):
        if not isinstance(item, dict):
            raise ValueError("Cada item de 'models' deve ser um objeto JSON.")
        model_specs.append(
            ModelSpec(
                model_id=item["model_id"],
                runner=item["runner"],
                enabled=item.get("enabled", True),
                dtype=item.get("dtype", "auto"),
                placement=item.get("placement", "single_device"),
                trust_remote_code=item.get("trust_remote_code", False),
                revision=item.get("revision"),
                prompt=item.get("prompt"),
                generation=_ensure_dict(item.get("generation"), "generation"),
                processor_kwargs=_ensure_dict(
                    item.get("processor_kwargs"),
                    "processor_kwargs",
                ),
                model_kwargs=_ensure_dict(item.get("model_kwargs"), "model_kwargs"),
            )
        )

    enabled_models = [model for model in model_specs if model.enabled]
    if not enabled_models:
        raise ValueError("Nenhum modelo habilitado em 'models'.")

    return AppConfig(
        benchmark=benchmark,
        generation_defaults=generation_defaults,
        models=enabled_models,
        config_path=path,
    )
