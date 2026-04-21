from __future__ import annotations

from .base import ModelRunner
from .generative_vlm import GenerativeVLMRunner


RUNNER_REGISTRY: dict[str, type[ModelRunner]] = {
    "image_to_text": GenerativeVLMRunner,
}


def build_runner(*args, runner_name: str, **kwargs) -> ModelRunner:
    if runner_name not in RUNNER_REGISTRY:
        supported = ", ".join(sorted(RUNNER_REGISTRY))
        raise ValueError(f"Runner '{runner_name}' nao suportado. Opcoes: {supported}")
    runner_class = RUNNER_REGISTRY[runner_name]
    return runner_class(*args, **kwargs)
