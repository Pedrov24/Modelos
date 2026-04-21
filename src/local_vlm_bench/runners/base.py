from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ..config import ModelSpec


class ModelRunner(ABC):
    """Contrato comum para qualquer runner que saiba carregar e inferir um modelo."""

    def __init__(
        self,
        spec: ModelSpec,
        generation_defaults: dict[str, Any],
    ) -> None:
        self.spec = spec
        self.generation_defaults = generation_defaults
        self.model = None
        self.processor = None

        self.cuda_available = torch.cuda.is_available()
        self.device = torch.device("cuda:0" if self.cuda_available else "cpu")
        self.device_map = "auto" if self.spec.placement == "auto" and self.cuda_available else None
        self.torch_dtype = self._resolve_dtype(self.spec.dtype)

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def generate(self, image: Image.Image, image_path: Path, prompt: str) -> str:
        raise NotImplementedError

    def unload(self) -> None:
        self.model = None
        self.processor = None

    def effective_prompt(self, default_prompt: str) -> str:
        return self.spec.prompt or default_prompt

    def generation_kwargs(self) -> dict[str, Any]:
        """Combina defaults globais com overrides do modelo atual."""
        merged = dict(self.generation_defaults)
        merged.update(self.spec.generation)

        # Temperatura e top_p so fazem sentido quando ha amostragem.
        if not merged.get("do_sample", False):
            merged.pop("temperature", None)
            merged.pop("top_p", None)
        return merged

    def _resolve_dtype(self, name: str) -> torch.dtype | None:
        """Traduz o dtype configurado em um valor valido para o PyTorch."""
        normalized = (name or "auto").lower()
        if normalized == "auto":
            if self.cuda_available:
                return torch.float16
            return torch.float32
        mapping: dict[str, torch.dtype] = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if normalized not in mapping:
            raise ValueError(
                f"dtype '{name}' nao suportado para o modelo {self.spec.model_id}."
            )
        if not self.cuda_available and mapping[normalized] in (torch.float16, torch.bfloat16):
            return torch.float32
        return mapping[normalized]

    def _common_from_pretrained_kwargs(self) -> dict[str, Any]:
        """Centraliza opcoes compartilhadas entre os carregamentos do modelo."""
        kwargs: dict[str, Any] = {
            "trust_remote_code": self.spec.trust_remote_code,
        }
        if self.spec.revision:
            kwargs["revision"] = self.spec.revision
        if self.torch_dtype is not None:
            kwargs["torch_dtype"] = self.torch_dtype
        if self.device_map is not None:
            kwargs["device_map"] = self.device_map

        kwargs.update(self.spec.model_kwargs)
        kwargs.setdefault("low_cpu_mem_usage", True)
        return kwargs

    def _post_load(self) -> None:
        """Padroniza o estado final do modelo apos o carregamento."""
        if self.model is None:
            raise RuntimeError("Modelo nao foi carregado.")
        self.model.eval()
        if self.cuda_available and self.device_map is None:
            self.model.to(self.device)

    def _move_inputs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Move tensores para a GPU local quando o device_map automatico nao esta em uso."""
        if self.device_map is not None:
            return payload

        moved: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, torch.Tensor):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved
