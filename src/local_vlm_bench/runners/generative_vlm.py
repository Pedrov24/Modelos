from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import AutoModelForImageTextToText
except ImportError:  # pragma: no cover - depende da versao do transformers
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except ImportError:  # pragma: no cover - depende da versao do transformers
    AutoModelForVision2Seq = None

from .base import ModelRunner


class GenerativeVLMRunner(ModelRunner):
    """Runner para VLMs generativos que recebem imagem e devolvem texto livre."""

    def load(self) -> None:
        # O processor cuida da parte multimodal: tokenizer, imagens e templates de chat.
        processor_kwargs: dict[str, Any] = {
            "trust_remote_code": self.spec.trust_remote_code,
        }
        if self.spec.revision:
            processor_kwargs["revision"] = self.spec.revision
        processor_kwargs.update(self.spec.processor_kwargs)

        self.processor = AutoProcessor.from_pretrained(
            self.spec.model_id,
            **processor_kwargs,
        )

        model_classes = [
            cls
            for cls in (AutoModelForImageTextToText, AutoModelForVision2Seq)
            if cls is not None
        ]
        if not model_classes:
            raise RuntimeError(
                "Nenhuma classe de modelo multimodal disponivel nesta versao do transformers."
            )

        last_error: Exception | None = None
        # Alguns modelos expostos no Hub encaixam melhor em uma classe do que em outra.
        for model_class in model_classes:
            try:
                self.model = model_class.from_pretrained(
                    self.spec.model_id,
                    **self._common_from_pretrained_kwargs(),
                )
                break
            except Exception as exc:
                last_error = exc

        if self.model is None:
            message = str(last_error) if last_error else "falha desconhecida"
            raise RuntimeError(
                f"Nao foi possivel carregar o modelo generativo '{self.spec.model_id}': {message}"
            )

        self._post_load()

    def generate(self, image: Image.Image, image_path: Path, prompt: str) -> str:
        """Executa a geracao e devolve apenas o texto novo produzido pelo modelo."""
        if self.processor is None or self.model is None:
            raise RuntimeError("Runner ainda nao foi carregado.")

        del image_path
        prompt_text, inputs = self._build_inputs(image=image, prompt=prompt)
        inputs = self._move_inputs(inputs)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                **self.generation_kwargs(),
            )

        input_length = 0
        # Quando ha input_ids, removemos o prefixo do prompt e ficamos so com a resposta.
        if "input_ids" in inputs:
            input_length = inputs["input_ids"].shape[-1]

        generated_only = generated_ids[:, input_length:] if input_length else generated_ids
        text = self.processor.batch_decode(
            generated_only,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()

        if text:
            return text

        full_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0].strip()
        if full_text.startswith(prompt_text):
            return full_text[len(prompt_text):].strip()
        return full_text

    def _build_inputs(self, image, prompt: str) -> tuple[str, dict[str, Any]]:
        """Adapta o payload para modelos com chat template ou entrada multimodal simples."""
        if hasattr(self.processor, "apply_chat_template"):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
            # Alguns processors aceitam uma imagem unica; outros, uma lista de imagens.
            for image_payload in (image, [image]):
                try:
                    inputs = self.processor(
                        text=prompt_text,
                        images=image_payload,
                        return_tensors="pt",
                    )
                    return prompt_text, inputs
                except Exception:
                    continue

        try:
            # Fallback para processors mais simples, sem formato de chat.
            inputs = self.processor(
                images=image,
                text=prompt,
                return_tensors="pt",
            )
            return prompt, inputs
        except Exception:
            inputs = self.processor(
                images=[image],
                text=prompt,
                return_tensors="pt",
            )
            return prompt, inputs
