# Example Configs

Estes exemplos mantem o benchmark focado em `image_to_text` e servem como ponto de partida para diferentes perfis de teste.

## Arquivos

- `models_light.json`
  - baseline leve para validar pipeline, download e consumo minimo.
- `models_balanced.json`
  - conjunto mais equilibrado para comparar modelos pequenos e medios.
- `models_capacity.json`
  - conjunto voltado a modelos mais fortes e mais exigentes em VRAM.

## Como usar

```bash
python benchmark.py --config config/examples/models_light.json
python benchmark.py --config config/examples/models_balanced.json
python benchmark.py --config config/examples/models_capacity.json
```

## Observacoes

- `HuggingFaceTB/SmolVLM-500M-Instruct` e um baseline bem leve.
- `HuggingFaceTB/SmolVLM-Instruct` aumenta capacidade sem sair da familia SmolVLM.
- `Qwen/Qwen2.5-VL-3B-Instruct` e um bom candidato para OCR visual e leitura semantica.
- `Qwen/Qwen2.5-VL-7B-Instruct` tende a exigir mais VRAM e tempo de carga.
- Se um modelo Qwen2.5-VL falhar com erro parecido com `KeyError: 'qwen2_5_vl'`, atualize `transformers` e `accelerate` antes de repetir o teste.

Se quiser manter comparabilidade, use o mesmo prompt, o mesmo conjunto de imagens e a mesma configuracao de geracao em todos os perfis.
