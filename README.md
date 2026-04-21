# Local Image-to-Text Benchmark

Benchmark local para validar modelos do Hugging Face do tipo `image-to-text`, isto e, modelos que recebem uma imagem e retornam texto gerado a partir dela.

O foco desta primeira etapa e:

- execucao local em Ubuntu com GPU NVIDIA;
- coleta real de metricas de RAM e VRAM;
- troca simples de modelos do mesmo tipo;
- resultados consolidados em CSV e logs detalhados em JSON;
- avaliacao manual posterior da qualidade da saida textual.


## Modelos iniciais

O arquivo `config/models.json`  vem focado apenas em modelos `image-to-text`:

- `HuggingFaceTB/SmolVLM-500M-Instruct`: baseline leve para rodar localmente.
- `Qwen/Qwen2.5-VL-3B-Instruct`: baseline mais forte para descricao detalhada e leitura visual.

Tambem deixei perfis prontos em `config/examples` para voce trocar o conjunto de modelos com um unico argumento de CLI.

Se algum modelo `Qwen2.5-VL` reclamar de suporte ausente no `transformers`, atualize `transformers` e `accelerate` antes de repetir o benchmark.

Nesta etapa, o benchmark usa apenas um runner:

- `image_to_text`: modelos generativos multimodais que recebem imagem e produzem texto.

## Instalação no Ubuntu

### Opção rápida

```bash
chmod +x scripts/setup_ubuntu.sh
./scripts/setup_ubuntu.sh
```

O script:

- cria `.venv`;
- atualiza `pip`, `setuptools` e `wheel`;
- instala `torch` com wheel CUDA quando `nvidia-smi` está disponível;
- instala as dependências restantes;
- valida o CLI com `python benchmark.py --help`.

### Opção manual

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential libgl1

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Se você quiser rodar somente em CPU, pode instalar `torch` sem o `index-url` CUDA.

## Como usar

1. Coloque as imagens em `data/input_images`.
2. Ajuste `config/models.json` se quiser trocar modelos, prompt ou parâmetros.
3. Ative o ambiente virtual.
4. Rode o benchmark.

```bash
source .venv/bin/activate
python benchmark.py --config config/models.json
```

Exemplo com diretório de imagens diferente:

```bash
python benchmark.py \
  --config config/models.json \
  --images-dir /caminho/para/imagens \
  --max-images 20
```

## Saídas geradas

- `outputs/results/benchmark_<timestamp>.csv`
  - resultados consolidados por imagem e por modelo;
- `outputs/logs/benchmark_<timestamp>.json`
  - metadados da execução, ambiente, métricas detalhadas e erros;
- resumo final no terminal
  - total de execuções, sucessos, falhas e caminhos dos artefatos.

## Campos registrados

O CSV inclui, entre outros:

- `model_id`
- `runner`
- `image_path`
- `model_size_gb`
- `model_size_source`
- `load_time_s`
- `image_load_time_s`
- `inference_time_s`
- `load_peak_vram_mb`
- `inference_peak_vram_mb`
- `load_peak_ram_mb`
- `inference_peak_ram_mb`
- `generated_text`
- `error`
- `device`

O log JSON também salva:

- snapshot do ambiente;
- métricas detalhadas de cada etapa;
- parâmetros usados;
- erros completos por modelo/imagem.

## Troca de modelos

Toda a troca acontece em `config/models.json`.

Se quiser trocar o conjunto inteiro de uma vez, use um dos exemplos:

```bash
python benchmark.py --config config/examples/models_light.json
python benchmark.py --config config/examples/models_balanced.json
python benchmark.py --config config/examples/models_capacity.json
```

Exemplo de entrada:

```json
{
  "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
  "runner": "image_to_text",
  "enabled": true,
  "dtype": "float16",
  "placement": "single_device",
  "trust_remote_code": false,
  "generation": {
    "max_new_tokens": 256,
    "do_sample": false
  }
}
```