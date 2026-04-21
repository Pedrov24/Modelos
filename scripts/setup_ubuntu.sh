#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python nao encontrado: $PYTHON_BIN" >&2
  exit 1
fi

sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential libgl1

"$PYTHON_BIN" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "[setup] NVIDIA detectada. Instalando wheel CUDA do PyTorch."
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
  echo "[setup] NVIDIA nao detectada. Instalando wheel padrao do PyTorch."
  python -m pip install torch torchvision
fi

python -m pip install -r requirements.txt
python benchmark.py --help >/dev/null

echo
echo "Ambiente pronto."
echo "Ative com: source $VENV_DIR/bin/activate"
echo "Execute com: python benchmark.py --config config/models.json"
