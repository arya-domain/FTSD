#!/usr/bin/env bash
# Prepare everything FTSD needs inside this folder:
#   .venv/    Python 3.12 virtual environment (requirements.txt + deepspeed)
#   .cache/   libcurand.so link for DeepSpeed CPU-Adam, kernel caches
#   models/   Qwen3-8B and Olmo-3-7B-Instruct at the revisions used for the paper
#
#   bash env_preparation.sh                     # all steps
#   SKIP_MODELS=1 bash env_preparation.sh       # venv only
#   INSTALL_FLASH_ATTN=1 bash env_preparation.sh  # also build flash-attn (optional;
#                                                 # run.sh falls back to PyTorch SDPA)
#
# Uses uv when it is on PATH (fast), else python3.12 -m venv + pip.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV=${VENV:-$HERE/.venv}
CACHE_DIR=$HERE/.cache
MODELS_DIR=$HERE/models
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
DEEPSPEED_VERSION=0.17.6
FLASH_ATTN_VERSION=2.8.3

# model -> "<hub id> <revision>"
declare -A MODELS=(
  [Qwen3-8B]="Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218"
  [Olmo-3-7B-Instruct]="allenai/Olmo-3-7B-Instruct 6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
)

echo "== 1/4 virtual environment: $VENV"
if command -v uv >/dev/null 2>&1; then
  [ -x "$VENV/bin/python" ] || uv venv --python "$PYTHON_VERSION" --seed "$VENV"
  PIP=(uv pip install --python "$VENV/bin/python")
else
  [ -x "$VENV/bin/python" ] || "python$PYTHON_VERSION" -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip
  PIP=("$VENV/bin/python" -m pip install)
fi
"${PIP[@]}" -r "$HERE/requirements.txt"
# DeepSpeed's setup.py imports torch, so it is built against the torch just installed.
"${PIP[@]}" --no-build-isolation "deepspeed==$DEEPSPEED_VERSION"
if [ "${INSTALL_FLASH_ATTN:-0}" = "1" ]; then
  "${PIP[@]}" --no-build-isolation "flash-attn==$FLASH_ATTN_VERSION"
fi

echo "== 2/4 libcurand.so link for DeepSpeed CPU-Adam"
CURAND_SRC=$(ls -d "$VENV"/lib/python3*/site-packages/nvidia/curand/lib | head -1)
mkdir -p "$CACHE_DIR/curand" "$CACHE_DIR/torch_extensions" "$CACHE_DIR/torchinductor"
ln -sfn "$CURAND_SRC/libcurand.so.10" "$CACHE_DIR/curand/libcurand.so"

echo "== 3/4 models -> $MODELS_DIR"
if [ "${SKIP_MODELS:-0}" = "1" ]; then
  echo "skipped (SKIP_MODELS=1)"
else
  for name in "${!MODELS[@]}"; do
    read -r repo rev <<<"${MODELS[$name]}"
    if [ -f "$MODELS_DIR/$name/config.json" ]; then
      echo "$name already present"; continue
    fi
    "$VENV/bin/hf" download "$repo" --revision "$rev" --local-dir "$MODELS_DIR/$name"
  done
fi

echo "== 4/4 checks"
export USER=${USER:-$(id -un 2>/dev/null || echo ftsd)}
export DS_ACCELERATOR=cuda
ENV_DIR=$VENV
# Some images put a CUDA forward-compat libcuda (/usr/local/cuda/compat) on
# LD_LIBRARY_PATH; with a newer host driver it fails (cudaGetDeviceCount error 803).
# Drop it only when CUDA does not initialize with it.
if [[ "${LD_LIBRARY_PATH:-}" == *cuda/compat* ]] && \
   ! "$ENV_DIR/bin/python" -c "import torch; torch.cuda.init()" 2>/dev/null; then
  export LD_LIBRARY_PATH=$(tr ':' '\n' <<<"$LD_LIBRARY_PATH" | grep -v 'cuda/compat' | paste -sd: -)
fi
"$VENV/bin/python" - <<'EOF'
import importlib
for m in ["torch", "vllm", "transformers", "deepspeed"]:
    print(f"{m:13s}", importlib.import_module(m).__version__)
try:
    import flash_attn
    print("flash_attn   ", flash_attn.__version__)
except ImportError:
    print("flash_attn    not installed (run.sh uses PyTorch SDPA)")
EOF
echo "Done. Train with: HW=gh200x4 bash run.sh   (or HW=h200x4 / HW=h100x8)"
