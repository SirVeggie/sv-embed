#!/usr/bin/env bash
# Linux counterpart of install-gpu.cmd: replaces the CPU-only torch with the CUDA build (which also runs on the CPU,
# so EMBED_DEVICE=cpu keeps working). Uses uv, since a uv-made .venv has no pip.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo "Virtual environment not found. Run setup first:"
  echo "  uv venv .venv && uv pip install --python .venv/bin/python -e ."
  exit 1
fi

# cu132: torch 2.15's CUDA build; needs an NVIDIA driver for CUDA 13.2 or newer
INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"

echo "Installing CUDA-enabled PyTorch ($INDEX) and project dependencies..."
uv pip uninstall --python .venv/bin/python torch torchvision torchaudio 2>/dev/null || true
uv pip install --python .venv/bin/python torch --index-url "$INDEX"
uv pip install --python .venv/bin/python -e .

.venv/bin/python -c "import torch; ok=torch.cuda.is_available(); print('torch', torch.__version__); print('cuda_available', ok); raise SystemExit(0 if ok else 1)" || {
  echo
  echo "CUDA is still unavailable. Check NVIDIA drivers and CUDA support, then retry."
  exit 1
}

echo
echo "GPU setup complete. Set EMBED_DEVICE=cuda in .env, then start the server."
