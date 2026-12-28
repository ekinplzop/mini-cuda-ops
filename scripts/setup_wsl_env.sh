#!/usr/bin/env bash
set -euo pipefail

# Reproducible Phase 0 environment setup for WSL2 Ubuntu 24.04 (RTX 5070 Ti, sm_120).
# IMPORTANT: Do NOT install Linux NVIDIA display drivers or the `cuda` metapackage inside WSL2.

sudo DEBIAN_FRONTEND=noninteractive apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  build-essential cmake ninja-build git curl wget pkg-config python3-venv python3-dev

wget -q -O /tmp/cuda-keyring_1.1-1_all.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i /tmp/cuda-keyring_1.1-1_all.deb
rm -f /tmp/cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-12-8

if ! grep -q "CUDA_HOME=/usr/local/cuda-12.8" "$HOME/.bashrc"; then
  cat <<'BASHRC' >> "$HOME/.bashrc"

# >>> mini-cuda-ops CUDA 12.8 >>>
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
# <<< mini-cuda-ops CUDA 12.8 <<<
BASHRC
fi

python3 -m venv "$HOME/venvs/mco"
source "$HOME/venvs/mco/bin/activate"
pip install -U pip setuptools wheel ninja packaging
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install pytest numpy transformers safetensors accelerate huggingface_hub tabulate

echo "Setup complete. Verify with: python3 scripts/verify_env.py"
