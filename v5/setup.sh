#!/bin/bash

# Lattice Mother Layer Architecture - Environment Setup
# Target: Python 3.11, JAX with CUDA 12, RTX 5060

set -e  # Exit on error

echo "========================================================================"
echo "Lattice Mother Layer Architecture - Environment Setup"
echo "========================================================================"
echo ""

# Create virtual environment
echo "[1/5] Creating Python 3.11 virtual environment..."
python3.11 -m venv lattice_env

# Activate environment
echo "[2/5] Activating virtual environment..."
source lattice_env/bin/activate

# Upgrade pip
echo "[3/5] Upgrading pip..."
pip install --upgrade pip

# Install JAX with CUDA 12 support (critical for RTX 5060)
echo "[4/5] Installing JAX with CUDA 12 support..."
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Install dependencies
echo "[5/5] Installing project dependencies..."
pip install flax optax orbax-checkpoint
pip install tensorflow-cpu  # CPU-only to save GPU VRAM
pip install openvino openvino-dev
pip install datasets scikit-learn sentence-transformers
pip install numpy scipy matplotlib
pip install transformers tokenizers

# Verify JAX sees GPU
echo ""
echo "========================================================================"
echo "Verifying JAX GPU Setup"
echo "========================================================================"
python -c "
import jax
print(f'JAX version: {jax.__version__}')
print(f'Available devices: {jax.devices()}')
print(f'Default backend: {jax.default_backend()}')

# Check if GPU is available
gpus = [d for d in jax.devices() if d.device_kind == 'gpu']
if gpus:
    print(f'\n✓ SUCCESS: Found {len(gpus)} GPU(s)')
    for i, gpu in enumerate(gpus):
        print(f'  GPU {i}: {gpu}')
else:
    print(f'\n✗ WARNING: No GPU found. JAX will use CPU.')
"

echo ""
echo "========================================================================"
echo "Setup Complete!"
echo "========================================================================"
echo ""
echo "To activate the environment:"
echo "  source lattice_env/bin/activate"
echo ""
echo "To verify installation:"
echo "  python -c 'import jax; print(jax.devices())'"
echo ""
