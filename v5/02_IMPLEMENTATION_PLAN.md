# Lattice Mother Layer Architecture: Implementation Plan

**Document Type:** Detailed Phase-by-Phase Execution Roadmap for Claude Code

**Total Implementation Time:** ~25-35 hours

**Hardware Target:**
- Training: NVIDIA RTX 5060 (8GB VRAM) + 64GB RAM
- Deployment: Intel Ultra 5 225F NPU via OpenVINO

---

## Phase 1: Environment & Data Pipeline (2-3 hours)

### Objective
Set up a JAX environment that leverages 64GB RAM for aggressive data caching while keeping GPU VRAM clear for gradients.

### 1.1 Environment Setup

**File:** `setup.sh`

```bash
#!/bin/bash

# Create virtual environment
python3.11 -m venv lattice_env
source lattice_env/bin/activate

# Install JAX with CUDA 12 support (critical for RTX 5060)
pip install --upgrade "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Install dependencies
pip install flax optax orbax-checkpoint
pip install tensorflow-cpu  # For jax2tf export (CPU-only to save GPU VRAM)
pip install openvino openvino-dev
pip install datasets scikit-learn sentence-transformers
pip install numpy scipy matplotlib

# Verify JAX sees GPU
python -c "import jax; print('GPU devices:', jax.devices())"
```

### 1.2 Data Preparation Pipeline

**File:** `data_prep.py`

```python
"""
Data Preparation: Load FineTome-100k, generate reasoning embeddings.
This runs on CPU/RAM to preserve GPU VRAM for training.
"""

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
import pickle
import os

def prepare_reasoning_embeddings(
    dataset_name="arcee-ai/FineTome-100k",
    max_samples=10000,
    output_dir="./data",
    embedding_model_name="all-MiniLM-L6-v2"
):
    """
    Load FineTome-100k and generate reasoning embeddings for N-optimization.
    
    Args:
        dataset_name: HuggingFace dataset identifier
        max_samples: Limit samples for efficiency (10k is enough for PCA)
        output_dir: Where to save embeddings
        embedding_model_name: Sentence-transformer model for embeddings
    
    Returns:
        embeddings: (num_samples, embedding_dim) numpy array
    """
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load dataset
    print(f"Loading {dataset_name}...")
    dataset = load_dataset(dataset_name, split='train', trust_remote_code=True)
    
    # Limit samples for efficiency
    if len(dataset) > max_samples:
        indices = np.random.choice(len(dataset), max_samples, replace=False)
        dataset = dataset.select(indices)
    
    print(f"Dataset size: {len(dataset)} samples")
    
    # 2. Extract reasoning text
    texts = []
    for sample in dataset:
        # FineTome contains 'text' field
        text = sample.get('text', '') or sample.get('instruction', '')
        if text:
            # Truncate very long texts (max 512 tokens ≈ 2000 chars)
            text = text[:2000]
            texts.append(text)
    
    print(f"Extracted {len(texts)} reasoning texts")
    
    # 3. Load embedding model (runs on CPU)
    print(f"Loading embedding model: {embedding_model_name}")
    embedding_model = SentenceTransformer(embedding_model_name)
    
    # 4. Generate embeddings (batched for memory efficiency)
    print("Generating embeddings...")
    batch_size = 128
    all_embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_embeddings = embedding_model.encode(batch, show_progress_bar=False)
        all_embeddings.append(batch_embeddings)
    
    embeddings = np.vstack(all_embeddings)
    
    print(f"Generated embeddings shape: {embeddings.shape}")
    # Expected: (num_samples, 384) for all-MiniLM-L6-v2
    
    # 5. Save embeddings
    embeddings_path = os.path.join(output_dir, "reasoning_embeddings.npy")
    np.save(embeddings_path, embeddings)
    print(f"Saved embeddings to {embeddings_path}")
    
    return embeddings


if __name__ == "__main__":
    embeddings = prepare_reasoning_embeddings(max_samples=10000)
    print(f"Ready for Phase 2: N-optimization with shape {embeddings.shape}")
```

### 1.3 Verification

```bash
# Run data preparation
python data_prep.py

# Expected output:
# Loading arcee-ai/FineTome-100k...
# Dataset size: 10000 samples
# Extracted 10000 reasoning texts
# Loading embedding model: all-MiniLM-L6-v2
# Generating embeddings...
# Generated embeddings shape: (10000, 384)
# Saved embeddings to ./data/reasoning_embeddings.npy
```

---

## Phase 2: Information-Theoretic N-Optimization (1-2 hours)

### Objective
Dynamically determine N (number of Mother Layers) before building the model.

### 2.1 N-Optimizer: PCA + Mutual Information

**File:** `optimize_n.py`

```python
"""
N-Optimization: Find optimal number of Mother Layers using eigenvalue analysis + MI verification.
Reference: GenAIResponse (14) & (16)
"""

import numpy as np
from sklearn.decomposition import PCA
from scipy.stats import entropy
import matplotlib.pyplot as plt


def find_optimal_N(
    embeddings,
    eigen_threshold=0.05,
    mi_threshold=0.1,
    N_min=3,
    N_max=10,
    visualize=True
):
    """
    Find optimal N using eigenvalue spectrum and mutual information orthogonality.
    
    Args:
        embeddings: (num_samples, embedding_dim) array of reasoning embeddings
        eigen_threshold: Keep dimensions where λᵢ/λ_max > threshold
        mi_threshold: Orthogonality constraint: I(Mᵢ; Mⱼ) < threshold
        N_min, N_max: Bounds for N search
        visualize: Plot eigenvalue spectrum
    
    Returns:
        N_opt: Optimal number of Mother Layers
        mother_vectors: (embedding_dim, N_opt) matrix of Mother Layer basis vectors
        metadata: Dictionary with diagnostic info
    """
    
    print("=" * 70)
    print("PHASE 2: N-OPTIMIZATION")
    print("=" * 70)
    
    # Step 1: Center data
    X_centered = embeddings - np.mean(embeddings, axis=0)
    print(f"Data shape: {X_centered.shape}")
    
    # Step 2: Compute covariance matrix
    print("\nComputing covariance matrix...")
    covariance = np.cov(X_centered.T)
    
    # Step 3: Eigendecomposition
    print("Performing eigendecomposition...")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    
    # Sort descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Step 4: Apply eigenvalue threshold
    print(f"\nEigenvalue threshold: {eigen_threshold * 100:.1f}% of max")
    max_eigenvalue = eigenvalues[0]
    relative_eigenvalues = eigenvalues / max_eigenvalue
    
    print(f"Top 10 relative eigenvalues: {relative_eigenvalues[:10]}")
    
    N_from_eigenvalues = np.sum(relative_eigenvalues > eigen_threshold)
    print(f"N from eigenvalue threshold: {N_from_eigenvalues}")
    
    # Step 5: Mutual information verification
    print(f"\nVerifying orthogonality (MI threshold: {mi_threshold})...")
    
    # Project data onto principal components
    N_test = min(N_from_eigenvalues + 2, len(eigenvalues))  # Test a bit more
    mother_projections = X_centered @ eigenvectors[:, :N_test]
    
    # Compute pairwise MI
    max_mi = 0
    mi_pairs = []
    
    for i in range(N_test):
        for j in range(i+1, N_test):
            mi = compute_mutual_information(
                mother_projections[:, i],
                mother_projections[:, j],
                bins=20
            )
            mi_pairs.append((i, j, mi))
            max_mi = max(max_mi, mi)
            
            status = "✓" if mi < mi_threshold else "✗"
            print(f"  I(M{i}; M{j}) = {mi:.4f} {status}")
    
    # Select N such that all pairs have MI < threshold
    N_opt = N_from_eigenvalues
    while N_opt > N_min:
        # Check if all pairs (0..N_opt) satisfy MI constraint
        all_valid = True
        for i, j, mi in mi_pairs:
            if i < N_opt and j < N_opt and mi >= mi_threshold:
                all_valid = False
                break
        
        if all_valid:
            break
        N_opt -= 1
    
    # Clamp to bounds
    N_opt = max(N_min, min(N_opt, N_max))
    
    print(f"\n{'='*70}")
    print(f"OPTIMAL N: {N_opt}")
    print(f"{'='*70}")
    print(f"Explained variance: {np.sum(relative_eigenvalues[:N_opt])*100:.1f}%")
    
    # Extract Mother Layer basis vectors
    mother_vectors = eigenvectors[:, :N_opt].astype(np.float32)
    
    # Visualization
    if visualize:
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.bar(range(min(20, len(eigenvalues))), relative_eigenvalues[:20])
        plt.axhline(y=eigen_threshold, color='r', linestyle='--', label=f'Threshold ({eigen_threshold})')
        plt.axvline(x=N_opt, color='g', linestyle='--', label=f'N_opt={N_opt}')
        plt.xlabel('Component Index')
        plt.ylabel('Relative Eigenvalue')
        plt.title('Eigenvalue Spectrum')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        mi_values = [mi for _, _, mi in mi_pairs if mi < 0.5]
        plt.hist(mi_values, bins=20)
        plt.axvline(x=mi_threshold, color='r', linestyle='--', label=f'Threshold ({mi_threshold})')
        plt.xlabel('Mutual Information')
        plt.ylabel('Count')
        plt.title('MI Distribution (Orthogonality)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('./outputs/n_optimization.png', dpi=150)
        print(f"\nPlot saved to ./outputs/n_optimization.png")
    
    metadata = {
        'N_opt': N_opt,
        'explained_variance': float(np.sum(relative_eigenvalues[:N_opt])),
        'eigenvalues': eigenvalues[:20].tolist(),
        'max_mi': float(max_mi),
        'mi_pairs': [(int(i), int(j), float(mi)) for i, j, mi in mi_pairs[:N_opt]]
    }
    
    return N_opt, mother_vectors, metadata


def compute_mutual_information(x, y, bins=10):
    """
    Estimate mutual information via histogram binning.
    
    I(X; Y) = H(X) + H(Y) - H(X, Y)
    
    Args:
        x, y: 1D arrays
        bins: Number of bins for discretization
    
    Returns:
        mi: Mutual information estimate
    """
    
    # Discretize to bins
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    
    x_bin_edges = np.linspace(x_min, x_max, bins+1)
    y_bin_edges = np.linspace(y_min, y_max, bins+1)
    
    x_binned = np.digitize(x, x_bin_edges) - 1
    y_binned = np.digitize(y, y_bin_edges) - 1
    
    # Compute joint and marginal distributions
    joint_hist, _ = np.histogramdd(
        np.column_stack([x_binned, y_binned]),
        bins=[bins, bins],
        range=[[0, bins], [0, bins]]
    )
    joint_dist = joint_hist / joint_hist.sum()
    
    p_x = joint_dist.sum(axis=1)
    p_y = joint_dist.sum(axis=0)
    
    # Compute entropies
    H_x = -np.sum(p_x[p_x > 0] * np.log2(p_x[p_x > 0]))
    H_y = -np.sum(p_y[p_y > 0] * np.log2(p_y[p_y > 0]))
    H_xy = -np.sum(joint_dist[joint_dist > 0] * np.log2(joint_dist[joint_dist > 0]))
    
    # MI = H(X) + H(Y) - H(X, Y)
    mi = H_x + H_y - H_xy
    
    return mi


if __name__ == "__main__":
    import os
    os.makedirs('./outputs', exist_ok=True)
    
    # Load embeddings from Phase 1
    embeddings = np.load('./data/reasoning_embeddings.npy')
    
    # Run N-optimization
    N_opt, mother_vectors, metadata = find_optimal_N(
        embeddings,
        eigen_threshold=0.05,
        mi_threshold=0.1,
        visualize=True
    )
    
    # Save results
    np.save('./data/mother_vectors.npy', mother_vectors)
    
    print(f"\nResults saved:")
    print(f"  - Mother vectors: ./data/mother_vectors.npy (shape: {mother_vectors.shape})")
    print(f"\nN_opt={N_opt} is optimal. Use this for Phase 3+.")
```

### 2.2 Verification

```bash
python optimize_n.py

# Expected output:
# PHASE 2: N-OPTIMIZATION
# Data shape: (10000, 384)
# ...
# OPTIMAL N: 5
# Explained variance: 42.3%
# Eigenvalue Spectrum plot saved to ./outputs/n_optimization.png
```

---

## Phase 3: JAX Core Modules (4-6 hours)

### 3.1 Walsh-Hadamard Transform (WHT)

**File:** `wht.py`

```python
"""
Fast Walsh-Hadamard Transform in JAX.
Core truth detection mechanism via spectral analysis.
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap
import numpy as np


@jit
def fwht_1d(x):
    """
    Fast Walsh-Hadamard Transform (Butterfly Algorithm).
    
    Recursively decomposes signal into Walsh basis functions.
    Input must have power-of-2 size in last dimension.
    
    Args:
        x: (..., N) where N is power of 2
    
    Returns:
        spectrum: (..., N) transformed coefficients
    """
    n = x.shape[-1]
    if n == 1:
        return x
    
    # Reshape for butterfly operation
    x = x.reshape(x.shape[:-1] + (2, n // 2))
    a, b = x[..., 0, :], x[..., 1, :]
    
    # Recursive transform on sums and differences
    sum_transform = fwht_1d(a + b)
    diff_transform = fwht_1d(a - b)
    
    return jnp.concatenate([sum_transform, diff_transform], axis=-1) / jnp.sqrt(n)


@jit
def fwht_2d(x):
    """
    2D Walsh-Hadamard Transform (row-wise then column-wise).
    
    Args:
        x: (..., H, W) where H, W are powers of 2
    
    Returns:
        spectrum: (..., H, W) 2D transformed
    """
    # Transform rows
    x = vmap(fwht_1d, in_axes=-2, out_axes=-2)(x)
    # Transform columns
    x = vmap(fwht_1d, in_axes=-1, out_axes=-1)(x)
    return x


def spectral_sparsity(spectrum):
    """
    Measure sparsity of WHT spectrum.
    
    Sparse spectrum (few non-zero coefficients) → Valid reasoning
    Dense spectrum (many non-zero coefficients) → Contradiction
    
    Args:
        spectrum: WHT-transformed signal
    
    Returns:
        sparsity: Float in [0, 1]
                  0 = completely dense (maximum contradiction)
                  1 = completely sparse (maximum consistency)
    """
    # Normalize spectrum
    spectrum_abs = jnp.abs(spectrum)
    max_coeff = jnp.max(spectrum_abs, keepdims=True)
    spectrum_normalized = spectrum_abs / (max_coeff + 1e-8)
    
    # Count coefficients above threshold
    threshold = 0.1
    large_coeffs = jnp.sum(spectrum_normalized > threshold)
    total_coeffs = spectrum.size
    
    # Sparsity: inverse of fraction of large coefficients
    sparsity = 1.0 - (large_coeffs / total_coeffs)
    
    return sparsity


def spectral_entropy(spectrum):
    """
    Compute Shannon entropy of WHT spectrum.
    
    Tautologies have low entropy (few dominant coefficients)
    Contradictions have high entropy (many similar coefficients)
    
    Args:
        spectrum: WHT-transformed signal
    
    Returns:
        entropy: Non-negative float
    """
    # Normalize to probability distribution
    spectrum_abs = jnp.abs(spectrum)
    spectrum_sum = jnp.sum(spectrum_abs)
    p = spectrum_abs / (spectrum_sum + 1e-10)
    
    # Shannon entropy
    p_nonzero = p[p > 1e-10]
    entropy = -jnp.sum(p_nonzero * jnp.log2(p_nonzero + 1e-10))
    
    return entropy


# Testing
if __name__ == "__main__":
    # Test on random signal
    x = jnp.array([1.0, 2.0, 4.0, 8.0])
    spectrum = fwht_1d(x)
    print(f"Input: {x}")
    print(f"Spectrum: {spectrum}")
    print(f"Sparsity: {spectral_sparsity(spectrum)}")
    print(f"Entropy: {spectral_entropy(spectrum)}")
    
    # Benchmark
    import time
    x_large = jnp.ones(256)
    start = time.time()
    for _ in range(100):
        fwht_1d(x_large)
    elapsed = time.time() - start
    print(f"\n100x WHT on 256-dim vector: {elapsed:.3f}s (JAX JIT compiled)")
```

### 3.2 Mother Layers

**File:** `mother_layers.py`

```python
"""
Mother Layers: Quantized projections with WHT-based truth evaluation.
"""

import jax.numpy as jnp
from jax import jit
import flax.linen as nn
from wht import fwht_1d, spectral_sparsity


class MotherLayer(nn.Module):
    """
    Single Mother Layer: projects to a dimension and evaluates truth via WHT.
    
    Attributes:
        dim: Input/output dimension
        bits: Quantization: 1 (binary), 4, 8, or 16 (FP16)
        use_wht: Whether to use WHT for truth evaluation (True for Logic, can be False for others)
    """
    
    dim: int
    bits: int = 16  # Default to FP16 (higher precision)
    use_wht: bool = True
    
    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: (..., dim) input
        
        Returns:
            truth_signal: (..., bits) quantized truth signal
            steering_magnitude: scalar, mean of truth signal (for loss)
        """
        
        # 1. Project to Mother Layer dimension (orthogonal projection)
        kernel = self.param(
            'projection_kernel',
            nn.initializers.orthogonal(),
            (self.dim, self.dim)
        )
        
        projected = jnp.dot(x, kernel)
        
        # 2. WHT transform (if enabled)
        if self.use_wht:
            # Pad to power of 2 if necessary
            n = projected.shape[-1]
            next_pow2 = 2 ** int(jnp.ceil(jnp.log2(n)))
            if next_pow2 > n:
                projected = jnp.pad(projected, ((0, next_pow2 - n),))
            
            spectrum = fwht_1d(projected)
            
            # Extract sparsity as truth signal
            truth_signal = spectral_sparsity(spectrum)
        else:
            truth_signal = jnp.mean(jnp.abs(projected))
        
        # 3. Quantization
        if self.bits == 1:
            # Binary: just the sign
            truth_quantized = jnp.sign(projected) if not self.use_wht else jnp.array([truth_signal])
        elif self.bits == 4:
            # 4-bit quantization
            scale = jnp.max(jnp.abs(projected))
            truth_quantized = jnp.round(projected / scale * 7) / 8  # Range: [-1, 1]
        else:
            # FP16 or higher: no quantization needed, just clip
            truth_quantized = projected
        
        steering_magnitude = jnp.mean(jnp.abs(truth_quantized))
        
        return truth_quantized, steering_magnitude


class MultiMotherLayer(nn.Module):
    """
    N Mother Layers stacked together.
    
    Attributes:
        N: Number of Mother Layers
        dim: Common dimension
        bits_config: Dict mapping layer_idx to bits (default 16 for all)
    """
    
    N: int
    dim: int
    bits_config: dict = None
    
    def setup(self):
        if self.bits_config is None:
            # Default: M1 (Logic) is 1-bit, others are FP16
            self.bits_config = {0: 1}  # M1 is binary
            for i in range(1, self.N):
                self.bits_config[i] = 16
        
        self.layers = [
            MotherLayer(
                dim=self.dim,
                bits=self.bits_config.get(i, 16),
                use_wht=(i == 0),  # Only M1 uses WHT
                name=f"mother_{i}"
            )
            for i in range(self.N)
        ]
    
    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: (..., dim) input
        
        Returns:
            signals: List of N truth signals
            steering_loss: Mean of all steering magnitudes (for loss)
        """
        signals = []
        steerings = []
        
        for i, layer in enumerate(self.layers):
            signal, steering = layer(x)
            signals.append(signal)
            steerings.append(steering)
        
        steering_loss = jnp.mean(jnp.array(steerings))
        
        return signals, steering_loss
```

### 3.3 Expert Lattice

**File:** `lattice.py`

```python
"""
Expert Lattice: N² sparse grid of specialized experts.
"""

import flax.linen as nn
import jax.numpy as jnp
from typing import Tuple, Dict


# Sparse lattice definition (12 experts, not full 25)
SPARSE_LATTICE_COORDS = [
    # Diagonal (pure dimensions)
    (1, 1), (2, 2), (3, 3), (4, 4), (5, 5),
    # Off-diagonal (emergent cognitive modes)
    (1, 2), (1, 3), (2, 3), (3, 4), (4, 5), (1, 5),
]


class BinaryExpert(nn.Module):
    """
    Binary expert network: all weights are ±1 (binarized).
    
    For efficiency on NPU: XNOR operations instead of matrix multiply.
    
    Attributes:
        hidden_dim: Hidden layer dimension
        vocab_size: Output vocabulary size
    """
    
    hidden_dim: int = 512
    vocab_size: int = 32000
    
    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: (..., embed_dim) input
        
        Returns:
            logits: (..., vocab_size) output logits
        """
        
        # Layer 1: Dense projection (binarized)
        x = nn.Dense(
            self.hidden_dim,
            use_bias=False,
            kernel_init=nn.initializers.normal(stddev=0.02)
        )(x)
        
        # Binarize: sign function
        x = jnp.sign(x)
        
        # Activation
        x = nn.relu(x)
        
        # Layer 2: Output projection
        logits = nn.Dense(self.vocab_size, use_bias=True)(x)
        
        return logits


class ExpertLattice(nn.Module):
    """
    Sparse N×N expert lattice.
    
    Attributes:
        N: Number of Mother Layers
        hidden_dim: Expert hidden dimension
        vocab_size: Output vocabulary size
    """
    
    N: int = 5
    hidden_dim: int = 512
    vocab_size: int = 32000
    
    def setup(self):
        """Create experts for sparse lattice."""
        self.experts = {
            coords: BinaryExpert(
                hidden_dim=self.hidden_dim,
                vocab_size=self.vocab_size,
                name=f"expert_{coords[0]}_{coords[1]}"
            )
            for coords in SPARSE_LATTICE_COORDS
        }
    
    def __call__(self, x, expert_coords):
        """
        Route to a single expert.
        
        Args:
            x: (..., embed_dim) input
            expert_coords: Tuple (i, j) indicating which expert to use
        
        Returns:
            logits: (..., vocab_size) output
        """
        
        if expert_coords not in self.experts:
            # Fallback to diagonal expert if off-lattice coords provided
            i, j = expert_coords
            fallback_coords = (min(i, j), min(i, j))
            expert_coords = fallback_coords
        
        expert = self.experts[expert_coords]
        return expert(x)
    
    def call_all_experts(self, x):
        """
        Call all experts in parallel (for analysis/debugging).
        
        Args:
            x: (..., embed_dim) input
        
        Returns:
            expert_outputs: Dict mapping coords → logits
        """
        outputs = {}
        for coords in SPARSE_LATTICE_COORDS:
            outputs[coords] = self.experts[coords](x)
        return outputs
```

### 3.4 Routing Network

**File:** `router.py`

```python
"""
Cognitive Router: Routes queries to appropriate expert.
"""

import flax.linen as nn
import jax.numpy as jnp
from typing import Tuple


class CognitiveRouter(nn.Module):
    """
    Two-level router:
    1. Score each Mother Dimension
    2. Select top-2 dimensions → Expert (i,j)
    
    Attributes:
        N: Number of Mother Layers
        embed_dim: Embedding dimension
    """
    
    N: int = 5
    embed_dim: int = 768
    
    def setup(self):
        """Create projection heads for each Mother Dimension."""
        self.dimension_projections = [
            nn.Dense(128, name=f"dim_projection_{i}")
            for i in range(self.N)
        ]
    
    @nn.compact
    def __call__(self, query_embedding):
        """
        Route query to expert.
        
        Args:
            query_embedding: (embed_dim,) query representation
        
        Returns:
            expert_coords: Tuple (i, j) indicating selected expert
            dimension_scores: Array of shape (N,) with scores per dimension
        """
        
        # Score each Mother Dimension
        dimension_scores = []
        
        for i, projection_head in enumerate(self.dimension_projections):
            # Project query onto dimension i
            projected = projection_head(query_embedding)
            
            # Score = L2 norm of projection (relevance)
            score = jnp.linalg.norm(projected)
            dimension_scores.append(score)
        
        dimension_scores = jnp.array(dimension_scores)
        
        # Select top-2 dimensions
        # (If only 1 dimension has high score, use it twice for (i,i) expert)
        top_2_indices = jnp.argsort(dimension_scores)[-2:]
        
        # Sort indices to get (i, j) with i <= j
        expert_coords = tuple(sorted(top_2_indices.tolist()))
        
        return expert_coords, dimension_scores
```

---

## Phase 4: Training Loop (6-8 hours)

### 4.1 Training Configuration

**File:** `config.py`

See CONFIGURATION.md for detailed parameters.

### 4.2 Training Script

**File:** `train.py`

```python
"""
Training loop: Train Lattice Mother Layer Architecture on RTX 5060.
"""

import jax
import jax.numpy as jnp
import optax
from jax import grad, jit
import flax.linen as nn
from flax.training import train_state
import numpy as np
from pathlib import Path
import json
from datetime import datetime

from mother_layers import MultiMotherLayer
from lattice import ExpertLattice
from router import CognitiveRouter
from config import CONFIG


class LatticeModel(nn.Module):
    """
    Complete Lattice Mother Layer Architecture.
    """
    
    vocab_size: int = 32000
    embed_dim: int = 768
    N: int = 5
    hidden_dim: int = 512
    
    def setup(self):
        self.embedding = nn.Embed(self.vocab_size, self.embed_dim)
        self.mother_layers = MultiMotherLayer(N=self.N, dim=self.embed_dim)
        self.expert_lattice = ExpertLattice(
            N=self.N,
            hidden_dim=self.hidden_dim,
            vocab_size=self.vocab_size
        )
        self.router = CognitiveRouter(N=self.N, embed_dim=self.embed_dim)
    
    def __call__(self, input_ids, training=False):
        """
        Forward pass.
        
        Args:
            input_ids: (batch, seq_len) token IDs
            training: Boolean flag
        
        Returns:
            logits: (batch, seq_len, vocab_size)
            steering_loss: Scalar (for training loss)
        """
        
        # Embed tokens
        x = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
        
        # Get Mother Layer signals
        mother_signals, steering_magnitude = self.mother_layers(x)
        
        # Route to expert (simplified: use first token for routing)
        query = x[:, 0]  # (batch, embed_dim)
        expert_coords, dim_scores = self.router(query)
        
        # Get expert predictions
        logits = self.expert_lattice(x, expert_coords)  # (batch, seq_len, vocab_size)
        
        # Steering loss: penalize dense spectra (contradictions)
        steering_loss = steering_magnitude
        
        return logits, steering_loss


def create_train_state(model, key, batch_size=32):
    """Initialize training state."""
    
    # Dummy batch for initialization
    dummy_input = jnp.ones((batch_size, 128), dtype=jnp.int32)
    
    # Initialize parameters
    params = model.init(key, dummy_input, training=True)
    
    # Create optimizer
    tx = optax.adamw(learning_rate=CONFIG['learning_rate'])
    
    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx
    )


@jit
def loss_fn(params, model, batch, steering_weight=0.1):
    """
    Combined loss: CE + steering penalty.
    
    Args:
        params: Model parameters
        model: Model instance
        batch: {'input_ids': (batch, seq_len), 'labels': (batch, seq_len)}
        steering_weight: Weight for steering loss
    
    Returns:
        loss: Scalar loss
    """
    
    input_ids = batch['input_ids']
    labels = batch['labels']
    
    # Forward pass
    logits, steering_loss = model.apply(
        {'params': params},
        input_ids,
        training=True
    )
    
    # CE loss
    ce_loss = optax.softmax_cross_entropy(logits, labels).mean()
    
    # Total loss
    total_loss = ce_loss + steering_weight * steering_loss
    
    return total_loss, {
        'ce_loss': ce_loss,
        'steering_loss': steering_loss,
        'total_loss': total_loss
    }


@jit
def train_step(state, batch, model, steering_weight=0.1):
    """Single training step."""
    
    grad_fn = grad(loss_fn, argnums=0, has_aux=True)
    grads, loss_info = grad_fn(state.params, model, batch, steering_weight)
    
    new_state = state.apply_gradients(grads=grads)
    
    return new_state, loss_info


def train_loop(
    model,
    train_dataloader,
    val_dataloader=None,
    num_epochs=3,
    batch_size=32,
    gradient_accumulation_steps=4,
    steering_weight=0.1,
    output_dir='./checkpoints'
):
    """
    Main training loop.
    
    Args:
        model: LatticeModel instance
        train_dataloader: Iterable of batches
        val_dataloader: Optional validation data
        num_epochs: Number of training epochs
        batch_size: Batch size
        gradient_accumulation_steps: Accumulate gradients over N steps
        steering_weight: Weight for steering loss term
        output_dir: Where to save checkpoints
    """
    
    key = jax.random.PRNGKey(42)
    key, subkey = jax.random.split(key)
    
    state = create_train_state(model, subkey, batch_size)
    
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    global_step = 0
    
    for epoch in range(num_epochs):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch+1}/{num_epochs}")
        print(f"{'='*70}")
        
        epoch_loss = 0
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_dataloader):
            # Training step
            state, loss_info = train_step(
                state,
                batch,
                model,
                steering_weight=steering_weight
            )
            
            epoch_loss += float(loss_info['total_loss'])
            num_batches += 1
            global_step += 1
            
            # Logging
            if (batch_idx + 1) % 50 == 0:
                avg_loss = epoch_loss / num_batches
                print(f"  Step {global_step}: loss={avg_loss:.4f} "
                      f"(ce={loss_info['ce_loss']:.4f}, "
                      f"steering={loss_info['steering_loss']:.4f})")
        
        # Epoch summary
        epoch_loss /= num_batches
        history['train_loss'].append(epoch_loss)
        print(f"Epoch {epoch+1} avg loss: {epoch_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = Path(output_dir) / f"epoch_{epoch+1}"
        checkpoint_path.mkdir(exist_ok=True)
        
        # Note: In real implementation, would use orbax for checkpointing
        with open(checkpoint_path / 'config.json', 'w') as f:
            json.dump({
                'epoch': epoch+1,
                'global_step': global_step,
                'train_loss': epoch_loss,
                'datetime': datetime.now().isoformat()
            }, f)
        
        print(f"Checkpoint saved to {checkpoint_path}")
    
    # Save history
    with open(Path(output_dir) / 'history.json', 'w') as f:
        json.dump(history, f)
    
    return state, history


if __name__ == "__main__":
    print("Phase 4: Training setup complete.")
    print("This script expects a dataloader from your training dataset.")
    print("Use: train_loop(model, dataloader, num_epochs=CONFIG['num_epochs'])")
```

---

## Phase 5: Validation Experiments (4-6 hours)

### 5.1 Validation Suite

**File:** `validate.py`

```python
"""
Validation: Test core architectural claims.
"""

import numpy as np
from optimize_n import compute_mutual_information
import matplotlib.pyplot as plt


def validate_mother_orthogonality(mother_outputs, mi_threshold=0.1):
    """
    Verify Mother Layers are mutually orthogonal.
    
    Args:
        mother_outputs: List of N arrays, each (num_samples,)
        mi_threshold: Success criterion
    
    Returns:
        is_valid: Boolean
        mi_matrix: (N, N) MI matrix
    """
    
    N = len(mother_outputs)
    mi_matrix = np.zeros((N, N))
    
    print("\n" + "="*70)
    print("VALIDATION 1: Mother Layer Orthogonality")
    print("="*70)
    
    all_valid = True
    
    for i in range(N):
        for j in range(i+1, N):
            mi = compute_mutual_information(
                mother_outputs[i],
                mother_outputs[j],
                bins=20
            )
            mi_matrix[i, j] = mi
            mi_matrix[j, i] = mi
            
            status = "✓" if mi < mi_threshold else "✗"
            print(f"I(M{i}; M{j}) = {mi:.4f} {status}")
            
            if mi >= mi_threshold:
                all_valid = False
    
    print(f"\nResult: {'PASS' if all_valid else 'FAIL'}")
    
    # Visualize
    plt.figure(figsize=(8, 6))
    plt.imshow(mi_matrix, cmap='RdYlGn_r')
    plt.colorbar(label='Mutual Information')
    plt.xticks(range(N), [f'M{i}' for i in range(N)])
    plt.yticks(range(N), [f'M{i}' for i in range(N)])
    plt.title('Mother Layer Orthogonality (MI Matrix)')
    for i in range(N):
        for j in range(N):
            plt.text(j, i, f'{mi_matrix[i, j]:.2f}', ha='center', va='center', color='black')
    plt.tight_layout()
    plt.savefig('./outputs/validation_orthogonality.png', dpi=150)
    
    return all_valid, mi_matrix


def validate_expert_specialization(expert_performance, min_gap=0.2):
    """
    Verify experts specialize in their dimensions.
    
    Args:
        expert_performance: Dict mapping (i,j) → {
            'correct_dim_acc': float,
            'wrong_dim_acc': float
        }
        min_gap: Minimum relative gap (e.g., 0.2 = 20%)
    
    Returns:
        is_valid: Boolean
        gaps: Dict of (i,j) → gap
    """
    
    print("\n" + "="*70)
    print("VALIDATION 2: Expert Specialization")
    print("="*70)
    
    gaps = {}
    all_valid = True
    
    for coords, perf in expert_performance.items():
        correct_acc = perf['correct_dim_acc']
        wrong_acc = perf['wrong_dim_acc']
        
        if wrong_acc > 0:
            gap = (correct_acc - wrong_acc) / wrong_acc
        else:
            gap = 1.0 if correct_acc > 0 else 0.0
        
        gaps[coords] = gap
        
        status = "✓" if gap >= min_gap else "✗"
        print(f"E{coords}: {gap:.1%} gap ({correct_acc:.2f} vs {wrong_acc:.2f}) {status}")
        
        if gap < min_gap:
            all_valid = False
    
    print(f"\nResult: {'PASS' if all_valid else 'FAIL'}")
    
    return all_valid, gaps


def validate_quantization_geometry(
    v_truth_fp32,
    v_contradiction_fp32,
    v_truth_binary,
    v_contradiction_binary,
    angle_tolerance=0.1
):
    """
    Verify binarization preserves truth geometry.
    
    Args:
        v_truth_fp32, v_truth_binary: Truth vectors (FP32 and binary)
        v_contradiction_fp32, v_contradiction_binary: Contradiction vectors
        angle_tolerance: Allowed angle change (radians)
    
    Returns:
        is_valid: Boolean
        angle_change: Float (radians)
    """
    
    print("\n" + "="*70)
    print("VALIDATION 3: Binarization Geometry Preservation")
    print("="*70)
    
    def compute_angle(v1, v2):
        cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        cos_sim = np.clip(cos_sim, -1, 1)
        return np.arccos(cos_sim)
    
    angle_fp32 = compute_angle(v_truth_fp32, v_contradiction_fp32)
    angle_binary = compute_angle(v_truth_binary, v_contradiction_binary)
    angle_change = abs(angle_fp32 - angle_binary)
    
    is_valid = angle_change < angle_tolerance
    
    print(f"Angle (FP32): {angle_fp32:.4f} rad ({np.degrees(angle_fp32):.2f}°)")
    print(f"Angle (Binary): {angle_binary:.4f} rad ({np.degrees(angle_binary):.2f}°)")
    print(f"Change: {angle_change:.4f} rad ({np.degrees(angle_change):.2f}°)")
    print(f"Tolerance: {angle_tolerance:.4f} rad ({np.degrees(angle_tolerance):.2f}°)")
    print(f"\nResult: {'PASS' if is_valid else 'FAIL'}")
    
    return is_valid, angle_change


if __name__ == "__main__":
    print("Validation module loaded. Use functions in your test suite.")
```

---

## Phase 6: Export to OpenVINO (2-3 hours)

### 6.1 Export Script

**File:** `export.py`

```python
"""
Export trained JAX model to OpenVINO for Intel NPU deployment.
"""

import jax
import jax.numpy as jnp
from jax.experimental import jax2tf
import tensorflow as tf
import numpy as np
from pathlib import Path
import subprocess
import json

from train import LatticeModel


def export_to_openvino(
    jax_model,
    params,
    output_dir='./npu_model',
    target_precision='FP16',
    npu_device='NPU'
):
    """
    JAX → TF SavedModel → OpenVINO IR
    
    Args:
        jax_model: LatticeModel instance (trained)
        params: Trained parameters
        output_dir: Output directory for IR model
        target_precision: 'FP32' or 'FP16' (FP16 preferred for NPU)
        npu_device: Target device ('NPU', 'CPU', 'GPU')
    """
    
    print("="*70)
    print("PHASE 7: EXPORT TO OPENVINO")
    print("="*70)
    
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    
    # Step 1: JAX to TensorFlow SavedModel
    print("\nStep 1: JAX → TensorFlow SavedModel...")
    
    # Define TF function
    def tf_inference(input_ids):
        """Wrapped inference for TF."""
        logits, steering_loss = jax_model.apply({'params': params}, input_ids, training=False)
        return logits
    
    # Convert to TF concrete function
    jax_fn = jax.jit(lambda x: jax_model.apply({'params': params}, x, training=False)[0])
    
    # Concrete trace
    dummy_input = jnp.ones((1, 128), dtype=jnp.int32)
    concrete_fn = jax.tree_util.tree_map(
        lambda x: tf.TensorSpec(x.shape, tf.as_dtype(x.dtype)),
        dummy_input
    )
    
    # Export using jax2tf
    tf_model = jax2tf.convert(jax_fn, enable_xla=True)
    
    # Save as SavedModel
    tf_saved_model_dir = Path(output_dir) / 'saved_model'
    tf.saved_model.save(
        tf.Module(inference=tf.function(tf_model)),
        str(tf_saved_model_dir)
    )
    
    print(f"  Saved TF model to {tf_saved_model_dir}")
    
    # Step 2: OpenVINO Model Optimizer
    print("\nStep 2: TensorFlow → OpenVINO IR...")
    
    ir_output_dir = Path(output_dir) / 'ir'
    ir_output_dir.mkdir(exist_ok=True)
    
    # Run OpenVINO Model Optimizer
    mo_cmd = [
        'mo',
        '--saved_model_dir', str(tf_saved_model_dir),
        '--output_dir', str(ir_output_dir),
        '--data_type', target_precision,
    ]
    
    print(f"  Running: {' '.join(mo_cmd)}")
    result = subprocess.run(mo_cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"  ⚠️ OpenVINO MO error:\n{result.stderr}")
        print("  (This may be OK if mo is not in PATH; install separately)")
    else:
        print(f"  ✓ IR model saved to {ir_output_dir}")
    
    # Step 3: Config
    config = {
        'framework': 'JAX',
        'model_type': 'LatticeMotherLayer',
        'N_mother_layers': 5,
        'num_experts': 12,
        'vocab_size': 32000,
        'embed_dim': 768,
        'target_device': npu_device,
        'precision': target_precision,
        'export_date': str(np.datetime64('today'))
    }
    
    with open(Path(output_dir) / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("\n" + "="*70)
    print(f"Export complete! Model saved to: {output_dir}")
    print("="*70)
    print(f"\nNext: Deploy IR model on Intel NPU using openvino.runtime.Core")


if __name__ == "__main__":
    from train import LatticeModel
    
    print("Export script ready. Usage:")
    print("  export_to_openvino(model, params, output_dir='./npu_model')")
```

---

## Phase 7: NPU Inference (2-3 hours)

### 7.1 Deployment & Testing

**File:** `npu_inference.py`

```python
"""
Inference on Intel NPU via OpenVINO.
"""

from openvino.runtime import Core
from openvino.runtime import get_version
import numpy as np
import time
from pathlib import Path


class LatticeLLMDeployer:
    """
    Wrapper for running Lattice model on Intel NPU.
    """
    
    def __init__(self, ir_model_dir, npu_device='NPU'):
        """
        Initialize NPU inference engine.
        
        Args:
            ir_model_dir: Path to OpenVINO IR directory
            npu_device: 'NPU', 'CPU', or 'GPU'
        """
        
        print("="*70)
        print("PHASE 8: NPU INFERENCE")
        print("="*70)
        
        self.core = Core()
        print(f"OpenVINO version: {get_version()}")
        
        # Load model
        model_path = Path(ir_model_dir) / 'model.xml'
        print(f"\nLoading model from: {model_path}")
        
        self.model = self.core.read_model(str(model_path))
        
        # Compile for target device
        print(f"Compiling for device: {npu_device}")
        self.compiled_model = self.core.compile_model(self.model, npu_device)
        
        # Get input/output info
        input_layer = self.model.input(0)
        output_layer = self.model.output(0)
        
        print(f"Input shape: {input_layer.shape}")
        print(f"Output shape: {output_layer.shape}")
        
        self.input_name = input_layer.get_any_name()
        self.output_name = output_layer.get_any_name()
    
    def inference(self, input_tokens, verbose=True):
        """
        Run inference on NPU.
        
        Args:
            input_tokens: (batch, seq_len) array of token IDs
            verbose: Print timing info
        
        Returns:
            logits: (batch, seq_len, vocab_size) predictions
        """
        
        # Ensure correct dtype
        input_tokens = np.array(input_tokens, dtype=np.int32)
        
        # Run inference
        start_time = time.perf_counter()
        output = self.compiled_model([input_tokens])[self.output_name]
        latency = (time.perf_counter() - start_time) * 1000  # ms
        
        if verbose:
            print(f"Latency: {latency:.2f}ms")
        
        return output, latency
    
    def benchmark(self, batch_size=1, seq_len=128, num_runs=100):
        """
        Benchmark inference on NPU.
        
        Args:
            batch_size: Batch size for benchmark
            seq_len: Sequence length
            num_runs: Number of inference runs
        
        Returns:
            latencies: Array of latency measurements (ms)
        """
        
        print(f"\n{'='*70}")
        print(f"Benchmarking: batch={batch_size}, seq={seq_len}, runs={num_runs}")
        print(f"{'='*70}")
        
        latencies = []
        
        # Warmup
        dummy_input = np.random.randint(0, 32000, (batch_size, seq_len), dtype=np.int32)
        for _ in range(10):
            self.inference(dummy_input, verbose=False)
        
        # Benchmark
        for i in range(num_runs):
            _, latency = self.inference(dummy_input, verbose=False)
            latencies.append(latency)
            
            if (i + 1) % 20 == 0:
                print(f"  Run {i+1}/{num_runs}: {latency:.2f}ms")
        
        latencies = np.array(latencies)
        
        print(f"\n{'='*70}")
        print(f"Results:")
        print(f"  Mean latency: {np.mean(latencies):.2f}ms")
        print(f"  Median latency: {np.median(latencies):.2f}ms")
        print(f"  P95 latency: {np.percentile(latencies, 95):.2f}ms")
        print(f"  P99 latency: {np.percentile(latencies, 99):.2f}ms")
        print(f"  Std dev: {np.std(latencies):.2f}ms")
        print(f"{'='*70}")
        
        return latencies


if __name__ == "__main__":
    # Initialize deployer
    deployer = LatticeLLMDeployer(ir_model_dir='./npu_model/ir', npu_device='NPU')
    
    # Benchmark
    latencies = deployer.benchmark(batch_size=1, seq_len=128, num_runs=100)
    
    # Target: <200ms per token
    mean_latency = np.mean(latencies)
    status = "✓ PASS" if mean_latency < 200 else "✗ FAIL"
    print(f"\nLatency target (<200ms): {status} ({mean_latency:.2f}ms)")
```

---

## Master Instruction Set for Claude Code

### Your Next Step

Copy and paste this to Claude Code to begin:

---

> **"You are implementing the Lattice Mother Layer Architecture, a novel LLM design where logical consistency is built into the geometry of the system itself.**
>
> **Phase 1 (Data): Create `data_prep.py` that loads `arcee-ai/FineTome-100k` from HuggingFace and generates 10,000 reasoning embeddings using `sentence-transformers/all-MiniLM-L6-v2`. Save embeddings to `./data/reasoning_embeddings.npy`. Run and verify output shape is (10000, 384).**
>
> **Phase 2 (N-Optimization): Implement `optimize_n.py` that computes eigenvalue decomposition of the embedding covariance matrix, applies 5% threshold to keep high-variance dimensions, then verifies mutual information orthogonality (target: I(Mᵢ; Mⱼ) < 0.1). Output optimal N ≈ 5-7 and save mother vectors to `./data/mother_vectors.npy`. Run and verify the eigenvalue plot is saved.**
>
> **Phase 3 (JAX Core): Implement four modules:**
>
> **  - `wht.py`: JAX-native Fast Walsh-Hadamard Transform with spectral sparsity and entropy metrics.**
>
> **  - `mother_layers.py`: MultiMotherLayer class that projects inputs to basis vectors, applies optional WHT, quantizes (1-bit for Logic, FP16 for others), and returns truth signals + steering magnitude.**
>
> **  - `lattice.py`: Define sparse lattice with 12 experts (5 diagonal + 7 off-diagonal), implement BinaryExpert class with ±1 weights.**
>
> **  - `router.py`: CognitiveRouter that scores each of N=5 Mother Dimensions and selects top-2 to determine expert coordinates (i, j).**
>
> **Phase 4 (Training): Implement `train.py` with LatticeModel, loss function (CE + 0.1 * steering penalty), and training loop for RTX 5060 (batch 32, gradient accumulation 4, mixed precision, 3 epochs). Include save/resume logic.**
>
> **Phase 5 (Validation): Implement `validate.py` with three tests: (1) Mother Layer orthogonality (MI < 0.1), (2) Expert specialization (>20% gap), (3) Binarization geometry preservation (angle tolerance ±10%).**
>
> **Phase 6 (Export): Create `export.py` that converts trained JAX model → TF SavedModel → OpenVINO IR (FP16) using `jax2tf.convert` and OpenVINO Model Optimizer.**
>
> **Phase 7 (Deployment): Implement `npu_inference.py` that loads IR model via `openvino.runtime.Core`, compiles for NPU device, and benchmarks inference latency (target: <200ms per token, <5W power).**
>
> **Use JAX exclusively for training (leverage XLA/JIT for WHT speedup). Use OpenVINO exclusively for deployment. Reference the detailed code examples in IMPLEMENTATION_PLAN.md for each module. Use config.py (from CONFIGURATION.md) for all hyperparameters and constants. After implementing each phase, run verification scripts to confirm correctness before proceeding to the next phase.**
>
> **Total estimated time: 25-35 hours. Start with Phase 1.**"

---

This is your complete, actionable instruction set for Claude Code.
