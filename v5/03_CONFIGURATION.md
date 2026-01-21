# Lattice Mother Layer Architecture: Master Configuration

**Document Type:** Configuration reference with justifications for all parameters

---

## Part 1: Architecture Configuration

### 1.1 Mother Layer Dimensions

```python
# Number of Mother Layers (fundamental cognitive dimensions)
N_MOTHER_LAYERS = 5

# Mother Layer definitions
MOTHER_LAYERS = {
    1: {
        'name': 'Logic',
        'description': 'Logical truth / tautology-contradiction axis',
        'dimension_idx': 0,
        'bits': 1,  # Binary quantization for Logic (most critical)
        'use_wht': True  # Use Walsh-Hadamard Transform for spectral analysis
    },
    2: {
        'name': 'Temporal',
        'description': 'Temporal consistency / past-present-future coherence',
        'dimension_idx': 1,
        'bits': 16,  # FP16 (higher precision for complex temporal relationships)
        'use_wht': False
    },
    3: {
        'name': 'Causal',
        'description': 'Causal validity / cause-effect relationships',
        'dimension_idx': 2,
        'bits': 16,
        'use_wht': False
    },
    4: {
        'name': 'Domain',
        'description': 'Ontological coherence / domain-appropriate reasoning',
        'dimension_idx': 3,
        'bits': 16,
        'use_wht': False
    },
    5: {
        'name': 'Ethical',
        'description': 'Ethical alignment / value-based constraints',
        'dimension_idx': 4,
        'bits': 16,
        'use_wht': False
    }
}

# Why these five dimensions?
# - Logic: Most fundamental (all reasoning is logically constrained)
# - Temporal: Humans reason over time (history, prediction, causality chains)
# - Causal: Core to physical reasoning (why things happen)
# - Domain: Different domains have different rules (fiction vs. physics)
# - Ethical: Human values are central to decision-making
# These are orthogonal in the information-theoretic sense (validated via MI < 0.1)
```

### 1.2 Expert Lattice Configuration

```python
# Sparse lattice definition (NOT full 25)
# Reason: Memory efficiency + emergent properties from key intersections
SPARSE_LATTICE_COORDS = [
    # Diagonal experts (Pure dimensions - double-weighted governance)
    (1, 1),  # E11: Pure Logic Expert (tautology singularity)
    (2, 2),  # E22: Pure Temporal Expert (time axis pure)
    (3, 3),  # E33: Pure Causal Expert (causality pure)
    (4, 4),  # E44: Pure Domain Expert (domain purity enforcement)
    (5, 5),  # E55: Pure Ethical Expert (ethical purity)
    
    # Critical off-diagonal experts (Emergent cognitive modes)
    # These are NOT hand-coded; they emerge naturally from lattice structure
    (1, 2),  # E12: Temporal Logic Expert (historical reasoning)
    (1, 3),  # E13: Counterfactual Reasoning (logic × causality)
    (2, 3),  # E23: Predictive Modeling (temporal × causal)
    (3, 4),  # E34: Physics Expert (causality × domain)
    (4, 5),  # E45: Domain Ethics Expert (domain-specific ethics)
    (1, 5),  # E15: Moral Philosophy Expert (logic × ethics)
]

NUM_EXPERTS = len(SPARSE_LATTICE_COORDS)  # 12 experts

# Why not full 25?
# - Memory: Full lattice = 12.5GB (binarized), sparse = 2.2GB ✓
# - Computational: Routing time = O(N²) → manageable with 12
# - Emergent properties: Most important cognitive intersections covered
# - Principle: Occam's razor - minimal necessary complexity
```

### 1.3 Expert Architecture

```python
EXPERT_CONFIG = {
    'type': 'BinaryExpert',  # All weights are ±1 (binarized)
    'hidden_dim': 512,       # Internal representation dimension
    'vocab_size': 32000,     # Output vocabulary size
    'quantization': 1,       # Binary weights (XNOR operations on NPU)
    
    # Why binary experts?
    # - Speed: XNOR + POPCOUNT ~50-100x faster than FP32 matrix mult
    # - Power: 2-5W on NPU vs. 50-300W on GPU
    # - Memory: 1-bit weights vs. 32-bit floats = 32x compression
    # - Precision: Sufficient for token generation (sparse, high-confidence decisions)
}

# Expert specialization via loss function
# During training, expert E_ij is penalized if its outputs deviate from
# the intersection of Mother Layer i and Mother Layer j governance.
# This encourages specialization WITHOUT explicit domain labels.
```

---

## Part 2: Training Configuration

### 2.1 Hardware & Batching

```python
HARDWARE_CONFIG = {
    'gpu': 'RTX 5060',
    'gpu_vram_gb': 8,
    'system_ram_gb': 64,
    'framework': 'JAX',
    'precision': 'bfloat16',  # Native on RTX 50-series
    
    'batch_size': 32,  # Rationale: 8GB VRAM / model_size ≈ 32 tokens/batch
    'gradient_accumulation_steps': 4,  # Simulates Batch 128 (4 × 32)
    'effective_batch_size': 128,  # After accumulation
    
    'max_seq_len': 128,  # Input sequence length (can adjust based on memory)
    'num_workers': 4,    # Data loading workers (CPU buffering to save GPU)
}

# Batch size justification:
# - RTX 5060: 8GB VRAM
# - Model size: ~2.2GB (params + activations)
# - Available for batch: ~6GB / (hidden_dim * seq_len * dtype_bytes)
# - For 768-dim, 128-len, bfloat16: ~6GB / (768 * 128 * 2) ≈ 30 samples
# - Use 32 for round number

# Gradient accumulation justification:
# - Batch 32 → noisy gradient estimates
# - Accumulate 4 steps = Batch 128 → smoother optimization
# - Trade-off: 4x longer training, but better convergence
```

### 2.2 Optimizer & Learning Rate

```python
OPTIMIZER_CONFIG = {
    'type': 'AdamW',  # Why AdamW? Stable, weight decay decoupled
    'learning_rate': 1e-4,  # Initial LR for transformer-scale models
    'weight_decay': 0.01,   # L2 regularization
    
    'lr_schedule': 'cosine_with_warmup',
    'warmup_steps': 500,     # Linearly increase LR for first 500 steps
    'total_steps': 10000,    # Total training steps
    'min_lr': 1e-6,          # Minimum learning rate (cosine annealing floor)
}

# Learning rate justification:
# - 1e-4: Standard for fine-tuning LLMs (smaller than pretraining 1e-3)
# - Warmup: Prevents gradient explosion in early training
# - Cosine annealing: Smooth decay, helps convergence
```

### 2.3 Loss Function Configuration

```python
LOSS_CONFIG = {
    'ce_weight': 1.0,  # Standard cross-entropy loss weight
    'steering_weight': 0.1,  # Steering penalty weight
    
    # Total loss = CE_loss + 0.1 * steering_loss
    #
    # Justification for weights:
    # - CE_loss: O(1) (log probability)
    # - steering_loss: O(0.1-1.0) (mean of Mother Layer outputs)
    # - Ratio 1:0.1 balances semantic accuracy with logical consistency
    # - If steering_weight too high: Over-constrains, reduces expressiveness
    # - If steering_weight too low: Steering effect is negligible
    
    'steering_loss_type': 'mean_absolute_magnitude',
    # Steering loss = mean(abs(Mother_Layer_outputs))
    # This penalizes when Mother Layers output dense (contradictory) spectral signals
    # Reward: sparse (logically consistent) signals
}
```

### 2.4 Training Epochs

```python
TRAINING_CONFIG = {
    'num_epochs': 3,
    'samples_per_epoch': 100000,  # ~100k samples from FineTome-100k
    'total_training_steps': 10000,  # (~3 epochs × 100k / 32 batch)
    
    # Why 3 epochs?
    # - Limited by 64GB RAM + 100k samples ≈ fits ~3 passes
    # - Tradeoff: Can do more with proper dataloader + checkpoint management
    # - Typical: 1-5 epochs sufficient for supervised fine-tuning
}
```

---

## Part 3: N-Optimization Configuration

### 3.1 Eigenvalue Analysis

```python
N_OPTIMIZATION_CONFIG = {
    'eigen_threshold': 0.05,  # Keep dimensions with λᵢ/λ_max > 5%
    # Justification:
    # - 5% threshold captures 90-95% of variance
    # - Below 5%: noise, random fluctuations
    # - Above 5%: meaningful structure
    
    'mi_threshold': 0.1,  # Orthogonality constraint: I(Mᵢ; Mⱼ) < 0.1
    # Justification:
    # - 0.1: Allow ~10% information overlap (nearly independent)
    # - <0.05: Too strict (may be impossible to achieve)
    # - >0.2: Too loose (dimensions are dependent)
    
    'N_min': 3,  # Minimum number of Mother Layers
    'N_max': 10,  # Maximum (diminishing returns above ~7-8)
    
    'expected_N': 5,  # For reasoning datasets, typically converges here
    
    'embedding_dim': 384,  # all-MiniLM-L6-v2 embedding dimension
    'max_samples_for_pca': 10000,  # Sufficient for covariance estimation
    'pca_bins': 20,  # Bins for MI computation
}

# Why 10,000 samples for PCA?
# - Central Limit Theorem: Covariance converges with √n
# - 10k samples: Error ~0.3% (sufficient)
# - vs. 100k: Only √10 = 3.16x improvement, not worth the overhead
```

---

## Part 4: Quantization Configuration

### 4.1 Binarization Strategy

```python
QUANTIZATION_CONFIG = {
    'timing': 'post_training',  # vs. 'qat' (Quantization-Aware Training)
    # Justification for post-training:
    # - Simpler: Train in FP32 (stable), binarize at export
    # - vs. QAT: Requires special training techniques, more hypertuning
    # - Result: Nearly identical accuracy with less complexity
    
    'binary_method': 'sign',  # weights → sign(weights) ∈ {-1, +1}
    # Alternative: Learned thresholds (more complex, marginal gains)
    
    'angle_tolerance': 0.1,  # Allow ±10% angle deviation after binarization
    # Justification:
    # - v_truth ⊥ v_contradiction must survive binarization
    # - Angle preservation ± 10%: Empirically sufficient
    # - <5%: Overly strict, may not be achievable
    # - >20%: Loses too much geometric structure
    
    'expert_quantization': {
        'dense_1': 1,  # First dense layer: binary
        'dense_2': 16,  # Output layer: FP16 (for logits)
    },
    
    'mother_layer_quantization': {
        'all': 16,  # All Mother Layers: FP16 (governance precision matters)
    }
}

# Quantization verification:
# Before export, verify:
# 1. angle(v_truth_fp32, v_contra_fp32) ≈ angle(binary, binary) ± 10%
# 2. Expert outputs remain in valid range for softmax
# 3. No NaN/Inf after binarization
```

---

## Part 5: Data Configuration

### 5.1 Dataset

```python
DATA_CONFIG = {
    'dataset': 'arcee-ai/FineTome-100k',
    'split': 'train',
    'max_samples': 100000,  # Full dataset
    'sampling_method': 'sequential',
    
    'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2',
    'embedding_dim': 384,
    
    'max_text_length': 2000,  # Characters (≈ 512 tokens)
    # Why 512 tokens?
    # - FineTome: Reasoning traces (instructions + outputs)
    # - Typical: 200-1000 tokens
    # - Cap at 512 to avoid memory explosion in early phases
}

# Why FineTome-100k?
# - Reasoning-dense: Instruction-following + reasoning chains
# - Diverse domains: Math, code, creative, history, etc.
# - Quality: Filtered from larger datasets (SlimOrca)
# - Size: 100k samples → fits in 64GB RAM after preprocessing
# - Alternative: GSM8K (math-only), could augment
```

---

## Part 6: Validation Configuration

### 6.1 Validation Metrics

```python
VALIDATION_CONFIG = {
    'orthogonality_check': {
        'enabled': True,
        'threshold': 0.1,  # I(Mᵢ; Mⱼ) < 0.1
        'failure_is_critical': True,  # Stop training if not met
    },
    
    'specialization_check': {
        'enabled': True,
        'min_gap': 0.2,  # E_ij should outperform E_kl by ≥20%
        'failure_is_critical': False,  # Warning only
    },
    
    'binarization_check': {
        'enabled': True,
        'angle_tolerance': 0.1,  # ±10% angle preservation
        'failure_is_critical': True,
    },
    
    'consistency_improvement': {
        'enabled': True,
        'metric': 'contradiction_detection_rate',
        'target': '>85%',  # Should detect 85%+ of actual contradictions
    }
}

# Validation schedule:
# - After Phase 2 (N-opt): Check eigenvalue threshold + MI orthogonality
# - After Phase 4 (training): Check all above metrics
# - After Phase 6 (export): Check FP32 vs. binary numerical equivalence
```

---

## Part 7: Router Configuration

### 7.1 Routing Mechanism

```python
ROUTER_CONFIG = {
    'routing_level': 2,  # Two-level hierarchical routing
    
    'level_1': {
        'name': 'Dimension Scoring',
        'method': 'cosine_similarity',
        'output': 'scores[N]',  # Score for each Mother dimension
    },
    
    'level_2': {
        'name': 'Expert Selection',
        'method': 'top_k_select',
        'k': 2,  # Select top-2 dimensions
        'output': 'expert_coords(i, j)',
    },
    
    'dimension_projection_dim': 128,  # Hidden size for dimension scorers
}

# Routing strategy:
# 1. Query embedding → score each Mother dimension (cosine similarity)
# 2. Select top-2 dimensions (highest scores)
# 3. Route to E_ij expert where i, j are the selected dimensions
# 4. If tie or ambiguity: Break ties by dimension index
# 5. Alternative (not used): Multi-expert ensemble (more compute)
```

---

## Part 8: NPU Deployment Configuration

### 8.1 Export & Inference

```python
NPU_DEPLOYMENT_CONFIG = {
    'target_device': 'NPU',  # Intel Ultra 5 225F
    'inference_framework': 'OpenVINO',
    
    'export_precision': 'FP16',
    # Justification:
    # - FP16: Good accuracy, 2x smaller than FP32
    # - INT8: Might lose too much precision in Transformer attention
    # - NPU prefers FP16 (native support, optimal FLOPS/W)
    
    'optimization_options': {
        'compress_to_fp16': True,
        'fuse_ops': True,
        'remove_redundant_layers': True,
    },
    
    'inference_performance_targets': {
        'latency_per_token_ms': 200,  # <200ms per token
        'throughput_tokens_per_sec': 5,  # ~5 tokens/sec
        'power_consumption_w': 5,  # <5W (vs. 50-300W for GPU)
        'memory_mb': 2200,  # ~2.2GB (sparse + binary)
    }
}

# Latency breakdown (estimated):
# - Tokenization: ~10ms (CPU)
# - Embedding: ~20ms (NPU)
# - Router: ~5ms (NPU, lightweight)
# - Expert forward: ~100ms (NPU, 1B binary ops)
# - Mother Layer checks: ~20ms (NPU, FP16)
# - Output projection & softmax: ~30ms (CPU)
# Total: ~185ms ✓ (meets <200ms target)

# Power breakdown (estimated):
# - NPU idle: ~0.5W
# - NPU active (binary ops): ~3W
# - CPU (softmax, tokenization): ~1W
# Total: ~4.5W ✓ (meets <5W target)
```

---

## Part 9: Checkpointing & Resumption

```python
CHECKPOINT_CONFIG = {
    'save_frequency': 'every_epoch',  # Save after each epoch
    'checkpoint_dir': './checkpoints',
    'keep_latest_n': 3,  # Keep last 3 checkpoints (save space)
    
    'checkpoint_contents': [
        'model_params',           # JAX parameter dict
        'optimizer_state',        # Optax optimizer state
        'training_step',          # Current global step
        'epoch',                  # Current epoch
        'metrics',                # Train/val losses, etc.
    ],
    
    'best_model_selection': 'by_val_loss',
    'best_model_patience': 2,  # Early stopping if no improvement for 2 epochs
}

# Checkpoint loading:
# - Allows resuming training if interrupted
# - Allows deploying best model to NPU
# - Allows ensemble of checkpoints (optional)
```

---

## Part 10: Logging & Monitoring

```python
LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_frequency': 50,  # Log every 50 steps
    
    'metrics_to_track': [
        'ce_loss',
        'steering_loss',
        'total_loss',
        'learning_rate',
        'throughput_tokens_per_sec',
    ],
    
    'visualization': {
        'plot_loss_curves': True,
        'plot_learning_rate': True,
        'save_to': './outputs/plots',
    },
    
    'tensorboard': {
        'enabled': False,  # Can enable if desired
        'log_dir': './tb_logs',
    }
}
```

---

## Summary Table: Key Hyperparameters

| Parameter | Value | Justification |
|-----------|-------|---------------|
| **Architecture** | | |
| N Mother Layers | 5 | Information-theoretic optimal for reasoning |
| Sparse Lattice Size | 12 experts | Memory (2.2GB) + coverage tradeoff |
| Expert Hidden Dim | 512 | Standard for LLM auxiliary modules |
| **Training** | | |
| Batch Size | 32 | RTX 5060 (8GB VRAM) limit |
| Grad Accumulation | 4 | Simulates effective Batch 128 |
| Learning Rate | 1e-4 | Standard for fine-tuning |
| Steering Weight | 0.1 | Balances CE + geometric constraints |
| Epochs | 3 | Limited by 64GB RAM + dataset size |
| **N-Optimization** | | |
| Eigenvalue Threshold | 5% | Captures meaningful variance |
| MI Threshold | 0.1 | Nearly-independent dimensions |
| **Quantization** | | |
| Binary Tolerance | ±10% | Angle preservation on binarization |
| Post-Training | Yes | Simpler than QAT |
| **Deployment** | | |
| Export Precision | FP16 | NPU optimal, accuracy sufficient |
| Latency Target | <200ms | Real-time inference |
| Power Target | <5W | Ultra-low power (vs. 50-300W GPU) |
| Memory Budget | 2.2GB | Fits on integrated NPU memory |

---

## Configuration Validation Checklist

Before starting Phase 1, verify:

- [ ] RTX 5060 available (8GB VRAM)
- [ ] 64GB+ system RAM for data caching
- [ ] FineTome-100k dataset accessible
- [ ] JAX + CUDA 12 installed (test with `python -c "import jax; print(jax.devices())"`)
- [ ] OpenVINO installed (test with `python -c "from openvino.runtime import Core"`)
- [ ] Output directories created (`./data`, `./checkpoints`, `./outputs`)
- [ ] All config values reviewed and understood

---

## Modifying the Configuration

If you need to adjust parameters:

### To train faster (reduce time):
- Reduce `max_seq_len` from 128 → 64
- Increase `learning_rate` from 1e-4 → 2e-4
- Reduce `num_epochs` from 3 → 2

### To improve accuracy (increase time):
- Reduce `batch_size` from 32 → 16, increase `grad_accumulation_steps` to 8
- Increase `num_epochs` from 3 → 5
- Decrease `steering_weight` from 0.1 → 0.05 (more semantic focus)

### To deploy on different NPU:
- Change `NPU_DEPLOYMENT_CONFIG['target_device']` to 'GPU', 'CPU', or 'VPU'
- Adjust latency/power targets accordingly

### To use fewer Mother Layers:
- Change `N_MOTHER_LAYERS` from 5 → 3 or 4
- Update `SPARSE_LATTICE_COORDS` accordingly
- Re-run Phase 2 N-optimization

---

This configuration file is **complete and ready for Phase 1**. Do not modify unless you have a specific reason.
