"""
Configuration file for Lattice Mother Layer Architecture.
All hyperparameters, constants, and architecture decisions centralized here.

Reference: 03_CONFIGURATION.md
"""

# ==============================================================================
# Part 1: Architecture Configuration
# ==============================================================================

# Mother Layer Dimensions
N_MOTHER_LAYERS = 5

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

# Sparse lattice definition (12 experts, not full 25)
SPARSE_LATTICE_COORDS = [
    # Diagonal experts (Pure dimensions)
    (1, 1),  # E11: Pure Logic Expert
    (2, 2),  # E22: Pure Temporal Expert
    (3, 3),  # E33: Pure Causal Expert
    (4, 4),  # E44: Pure Domain Expert
    (5, 5),  # E55: Pure Ethical Expert

    # Critical off-diagonal experts (Emergent cognitive modes)
    (1, 2),  # E12: Temporal Logic Expert
    (1, 3),  # E13: Counterfactual Reasoning (logic × causality)
    (2, 3),  # E23: Predictive Modeling (temporal × causal)
    (3, 4),  # E34: Physics Expert (causality × domain)
    (4, 5),  # E45: Domain Ethics Expert
    (1, 5),  # E15: Moral Philosophy Expert
    (2, 5),  # E25: Ethical Evolution Expert (time × ethics)
]

NUM_EXPERTS = len(SPARSE_LATTICE_COORDS)  # 12 experts

# Expert Architecture
EXPERT_CONFIG = {
    'type': 'BinaryExpert',
    'hidden_dim': 512,
    'vocab_size': 50257,  # GPT-2 tokenizer vocab size
    'quantization_bits': 1,  # Binary weights
}

# Model dimensions
MODEL_CONFIG = {
    'vocab_size': 50257,  # Must match GPT-2 tokenizer vocab size
    'embed_dim': 768,
    'hidden_dim': 512,
    'N': N_MOTHER_LAYERS,
    'num_experts': NUM_EXPERTS,
    'router_projection_dim': 128,
}

# ==============================================================================
# Part 2: Training Configuration
# ==============================================================================

# Hardware & Batching
HARDWARE_CONFIG = {
    'gpu': 'RTX 5060',
    'gpu_vram_gb': 8,
    'system_ram_gb': 64,
    'framework': 'JAX',
    'precision': 'bfloat16',  # Native on RTX 50-series

    'batch_size': 8,                      # Micro-batch size (conservative for stability)
    'gradient_accumulation_steps': 4,     # Accumulate 4 micro-batches
    'effective_batch_size': 32,           # 8 × 4 = 32 effective batch

    'max_seq_len': 128,
    'num_workers': 4,
}

# Optimizer & Learning Rate
OPTIMIZER_CONFIG = {
    'type': 'AdamW',
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'beta1': 0.9,
    'beta2': 0.999,
    'eps': 1e-8,

    'lr_schedule': 'cosine_with_warmup',
    'warmup_steps': 500,
    'total_steps': 10000,
    'min_lr': 1e-6,
}

# Loss Function
LOSS_CONFIG = {
    'ce_weight': 1.0,  # Cross-entropy weight
    'steering_weight': 0.1,  # Steering penalty weight

    'steering_loss_type': 'mean_absolute_magnitude',
    # Total loss = CE_loss + 0.1 * steering_loss
}

# Training Epochs
TRAINING_CONFIG = {
    'num_epochs': 3,
    'samples_per_epoch': 100000,
    'total_training_steps': 10000,

    'checkpoint_every_n_steps': 1000,
    'log_every_n_steps': 50,
    'eval_every_n_steps': 500,

    'save_checkpoints': True,
    'checkpoint_dir': './checkpoints',
    'max_checkpoints_to_keep': 5,
}

# ==============================================================================
# Part 3: N-Optimization Configuration
# ==============================================================================

N_OPTIMIZATION_CONFIG = {
    'eigen_threshold': 0.05,  # Keep dimensions with λᵢ/λ_max > 5%
    'mi_threshold': 0.1,  # Orthogonality constraint: I(Mᵢ; Mⱼ) < 0.1

    'N_min': 3,
    'N_max': 10,
    'expected_N': 5,

    'embedding_dim': 384,  # all-MiniLM-L6-v2 dimension
    'max_samples_for_pca': 10000,
    'pca_bins': 20,
}

# ==============================================================================
# Part 4: Data Configuration
# ==============================================================================

DATA_CONFIG = {
    'dataset_name': 'mlabonne/guanaco-llama2-1k',  # Alternative: accessible dataset
    'dataset_split': 'train',
    'max_samples': 1000,

    # For N-optimization (Phase 2)
    'embedding_model': 'all-MiniLM-L6-v2',
    'embedding_samples': 10000,
    'max_text_length': 2000,  # chars ≈ 512 tokens

    # For training (Phase 4)
    'tokenizer': 'gpt2',  # Or custom tokenizer
    'max_token_length': 128,

    'data_dir': './data',
    'cache_dir': './data/cache',
}

# ==============================================================================
# Part 5: Validation Configuration
# ==============================================================================

VALIDATION_CONFIG = {
    # Experiment 1: Mother Layer Orthogonality
    'orthogonality_mi_threshold': 0.1,

    # Experiment 2: Expert Specialization
    'specialization_gap_threshold': 0.2,  # 20% minimum gap

    # Experiment 3: Binarization Geometry Preservation
    'angle_tolerance': 0.1,  # ±10% angle preservation

    # Experiment 4: Truth Vector Universality (optional)
    'cross_domain_correlation_threshold': 0.85,

    'validation_samples': 1000,
    'validation_output_dir': './outputs',
}

# ==============================================================================
# Part 6: Export & Deployment Configuration
# ==============================================================================

EXPORT_CONFIG = {
    # OpenVINO export
    'export_format': 'openvino',
    'target_precision': 'FP16',  # Optimal for NPU
    'target_device': 'NPU',

    'output_dir': './npu_model',
    'saved_model_dir': './npu_model/saved_model',
    'ir_output_dir': './npu_model/ir',

    'enable_xla': True,  # For jax2tf export
}

DEPLOYMENT_CONFIG = {
    'npu_device': 'NPU',
    'fallback_device': 'CPU',

    # Performance targets
    'target_latency_ms': 200,  # <200ms per token
    'target_power_watts': 5,   # <5W

    # Benchmarking
    'warmup_runs': 10,
    'benchmark_runs': 100,
    'benchmark_batch_sizes': [1, 2, 4],
    'benchmark_seq_lengths': [32, 64, 128, 256],
}

# ==============================================================================
# Part 7: WHT Configuration
# ==============================================================================

WHT_CONFIG = {
    'sparsity_threshold': 0.1,  # Threshold for "large" coefficients
    'use_2d_wht': False,  # Use 1D WHT by default
    'auto_pad': True,  # Automatically pad to power of 2
}

# ==============================================================================
# Part 8: Miscellaneous
# ==============================================================================

RANDOM_SEED = 42

LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_to_file': True,
    'log_file': './outputs/training.log',
    'tensorboard_dir': './outputs/tensorboard',
}

# Output directories
OUTPUT_DIRS = {
    'data': './data',
    'outputs': './outputs',
    'checkpoints': './checkpoints',
    'npu_model': './npu_model',
}

# ==============================================================================
# Convenience: Combined CONFIG dict
# ==============================================================================

CONFIG = {
    # Architecture
    'N': N_MOTHER_LAYERS,
    'mother_layers': MOTHER_LAYERS,
    'lattice_coords': SPARSE_LATTICE_COORDS,
    'num_experts': NUM_EXPERTS,

    # Model
    'vocab_size': MODEL_CONFIG['vocab_size'],
    'embed_dim': MODEL_CONFIG['embed_dim'],
    'hidden_dim': MODEL_CONFIG['hidden_dim'],
    'router_projection_dim': MODEL_CONFIG['router_projection_dim'],

    # Training
    'batch_size': HARDWARE_CONFIG['batch_size'],
    'gradient_accumulation_steps': HARDWARE_CONFIG['gradient_accumulation_steps'],
    'effective_batch_size': HARDWARE_CONFIG['effective_batch_size'],
    'max_seq_len': HARDWARE_CONFIG['max_seq_len'],
    'num_epochs': TRAINING_CONFIG['num_epochs'],

    # Optimizer
    'learning_rate': OPTIMIZER_CONFIG['learning_rate'],
    'weight_decay': OPTIMIZER_CONFIG['weight_decay'],
    'warmup_steps': OPTIMIZER_CONFIG['warmup_steps'],
    'total_steps': OPTIMIZER_CONFIG['total_steps'],

    # Loss
    'ce_weight': LOSS_CONFIG['ce_weight'],
    'steering_weight': LOSS_CONFIG['steering_weight'],

    # Data
    'dataset_name': DATA_CONFIG['dataset_name'],
    'tokenizer': DATA_CONFIG['tokenizer'],

    # Paths
    'checkpoint_dir': TRAINING_CONFIG['checkpoint_dir'],
    'data_dir': DATA_CONFIG['data_dir'],

    # Logging
    'log_every_n_steps': TRAINING_CONFIG['log_every_n_steps'],
    'checkpoint_every_n_steps': TRAINING_CONFIG['checkpoint_every_n_steps'],

    # Seed
    'seed': RANDOM_SEED,
}


# ==============================================================================
# Helper functions
# ==============================================================================

def get_bits_config(N=N_MOTHER_LAYERS):
    """Get bits configuration for Mother Layers."""
    return {
        i: MOTHER_LAYERS.get(i+1, {}).get('bits', 16)
        for i in range(N)
    }


def get_wht_config(N=N_MOTHER_LAYERS):
    """Get WHT usage configuration for Mother Layers."""
    return {
        i: MOTHER_LAYERS.get(i+1, {}).get('use_wht', False)
        for i in range(N)
    }


def print_config():
    """Print configuration summary."""
    print("=" * 70)
    print("LATTICE MOTHER LAYER ARCHITECTURE - CONFIGURATION")
    print("=" * 70)
    print(f"\nModel Architecture:")
    print(f"  N Mother Layers: {N_MOTHER_LAYERS}")
    print(f"  Experts: {NUM_EXPERTS}")
    print(f"  Vocab size: {MODEL_CONFIG['vocab_size']}")
    print(f"  Embedding dim: {MODEL_CONFIG['embed_dim']}")
    print(f"  Hidden dim: {MODEL_CONFIG['hidden_dim']}")

    print(f"\nTraining:")
    print(f"  Batch size: {HARDWARE_CONFIG['batch_size']}")
    print(f"  Gradient accumulation: {HARDWARE_CONFIG['gradient_accumulation_steps']}")
    print(f"  Effective batch: {HARDWARE_CONFIG['effective_batch_size']}")
    print(f"  Epochs: {TRAINING_CONFIG['num_epochs']}")
    print(f"  Learning rate: {OPTIMIZER_CONFIG['learning_rate']}")
    print(f"  Steering weight: {LOSS_CONFIG['steering_weight']}")

    print(f"\nHardware:")
    print(f"  GPU: {HARDWARE_CONFIG['gpu']}")
    print(f"  VRAM: {HARDWARE_CONFIG['gpu_vram_gb']} GB")
    print(f"  System RAM: {HARDWARE_CONFIG['system_ram_gb']} GB")
    print(f"  Precision: {HARDWARE_CONFIG['precision']}")

    print(f"\nData:")
    print(f"  Dataset: {DATA_CONFIG['dataset_name']}")
    print(f"  Max samples: {DATA_CONFIG['max_samples']}")
    print(f"  Seq length: {HARDWARE_CONFIG['max_seq_len']}")

    print("=" * 70)


if __name__ == "__main__":
    print_config()

    print("\nMother Layer Configuration:")
    for i in range(1, N_MOTHER_LAYERS + 1):
        layer = MOTHER_LAYERS[i]
        print(f"  M{i} ({layer['name']}): {layer['bits']}-bit, WHT={layer['use_wht']}")

    print(f"\nExpert Lattice Coordinates ({NUM_EXPERTS} experts):")
    for coords in SPARSE_LATTICE_COORDS:
        print(f"  E{coords}")

    print("\n✓ Configuration loaded successfully")
