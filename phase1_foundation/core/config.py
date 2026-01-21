#!/usr/bin/env python3
"""
Configuration for Spectral-LLM-125M

Model architecture specifications for the proof-of-concept Spectral-Native LLM.
Designed to be trainable on RTX 5060 (8GB VRAM) in 2-5 days using JAX/Flax.

Key Innovation: Explicit constraint/signal stream separation where:
- Constraint stream (99% capacity): Binary weights in WHT domain, captures language structure
- Signal stream (1% capacity): FP16 weights in spatial domain, captures specific content

Target Performance:
- Size: ~5.3MB on disk (100x compression vs FP16)
- Training: 2-5 days on RTX 5060 (CUDA/JAX)
- Perplexity: 35-40 on WikiText-2 (acceptable for proof-of-concept)
- Deployment: Optional OpenVINO export for Intel NPU
"""

from dataclasses import dataclass
from typing import List


@dataclass
class SpectralLLMConfig:
    """
    Configuration for Spectral-LLM-125M architecture.

    This configuration implements a dual-stream design:
    - Constraint stream: High-capacity (99%), binary (1-bit), WHT-domain
    - Signal stream: Low-capacity (1%), high-precision (FP16), spatial

    The architecture uses zone-aware precision allocation:
    - Zone 1 (Early layers): Signal-dominant for feature extraction
    - Zone 2 (Middle layers): Constraint-dominant for transformation
    - Zone 3 (Output layers): Signal-dominant for decision output
    """

    # ============================================================================
    # MODEL DIMENSIONS (Scaled for RTX 5060)
    # ============================================================================

    # Overall capacity
    hidden_dim: int = 512           # Down from 2048 (Qwen3-1.7B)
    num_layers: int = 12            # Down from 28 (Qwen3-1.7B)
    vocab_size: int = 50257         # GPT-2 tokenizer actual vocab size

    # Context length
    max_seq_length: int = 512       # Short context for PoC

    # ============================================================================
    # CONSTRAINT/SIGNAL STREAM CONFIGURATION
    # ============================================================================

    # Constraint stream (99% of parameters, binary)
    constraint_dim: int = 512       # Full hidden dimension allocated to constraints
    constraint_dtype: str = "binary"  # 1-bit quantization

    # Signal stream (1% of parameters, FP16)
    signal_dim: int = 5             # Tiny signal subspace
    signal_dtype: str = "fp16"      # High precision
    signal_expansion: int = 4       # Signal FFN expansion ratio

    # ============================================================================
    # ATTENTION CONFIGURATION
    # ============================================================================

    num_heads: int = 8              # Down from 16 (Qwen3-1.7B)
    head_dim: int = 64              # hidden_dim / num_heads = 512 / 8

    # Constraint attention (binary, WHT-domain)
    constraint_attention_heads: int = 8
    constraint_head_dim: int = 64

    # Signal attention (FP16, spatial)
    signal_attention_heads: int = 1  # Minimal attention for signal
    signal_head_dim: int = 5  # signal_dim / signal_attention_heads = 5 / 1

    # ============================================================================
    # FEEDFORWARD NETWORK CONFIGURATION
    # ============================================================================

    # Constraint FFN (binary)
    constraint_ffn_expansion: int = 4  # 512 → 2048 → 512 (in 1-bit!)

    # Signal FFN (FP16)
    signal_ffn_expansion: int = 4      # 5 → 20 → 5 (high precision)

    # ============================================================================
    # ZONE-AWARE PRECISION ALLOCATION
    # ============================================================================

    # Zone 1: Feature Extraction (Early layers)
    # - Critical for foundational features, no downstream correction
    # - Signal stream dominates (30% weight to signal)
    zone_1_layers: List[int] = None  # [0, 1, 2, 3]
    zone_1_signal_weight: float = 0.30

    # Zone 2: Transformation (Middle layers)
    # - Multiple representational paths, redundancy
    # - Constraint stream dominates (5% weight to signal)
    zone_2_layers: List[int] = None  # [4, 5, 6, 7, 8, 9]
    zone_2_signal_weight: float = 0.05

    # Zone 3: Decision Output (Late layers)
    # - Critical for final predictions, no downstream correction
    # - Signal stream dominates (50% weight to signal)
    zone_3_layers: List[int] = None  # [10, 11]
    zone_3_signal_weight: float = 0.50

    def __post_init__(self):
        """Initialize zone layer assignments after dataclass creation."""
        if self.zone_1_layers is None:
            # First 4 layers (33% of model)
            self.zone_1_layers = list(range(0, 4))

        if self.zone_2_layers is None:
            # Middle 6 layers (50% of model)
            self.zone_2_layers = list(range(4, 10))

        if self.zone_3_layers is None:
            # Last 2 layers (17% of model)
            self.zone_3_layers = list(range(10, 12))

        # Validate layer assignments
        assert len(self.zone_1_layers) + len(self.zone_2_layers) + len(self.zone_3_layers) == self.num_layers, \
            f"Zone layers ({len(self.zone_1_layers)} + {len(self.zone_2_layers)} + {len(self.zone_3_layers)}) must sum to num_layers ({self.num_layers})"

    def get_layer_signal_weight(self, layer_idx: int) -> float:
        """
        Get signal stream fusion weight for a specific layer.

        Args:
            layer_idx: Layer index (0-indexed)

        Returns:
            Signal weight (0-1), where 1 = full signal, 0 = full constraint
        """
        if layer_idx in self.zone_1_layers:
            return self.zone_1_signal_weight
        elif layer_idx in self.zone_2_layers:
            return self.zone_2_signal_weight
        elif layer_idx in self.zone_3_layers:
            return self.zone_3_signal_weight
        else:
            raise ValueError(f"Layer {layer_idx} not in any zone")

    # ============================================================================
    # WHT CONFIGURATION
    # ============================================================================

    wht_domain: bool = True         # All constraint ops in WHT domain
    learned_wht_mixing: bool = False  # Use fixed FWHT for PoC (simplicity)
    wht_normalization: str = "divide_n"  # Normalization: divide by n

    # ============================================================================
    # TRAINING CONFIGURATION
    # ============================================================================

    # Fusion gate initialization
    # Start constraint-dominant to encourage separation
    fusion_gate_init: float = 0.01  # Initial signal weight

    # Gradient clipping
    max_grad_norm: float = 1.0

    # Dropout (if needed)
    dropout: float = 0.0  # Disabled for PoC

    # ============================================================================
    # PARAMETER COUNT ESTIMATION
    # ============================================================================

    def estimate_parameters(self) -> dict:
        """
        Estimate parameter count and memory usage.

        Returns:
            dict: Parameter counts and memory estimates
        """
        # Embeddings (constraint stream, binary)
        embedding_params = self.vocab_size * self.constraint_dim  # 32000 * 512 = 16.4M

        # Per-layer parameters
        # Constraint stream (binary)
        constraint_attn_params = 4 * self.constraint_dim ** 2  # Q, K, V, O projections
        constraint_ffn_params = 2 * self.constraint_dim * (self.constraint_dim * self.constraint_ffn_expansion)
        constraint_per_layer = constraint_attn_params + constraint_ffn_params

        # Signal stream (FP16)
        signal_attn_params = 4 * self.signal_dim ** 2
        signal_ffn_params = 2 * self.signal_dim * (self.signal_dim * self.signal_ffn_expansion)
        signal_per_layer = signal_attn_params + signal_ffn_params

        # Total per layer
        total_per_layer = constraint_per_layer + signal_per_layer

        # All layers
        total_layer_params = total_per_layer * self.num_layers

        # Output head (FP16)
        output_params = self.constraint_dim * self.vocab_size  # 512 * 32000 = 16.4M

        # Fusion gates (FP16)
        fusion_params = self.num_layers * self.constraint_dim  # 12 * 512 = 6K

        # Total
        total_params = embedding_params + total_layer_params + output_params + fusion_params

        # Memory estimation (binary = 1/16 of FP16)
        constraint_memory_mb = (embedding_params + constraint_per_layer * self.num_layers) / (8 * 1024 * 1024)  # bits → MB
        signal_memory_mb = (signal_per_layer * self.num_layers + output_params + fusion_params) * 2 / (1024 * 1024)  # FP16 = 2 bytes
        total_memory_mb = constraint_memory_mb + signal_memory_mb

        return {
            "total_parameters": total_params,
            "constraint_parameters": embedding_params + constraint_per_layer * self.num_layers,
            "signal_parameters": signal_per_layer * self.num_layers + output_params + fusion_params,
            "constraint_memory_mb": constraint_memory_mb,
            "signal_memory_mb": signal_memory_mb,
            "total_memory_mb": total_memory_mb,
            "compression_ratio": (total_params * 2) / (total_memory_mb * 1024 * 1024),  # vs FP16
        }

    def print_config_summary(self):
        """Print human-readable configuration summary."""
        params = self.estimate_parameters()

        print("=" * 80)
        print(" SPECTRAL-LLM-125M CONFIGURATION")
        print("=" * 80)
        print(f"\nModel Architecture:")
        print(f"  Hidden Dimension:     {self.hidden_dim}")
        print(f"  Number of Layers:     {self.num_layers}")
        print(f"  Vocabulary Size:      {self.vocab_size:,}")
        print(f"  Max Sequence Length:  {self.max_seq_length}")

        print(f"\nConstraint/Signal Split:")
        print(f"  Constraint Dim:       {self.constraint_dim} (binary, WHT-domain)")
        print(f"  Signal Dim:           {self.signal_dim} (FP16, spatial)")
        print(f"  Signal Expansion:     {self.signal_expansion}x")

        print(f"\nZone Configuration:")
        print(f"  Zone 1 (Feature):     Layers {self.zone_1_layers[0]}-{self.zone_1_layers[-1]} ({len(self.zone_1_layers)} layers, {self.zone_1_signal_weight:.0%} signal)")
        print(f"  Zone 2 (Transform):   Layers {self.zone_2_layers[0]}-{self.zone_2_layers[-1]} ({len(self.zone_2_layers)} layers, {self.zone_2_signal_weight:.0%} signal)")
        print(f"  Zone 3 (Output):      Layers {self.zone_3_layers[0]}-{self.zone_3_layers[-1]} ({len(self.zone_3_layers)} layers, {self.zone_3_signal_weight:.0%} signal)")

        print(f"\nParameter Count:")
        print(f"  Total Parameters:     {params['total_parameters']:,}")
        print(f"  Constraint Params:    {params['constraint_parameters']:,} (binary)")
        print(f"  Signal Params:        {params['signal_parameters']:,} (FP16)")

        print(f"\nMemory Usage:")
        print(f"  Constraint Stream:    {params['constraint_memory_mb']:.2f} MB")
        print(f"  Signal Stream:        {params['signal_memory_mb']:.2f} MB")
        print(f"  Total Model Size:     {params['total_memory_mb']:.2f} MB")
        print(f"  Compression Ratio:    {params['compression_ratio']:.1f}x vs FP16")

        print(f"\nTraining Configuration:")
        print(f"  WHT Domain:           {self.wht_domain}")
        print(f"  Learned WHT Mixing:   {self.learned_wht_mixing}")
        print(f"  Fusion Gate Init:     {self.fusion_gate_init}")
        print(f"  Max Grad Norm:        {self.max_grad_norm}")

        print("=" * 80)


# Default configuration instance
DEFAULT_CONFIG = SpectralLLMConfig()


if __name__ == "__main__":
    # Print configuration summary
    config = SpectralLLMConfig()
    config.print_config_summary()
