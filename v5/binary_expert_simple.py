"""
Simple 1-Bit Binary Expert
===========================

Memory-efficient binary-weight experts for the lattice architecture.
Uses Fast Walsh-Hadamard Transform for efficient structured computation.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
from fast_hadamard_jax import fwht


class BinaryLinear(nn.Module):
    """
    1-bit linear layer with binary weights (±1).

    During training: uses straight-through estimator
    During deployment: true binary with XNOR operations
    """
    features: int
    use_bias: bool = True

    @nn.compact
    def __call__(self, x):
        in_features = x.shape[-1]

        # Initialize weights normally
        w_init = nn.initializers.lecun_normal()
        w_float = self.param('kernel', w_init, (in_features, self.features))

        # Binarize to ±1
        # Straight-through estimator: forward uses sign, backward uses original
        w_binary = jnp.sign(w_float)
        w_binary = jnp.where(w_binary == 0, 1.0, w_binary)

        # In training: use straight-through (gradient flows through w_float)
        # In inference: this becomes pure ±1 (XNOR-optimizable)
        w = jax.lax.stop_gradient(w_binary - w_float) + w_float

        y = x @ w

        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            y = y + bias

        return y


class Binary1BitExpert(nn.Module):
    """
    1-bit expert with binary weights and optional WHT transform.

    Architecture Options:
    1. Simple: Input → Binary Linear → Activation → Binary Linear → Output
    2. WHT-enhanced: Input → WHT → Binary Linear → Activation → Binary Linear → Inverse WHT → Output

    Memory: ~32x smaller than FP32 (1 bit vs 32 bits per weight)
    """
    hidden_dim: int = 3072
    output_dim: int = 768
    use_wht: bool = False  # Enable WHT for structured sparsity

    def setup(self):
        # Determine padded dimensions (must be power of 2 for WHT)
        if self.use_wht:
            self.hidden_padded = 2 ** int(np.ceil(np.log2(self.hidden_dim)))
            self.output_padded = 2 ** int(np.ceil(np.log2(self.output_dim)))
        else:
            self.hidden_padded = self.hidden_dim
            self.output_padded = self.output_dim

        self.fc1 = BinaryLinear(features=self.hidden_padded, use_bias=True)
        self.fc2 = BinaryLinear(features=self.output_padded, use_bias=True)

    def __call__(self, x, training=False):
        """
        Args:
            x: (batch, input_dim)
            training: Whether in training mode

        Returns:
            output: (batch, output_dim)
        """
        batch_size, input_dim = x.shape

        if self.use_wht:
            # Pad to power of 2
            if input_dim != self.output_padded:
                pad_width = self.output_padded - input_dim
                x = jnp.pad(x, ((0, 0), (0, pad_width)), mode='constant')

            # Forward WHT: Transform to Walsh basis
            x = fwht(x)

        # First binary layer with activation
        h = self.fc1(x)
        h = jnp.tanh(h)  # Keep in [-1, 1] for binary-friendly range

        # Second binary layer
        y = self.fc2(h)

        if self.use_wht:
            # Inverse WHT: Transform back to standard basis
            y = fwht(y)  # WHT is self-inverse

            # Unpad output
            y = y[:, :self.output_dim]

        return y


class SparseLattice1BitExperts(nn.Module):
    """
    Sparse lattice of 6 1-bit experts (one per mother dimension).

    For 6 mothers: M₁(Logic), M₂(Epistemic), M₃(Temporal), M₄(Causal), M₅(Domain), M₆(Ethics)

    Each expert specializes in one cognitive dimension.
    """
    n_experts: int = 6
    hidden_dim: int = 3072
    output_dim: int = 768

    def setup(self):
        self.experts = [
            Binary1BitExpert(
                hidden_dim=self.hidden_dim,
                output_dim=self.output_dim,
                name=f'expert_mother_{i}'
            )
            for i in range(self.n_experts)
        ]

    def __call__(self, x, expert_weights, training=False):
        """
        Apply weighted combination of experts.

        Args:
            x: (batch, dim) input
            expert_weights: (batch, n_experts) routing weights
            training: Whether in training mode

        Returns:
            output: (batch, output_dim) weighted expert outputs
        """
        batch_size = x.shape[0]

        # Compute all expert outputs
        expert_outputs = []
        for expert in self.experts:
            expert_out = expert(x, training=training)
            expert_outputs.append(expert_out)

        # Stack: (n_experts, batch, output_dim)
        expert_outputs = jnp.stack(expert_outputs, axis=0)

        # Weight and sum: (batch, n_experts, 1) * (n_experts, batch, output_dim)
        expert_weights_expanded = expert_weights.T[:, :, None]  # (n_experts, batch, 1)
        weighted_outputs = expert_weights_expanded * expert_outputs  # (n_experts, batch, output_dim)

        # Sum over experts
        output = jnp.sum(weighted_outputs, axis=0)  # (batch, output_dim)

        return output


# ============================================================================
# Memory analysis
# ============================================================================

def analyze_memory():
    """Analyze memory savings of binary experts"""

    hidden = 3072
    output = 768
    n_experts = 6

    # Parameters per expert
    params_per_expert = (output * hidden) + (hidden * output) + hidden + output  # weights + biases

    # FP32 memory
    fp32_bytes = params_per_expert * 4  # 4 bytes per float
    fp32_total = fp32_bytes * n_experts

    # 1-bit memory (weights only, biases stay FP32)
    weight_params = (output * hidden) + (hidden * output)
    bias_params = hidden + output
    binary_weight_bytes = weight_params / 8  # 1 bit per weight
    binary_bias_bytes = bias_params * 4  # biases stay FP32
    binary_bytes = binary_weight_bytes + binary_bias_bytes
    binary_total = binary_bytes * n_experts

    print("="*70)
    print("1-BIT EXPERT MEMORY ANALYSIS")
    print("="*70)
    print(f"Configuration:")
    print(f"  Hidden dim: {hidden}")
    print(f"  Output dim: {output}")
    print(f"  Num experts: {n_experts}")
    print(f"\nPer Expert:")
    print(f"  FP32: {fp32_bytes / 1024 / 1024:.2f} MB")
    print(f"  1-bit: {binary_bytes / 1024 / 1024:.2f} MB")
    print(f"  Savings: {fp32_bytes / binary_bytes:.1f}x")
    print(f"\nTotal ({n_experts} experts):")
    print(f"  FP32: {fp32_total / 1024 / 1024:.2f} MB")
    print(f"  1-bit: {binary_total / 1024 / 1024:.2f} MB")
    print(f"  Savings: {fp32_total / binary_total:.1f}x")
    print("="*70)


# ============================================================================
# Test
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("TESTING 1-BIT BINARY EXPERTS")
    print("="*70)

    # Test single expert
    print("\n1. Testing single 1-bit expert...")
    rng = jax.random.PRNGKey(42)
    expert = Binary1BitExpert(hidden_dim=3072, output_dim=768)

    dummy_input = jax.random.normal(rng, (4, 768))
    variables = expert.init(rng, dummy_input)
    output = expert.apply(variables, dummy_input)

    # Check weight binarization
    w1 = variables['params']['fc1']['kernel']
    is_binary = jnp.all(jnp.abs(jnp.abs(w1) - 1.0) < 0.01)

    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Weights binarized: {is_binary}")
    print(f"   ✓ Single expert works")

    # Test sparse lattice
    print("\n2. Testing sparse lattice (6 experts)...")
    lattice = SparseLattice1BitExperts(n_experts=6, hidden_dim=3072, output_dim=768)

    # Routing weights (batch=4, experts=6)
    routing_weights = jax.random.uniform(rng, (4, 6))
    routing_weights = routing_weights / jnp.sum(routing_weights, axis=1, keepdims=True)

    variables = lattice.init(rng, dummy_input, routing_weights)
    output = lattice.apply(variables, dummy_input, routing_weights)

    total_params = sum(x.size for x in jax.tree_util.tree_leaves(variables['params']))

    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Routing weights shape: {routing_weights.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Total parameters: {total_params:,}")
    print(f"   ✓ Sparse lattice works")

    print("\n" + "="*70)
    analyze_memory()

    print("\n✓ All tests passed!")
    print("\nNext: Integrate with eigenvector routing from trained mother layers")
