"""
Inference Script for ROUTED SpectralBit Model
==============================================

This script loads the model trained with ACTUAL routing (Mother Layers).

Architecture:
- Trainable Semantic Router (384-dimensional semantic space)
- 32 Physical Experts (vmapped)
- Top-2 Expert Selection per token
- Proper gradient flow through Mother Layers
"""

import os
os.environ["JAX_DISABLE_JIT"] = "1"  # Fast startup for inference

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import checkpoints
import numpy as np
from transformers import AutoTokenizer
from pathlib import Path

# --- CONFIGURATION ---
NUM_MOTHERS = 6
EXPERTS_PER_MOTHER = 64
NUM_PHYSICAL_EXPERTS = 32
TOP_K_EXPERTS = 2
EMBED_DIM = 768
EXPERT_HIDDEN_DIM = 2048
VOCAB_SIZE = 50257
SEQ_LENGTH = 512

# --- ARCHITECTURE (Must match training) ---

class SpectralGate(nn.Module):
    """Dynamic noise filter via FFT"""
    threshold_percentile: float = 0.2

    @nn.compact
    def __call__(self, x):
        x_freq = jnp.fft.rfft(x, axis=-1)
        amplitude = jnp.abs(x_freq)
        noise_floor = jnp.mean(amplitude, axis=-1, keepdims=True)
        threshold = noise_floor * self.threshold_percentile
        mask = nn.sigmoid((amplitude - threshold) * 10.0)
        x_filtered_freq = x_freq * mask
        x_clean = jnp.fft.irfft(x_filtered_freq, n=x.shape[-1], axis=-1)
        return x_clean


class BinaryLinear(nn.Module):
    """1-Bit Linear with STE"""
    features: int

    @nn.compact
    def __call__(self, x):
        w = self.param('kernel', nn.initializers.xavier_uniform(),
                       (x.shape[-1], self.features))
        alpha = jnp.mean(jnp.abs(w), axis=0, keepdims=True)
        w_bin = jnp.sign(w)
        w_bin = jnp.where(w_bin == 0, 1.0, w_bin)
        w_ste = w + jax.lax.stop_gradient(w_bin * alpha - w)
        return jnp.dot(x, w_ste)


class SpectralExpert(nn.Module):
    """Spectral Ternary Expert: FFT Gating + Binary Weights"""
    hidden_dim: int = 2048

    @nn.compact
    def __call__(self, x):
        x = SpectralGate()(x)
        x = BinaryLinear(features=self.hidden_dim)(x)
        x = nn.silu(x)
        x = BinaryLinear(features=x.shape[-1])(x)
        return x


class SemanticRouter(nn.Module):
    """
    Trainable Semantic Prism - Projects tokens onto Mother Layers
    """
    num_mothers: int = 6
    experts_per_mother: int = 64
    embed_dim: int = 768

    @nn.compact
    def __call__(self, x):
        # The learned Mother Layers
        lattice = self.param(
            'mother_layers',
            nn.initializers.orthogonal(),
            (self.num_mothers, self.experts_per_mother, self.embed_dim)
        )

        flat_lattice = lattice.reshape(-1, self.embed_dim)
        router_logits = jnp.dot(x, flat_lattice.T)

        return router_logits


class RoutedSpectralLM(nn.Module):
    """
    Full Language Model WITH ROUTING
    """
    vocab_size: int = VOCAB_SIZE
    seq_length: int = SEQ_LENGTH
    embed_dim: int = EMBED_DIM
    num_mothers: int = NUM_MOTHERS
    experts_per_mother: int = EXPERTS_PER_MOTHER
    num_physical_experts: int = NUM_PHYSICAL_EXPERTS
    top_k: int = TOP_K_EXPERTS
    expert_hidden_dim: int = EXPERT_HIDDEN_DIM

    def setup(self):
        self.embed = nn.Embed(self.vocab_size, self.embed_dim)
        self.pos_embed = self.param('pos_embed',
                                     nn.initializers.normal(stddev=0.02),
                                     (self.seq_length, self.embed_dim))

        # Router with Mother Layers
        self.router = SemanticRouter(
            num_mothers=self.num_mothers,
            experts_per_mother=self.experts_per_mother,
            embed_dim=self.embed_dim
        )

        # Expert Bank (vmapped)
        self.experts = nn.vmap(
            SpectralExpert,
            variable_axes={'params': 0},
            split_rngs={'params': True},
            in_axes=None,
            out_axes=0,
            axis_size=self.num_physical_experts
        )(hidden_dim=self.expert_hidden_dim)

        self.lm_head = BinaryLinear(features=self.vocab_size)

    def __call__(self, input_ids):
        B, S = input_ids.shape

        # Embeddings
        x = self.embed(input_ids)
        x = x + self.pos_embed[:S, :]

        # Routing
        router_logits = self.router(x)  # [B, S, 384]

        # Top-K Expert Selection
        top_k_logits, top_k_indices = jax.lax.top_k(router_logits, self.top_k)
        routing_weights = nn.softmax(top_k_logits, axis=-1)  # [B, S, K]

        # Map to Physical Experts
        physical_indices = top_k_indices % self.num_physical_experts  # [B, S, K]

        # Parallel Expert Execution
        all_expert_outputs = self.experts(x)  # [Num_Experts, B, S, Dim]

        # Select Outputs
        all_expert_outputs = jnp.transpose(all_expert_outputs, (1, 2, 0, 3))
        selected_outputs = jnp.take_along_axis(
            all_expert_outputs,
            physical_indices[..., None],
            axis=2
        )

        # Weighted Sum
        weighted_outputs = selected_outputs * routing_weights[..., None]
        x_routed = jnp.sum(weighted_outputs, axis=2)

        # Language Modeling Head
        logits = self.lm_head(x_routed)

        return logits


# --- GENERATION ---

def generate(prompt, model, params, tokenizer, max_new_tokens=50, temperature=0.8):
    """Generate text with the routed model"""
    print(f"\n{'='*70}")
    print(f"Prompt: '{prompt}'")
    print(f"{'='*70}")

    tokens = tokenizer.encode(prompt)
    input_ids = np.array([tokens])  # [1, len]

    print("\nGeneration: ", end="", flush=True)

    for i in range(max_new_tokens):
        # Forward pass
        logits = model.apply({'params': params}, input_ids)

        # Get next token logits
        next_token_logits = logits[0, -1, :] / temperature

        # Greedy sampling
        next_token = int(np.argmax(next_token_logits))

        # Append
        input_ids = np.concatenate([input_ids, [[next_token]]], axis=1)

        # Decode and print
        word = tokenizer.decode([next_token])
        print(word, end="", flush=True)

        # Stop on EOS
        if next_token == tokenizer.eos_token_id:
            break

    print("\n")
    return tokenizer.decode(input_ids[0])


# --- MAIN ---

def main():
    LATTICE_PATH = str(Path("v5/lattice_basis.npy").absolute())
    CKPT_DIR = str(Path("v5/checkpoints/spectral_lm_routed").absolute())

    print("=" * 70)
    print("ROUTED SPECTRALBIT INFERENCE")
    print("=" * 70)
    print(f"\nArchitecture:")
    print(f"  - Semantic dimensions: {NUM_MOTHERS * EXPERTS_PER_MOTHER}")
    print(f"  - Physical experts: {NUM_PHYSICAL_EXPERTS}")
    print(f"  - Top-K per token: {TOP_K_EXPERTS}")
    print(f"  - Mother layers: TRAINED (not frozen)")
    print(f"\nCheckpoint: {CKPT_DIR}")
    print()

    # Load lattice (for initialization only - actual values come from checkpoint)
    original_lattice = jnp.array(np.load(LATTICE_PATH))
    print(f"✓ Loaded original lattice: {original_lattice.shape}")

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    print(f"✓ Tokenizer ready")

    # Initialize model
    model = RoutedSpectralLM()
    dummy_input = jnp.ones((1, 1), dtype=jnp.int32)
    rng = jax.random.PRNGKey(42)
    variables = model.init(rng, dummy_input)

    print(f"\n✓ Model architecture initialized")

    # Load checkpoint
    print(f"\nRestoring checkpoint from: {CKPT_DIR}")
    try:
        state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=None)
        params = state['params']
        print(f"✓ Checkpoint loaded successfully!")
        print(f"  Model has learned routing via Mother Layers")
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        print(f"  Using randomly initialized weights instead")
        params = variables['params']

    # Test prompts
    prompts = [
        "The future of AI is",
        "Deep learning is",
        "One plus one equals",
        "def fibonacci(n):",
        "The capital of France is",
        "In mathematics, a prime number is",
    ]

    print("\n" + "=" * 70)
    print("INFERENCE TESTS")
    print("=" * 70)

    for prompt in prompts:
        generate(prompt, model, params, tokenizer, max_new_tokens=30)

    print("\n" + "=" * 70)
    print("INFERENCE COMPLETE")
    print("=" * 70)
    print(f"\nThe model now routes tokens through {NUM_PHYSICAL_EXPERTS} experts")
    print(f"based on learned semantic meanings in the Mother Layers.")


if __name__ == "__main__":
    main()
