"""
Stage 1d: Train M₁ (Logic) + M₂ (Temporal) + M₃ (Causal) - WITH Domain-Specific Attention

This version uses the updated mother_layers.py with:
- M₁ (Logic): WHT-based spectral analysis
- M₂ (Temporal): Temporal coherence via sequential variance
- M₃ (Causal): Causal validity via attention entropy

Expected: M₂ and M₃ should now differentiate better than v1 (0.62 similarity → ~0.25)
"""

import jax
import jax.numpy as jnp
from jax import jit, value_and_grad
import flax.linen as nn
from flax.training import train_state
import optax
import numpy as np
from pathlib import Path
import pickle
from dataloader import FineTomeDataLoader

# Model configuration
MODEL_CONFIG = {
    'vocab_size': 50257,
    'embed_dim': 768,
    'N': 3,  # M₁ + M₂ + M₃
}


class ThreeMothersModelV2(nn.Module):
    """
    Model with 3 mother layers WITH domain-specific attention:
    - M₁ (Logic): WHT-based, binary quantization
    - M₂ (Temporal): Sequential variance, FP16
    - M₃ (Causal): Attention entropy, FP16
    """

    vocab_size: int = MODEL_CONFIG['vocab_size']
    embed_dim: int = MODEL_CONFIG['embed_dim']
    N: int = MODEL_CONFIG['N']

    @nn.compact
    def __call__(self, x, training=False):
        from mother_layers import MultiMotherLayer

        # 1. Embedding
        embedding_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name='token_embedding'
        )
        x = embedding_layer(x)  # (batch, seq, embed_dim)

        # 2. Mother Layers with domain-specific attention
        # The layer_type_config is now the default:
        # 0 -> 'logic', 1 -> 'temporal', 2 -> 'causal'
        mother_layers = MultiMotherLayer(
            N=self.N,
            dim=self.embed_dim,
            bits_config={
                0: 1,   # M₁ (Logic): binary
                1: 16,  # M₂ (Temporal): FP16
                2: 16,  # M₃ (Causal): FP16
            },
            # layer_type_config automatically set by defaults:
            # 0: 'logic', 1: 'temporal', 2: 'causal'
            name='mother_layers'
        )

        mother_projections, steering_loss = mother_layers(x)

        # 3. Aggregate mother layer outputs
        mother_stack = jnp.stack(mother_projections, axis=0)  # (N, batch, seq, embed_dim)
        aggregated = jnp.mean(mother_stack, axis=0)  # (batch, seq, embed_dim)

        # 4. Output head
        logits = nn.Dense(
            features=self.vocab_size,
            use_bias=True,
            kernel_init=nn.initializers.normal(stddev=0.02),
            name='output_head'
        )(aggregated)

        if training:
            return logits, steering_loss
        else:
            return logits


@jit
def train_step(state, batch, steering_weight=0.1):
    """Single training step with JIT compilation."""

    def loss_fn(params):
        logits, steering_loss = state.apply_fn(
            {'params': params}, batch['input_ids'], training=True
        )

        # Cross-entropy loss
        labels_onehot = jax.nn.one_hot(batch['labels'], MODEL_CONFIG['vocab_size'])
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        ce_loss = -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=-1))

        # Total loss with steering term
        total_loss = ce_loss + steering_weight * steering_loss

        metrics = {
            'loss': total_loss,
            'ce_loss': ce_loss,
            'steering_loss': steering_loss,
            'perplexity': jnp.exp(ce_loss)
        }

        return total_loss, metrics

    (loss, metrics), grads = value_and_grad(loss_fn, has_aux=True)(state.params)
    new_state = state.apply_gradients(grads=grads)

    return new_state, metrics


def train_epoch(state, dataloader, epoch, steering_weight=0.1):
    """Train for one epoch."""
    epoch_loss = 0.0
    epoch_ce = 0.0
    epoch_steering = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        state, metrics = train_step(state, batch, steering_weight)

        epoch_loss += float(metrics['loss'])
        epoch_ce += float(metrics['ce_loss'])
        epoch_steering += float(metrics['steering_loss'])
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx:3d} | Loss: {metrics['loss']:.4f} | "
                  f"CE: {metrics['ce_loss']:.4f} | "
                  f"Steering: {metrics['steering_loss']:.4f} | PPL: {metrics['perplexity']:.2f}")

    avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
    avg_ce = epoch_ce / num_batches if num_batches > 0 else 0.0
    avg_steering = epoch_steering / num_batches if num_batches > 0 else 0.0

    return state, {
        'loss': avg_loss,
        'ce_loss': avg_ce,
        'steering_loss': avg_steering,
        'perplexity': np.exp(avg_ce)
    }


def create_train_state(rng, model, learning_rate, dummy_input):
    """Initialize training state."""
    print("Initializing model parameters...")
    variables = model.init(rng, dummy_input, training=True)

    # Count parameters
    from jax.tree_util import tree_map, tree_reduce
    import operator
    param_count = tree_reduce(
        operator.add,
        tree_map(lambda x: x.size, variables['params'])
    )
    print(f"  Total parameters: {param_count:,}")
    print(f"  Memory estimate: {param_count * 4 / 1024**2:.1f} MB")

    # Create optimizer
    tx = optax.adamw(learning_rate=learning_rate)

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=tx,
    )


def save_checkpoint(state, epoch):
    """Save checkpoint."""
    checkpoint_dir = Path('./checkpoints/stage1d_three_mothers_v2')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f'epoch_{epoch}.pkl'

    with open(checkpoint_path, 'wb') as f:
        pickle.dump({
            'params': state.params,
            'epoch': epoch,
        }, f)

    print(f"  ✓ Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    print("=" * 70)
    print("STAGE 1d: TRAIN M₁ + M₂ + M₃ WITH DOMAIN-SPECIFIC ATTENTION")
    print("=" * 70)
    print()

    # Config
    batch_size = 32
    epochs = 10
    learning_rate = 3e-4
    steering_weight = 0.1

    # Create dataloader
    print("[1/4] Creating dataloader...")
    dataloader = FineTomeDataLoader(
        dataset_name='mlabonne/guanaco-llama2-1k',
        tokenizer_name='gpt2',
        max_length=128,
        batch_size=batch_size,
    )
    print(f"  ✓ {len(dataloader.dataset)} samples loaded")
    print()

    # Initialize model
    print("[2/4] Initializing Three-Mothers model (V2 with domain-specific attention)...")
    print("  Architecture:")
    print("    - M₁ (Logic): WHT spectral analysis, 1-bit quantization")
    print("    - M₂ (Temporal): Sequential variance attention, FP16")
    print("    - M₃ (Causal): Attention entropy, FP16")
    print("    - Expected: Better differentiation than V1 (M₂ vs M₃ similarity < 0.4)")
    print()

    rng = jax.random.PRNGKey(42)
    model = ThreeMothersModelV2()

    # Dummy input for initialization
    dummy_input = jnp.ones((batch_size, 128), dtype=jnp.int32)

    state = create_train_state(rng, model, learning_rate, dummy_input)
    print("  ✓ Model initialized")
    print()

    # Training loop
    print("[3/4] Training...")
    print(f"  Configuration:")
    print(f"    - N=3 (M₁ + M₂ + M₃)")
    print(f"    - Epochs: {epochs}")
    print(f"    - Batch size: {batch_size}")
    print(f"    - Steering weight: {steering_weight}")
    print(f"  Expected:")
    print(f"    - M₂ (Temporal) and M₃ (Causal) should differentiate better")
    print(f"    - Steering loss pattern should show distinct behaviors")
    print()

    history = {'train_loss': [], 'train_ce': [], 'train_steering': [], 'train_ppl': []}

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 70)

        state, metrics = train_epoch(state, dataloader, epoch, steering_weight)

        history['train_loss'].append(metrics['loss'])
        history['train_ce'].append(metrics['ce_loss'])
        history['train_steering'].append(metrics['steering_loss'])
        history['train_ppl'].append(metrics['perplexity'])

        print(f"\n  Epoch {epoch + 1} Summary:")
        print(f"    Total Loss: {metrics['loss']:.4f}")
        print(f"    CE Loss: {metrics['ce_loss']:.4f}")
        print(f"    Steering Loss: {metrics['steering_loss']:.4f}")
        print(f"    Perplexity: {metrics['perplexity']:.2f}")

        # Save checkpoint every epoch
        save_checkpoint(state, epoch + 1)

    print()
    print("[4/4] Training complete!")
    print("=" * 70)
    print()
    print("✓ M₁ (Logic) + M₂ (Temporal) + M₃ (Causal) trained WITH domain-specific attention")
    print("✓ Next: Analyze differentiation to compare with V1")
    print("✓ Expected: M₂ vs M₃ similarity should be < 0.4 (vs 0.62 in V1)")
