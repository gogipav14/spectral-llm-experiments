"""
Retrain 6-Mother Architecture with Comprehensive WHT Steering Loss
==================================================================

This script retrains the 6-mother model with WHT-based geometric truth detection
applied to ALL mother outputs (not just M₁/Logic).

Key difference from original training:
- Original: Domain-specific steering losses (WHT for M₁, variance for others)
- This version: Comprehensive WHT steering loss for ALL mother projections

This forces all mothers to develop sparse WHT representations, which should
reveal clearer sparsity patterns for optimal expert placement.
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
from datasets import load_from_disk, concatenate_datasets

from steering_loss import compute_steering_loss

# Model configuration
MODEL_CONFIG = {
    'vocab_size': 50257,  # GPT-2 tokenizer
    'embed_dim': 768,
    'N': 6,  # All 6 mother layers
}


class MotherLayerSimple(nn.Module):
    """
    Simplified Mother Layer: just orthogonal projection.
    WHT steering loss is applied globally to all outputs.
    """
    dim: int
    bits: int = 16
    name: str = "mother_layer"

    @nn.compact
    def __call__(self, x):
        # Orthogonal projection
        kernel = self.param(
            'projection_kernel',
            nn.initializers.orthogonal(),
            (self.dim, self.dim)
        )
        projected = jnp.dot(x, kernel)

        # Quantization
        if self.bits == 1:
            projected_quantized = jnp.sign(projected)
        elif self.bits == 4:
            scale = jnp.max(jnp.abs(projected), axis=-1, keepdims=True)
            projected_normalized = projected / (scale + 1e-8)
            projected_quantized = jnp.round(projected_normalized * 7) / 7
        elif self.bits == 8:
            scale = jnp.max(jnp.abs(projected), axis=-1, keepdims=True)
            projected_normalized = projected / (scale + 1e-8)
            projected_quantized = jnp.round(projected_normalized * 127) / 127
        else:
            projected_quantized = projected

        return projected_quantized


class SixMothersWithWHTSteering(nn.Module):
    """
    6-mother architecture with comprehensive WHT steering loss.

    All mothers use the same WHT-based geometric truth detection,
    forcing them to develop sparse spectral representations.
    """
    vocab_size: int = MODEL_CONFIG['vocab_size']
    embed_dim: int = MODEL_CONFIG['embed_dim']
    N: int = MODEL_CONFIG['N']

    @nn.compact
    def __call__(self, x, training=False):
        # 1. Embedding
        embedding_layer = nn.Embed(
            num_embeddings=self.vocab_size,
            features=self.embed_dim,
            name='token_embedding'
        )
        x = embedding_layer(x)  # (batch, seq, embed_dim)

        # 2. All 6 Mother Layers (simplified - no domain-specific steering)
        bits_config = {
            0: 1,   # M₁ (Logic): binary
            1: 8,   # M₂ (Epistemic): FP8
            2: 4,   # M₃ (Temporal): FP4
            3: 4,   # M₄ (Causal): FP4
            4: 1,   # M₅ (Domain): binary
            5: 8,   # M₆ (Ethics): FP8
        }

        mother_projections = []
        for i in range(self.N):
            mother = MotherLayerSimple(
                dim=self.embed_dim,
                bits=bits_config[i],
                name=f'mother_{i}'
            )
            projected = mother(x)
            mother_projections.append(projected)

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
            # Compute WHT steering loss on aggregated mother outputs
            # Flatten (batch, seq, dim) -> (batch*seq, dim) for WHT analysis
            batch_size, seq_len, dim = aggregated.shape
            aggregated_flat = aggregated.reshape(-1, dim)

            # Compute steering loss using WHT spectral density
            steering_loss, density = compute_steering_loss(
                aggregated_flat,
                steering_weight=1.0  # Will be weighted externally
            )

            return logits, steering_loss, density
        else:
            return logits


@jit
def train_step(state, batch, steering_weight=0.1):
    """Single training step with comprehensive WHT steering loss."""

    def loss_fn(params):
        logits, steering_loss, density = state.apply_fn(
            {'params': params}, batch['input_ids'], training=True
        )

        # Cross-entropy loss
        labels_onehot = jax.nn.one_hot(batch['labels'], MODEL_CONFIG['vocab_size'])
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        ce_loss = -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=-1))

        # Total loss with WHT steering term
        total_loss = ce_loss + steering_weight * steering_loss

        metrics = {
            'loss': total_loss,
            'ce_loss': ce_loss,
            'steering_loss': steering_loss,
            'density': density,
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
    epoch_density = 0.0
    num_batches = 0

    for batch_idx, batch in enumerate(dataloader):
        state, metrics = train_step(state, batch, steering_weight)

        epoch_loss += float(metrics['loss'])
        epoch_ce += float(metrics['ce_loss'])
        epoch_steering += float(metrics['steering_loss'])
        epoch_density += float(metrics['density'])
        num_batches += 1

        if batch_idx % 10 == 0:
            print(f"  Batch {batch_idx:3d} | Loss: {metrics['loss']:.4f} | "
                  f"CE: {metrics['ce_loss']:.4f} | "
                  f"Steering: {metrics['steering_loss']:.4f} | "
                  f"Density: {metrics['density']:.4f} | PPL: {metrics['perplexity']:.2f}")

    avg_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
    avg_ce = epoch_ce / num_batches if num_batches > 0 else 0.0
    avg_steering = epoch_steering / num_batches if num_batches > 0 else 0.0
    avg_density = epoch_density / num_batches if num_batches > 0 else 0.0

    return state, {
        'loss': avg_loss,
        'ce_loss': avg_ce,
        'steering_loss': avg_steering,
        'density': avg_density,
        'perplexity': np.exp(avg_ce)
    }


def create_domain_dataloader(batch_size=16, max_length=128, shuffle=True):
    """
    Load all 6 domain-specific datasets and combine them.

    Dataset breakdown:
    - M₁ (Logic): 50,270 samples
    - M₂ (Epistemic): 100,000 samples
    - M₃ (Temporal): 100,000 samples
    - M₄ (Causal): 90,044 samples
    - M₅ (Domain): 68,893 samples
    - M₆ (Ethics): 80,000 samples
    Total: 489,207 samples
    """
    print("\nLoading domain datasets...")

    dataset_paths = [
        'data/preprocessed/M1_logic/dataset_arrow',
        'data/preprocessed/M2_epistemic/dataset_arrow',
        'data/preprocessed/M3_time/dataset_arrow',
        'data/preprocessed/M4_causal/dataset_arrow',
        'data/preprocessed/M5_domain/dataset_arrow',
        'data/preprocessed/M6_ethics/dataset_arrow',
    ]

    all_datasets = []
    for path in dataset_paths:
        try:
            ds = load_from_disk(path)
            all_datasets.append(ds)
            print(f"  ✓ Loaded {Path(path).name}: {len(ds):,} samples")
        except Exception as e:
            print(f"  ✗ Failed to load {path}: {e}")

    # Concatenate all datasets
    combined_dataset = concatenate_datasets(all_datasets)
    print(f"\n✓ Combined dataset: {len(combined_dataset):,} total samples")

    if shuffle:
        combined_dataset = combined_dataset.shuffle(seed=42)
        print("  ✓ Shuffled dataset")

    # Create batches
    def batch_generator():
        for i in range(0, len(combined_dataset), batch_size):
            batch_data = combined_dataset[i:i+batch_size]

            # Convert to JAX arrays
            input_ids = jnp.array(batch_data['input_ids'])
            labels = jnp.array(batch_data['labels'])

            yield {
                'input_ids': input_ids,
                'labels': labels
            }

    return batch_generator, len(combined_dataset) // batch_size


def main():
    print("=" * 70)
    print("RETRAINING 6-MOTHER ARCHITECTURE")
    print("WITH COMPREHENSIVE WHT STEERING LOSS")
    print("=" * 70)

    # Hyperparameters
    learning_rate = 3e-4
    num_epochs = 3
    batch_size = 16
    steering_weight = 0.1  # Weight for WHT steering loss

    print(f"\nConfiguration:")
    print(f"  Model: 6-Mother Architecture (WHT Steering)")
    print(f"  Vocabulary size: {MODEL_CONFIG['vocab_size']:,}")
    print(f"  Embedding dim: {MODEL_CONFIG['embed_dim']}")
    print(f"  Mothers: {MODEL_CONFIG['N']}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Steering weight: {steering_weight}")
    print(f"\nSteering Loss: Comprehensive WHT (geometric truth detection)")
    print(f"  Applied to: ALL mother outputs (not just M₁)")
    print(f"  Goal: Force all mothers to develop sparse WHT representations")

    # Create dataloader
    dataloader_fn, num_batches = create_domain_dataloader(
        batch_size=batch_size,
        shuffle=True
    )

    print(f"\nDataset info:")
    print(f"  Total batches per epoch: {num_batches:,}")

    # Initialize model
    print("\nInitializing model...")
    model = SixMothersWithWHTSteering()
    key = jax.random.PRNGKey(0)

    # Create dummy input for initialization
    dummy_input = jnp.ones((batch_size, 128), dtype=jnp.int32)
    variables = model.init(key, dummy_input, training=False)

    print("✓ Model initialized")

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(variables['params']))
    print(f"  Parameters: {param_count:,}")

    # Create optimizer and training state
    optimizer = optax.adam(learning_rate)
    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=optimizer
    )

    print("✓ Optimizer initialized")

    # Training loop
    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    checkpoint_dir = Path('checkpoints/six_mothers_wht_steering')
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    training_history = []

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 70)

        # Create fresh dataloader for each epoch
        dataloader = dataloader_fn()

        # Train one epoch
        state, metrics = train_epoch(state, dataloader, epoch, steering_weight)

        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Avg Loss: {metrics['loss']:.4f}")
        print(f"  Avg CE Loss: {metrics['ce_loss']:.4f}")
        print(f"  Avg Steering: {metrics['steering_loss']:.4f}")
        print(f"  Avg Spectral Density: {metrics['density']:.4f}")
        print(f"  Perplexity: {metrics['perplexity']:.2f}")

        training_history.append(metrics)

        # Save checkpoint
        checkpoint_path = checkpoint_dir / f"epoch_{epoch+1}.pkl"
        with open(checkpoint_path, 'wb') as f:
            pickle.dump({
                'params': state.params,
                'epoch': epoch + 1,
                'metrics': metrics
            }, f)
        print(f"  ✓ Saved checkpoint: {checkpoint_path}")

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    # Print final metrics
    print("\nTraining History:")
    for i, metrics in enumerate(training_history):
        print(f"  Epoch {i+1}: Loss={metrics['loss']:.4f}, "
              f"Density={metrics['density']:.4f}, PPL={metrics['perplexity']:.2f}")

    # Save final model
    final_path = checkpoint_dir / 'final_model.pkl'
    with open(final_path, 'wb') as f:
        pickle.dump({
            'params': state.params,
            'config': MODEL_CONFIG,
            'training_history': training_history
        }, f)

    print(f"\n✓ Final model saved: {final_path}")
    print("\nNext steps:")
    print("  1. Run: python extract_routing_eigenvectors.py")
    print("     (Use new checkpoint: checkpoints/six_mothers_wht_steering/final_model.pkl)")
    print("  2. Run: python analyze_wht_expert_placement.py")
    print("     (Analyze new eigenvectors in WHT space)")
    print("  3. Compare sparsity patterns with original mothers")


if __name__ == "__main__":
    main()
