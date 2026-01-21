"""
Stage 1e: Train All 6 Mother Layers with Domain-Specific Datasets

This trains the complete 6-mother architecture:
- M₁ (Logic, 1-bit): Verified synthetic logic + real datasets
- M₂ (Epistemic, FP8): Factuality verification datasets
- M₃ (Temporal, FP4): Temporal reasoning datasets
- M₄ (Causal, FP4): Causal reasoning datasets
- M₅ (Domain, 1-bit): Cross-domain knowledge datasets
- M₆ (Ethics, FP8): Moral reasoning datasets

Total: 489,207 preprocessed samples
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
from datasets import load_from_disk

# Model configuration
MODEL_CONFIG = {
    'vocab_size': 50257,  # GPT-2 tokenizer
    'embed_dim': 768,
    'N': 6,  # All 6 mother layers
}


class SixMothersModel(nn.Module):
    """
    Complete 6-mother architecture with domain-specific attention:
    - M₁ (Logic): WHT-based spectral analysis, 1-bit
    - M₂ (Epistemic): Factuality verification, FP8
    - M₃ (Temporal): Temporal coherence, FP4
    - M₄ (Causal): Causal validity, FP4
    - M₅ (Domain): Cross-domain knowledge, 1-bit
    - M₆ (Ethics): Moral reasoning, FP8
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

        # 2. All 6 Mother Layers with domain-specific attention
        mother_layers = MultiMotherLayer(
            N=self.N,
            dim=self.embed_dim,
            bits_config={
                0: 1,   # M₁ (Logic): binary
                1: 8,   # M₂ (Epistemic): FP8
                2: 4,   # M₃ (Temporal): FP4
                3: 4,   # M₄ (Causal): FP4
                4: 1,   # M₅ (Domain): binary
                5: 8,   # M₆ (Ethics): FP8
            },
            # layer_type_config uses defaults:
            # 0: 'logic', 1: 'epistemic', 2: 'temporal',
            # 3: 'causal', 4: 'domain', 5: 'ethical'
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
    from datasets import concatenate_datasets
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
    print("STAGE 1e: TRAINING 6-MOTHER ARCHITECTURE")
    print("=" * 70)

    # Hyperparameters
    learning_rate = 3e-4
    num_epochs = 3
    batch_size = 16
    steering_weight = 0.1

    print(f"\nConfiguration:")
    print(f"  Model: 6-Mother Architecture")
    print(f"  Vocabulary size: {MODEL_CONFIG['vocab_size']:,}")
    print(f"  Embedding dim: {MODEL_CONFIG['embed_dim']}")
    print(f"  Mothers: {MODEL_CONFIG['N']}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Steering weight: {steering_weight}")

    # Create dataloader
    dataloader_fn, num_batches = create_domain_dataloader(
        batch_size=batch_size,
        shuffle=True
    )

    print(f"\nDataset info:")
    print(f"  Total batches per epoch: {num_batches:,}")

    # Initialize model
    print("\nInitializing model...")
    model = SixMothersModel()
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

    checkpoint_dir = Path('checkpoints/stage1e_six_mothers')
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
              f"PPL={metrics['perplexity']:.2f}")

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
    print("  1. Run eigenanalysis: python analyze_six_mothers.py")
    print("  2. Validate orthogonality of mother projections")
    print("  3. Test on held-out domain-specific tasks")


if __name__ == "__main__":
    main()
