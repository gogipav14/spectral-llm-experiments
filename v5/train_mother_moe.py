"""
Train 36-expert (6x6) MoE with Truth-Based Routing
==================================================

Route-directed training where the fixed routing system guides expert specialization.
Domain-priority dataset: 978k domain samples (2x) + 200k diverse samples.
"""

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state, checkpoints
from datasets import load_from_disk
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm

from gpt_mother_moe import GPTMotherMoE, GPTMotherMoEConfig
from steering_loss import compute_steering_loss

# ============================================================================
# Configuration
# ============================================================================

class TrainingConfig:
    # Model
    vocab_size = 50257
    n_embd = 768
    n_layer = 12
    n_head = 12
    n_experts = 6  # 6 mother experts (1-bit each)
    top_k = 2  # Activate top-2 experts per token
    routing_mode = 'soft'  # 'soft' or 'topk'

    # Data
    data_dir = 'data/preprocessed/training_ready_diverse'
    seq_length = 128

    # Training
    batch_size = 32
    num_epochs = 3
    learning_rate = 3e-4
    warmup_steps = 500
    weight_decay = 0.1
    grad_clip = 1.0

    # Steering loss (geometric truth detection via WHT)
    steering_weight = 0.1  # Weight for steering loss vs CE loss
    use_steering_loss = True  # Enable WHT-based contradiction detection

    # Checkpointing
    checkpoint_dir = 'checkpoints/mother_moe_with_steering'  # Separate folder for steering model
    save_every_steps = 1000
    eval_every_steps = 500

# ============================================================================
# Data Loading
# ============================================================================

def load_dataset(config):
    """Load tokenized dataset with diverse data"""
    print("\n" + "="*70)
    print("LOADING DATASET")
    print("="*70)

    train_ds = load_from_disk(f"{config.data_dir}/train")
    val_ds = load_from_disk(f"{config.data_dir}/validation")

    # Load metadata
    with open(f"{config.data_dir}/metadata.json", 'r') as f:
        metadata = json.load(f)

    print(f"✓ Training samples: {len(train_ds):,}")
    print(f"✓ Validation samples: {len(val_ds):,}")
    print(f"✓ Domain weight: {metadata['domain_weight']}x")
    print(f"\nSource distribution:")
    for source, count in metadata['source_distribution'].items():
        pct = (count / metadata['total_samples']) * 100
        print(f"  {source:15s}: {count:>7,} ({pct:>5.1f}%)")

    return train_ds, val_ds, metadata

def data_loader(dataset, batch_size, rng, shuffle=True):
    """Create batches from dataset"""
    num_samples = len(dataset)

    if shuffle:
        indices = jax.random.permutation(rng, num_samples)
        indices = np.array(indices)
    else:
        indices = np.arange(num_samples)

    num_batches = num_samples // batch_size

    for i in range(num_batches):
        batch_indices = indices[i * batch_size:(i + 1) * batch_size]
        batch = dataset.select(batch_indices.tolist())

        input_ids = np.array(batch['input_ids'])
        labels = np.array(batch['labels'])

        yield jnp.array(input_ids), jnp.array(labels)

# ============================================================================
# Training State
# ============================================================================

# Use standard train state (expert usage tracking moved to separate analysis)
TrainState = train_state.TrainState

def create_train_state(rng, config):
    """Initialize model and optimizer"""
    print("\n" + "="*70)
    print("INITIALIZING MODEL")
    print("="*70)

    # Model config
    model_config = GPTMotherMoEConfig(
        vocab_size=config.vocab_size,
        n_embd=config.n_embd,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_experts=config.n_experts,
        expert_hidden_dim=3072,
        routing_mode=config.routing_mode,
        top_k=config.top_k,
        temperature=1.0,
        block_size=config.seq_length,
        dropout=0.1,
    )

    model = GPTMotherMoE(config=model_config)

    # Initialize parameters
    dummy_input = jnp.ones((1, config.seq_length), dtype=jnp.int32)
    variables = model.init(rng, dummy_input)
    params = variables['params']

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"✓ Model: 6-expert Mother-Routed MoE (1-bit)")
    print(f"✓ Routing: Eigenvector-based, mode={config.routing_mode}")
    print(f"✓ Parameters: {param_count:,}")
    print(f"✓ Embedding dim: {config.n_embd}")
    print(f"✓ Layers: {config.n_layer}")
    print(f"✓ Heads: {config.n_head}")

    # Estimate memory
    expert_params_per_layer = 6 * ((768 * 3072) + (3072 * 768))
    expert_params_total = expert_params_per_layer * config.n_layer
    expert_memory_binary = expert_params_total / 8 / 1024 / 1024
    other_params = param_count - expert_params_total
    other_memory = other_params * 4 / 1024 / 1024
    total_memory = expert_memory_binary + other_memory
    print(f"✓ Estimated memory: {total_memory:.0f} MB (fits in 8GB)")

    # Learning rate schedule with warmup
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.learning_rate,
        warmup_steps=config.warmup_steps,
        decay_steps=config.num_epochs * (1119494 // config.batch_size),
        end_value=config.learning_rate * 0.1,
    )

    # Optimizer with weight decay
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=config.weight_decay),
    )

    state = TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
    )

    print(f"✓ Optimizer: AdamW (lr={config.learning_rate}, warmup={config.warmup_steps})")
    print(f"✓ Gradient clipping: {config.grad_clip}")

    return state, model

# ============================================================================
# Training Functions
# ============================================================================

def compute_loss(logits, labels):
    """Cross-entropy loss"""
    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    # Compute loss
    loss = optax.softmax_cross_entropy_with_integer_labels(
        shift_logits, shift_labels
    )

    return jnp.mean(loss)

def create_train_step(config):
    """Create training step function with optional steering loss"""

    if config.use_steering_loss:
        # Training with steering loss (geometric truth detection)
        @jax.jit
        def train_step(state, batch):
            input_ids, labels = batch

            def loss_fn(params):
                # Forward pass with expert outputs
                logits, aux = state.apply_fn(
                    {'params': params},
                    input_ids,
                    training=True,
                    return_expert_outputs=True
                )

                # Standard cross-entropy loss
                ce_loss = compute_loss(logits, labels)

                # Steering loss (WHT-based contradiction detection)
                expert_outputs = aux['expert_outputs']
                steer_loss, density = compute_steering_loss(
                    expert_outputs,
                    steering_weight=config.steering_weight
                )

                # Combined loss
                total_loss = ce_loss + steer_loss

                return total_loss, {'ce_loss': ce_loss, 'steering_loss': steer_loss, 'density': density}

            grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
            (total_loss, aux), grads = grad_fn(state.params)

            # Update parameters
            state = state.apply_gradients(grads=grads)

            return state, total_loss, aux

    else:
        # Standard training without steering loss
        @jax.jit
        def train_step(state, batch):
            input_ids, labels = batch

            def loss_fn(params):
                logits = state.apply_fn(
                    {'params': params},
                    input_ids,
                    training=True
                )
                loss = compute_loss(logits, labels)
                return loss

            grad_fn = jax.value_and_grad(loss_fn)
            loss, grads = grad_fn(state.params)

            # Update parameters
            state = state.apply_gradients(grads=grads)

            return state, loss, None

    return train_step

@jax.jit
def eval_step(state, batch):
    """Evaluation step"""
    input_ids, labels = batch
    logits = state.apply_fn({'params': state.params}, input_ids)
    loss = compute_loss(logits, labels)
    return loss

# ============================================================================
# Expert Usage Monitoring (simplified - logs routing after training)
# ============================================================================

# ============================================================================
# Main Training Loop
# ============================================================================

def train(config):
    """Main training function"""
    print("\n" + "="*70)
    print("TRAINING 6-EXPERT MOTHER-ROUTED MoE")
    if config.use_steering_loss:
        print("WITH WHT STEERING LOSS (Geometric Truth Detection)")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Create checkpoint directory
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    # Initialize RNG
    rng = jax.random.PRNGKey(42)
    rng, init_rng, data_rng = jax.random.split(rng, 3)

    # Load dataset
    train_ds, val_ds, metadata = load_dataset(config)

    # Initialize model
    state, model = create_train_state(init_rng, config)

    # Create train step function
    train_step = create_train_step(config)

    # Training loop
    print("\n" + "="*70)
    print("TRAINING")
    if config.use_steering_loss:
        print(f"Steering weight: {config.steering_weight}")
    print("="*70)

    global_step = 0
    best_val_loss = float('inf')

    for epoch in range(config.num_epochs):
        print(f"\nEpoch {epoch + 1}/{config.num_epochs}")
        print("-" * 70)

        # Training
        data_rng, epoch_rng = jax.random.split(data_rng)
        train_loader = data_loader(train_ds, config.batch_size, epoch_rng, shuffle=True)

        epoch_losses = []
        if config.use_steering_loss:
            ce_losses = []
            steering_losses = []
            densities = []

        for batch in tqdm(train_loader, desc="Training", total=len(train_ds)//config.batch_size):
            if config.use_steering_loss:
                state, loss, aux = train_step(state, batch)
                epoch_losses.append(float(loss))
                ce_losses.append(float(aux['ce_loss']))
                steering_losses.append(float(aux['steering_loss']))
                densities.append(float(aux['density']))
            else:
                state, loss, _ = train_step(state, batch)
                epoch_losses.append(float(loss))
            global_step += 1

            # Evaluation
            if global_step % config.eval_every_steps == 0:
                val_rng, data_rng = jax.random.split(data_rng)
                val_loader = data_loader(val_ds, config.batch_size, val_rng, shuffle=False)

                val_losses = []
                for val_batch in val_loader:
                    val_loss = eval_step(state, val_batch)
                    val_losses.append(float(val_loss))

                val_loss = np.mean(val_losses)
                train_loss = np.mean(epoch_losses[-100:])

                print(f"\nStep {global_step}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

                # Save best model
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    checkpoints.save_checkpoint(
                        config.checkpoint_dir,
                        state,
                        step=global_step,
                        prefix='best_',
                        keep=3,
                    )
                    print(f"✓ Saved best model (val_loss={val_loss:.4f})")

            # Regular checkpoint
            if global_step % config.save_every_steps == 0:
                checkpoints.save_checkpoint(
                    config.checkpoint_dir,
                    state,
                    step=global_step,
                    keep=5,
                )
                print(f"✓ Checkpoint saved @ step {global_step}")

        # Epoch summary
        avg_train_loss = np.mean(epoch_losses)
        if config.use_steering_loss:
            avg_ce = np.mean(ce_losses)
            avg_steer = np.mean(steering_losses)
            avg_density = np.mean(densities)
            print(f"\nEpoch {epoch + 1} complete:")
            print(f"  Total loss: {avg_train_loss:.4f}")
            print(f"  CE loss: {avg_ce:.4f}")
            print(f"  Steering loss: {avg_steer:.4f}")
            print(f"  Avg spectral density: {avg_density:.4f}")
        else:
            print(f"\nEpoch {epoch + 1} complete: avg_train_loss={avg_train_loss:.4f}")

    # Final checkpoint
    checkpoints.save_checkpoint(
        config.checkpoint_dir,
        state,
        step=global_step,
        prefix='final_',
        keep=1,
    )

    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {config.checkpoint_dir}")

if __name__ == '__main__':
    config = TrainingConfig()
    train(config)
