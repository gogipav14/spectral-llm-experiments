"""
SpectralBit: Continue Training from Checkpoint
===============================================

Resume training from a saved checkpoint and train for additional epochs.

This script is for when your model has converged for 1 epoch but output
is still incoherent - you need MORE DATA exposure.

Usage:
    python v5/continue_training.py

It will:
1. Load your saved checkpoint from v5/checkpoints/spectral_lm/
2. Continue training for ADDITIONAL_EPOCHS (default: 5 more epochs)
3. Save new checkpoint with updated step count
"""

import os

# --- CRITICAL MEMORY SETTINGS ---
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state, checkpoints
import optax
import numpy as np
from pathlib import Path
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

# --- CONFIGURATION ---
LATTICE_BASIS_PATH = str(Path("v5/lattice_basis.npy").absolute())
CHECKPOINT_DIR = str(Path("v5/checkpoints/spectral_lm").absolute())
NUM_MOTHERS = 6
EXPERTS_PER_MOTHER = 64
TOTAL_EXPERTS = NUM_MOTHERS * EXPERTS_PER_MOTHER
EMBED_DIM = 768
EXPANSION_FACTOR = 2048
VOCAB_SIZE = 50257

# --- MEMORY TUNING ---
SEQ_LENGTH = 512
BATCH_SIZE = 4
TOKENIZATION_CHUNK_SIZE = 2000

# --- TRAINING PARAMETERS ---
LEARNING_RATE = 1e-4  # Lower LR for continued training (was 3e-4)
ADDITIONAL_EPOCHS = 5  # Train for 5 MORE epochs
STEPS_PER_EPOCH = 10000
WARMUP_STEPS = 100  # Short warmup since we're continuing
LOG_INTERVAL = 50

print("=" * 70)
print("SPECTRAL 1-BIT LLM: CONTINUE TRAINING FROM CHECKPOINT")
print("=" * 70)
print(f"\nContinuation Settings:")
print(f"  - Additional epochs: {ADDITIONAL_EPOCHS}")
print(f"  - Steps per epoch: {STEPS_PER_EPOCH}")
print(f"  - Total new steps: {ADDITIONAL_EPOCHS * STEPS_PER_EPOCH:,}")
print(f"  - Learning rate: {LEARNING_RATE} (reduced for stability)")
print(f"\nCheckpoint directory: {CHECKPOINT_DIR}")
print()

# --- ARCHITECTURE (Must match original training) ---

class SpectralGate(nn.Module):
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


@nn.remat
class SpectralExpert(nn.Module):
    hidden_dim: int = 2048

    @nn.compact
    def __call__(self, x):
        x = SpectralGate()(x)
        x = BinaryLinear(features=self.hidden_dim)(x)
        x = nn.silu(x)
        x = BinaryLinear(features=x.shape[-1])(x)
        return x


class SpectralLM(nn.Module):
    lattice_basis: jnp.ndarray
    vocab_size: int = VOCAB_SIZE
    seq_length: int = SEQ_LENGTH
    embed_dim: int = EMBED_DIM
    expansion_factor: int = EXPANSION_FACTOR

    def setup(self):
        self.embed = nn.Embed(self.vocab_size, self.embed_dim)
        self.pos_embed = self.param('pos_embed',
                                     nn.initializers.normal(stddev=0.02),
                                     (self.seq_length, self.embed_dim))
        self.expert = SpectralExpert(hidden_dim=self.expansion_factor)
        self.lm_head = BinaryLinear(features=self.vocab_size)

    def __call__(self, input_ids):
        B, S = input_ids.shape
        x = self.embed(input_ids)
        x = x + self.pos_embed[:S, :]
        x = self.expert(x)
        logits = self.lm_head(x)
        return logits


# --- DATA LOADING ---

def create_data_loader(tokenizer, split='train', max_samples=10000):
    print(f"\nLoading FineTome-100k ({split} split)...")
    dataset = load_dataset("mlabonne/FineTome-100k", split=split, streaming=True)
    dataset = dataset.take(max_samples)
    text_buffer = []

    for example in dataset:
        if 'conversations' in example:
            text = " ".join([turn['value'] for turn in example['conversations']])
        elif 'text' in example:
            text = example['text']
        else:
            continue

        text_buffer.append(text)

        if len(text_buffer) >= TOKENIZATION_CHUNK_SIZE:
            batch_encoded = tokenizer(
                text_buffer,
                max_length=SEQ_LENGTH,
                truncation=True,
                padding='max_length',
                return_tensors='np'
            )

            total_items = len(text_buffer)
            for i in range(0, total_items, BATCH_SIZE):
                input_chunk = batch_encoded['input_ids'][i : i + BATCH_SIZE]
                if len(input_chunk) < BATCH_SIZE:
                    continue

                input_ids = input_chunk[:, :-1]
                target_ids = input_chunk[:, 1:]

                yield {
                    'input_ids': jnp.array(input_ids),
                    'target_ids': jnp.array(target_ids)
                }

            text_buffer = []

    # Process remaining
    if len(text_buffer) >= BATCH_SIZE:
        batch_encoded = tokenizer(
            text_buffer,
            max_length=SEQ_LENGTH,
            truncation=True,
            padding='max_length',
            return_tensors='np'
        )

        for i in range(0, len(text_buffer), BATCH_SIZE):
            input_chunk = batch_encoded['input_ids'][i : i + BATCH_SIZE]
            if len(input_chunk) < BATCH_SIZE:
                continue

            yield {
                'input_ids': jnp.array(input_chunk[:, :-1]),
                'target_ids': jnp.array(input_chunk[:, 1:])
            }


# --- TRAINING ---

def compute_loss(params, batch, apply_fn):
    logits = apply_fn({'params': params}, batch['input_ids'])
    logits_flat = logits.reshape(-1, VOCAB_SIZE)
    targets_flat = batch['target_ids'].reshape(-1)
    log_probs = jax.nn.log_softmax(logits_flat, axis=-1)
    targets_one_hot = jax.nn.one_hot(targets_flat, VOCAB_SIZE)
    loss = -jnp.mean(jnp.sum(targets_one_hot * log_probs, axis=-1))
    perplexity = jnp.exp(loss)
    return loss, perplexity


@jax.jit
def train_step(state, batch):
    def loss_fn(params):
        loss, perplexity = compute_loss(params, batch, state.apply_fn)
        return loss, perplexity

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, perplexity), grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss, perplexity


def main():
    """Continue training from checkpoint"""

    # 1. Load Frozen Prism
    print("\n" + "=" * 70)
    print("INITIALIZATION")
    print("=" * 70)

    lattice_basis = jnp.array(np.load(LATTICE_BASIS_PATH))
    print(f"\n✓ Loaded Frozen Prism: {lattice_basis.shape}")

    # 2. Initialize Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Tokenizer ready (vocab size: {tokenizer.vocab_size})")

    # 3. Initialize Model (same as training)
    model = SpectralLM(lattice_basis=lattice_basis)
    dummy_input = jnp.ones((1, SEQ_LENGTH - 1), dtype=jnp.int32)
    rng = jax.random.PRNGKey(42)
    variables = model.init(rng, dummy_input)

    # 4. Setup Optimizer (IMPORTANT: Must match original for checkpoint loading)
    total_steps = ADDITIONAL_EPOCHS * STEPS_PER_EPOCH
    warmup_schedule = optax.linear_schedule(
        init_value=0.0,
        end_value=LEARNING_RATE,
        transition_steps=WARMUP_STEPS
    )
    cosine_schedule = optax.cosine_decay_schedule(
        init_value=LEARNING_RATE,
        decay_steps=total_steps - WARMUP_STEPS
    )
    schedule = optax.join_schedules(
        schedules=[warmup_schedule, cosine_schedule],
        boundaries=[WARMUP_STEPS]
    )

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adam(schedule)
    )

    # 5. Load Checkpoint
    print("\n" + "=" * 70)
    print("LOADING CHECKPOINT")
    print("=" * 70)

    try:
        # Restore checkpoint
        restored_state = checkpoints.restore_checkpoint(
            ckpt_dir=CHECKPOINT_DIR,
            target=None
        )

        # Create new state with restored params
        state = train_state.TrainState.create(
            apply_fn=model.apply,
            params=restored_state['params'],
            tx=tx
        )

        print(f"\n✓ Checkpoint loaded from: {CHECKPOINT_DIR}")
        print(f"  Resuming training with learned weights")

    except Exception as e:
        print(f"\n❌ Failed to load checkpoint: {e}")
        print("Starting from scratch instead...")
        state = train_state.TrainState.create(
            apply_fn=model.apply,
            params=variables['params'],
            tx=tx
        )

    print(f"\n✓ Optimizer: Adam (LR={LEARNING_RATE})")

    # 6. Train for Additional Epochs
    print("\n" + "=" * 70)
    print("CONTINUED TRAINING")
    print("=" * 70)
    print(f"Training for {ADDITIONAL_EPOCHS} more epochs")
    print(f"Total new steps: {total_steps:,}")
    print()

    global_step = 0

    for epoch in range(ADDITIONAL_EPOCHS):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch + 1}/{ADDITIONAL_EPOCHS}")
        print(f"{'='*70}\n")

        # Create data loader for this epoch
        train_loader = create_data_loader(
            tokenizer,
            split='train',
            max_samples=STEPS_PER_EPOCH * BATCH_SIZE
        )

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", total=STEPS_PER_EPOCH)

        for step, batch in enumerate(pbar):
            state, loss, perplexity = train_step(state, batch)
            global_step += 1

            pbar.set_postfix({
                'loss': f'{float(loss):.4f}',
                'ppl': f'{float(perplexity):.2f}'
            })

            if (step + 1) % LOG_INTERVAL == 0:
                pbar.write(
                    f"Epoch {epoch+1} | Step {step+1:>5}/{STEPS_PER_EPOCH} | "
                    f"Global {global_step:>6} | Loss: {float(loss):.4f} | "
                    f"Perplexity: {float(perplexity):>8.2f}"
                )

            if step >= STEPS_PER_EPOCH - 1:
                break

        # Save checkpoint after each epoch
        print(f"\n{'='*70}")
        print(f"SAVING CHECKPOINT (Epoch {epoch+1})")
        print(f"{'='*70}")

        checkpoints.save_checkpoint(
            ckpt_dir=CHECKPOINT_DIR,
            target=state,
            step=global_step,
            overwrite=True
        )
        print(f"✓ Checkpoint saved (global_step={global_step})")

    # 7. Final Summary
    print("\n" + "=" * 70)
    print("CONTINUED TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nTraining Summary:")
    print(f"  Additional epochs: {ADDITIONAL_EPOCHS}")
    print(f"  Total new steps: {global_step:,}")
    print(f"  Final Loss: {float(loss):.4f}")
    print(f"  Final Perplexity: {float(perplexity):.2f}")
    print(f"\n✅ Model should be more coherent now!")
    print(f"   Try generating text to verify improvement.")
    print("=" * 70)


if __name__ == "__main__":
    main()
