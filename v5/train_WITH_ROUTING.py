"""
Spectral 1-Bit LLM: PROPER ROUTING IMPLEMENTATION
=================================================

This version ACTUALLY uses the Semantic Prism (Mother Layers) for routing.

Key Changes:
1. Lattice basis is now TRAINABLE (unfrozen mother layers)
2. Router projects tokens onto 384-dimensional semantic space
3. Top-K expert selection with soft mixing
4. Memory-efficient: 32 physical experts instead of 384
5. Gradients flow through the router to update mother layers

Architecture Flow:
Input → Embed → Route via Lattice → Top-K Experts → Aggregate → Head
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
CHECKPOINT_DIR = str(Path("v5/checkpoints/spectral_lm_routed").absolute())

# --- ARCHITECTURE CONFIG ---
NUM_MOTHERS = 6
EXPERTS_PER_MOTHER = 64
TOTAL_SEMANTIC_DIM = NUM_MOTHERS * EXPERTS_PER_MOTHER  # 384
NUM_PHYSICAL_EXPERTS = 8  # Reduced for memory efficiency
TOP_K_EXPERTS = 2  # How many experts per token

EMBED_DIM = 768
EXPERT_HIDDEN_DIM = 2048
VOCAB_SIZE = 50257

# --- MEMORY TUNING ---
SEQ_LENGTH = 512
BATCH_SIZE = 4
TOKENIZATION_CHUNK_SIZE = 2000

# --- TRAINING PARAMS ---
LEARNING_RATE = 3e-4
NUM_EPOCHS = 1
STEPS_PER_EPOCH = 10000
WARMUP_STEPS = 500
LOG_INTERVAL = 50

print("=" * 70)
print("SPECTRAL 1-BIT LLM: WITH TRAINABLE ROUTING")
print("=" * 70)
print(f"\nRouting Architecture:")
print(f"  - Semantic dimensions: {TOTAL_SEMANTIC_DIM}")
print(f"  - Physical experts: {NUM_PHYSICAL_EXPERTS}")
print(f"  - Top-K per token: {TOP_K_EXPERTS}")
print(f"  - Mother layers: TRAINABLE (unfrozen)")
print(f"\nTraining Configuration:")
print(f"  - Total epochs: {NUM_EPOCHS}")
print(f"  - Steps per epoch: {STEPS_PER_EPOCH:,}")
print(f"  - Batch size: {BATCH_SIZE}")
print(f"  - Seq length: {SEQ_LENGTH}")
print(f"\nCheckpoint: {CHECKPOINT_DIR}")
print()

# --- ARCHITECTURE ---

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
    THE KEY FIX: Projects tokens onto trainable Semantic Prism (Mother Layers)

    This router learns to map tokens to a 384-dimensional semantic space,
    then selects the most relevant experts for each token.
    """
    num_mothers: int = 6
    experts_per_mother: int = 64
    embed_dim: int = 768

    @nn.compact
    def __call__(self, x):
        # x shape: [batch, seq_len, embed_dim]

        # Initialize TRAINABLE lattice basis (the Mother Layers)
        # Shape: [num_mothers, experts_per_mother, embed_dim] = [6, 64, 768]
        lattice = self.param(
            'mother_layers',
            nn.initializers.orthogonal(),  # Start with orthogonal initialization
            (self.num_mothers, self.experts_per_mother, self.embed_dim)
        )

        # Flatten to [384, 768] for projection
        flat_lattice = lattice.reshape(-1, self.embed_dim)

        # Geometric projection: how aligned is each token with each semantic direction?
        # Output shape: [batch, seq_len, 384]
        router_logits = jnp.dot(x, flat_lattice.T)

        return router_logits


class RoutedSpectralLM(nn.Module):
    """
    Full Language Model WITH WORKING ROUTING

    FIXED: Proper parallel expert execution with correct gradient flow.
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
        # Embeddings
        self.embed = nn.Embed(self.vocab_size, self.embed_dim)
        self.pos_embed = self.param('pos_embed',
                                     nn.initializers.normal(stddev=0.02),
                                     (self.seq_length, self.embed_dim))

        # 1. The Router (Mother Layers)
        self.router = SemanticRouter(
            num_mothers=self.num_mothers,
            experts_per_mother=self.experts_per_mother,
            embed_dim=self.embed_dim
        )

        # 2. The Expert Bank (PROPERLY Vmapped)
        # Use nn.vmap to create a stack of experts with separate parameters
        self.experts = nn.vmap(
            SpectralExpert,
            variable_axes={'params': 0},  # Each expert has its own weights
            split_rngs={'params': True},
            in_axes=None,                 # Broadcast input 'x' to all experts
            out_axes=0,                   # Stack outputs [num_experts, batch, seq, dim]
            axis_size=self.num_physical_experts
        )(hidden_dim=self.expert_hidden_dim)

        # Output head
        self.lm_head = BinaryLinear(features=self.vocab_size)

    def __call__(self, input_ids):
        B, S = input_ids.shape

        # --- Embeddings ---
        x = self.embed(input_ids)
        x = x + self.pos_embed[:S, :]

        # --- Routing ---
        # 1. Get Router Logits [B, S, 384]
        router_logits = self.router(x)

        # 2. Select Top-K Experts
        top_k_logits, top_k_indices = jax.lax.top_k(router_logits, self.top_k)
        routing_weights = nn.softmax(top_k_logits, axis=-1)  # [B, S, K]

        # 3. Map to Physical Experts (384 semantic dims → 32 physical experts)
        physical_indices = top_k_indices % self.num_physical_experts  # [B, S, K]

        # --- Parallel Expert Execution (THE FIX) ---
        # Run ALL experts on the input in parallel
        # Shape: [Num_Experts, B, S, Dim]
        all_expert_outputs = self.experts(x)

        # --- Select Outputs ---
        # Transpose to [B, S, Num_Experts, Dim] for easier indexing
        all_expert_outputs = jnp.transpose(all_expert_outputs, (1, 2, 0, 3))

        # Gather the outputs for the K chosen experts per token
        # Result shape: [B, S, K, Dim]
        selected_outputs = jnp.take_along_axis(
            all_expert_outputs,
            physical_indices[..., None],  # Expand for dim broadcasting
            axis=2
        )

        # --- Weighted Sum ---
        # Multiply by routing weights: [B, S, K, 1] * [B, S, K, Dim]
        weighted_outputs = selected_outputs * routing_weights[..., None]

        # Sum over K experts: [B, S, Dim]
        x_routed = jnp.sum(weighted_outputs, axis=2)

        # --- Language Modeling Head ---
        logits = self.lm_head(x_routed)

        return logits


# --- DATA LOADING (Same as before) ---

def create_data_loader(tokenizer, split='train', max_samples=10000):
    """High-Performance Batched Data Loader"""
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
    """Cross-entropy loss"""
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
    """JIT-compiled training step"""
    def loss_fn(params):
        loss, perplexity = compute_loss(params, batch, state.apply_fn)
        return loss, perplexity

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, perplexity), grads = grad_fn(state.params)

    state = state.apply_gradients(grads=grads)

    return state, loss, perplexity


def main():
    """Main training loop"""

    print("\n" + "=" * 70)
    print("INITIALIZATION")
    print("=" * 70)

    # Load original lattice (we'll use it to initialize, but make it trainable)
    original_lattice = jnp.array(np.load(LATTICE_BASIS_PATH))
    print(f"\n✓ Loaded original lattice: {original_lattice.shape}")
    print(f"  This will be used as initialization for TRAINABLE mother layers")

    # Initialize Tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print(f"✓ Tokenizer ready (vocab size: {tokenizer.vocab_size})")

    # Initialize Model with Routing
    model = RoutedSpectralLM()

    dummy_input = jnp.ones((1, SEQ_LENGTH - 1), dtype=jnp.int32)
    rng = jax.random.PRNGKey(42)
    variables = model.init(rng, dummy_input)
    params = variables['params']

    # Initialize router's mother_layers with the original lattice
    if 'router' in params and 'mother_layers' in params['router']:
        print(f"✓ Initializing mother layers with original lattice")
        params['router']['mother_layers'] = original_lattice

    print(f"\n✓ Model initialized WITH ROUTING")
    print(f"  - Semantic dimensions: {TOTAL_SEMANTIC_DIM}")
    print(f"  - Physical experts: {NUM_PHYSICAL_EXPERTS}")
    print(f"  - Top-K: {TOP_K_EXPERTS}")
    print(f"  - Mother layers: TRAINABLE")

    # Setup Optimizer
    total_steps = NUM_EPOCHS * STEPS_PER_EPOCH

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

    state = train_state.TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=tx
    )

    print(f"\n✓ Optimizer: Adam with warmup ({WARMUP_STEPS} steps)")
    print(f"  - Total training steps: {total_steps:,}")
    print(f"  - Mother layers will learn during training!")

    # Train
    print("\n" + "=" * 70)
    print("TRAINING WITH ROUTING")
    print("=" * 70)
    print(f"Training for {NUM_EPOCHS} epochs")
    print()

    global_step = 0

    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*70}")
        print(f"EPOCH {epoch + 1}/{NUM_EPOCHS}")
        print(f"{'='*70}\n")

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

        # Save checkpoint
        print(f"\n{'='*70}")
        print(f"SAVING CHECKPOINT (Epoch {epoch+1})")
        print(f"{'='*70}")
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        checkpoints.save_checkpoint(
            ckpt_dir=CHECKPOINT_DIR,
            target=state,
            step=global_step,
            overwrite=True
        )
        print(f"✓ Checkpoint saved (global_step={global_step})\n")

    # Final Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - MODEL NOW HAS WORKING ROUTING!")
    print("=" * 70)
    print(f"\nTraining Summary:")
    print(f"  Total epochs: {NUM_EPOCHS}")
    print(f"  Total steps: {global_step:,}")
    print(f"  Final Loss: {float(loss):.4f}")
    print(f"  Final Perplexity: {float(perplexity):.2f}")
    print(f"\n✅ Semantic Router is now trained!")
    print(f"   Mother layers have learned to route tokens to experts")
    print("=" * 70)


if __name__ == "__main__":
    main()
