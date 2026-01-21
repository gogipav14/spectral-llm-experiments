"""
Optimized Trainer for Spectral Weaver V4.1
Target: 8GB VRAM (RTX 5060 / similar)

Features:
- Gradient Accumulation via optax.MultiSteps
- Proper RNG handling for dropout
- Checkpoint saving
- Loss/grad norm logging
"""

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import train_state, checkpoints
import optax
import time
import os
import sys
from functools import partial

# Path setup
sys.path.insert(0, '/home/gogip/Spectral-LLM')

from v4_spectral_weaver.model.weaver_llm import WeaverLLM, count_params
from v3.data_utils import TinyStoriesDataLoader


class TrainState(train_state.TrainState):
    """Extended TrainState with RNG key."""
    rng: jax.Array


def create_train_state(rng, model, learning_rate, accum_steps):
    """Initialize training state."""
    rng, init_rng, dropout_rng = jax.random.split(rng, 3)
    
    # Initialize model
    dummy_input = jnp.ones((1, 128), dtype=jnp.int32)
    params = model.init(init_rng, dummy_input, train=False)['params']
    
    # Optimizer with gradient accumulation
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=learning_rate, weight_decay=0.01),
    )
    optimizer = optax.MultiSteps(optimizer, every_k_schedule=accum_steps)
    
    return TrainState.create(
        apply_fn=model.apply,
        params=params,
        tx=optimizer,
        rng=dropout_rng,
    )


@partial(jax.jit, donate_argnums=(0,))
def train_step(state, batch):
    """Single training step with JIT compilation."""
    rng, dropout_rng = jax.random.split(state.rng)
    
    def loss_fn(params):
        logits = state.apply_fn(
            {'params': params},
            batch['input_ids'],
            train=True,
            rngs={'dropout': dropout_rng}
        )
        # Next token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = batch['input_ids'][:, 1:]
        
        loss = optax.softmax_cross_entropy_with_integer_labels(
            shift_logits, shift_labels
        )
        return jnp.mean(loss)
    
    loss, grads = jax.value_and_grad(loss_fn)(state.params)
    grad_norm = optax.global_norm(grads)
    
    state = state.apply_gradients(grads=grads)
    state = state.replace(rng=rng)
    
    return state, loss, grad_norm


def main():
    print("=" * 60)
    print("Spectral Weaver V4.1 Training")
    print("=" * 60)
    
    # ========================
    # CONFIGURATION
    # ========================
    
    # --- QUICK TEST CONFIG (for verification) ---
    # config = {
    #     'batch_size': 1,
    #     'accum_steps': 4,
    #     'seq_len': 128,
    #     'learning_rate': 3e-4,
    #     'total_steps': 100,
    #     'log_interval': 10,
    #     'save_interval': 100,
    #     'max_examples': 1000,
    # }
    # model = WeaverLLM(num_layers=4, num_heads=4, embed_dim=256, max_len=config['seq_len'])
    
    # --- PRODUCTION CONFIG (124M params, 8GB VRAM) ---
    # Note: First compilation ~5-10 minutes (use_remat=False)
    config = {
        'batch_size': 1,        # Physical batch (low for 8GB VRAM)
        'accum_steps': 32,      # Effective batch = 32
        'seq_len': 512,         # Full context
        'learning_rate': 1e-4,
        'total_steps': 5000,    # Reasonable training run
        'log_interval': 50,
        'save_interval': 500,
        'max_examples': 50000,  # Subset for faster experimentation (set to None for full dataset)
    }
    model = WeaverLLM(max_len=config['seq_len'], use_remat=False)
    
    print(f"Config: {config}")
    print(f"Effective batch size: {config['batch_size'] * config['accum_steps']}")
    
    # Data
    print("\nLoading data...")
    data_loader = TinyStoriesDataLoader(
        batch_size=config['batch_size'],
        seq_length=config['seq_len'],
        split='train',
        max_examples=config['max_examples'],
    )
    
    # Initialize
    print("\nInitializing model...")
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng, model, config['learning_rate'], config['accum_steps'])
    
    print(f"Parameters: {count_params(state.params):,}")
    
    # Checkpoint directory
    ckpt_dir = './v4_spectral_weaver/checkpoints'
    os.makedirs(ckpt_dir, exist_ok=True)
    
    # Training loop
    print("\nStarting training...")
    start_time = time.time()
    
    losses = []
    iterator = data_loader.get_batch_iterator(shuffle=True, use_gpu_cache=False)
    
    for step in range(config['total_steps']):
        try:
            batch = next(iterator)
        except StopIteration:
            # Reset iterator
            iterator = data_loader.get_batch_iterator(shuffle=True, use_gpu_cache=False)
            batch = next(iterator)
        
        state, loss, grad_norm = train_step(state, batch)
        losses.append(float(loss))
        
        if step % config['log_interval'] == 0:
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1) / elapsed if elapsed > 0 else 0
            avg_loss = sum(losses[-100:]) / len(losses[-100:])
            
            print(f"Step {step:5d} | Loss: {loss:.4f} | Avg: {avg_loss:.4f} | "
                  f"GradNorm: {grad_norm:.2f} | {steps_per_sec:.2f} steps/s")
        
        if step > 0 and step % config['save_interval'] == 0:
            checkpoints.save_checkpoint(ckpt_dir, state, step, keep=3)
            print(f"  → Saved checkpoint at step {step}")
    
    # Final save
    checkpoints.save_checkpoint(ckpt_dir, state, config['total_steps'], keep=3)
    
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"Training complete!")
    print(f"Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"Final loss: {losses[-1]:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
