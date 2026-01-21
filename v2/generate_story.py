#!/usr/bin/env python3
"""
The Final Test: Does it Speak?

Tests the trained MinimalBinaryLLM by generating stories.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import jax
import jax.numpy as jnp
from transformers import AutoTokenizer

# Import our model
from minimal_binary_llm import MinimalBinaryLLM

# --- Configuration ---
TOKENIZER_ID = "gpt2"  # We used GPT-2 tokenizer
MAX_LEN = 200
TEMPERATURE = 0.8
TOP_K = 40

print("="*80)
print(" MINIMAL BINARY LLM STORYTELLER")
print(" Testing the 71M Parameter Binary Brain")
print("="*80)
print()

# 1. Load Tokenizer
print(f"Loading tokenizer: {TOKENIZER_ID}...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"  ✓ Vocab size: {len(tokenizer)}")
print()

# 2. Recreate Model Structure (must match training config!)
print("Initializing model architecture...")
print("  Model: 71M params (6 layers, 512 hidden dim, 8 heads)")
model = MinimalBinaryLLM(
    vocab_size=len(tokenizer),
    hidden_dim=512,
    num_layers=6,
    num_heads=8,
    max_seq_len=512
)
print("  ✓ Model architecture created")
print()

# 3. Initialize Variables (to get parameter structure)
print("Initializing parameters...")
rng = jax.random.PRNGKey(42)
dummy_input = jnp.zeros((1, 1), dtype=jnp.int32)
variables = model.init(rng, dummy_input, training=False)
print("  ✓ Parameter structure initialized")
print()

# 4. Load Trained Parameters
import pickle
import os

checkpoint_path = "checkpoints/best_checkpoint.pkl"

if os.path.exists(checkpoint_path):
    print(f"Loading checkpoint: {checkpoint_path}...")
    with open(checkpoint_path, 'rb') as f:
        checkpoint = pickle.load(f)

    params = checkpoint['params']
    step = checkpoint['step']
    best_val_loss = checkpoint['best_val_loss']

    print(f"  ✓ Loaded checkpoint from step {step}")
    print(f"  ✓ Best validation loss: {best_val_loss:.4f}")
    print(f"  ✓ Perplexity: {jnp.exp(best_val_loss):.2f}")
    print("✅ Model ready with trained weights!")
else:
    print(f"WARNING: No checkpoint found at {checkpoint_path}")
    print("         Using random initialization.")
    print("         Run train_with_checkpoints.py first!")
    params = variables['params']
    print("✅ Model ready (random weights)")
print()

# --- Generation Function ---
@jax.jit
def generate_step(rng, params, current_seq, temp=1.0):
    """Generate next token."""
    # Forward pass
    logits = model.apply({'params': params}, current_seq, training=False)

    # Get logits of the last token
    next_token_logits = logits[0, -1, :] / temp

    # Top-k filtering
    if TOP_K > 0:
        top_k_logits, top_k_indices = jax.lax.top_k(next_token_logits, TOP_K)
        # Sample from top-k
        next_token_idx = jax.random.categorical(rng, top_k_logits)
        next_token = top_k_indices[next_token_idx]
    else:
        # Sample from all
        next_token = jax.random.categorical(rng, next_token_logits)

    return next_token

def generate(prompt_text, max_len=MAX_LEN):
    """Generate text continuation from prompt."""
    print(f"Prompt: '{prompt_text}'")

    # Tokenize
    input_ids = tokenizer.encode(prompt_text, return_tensors="np")
    current_seq = jnp.array(input_ids)

    print("Generating...", end="", flush=True)

    # Generation loop
    gen_rng = jax.random.PRNGKey(5060)
    for i in range(max_len):
        gen_rng, step_rng = jax.random.split(gen_rng)

        # Generate next token (JIT compiled)
        next_token_id = generate_step(step_rng, params, current_seq, TEMPERATURE)

        # Append to sequence
        current_seq = jnp.concatenate([current_seq, next_token_id.reshape(1, 1)], axis=1)

        # Print progress
        if (i + 1) % 20 == 0:
            print(f" {i+1}", end="", flush=True)

        # Stop if EOS
        if int(next_token_id) == tokenizer.eos_token_id:
            print(" [EOS]")
            break
    else:
        print(" [MAX]")

    # Decode
    output_text = tokenizer.decode(current_seq[0].tolist(), skip_special_tokens=True)
    print("="*80)
    print(output_text)
    print("="*80)
    print()

    return output_text

# --- Run Stories ---
print("="*80)
print(" GENERATING STORIES")
print("="*80)
print()

prompts = [
    "Once upon a time, there was a little dog named Spot.",
    "The princess looked out the window and saw",
    "Timmy found a shiny red ball in the",
    "One day, a big storm came to the forest."
]

print(f"Temperature: {TEMPERATURE}")
print(f"Top-K: {TOP_K}")
print(f"Max length: {MAX_LEN} tokens")
print()

results = []
for i, prompt in enumerate(prompts, 1):
    print(f"\n--- Story {i}/{len(prompts)} ---")
    story = generate(prompt)
    results.append(story)

print()
print("="*80)
print(" GENERATION COMPLETE")
print("="*80)
print()
print("Note: These stories use random weights. To use trained weights:")
print("  1. Add checkpoint saving to train_minimal_tinystories.py")
print("  2. Load checkpoint here using flax.training.checkpoints")
print()
