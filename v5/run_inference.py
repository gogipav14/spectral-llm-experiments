"""
Phase 5: Inference - Final (Matches Trained Checkpoint)
=======================================================

Fixes the Shape Error by matching the training Sequence Length (512).
Disables JIT for instant startup.
"""

import os
os.environ["JAX_DISABLE_JIT"] = "1" # Prevent compilation hang

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.training import checkpoints
import numpy as np
from transformers import AutoTokenizer
from pathlib import Path

# --- 1. ARCHITECTURE (Must match training EXACTLY) ---

class SpectralGate(nn.Module):
    threshold_percentile: float = 0.2
    @nn.compact
    def __call__(self, x):
        x_freq = jnp.fft.rfft(x, axis=-1)
        amplitude = jnp.abs(x_freq)
        noise_floor = jnp.mean(amplitude, axis=-1, keepdims=True)
        threshold = noise_floor * self.threshold_percentile
        mask = nn.sigmoid((amplitude - threshold) * 10.0)
        return jnp.fft.irfft(x_freq * mask, n=x.shape[-1], axis=-1)

class BinaryLinear(nn.Module):
    features: int
    @nn.compact
    def __call__(self, x):
        w = self.param('kernel', nn.initializers.xavier_uniform(), (x.shape[-1], self.features))
        alpha = jnp.mean(jnp.abs(w), axis=0, keepdims=True)
        w_bin = jnp.where(jnp.sign(w) == 0, 1.0, jnp.sign(w))
        return jnp.dot(x, w_bin * alpha)

class SpectralExpert(nn.Module):
    hidden_dim: int = 2048
    @nn.compact
    def __call__(self, x):
        x = SpectralGate()(x)
        x = BinaryLinear(self.hidden_dim)(x)
        x = nn.silu(x)
        return BinaryLinear(x.shape[-1])(x)

class SpectralLM(nn.Module):
    lattice_basis: jnp.ndarray
    vocab_size: int = 50257
    seq_length: int = 512  # FIXED: Matched to your checkpoint (was 256)
    embed_dim: int = 768
    expansion_factor: int = 2048

    def setup(self):
        self.embed = nn.Embed(self.vocab_size, self.embed_dim)
        self.pos_embed = self.param('pos_embed', nn.initializers.normal(stddev=0.02), (self.seq_length, self.embed_dim))
        self.expert = SpectralExpert(hidden_dim=self.expansion_factor)
        self.lm_head = BinaryLinear(features=self.vocab_size)

    def __call__(self, input_ids):
        B, S = input_ids.shape
        # Dynamic slicing handles inputs shorter than 512 safely
        x = self.embed(input_ids)
        x = x + self.pos_embed[:S, :]
        x = self.expert(x)
        return self.lm_head(x)

# --- 2. GENERATION LOGIC ---

def generate(prompt, model, params, tokenizer, max_new_tokens=30):
    print(f"\nPrompt: '{prompt}'")
    
    tokens = tokenizer.encode(prompt)
    input_ids = np.array([tokens]) # [1, len]
    
    print("Generating: ", end="", flush=True)
    
    for _ in range(max_new_tokens):
        # 1. Forward Pass (Eager Mode)
        logits = model.apply({'params': params}, input_ids)
        
        # 2. Select Token (Greedy)
        next_token_logits = logits[0, -1, :]
        next_token = int(np.argmax(next_token_logits))
        
        # 3. Append
        input_ids = np.concatenate([input_ids, [[next_token]]], axis=1)
        
        # 4. Print
        word = tokenizer.decode([next_token])
        print(word, end="", flush=True)
        
        if next_token == tokenizer.eos_token_id:
            break
            
    print("\n")

# --- 3. MAIN ---

def main():
    LATTICE_PATH = str(Path("v5/lattice_basis.npy").absolute())
    CKPT_DIR = str(Path("v5/checkpoints/spectral_lm").absolute())
    
    print("Initializing final inference...")
    
    lattice_basis = jnp.array(np.load(LATTICE_PATH))
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    model = SpectralLM(lattice_basis=lattice_basis)
    dummy_input = jnp.ones((1, 1), dtype=jnp.int32)
    variables = model.init(jax.random.PRNGKey(0), dummy_input)
    
    print(f"Restoring from {CKPT_DIR}...")
    state = checkpoints.restore_checkpoint(ckpt_dir=CKPT_DIR, target=None)
    params = state['params']
    print("✅ Model loaded.")
    
    prompts = [
        "The future of AI is",
        "Deep learning is",
        "One plus one equals",
    ]
    
    for p in prompts:
        generate(p, model, params, tokenizer)

if __name__ == "__main__":
    main()