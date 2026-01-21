# Spectral Weaver V4.1

A memory-optimized 124M parameter Transformer using 1-bit quantized spectral projections.

## Key Improvements in V4.1

| Issue in V4.0 | Fix in V4.1 |
|---------------|-------------|
| WHT compilation took forever (nested loops) | Vectorized butterfly stages compile in <1s |
| 181M params (33% overhead from padding) | 124M params with SpectralWeaverLayerLite (no padding) |
| OOM on 8GB VRAM | Batch size 1 + gradient accumulation works |
| Shock Ratio always 0 | Van Leer limiter properly implemented |

## Architecture

```
WeaverLLM (124M params)
├── Token Embedding (50257 × 768)
├── Positional Embedding (1024 × 768)
├── 12× WeaverBlock
│   ├── LayerNorm
│   ├── WeaverAttention (standard dense Q/K/V)
│   ├── LayerNorm
│   └── WeaverMLP (SpectralWeaverLayerLite × 2)
├── LayerNorm
└── Output (weight-tied with embedding)
```

## Components

### `core/wht_transform_v4.py`
Vectorized Walsh-Hadamard Transform:
- Compiles in 0.2s (was hanging indefinitely)
- Numerically stable (reconstruction error < 1e-5)
- Energy preserving (ratio = 1.0)

### `core/weaver_layer.py`
Two layer variants:
- **SpectralWeaverLayer**: Full WHT + Binary projection + Van Leer limiter
- **SpectralWeaverLayerLite**: Binary projection only (faster, no padding overhead)

### `model/weaver_llm.py`
124M Transformer with:
- Weight tying (embedding ↔ output)
- Gradient checkpointing (`nn.remat`)
- Fused QKV projection

### `train_v4.py`
Training script with:
- Gradient accumulation (`optax.MultiSteps`)
- Checkpoint saving
- Loss/grad norm logging

## Usage

### Quick Test (verify training works)
```python
# In train_v4.py, uncomment the QUICK TEST CONFIG section
python3 v4_spectral_weaver/train_v4.py
```

### Production Training (8GB VRAM)
```python
# Uses PRODUCTION CONFIG by default
python3 v4_spectral_weaver/train_v4.py
```

## Memory Budget (8GB VRAM)

| Component | Memory |
|-----------|--------|
| Model params (FP32) | ~500MB |
| Optimizer state (AdamW) | ~1GB |
| Activations (batch=1, seq=512) | ~2GB |
| Gradient accumulation | ~500MB |
| **Total** | **~4GB** |

With `nn.remat` on WeaverBlock, peak memory stays under 6GB.

## Performance

On RTX 3060 12GB (similar to RTX 5060 8GB):
- Init: ~7s (first-time compilation)
- Training: ~1.5 steps/sec (batch=1, accum=32)
- Time to 10k steps: ~2 hours

## Known Limitations

1. **Long initial compilation**: First train step takes ~30s due to JIT compilation of the full backward pass.
2. **No mixed precision**: Currently FP32 only. BF16 would reduce memory by 50%.
3. **Van Leer not triggering**: With well-initialized weights, gradient shocks rarely occur in early training.

## Files

```
v4_spectral_weaver/
├── core/
│   ├── wht_transform_v4.py    # Optimized WHT
│   └── weaver_layer.py        # SpectralWeaverLayer
├── model/
│   └── weaver_llm.py          # 124M Transformer
├── train_v4.py                # Training script
├── checkpoints/               # Saved checkpoints
└── README.md                  # This file
```
