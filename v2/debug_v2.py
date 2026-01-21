import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / 'phase1_foundation' / 'core'))
sys.path.insert(0, str(Path.cwd().parent / 'phase3_training'))
from variance_scaled_dense import patch_flax_dense
from variance_scaled_embed import patch_flax_embed
patch_flax_dense()
patch_flax_embed()

import jax
import jax.numpy as jnp
from spectral_llm import SpectralLLM
from config import SpectralLLMConfig

config = SpectralLLMConfig()
model = SpectralLLM(config=config)
key = jax.random.PRNGKey(42)
input_ids = jax.random.randint(key, (2, 64), 0, config.vocab_size)
variables = model.init(key, input_ids)

def loss_fn(params, input_ids):
    logits = model.apply({'params': params}, input_ids)
    return jnp.mean(logits)

grads = jax.grad(loss_fn)(variables['params'], input_ids)

def flatten_dict(d, parent_key=''):
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key))
        else:
            items.append((new_key, v))
    return items

flat_grads = flatten_dict(grads)
grad_norms = [(name, float(jnp.linalg.norm(grad))) for name, grad in flat_grads]
grad_norms.sort(key=lambda x: x[1], reverse=True)

print("Top 10 gradient norms:")
for name, norm in grad_norms[:10]:
    print(f"  {name:<60} {norm:15.2f}")
