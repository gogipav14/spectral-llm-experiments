# Expert Training Strategy for 6×6 System

## Quick Answer

**Use route-directed MoE training with the full mixed dataset.**

Don't train layer-by-layer like the mother layers. Instead, use the routing system to automatically direct samples to the appropriate experts during training.

---

## Training Approaches Comparison

### ❌ Option A: Layer-by-Layer (Like Mother Training)

```
Logic_0, Logic_1, ..., Logic_5 → all train on Logic dataset
Epistemic_0, ..., Epistemic_5 → all train on Epistemic dataset
etc.
```

**Problems:**
- All 6 sub-experts within a dimension see identical data
- Differentiation only from random initialization
- Likely to learn redundant representations
- Doesn't leverage the routing system

### ❌ Option B: Split Domain Datasets

```
Logic_0 → Logic samples 0-8,378
Logic_1 → Logic samples 8,379-16,756
etc.
```

**Problems:**
- Arbitrary split doesn't align with eigenvector structure
- Each expert sees only 1/6 of domain data (worse generalization)
- No principled way to split the data

### ✅ Option C: Route-Directed MoE Training (RECOMMENDED)

```
For each training sample:
  1. Run routing to get top-k experts
  2. Forward through activated experts only
  3. Backprop only to activated experts
  4. Routing guides specialization automatically
```

**Advantages:**
- ✓ Routing naturally sends samples to appropriate experts
- ✓ Experts see diverse data aligned with their eigenvector directions
- ✓ Natural specialization emerges from routing patterns
- ✓ Standard MoE training approach
- ✓ Leverages the learned routing structure

---

## Recommended: Route-Directed Training

### Step 1: Prepare Mixed Dataset

Use **all 489,207 samples** from all 6 domains:

```python
from datasets import load_from_disk, concatenate_datasets

# Load all domain datasets
datasets = []
for mother in ['M1_logic', 'M2_epistemic', 'M3_time',
               'M4_causal', 'M5_domain', 'M6_ethics']:
    ds = load_from_disk(f'data/preprocessed/{mother}/dataset_arrow')
    datasets.append(ds)

# Concatenate into one large dataset
full_dataset = concatenate_datasets(datasets)

# Shuffle
full_dataset = full_dataset.shuffle(seed=42)

print(f"Total training samples: {len(full_dataset)}")
# Output: Total training samples: 489207
```

### Step 2: Route-Directed Training Loop

```python
import jax
import jax.numpy as jnp
import optax
from truth_routing_moe_6x6 import TruthRoutedMoE6x6

# Initialize model
model = TruthRoutedMoE6x6(
    n_experts=36,
    hidden_dim=3072,
    output_dim=768,
    routing_mode='topk',
    top_k=4,  # Train only top-4 experts per sample
    temperature=0.5
)

# Initialize parameters
key = jax.random.PRNGKey(42)
dummy_input = jnp.ones((1, 768))
params = model.init(key, dummy_input)

# Optimizer
optimizer = optax.adam(learning_rate=3e-4)
opt_state = optimizer.init(params)

# Training loop
def train_step(params, opt_state, batch, labels):
    """
    Train only the experts that are routed to for each sample.
    """
    def loss_fn(params):
        # Forward pass
        output, routing_aux = model.apply(params, batch)

        # Compute loss (e.g., cross-entropy for next-token prediction)
        loss = jnp.mean((output - labels) ** 2)

        # Optional: Add auxiliary losses
        # - Load balancing loss to encourage even expert usage
        # - Routing entropy loss to prevent collapse

        return loss, routing_aux

    # Compute gradients
    (loss, routing_aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)

    # Key insight: Gradients are sparse!
    # Only experts that were activated have non-zero gradients
    # JAX automatically handles this through the routing weights

    # Update parameters
    updates, opt_state = optimizer.update(grads, opt_state)
    params = optax.apply_updates(params, updates)

    return params, opt_state, loss, routing_aux

# Training
for epoch in range(3):
    for batch in dataloader:
        # Tokenize and encode
        inputs = encode(batch['text'])  # (batch_size, seq_len)
        labels = inputs[:, 1:]  # Next token prediction
        inputs = inputs[:, :-1]

        # Embed inputs
        embedded = embed(inputs)  # (batch_size, seq_len, 768)

        # Train
        params, opt_state, loss, routing_aux = train_step(
            params, opt_state, embedded, labels
        )

        # Log routing statistics
        if step % 100 == 0:
            print(f"Step {step}, Loss: {loss:.4f}")
            print(f"Expert usage: {routing_aux['expert_usage']}")
            print(f"Mother usage: {routing_aux['mother_usage']}")
```

### Step 3: How Specialization Emerges

**Automatic Specialization Through Routing:**

1. **Logic sample** arrives
   - Routing scores: Logic experts get high scores (due to eigenvector alignment)
   - Top-4 might be: Logic_2, Logic_5, Logic_0, Logic_3
   - Only these 4 experts receive gradients from this sample
   - Other 32 experts are not updated

2. **Ethics sample** arrives
   - Routing scores: Ethics experts get high scores
   - Top-4 might be: Ethics_4, Ethics_1, Ethics_5, Domain_2
   - Only these experts receive gradients
   - Logic experts are not updated

3. **Over time:**
   - Logic experts see mostly Logic samples (due to routing)
   - Ethics experts see mostly Ethics samples
   - Within each dimension, sub-experts differentiate based on:
     - Which specific eigenvector directions align with different sample types
     - Gradient dynamics and initialization differences
     - Natural specialization from MoE training

**Result**: Experts automatically specialize without manual data splitting!

---

## Training Configuration

### Recommended Hyperparameters

```python
TRAINING_CONFIG = {
    # Data
    'dataset': 'all_domains_mixed',  # All 489k samples
    'batch_size': 32,
    'shuffle': True,

    # Model
    'n_experts': 36,
    'routing_mode': 'topk',
    'top_k': 4,  # Activate 4 experts per sample
    'temperature': 0.5,  # Routing sharpness

    # Optimization
    'learning_rate': 3e-4,
    'num_epochs': 3,
    'warmup_steps': 1000,
    'weight_decay': 0.01,

    # Auxiliary losses (optional)
    'load_balance_weight': 0.01,  # Encourage even expert usage
    'router_z_loss_weight': 0.001,  # Prevent routing collapse
}
```

### Load Balancing Loss (Recommended)

To prevent all samples routing to the same few experts:

```python
def load_balancing_loss(routing_weights):
    """
    Encourage uniform expert usage across the batch.

    Args:
        routing_weights: (batch_size, n_experts)

    Returns:
        loss: scalar load balancing loss
    """
    # Average usage per expert
    usage = jnp.mean(routing_weights, axis=0)  # (n_experts,)

    # Ideal uniform distribution
    target = 1.0 / routing_weights.shape[1]

    # Penalize deviation from uniform
    loss = jnp.sum((usage - target) ** 2)

    return loss

# In training loop:
total_loss = prediction_loss + 0.01 * load_balancing_loss(routing_weights)
```

---

## Alternative: Staged Training

If route-directed training is too complex initially, use this simpler staged approach:

### Stage 1: Initialize from Pretrained

```python
# Option A: Random initialization
params = model.init(key, dummy_input)

# Option B: Initialize from a pretrained transformer
# (recommended if you have one)
pretrained_params = load_pretrained_gpt2()
params = initialize_experts_from_pretrained(pretrained_params)
```

### Stage 2: Joint Training

```python
# Train all experts jointly on mixed dataset
# Routing is FROZEN (not learned, just used for forward pass)
for epoch in range(3):
    for batch in mixed_dataloader:
        # All experts see all data
        # Routing determines mixing weights only
        output, _ = model.apply(params, batch)
        loss = compute_loss(output, labels)
        # Backprop through ALL experts
```

### Stage 3: Fine-tune with Route-Directed Training

```python
# Now switch to sparse training
# Only backprop to activated experts
for epoch in range(1):
    for batch in mixed_dataloader:
        # Route-directed training (as described above)
        # Only activated experts receive gradients
```

---

## Dataset Preparation

You already have the datasets from mother training:

```bash
data/preprocessed/
├── M1_logic/dataset_arrow/        # 50,270 samples
├── M2_epistemic/dataset_arrow/    # 100,000 samples
├── M3_time/dataset_arrow/         # 100,000 samples
├── M4_causal/dataset_arrow/       # 90,044 samples
├── M5_domain/dataset_arrow/       # 68,893 samples
└── M6_ethics/dataset_arrow/       # 80,000 samples
```

### Create Mixed Dataset

```python
# mix_datasets.py
from datasets import load_from_disk, concatenate_datasets

datasets = []
for domain in ['M1_logic', 'M2_epistemic', 'M3_time',
               'M4_causal', 'M5_domain', 'M6_ethics']:
    ds = load_from_disk(f'data/preprocessed/{domain}/dataset_arrow')
    datasets.append(ds)

mixed = concatenate_datasets(datasets)
mixed = mixed.shuffle(seed=42)

# Save mixed dataset
mixed.save_to_disk('data/preprocessed/mixed_all_domains/dataset_arrow')

print(f"Mixed dataset: {len(mixed)} samples")
```

---

## Monitoring Expert Specialization

Track which experts handle which types of data:

```python
import numpy as np
from collections import defaultdict

expert_domain_counts = defaultdict(lambda: defaultdict(int))

for batch in validation_dataloader:
    inputs, domain_labels = batch['input'], batch['domain']

    # Get routing decisions
    _, routing_aux = model.apply(params, inputs)
    top_experts = routing_aux['top_k_indices']

    # Count domain → expert assignments
    for i in range(len(inputs)):
        domain = domain_labels[i]  # e.g., "Logic"
        for expert_id in top_experts[i]:
            expert_domain_counts[expert_id][domain] += 1

# Analyze specialization
for expert_id in range(36):
    counts = expert_domain_counts[expert_id]
    total = sum(counts.values())
    print(f"\nExpert {expert_id} ({expert_names[expert_id]}):")
    for domain, count in sorted(counts.items(), key=lambda x: -x[1]):
        pct = 100 * count / total
        print(f"  {domain}: {count}/{total} ({pct:.1f}%)")
```

**Expected Result:**
```
Expert 0 (Logic_0):
  Logic: 4523/5000 (90.5%)
  Domain: 300/5000 (6.0%)
  Causal: 177/5000 (3.5%)

Expert 30 (Ethics_0):
  Ethics: 4701/5000 (94.0%)
  Domain: 201/5000 (4.0%)
  Logic: 98/5000 (2.0%)
```

This confirms experts are specializing as intended!

---

## Summary

**DO THIS:**
1. ✅ Use the full mixed dataset (489,207 samples)
2. ✅ Route-directed training (top-k experts per sample)
3. ✅ Let routing guide specialization automatically
4. ✅ Add load balancing loss to prevent collapse
5. ✅ Monitor expert usage and specialization

**DON'T DO THIS:**
1. ❌ Train layer-by-layer on separate domain datasets
2. ❌ Manually split data for each sub-expert
3. ❌ Train all 36 experts on identical data

The routing system you built is **designed** to direct samples to the right experts during training. Trust it and let it work!

---

## Next Step

Create the training script:

```bash
python create_mixed_dataset.py       # Mix all domain datasets
python train_6x6_experts.py          # Train with route-directed MoE
python analyze_specialization.py     # Verify experts specialized correctly
```

Would you like me to create these scripts?
