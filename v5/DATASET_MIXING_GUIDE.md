# Dataset Mixing Guide for Expert Training

## Quick Answer

**Recommended Mix**: 50% domain-specific + 50% diverse

```
Your domain data:     489k samples (specialization)
+ Diverse data:       500k samples (generalization)
= Balanced training:  ~1M samples total
```

---

## Why Add Diverse Data?

### Problem with Domain-Only Training
If you train ONLY on your 489k domain-specific samples:
- ✓ Experts will specialize well (good routing alignment)
- ✗ Model may overfit to domain patterns
- ✗ Poor generalization to out-of-domain inputs
- ✗ Limited vocabulary/knowledge coverage

### Benefits of Adding Diverse Data
- ✓ Better generalization to unseen inputs
- ✓ Broader vocabulary and knowledge
- ✓ More robust to distribution shift
- ✓ Still maintains specialization (routing guides it)

**Key insight**: The routing system will still direct domain-specific samples to the right experts, while diverse data improves overall capability.

---

## Recommended Dataset Mix

### Core: Domain-Specific (489k) - 50%

```
Logic:        50k samples  → Routes to Logic experts
Epistemic:   100k samples  → Routes to Epistemic experts
Temporal:    100k samples  → Routes to Temporal experts
Causal:       90k samples  → Routes to Causal experts
Domain:       69k samples  → Routes to Domain experts
Ethics:       80k samples  → Routes to Ethics experts
```

### Diverse: General Data (500k) - 50%

Recommended sources and amounts:

| Source | Samples | Routing Target | Purpose |
|--------|---------|---------------|---------|
| **OpenHermes** | 100k | Mixed (all experts) | High-quality conversations |
| **The Stack (Python)** | 50k | Logic, Causal | Code reasoning |
| **Wikipedia** | 100k | Domain, Epistemic | General knowledge |
| **OpenOrca** | 100k | Logic, Causal | Reasoning chains |
| **Books** | 50k | All (diverse) | Long-form text |
| **ArXiv** | 50k | Epistemic, Domain | Scientific knowledge |
| **DailyDialog** | 50k | Temporal, Ethics | Conversations |

**Total diverse**: ~500k samples

---

## Easy Customization

### Option 1: Use My Script

```bash
# Edit the sources in create_balanced_training_dataset.py
# Then run:
python create_balanced_training_dataset.py
```

### Option 2: Simple Manual Mix

If you want to quickly test with just domain data + one diverse source:

```python
from datasets import load_dataset, load_from_disk, concatenate_datasets

# 1. Load your domain data
domain_datasets = []
for domain in ['M1_logic', 'M2_epistemic', 'M3_time',
               'M4_causal', 'M5_domain', 'M6_ethics']:
    ds = load_from_disk(f'data/preprocessed/{domain}/dataset_arrow')
    domain_datasets.append(ds)

domain_data = concatenate_datasets(domain_datasets)
print(f"Domain samples: {len(domain_data):,}")

# 2. Add ONE diverse source (e.g., Wikipedia)
diverse_data = load_dataset('wikipedia', '20220301.en', split='train')
diverse_data = diverse_data.shuffle(seed=42).select(range(500_000))
print(f"Diverse samples: {len(diverse_data):,}")

# 3. Combine and shuffle
final_data = concatenate_datasets([domain_data, diverse_data])
final_data = final_data.shuffle(seed=42)

# 4. Save
final_data.save_to_disk('data/preprocessed/mixed_training/dataset_arrow')
print(f"Total: {len(final_data):,} samples")
```

### Option 3: Different Ratios

You can adjust the ratio based on your goals:

**75% domain / 25% diverse** - Maximum specialization
```python
domain_samples = 489_000  # All domain data
diverse_samples = 163_000  # 1/3 of domain
```

**50% domain / 50% diverse** - Balanced (recommended)
```python
domain_samples = 489_000  # All domain data
diverse_samples = 500_000  # ~Same as domain
```

**25% domain / 75% diverse** - Maximum generalization
```python
domain_samples = 489_000  # All domain data
diverse_samples = 1_500_000  # 3x domain
```

---

## Free/Easy Diverse Datasets

### Easiest to Download (No Authentication)

1. **Wikipedia** - General knowledge
   ```python
   from datasets import load_dataset
   wiki = load_dataset('wikipedia', '20220301.en', split='train')
   wiki = wiki.shuffle(seed=42).select(range(100_000))
   ```

2. **OpenOrca** - Reasoning chains
   ```python
   orca = load_dataset('Open-Orca/OpenOrca', split='train')
   orca = orca.shuffle(seed=42).select(range(100_000))
   ```

3. **DailyDialog** - Conversations
   ```python
   dialog = load_dataset('daily_dialog', split='train')
   dialog = dialog.shuffle(seed=42).select(range(50_000))
   ```

### Requires HuggingFace Account (Free)

4. **OpenHermes** - High-quality multi-turn
   ```python
   # Need to accept license on HF website first
   hermes = load_dataset('teknium/OpenHermes-2.5', split='train')
   ```

5. **The Stack** - Code data
   ```python
   # Need to accept license
   code = load_dataset('bigcode/the-stack', 'data/python', split='train')
   ```

### Alternative: Use C4 (Cleaned Common Crawl)

If you can't access the above, use C4 (no auth needed):

```python
from datasets import load_dataset

# C4 is huge, so stream and take what you need
c4 = load_dataset('c4', 'en', split='train', streaming=True)
samples = []
for i, example in enumerate(c4):
    if i >= 500_000:
        break
    samples.append(example)

from datasets import Dataset
diverse_data = Dataset.from_list(samples)
```

---

## Minimum Viable Mix

**If you're in a hurry**, just do this:

```bash
# 1. Mix your domain data
python << EOF
from datasets import load_from_disk, concatenate_datasets

datasets = []
for domain in ['M1_logic', 'M2_epistemic', 'M3_time',
               'M4_causal', 'M5_domain', 'M6_ethics']:
    ds = load_from_disk(f'data/preprocessed/{domain}/dataset_arrow')
    datasets.append(ds)

mixed = concatenate_datasets(datasets)
mixed = mixed.shuffle(seed=42)
mixed.save_to_disk('data/preprocessed/mixed_training/dataset_arrow')
print(f"Saved {len(mixed):,} samples")
EOF

# 2. Train with just domain data
# Add diverse data later if needed
```

This gives you **489k samples** to start training immediately.

---

## How Routing Handles Mixed Data

### During Training

**Domain-specific sample** (e.g., Logic problem):
```
Input: "If A→B and B→C, then A→?"
  ↓ Routing
Expert scores: [45.2, 12.1, 8.3, 15.7, 9.2, 6.1]
                Logic  Epis  Temp  Caus  Dom   Eth
  ↓ Top-4 selection
Activated: Logic_2, Logic_5, Logic_0, Causal_1
  ↓ Training
Only these 4 experts receive gradients
```

**Diverse sample** (e.g., Wikipedia about history):
```
Input: "The Roman Empire fell in 476 AD..."
  ↓ Routing
Expert scores: [8.1, 23.4, 15.2, 12.7, 38.9, 9.2]
                Logic Epis  Temp  Caus  Dom   Eth
  ↓ Top-4 selection
Activated: Domain_3, Epistemic_4, Temporal_2, Causal_0
  ↓ Training
Different experts activated for diverse data
```

**Result**: Experts still specialize on their domains, but also learn general capabilities.

---

## Monitoring During Training

Track where different data types route:

```python
# In your training loop
domain_routing = defaultdict(list)
diverse_routing = defaultdict(list)

for batch in dataloader:
    _, routing_info = model(batch['input'])

    for i, is_domain in enumerate(batch['is_domain_specific']):
        top_experts = routing_info['top_k_indices'][i]

        if is_domain:
            domain_routing['experts'].append(top_experts)
        else:
            diverse_routing['experts'].append(top_experts)

# Analyze
print("Domain samples mostly route to:",
      Counter(domain_routing['experts'].flatten()).most_common(5))
print("Diverse samples route to:",
      Counter(diverse_routing['experts'].flatten()).most_common(5))
```

Expected result:
```
Domain samples mostly route to:
  Logic experts (when logic samples)
  Ethics experts (when ethics samples)
  etc.

Diverse samples route to:
  Domain experts (general knowledge)
  Mix of experts (varied content)
```

---

## Summary

### Recommended Approach

1. **Start Simple**: Use just your 489k domain data
2. **Add Wikipedia**: +100k samples for general knowledge
3. **Optional**: Add more diverse sources as needed (OpenOrca, DailyDialog, etc.)

### Target Composition

```
Domain-specific:  489k (50%)  ← Maintains specialization
Wikipedia:        100k (10%)  ← General knowledge
OpenOrca:         100k (10%)  ← Reasoning
DailyDialog:       50k (5%)   ← Conversations
Books:             50k (5%)   ← Long-form
ArXiv:             50k (5%)   ← Scientific
Python Code:       50k (5%)   ← Code reasoning
Other:            100k (10%)  ← Your choice
─────────────────────────────
Total:          ~1,000k (100%)
```

### Next Step

Run the dataset creation:
```bash
python create_balanced_training_dataset.py
```

Or use the simple 2-line version if you just want domain + Wikipedia!
