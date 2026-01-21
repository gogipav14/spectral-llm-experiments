"""
Simple version: Just prepare domain datasets for training
(No diverse data, no user prompts - runs automatically)
"""

import numpy as np
from datasets import load_from_disk, concatenate_datasets
from transformers import GPT2TokenizerFast
from pathlib import Path
from collections import Counter
import json


# Paths
DOMAIN_DATA_PATH = Path('data/preprocessed')
OUTPUT_PATH = Path('data/preprocessed/training_ready')
MAX_SEQ_LENGTH = 512

# Domain datasets
DOMAINS = ['M1_logic', 'M2_epistemic', 'M3_time', 'M4_causal', 'M5_domain', 'M6_ethics']


print("="*70)
print("PREPARING DOMAIN DATASETS FOR TRAINING")
print("="*70)

# 1. Load tokenizer
print("\n1. Loading GPT-2 tokenizer...")
tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"   ✓ Vocab size: {tokenizer.vocab_size:,}")

# 2. Load domain datasets
print("\n2. Loading domain datasets...")
datasets = []
for domain in DOMAINS:
    path = DOMAIN_DATA_PATH / domain / 'dataset_arrow'
    if path.exists():
        ds = load_from_disk(str(path))
        ds = ds.add_column('source_domain', [domain] * len(ds))
        ds = ds.add_column('is_domain_specific', [True] * len(ds))
        datasets.append(ds)
        print(f"   ✓ {domain}: {len(ds):,} samples")

combined = concatenate_datasets(datasets)
print(f"\n   Total: {len(combined):,} samples")

# 3. Shuffle
print("\n3. Shuffling...")
combined = combined.shuffle(seed=42)

# 4. Tokenize
print("\n4. Tokenizing (this may take a few minutes)...")

def tokenize_batch(examples):
    tokenized = tokenizer(
        examples['text'],
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
        padding='max_length',
        return_tensors='np'
    )
    labels = tokenized['input_ids'].copy()
    labels[tokenized['attention_mask'] == 0] = -100

    return {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'labels': labels
    }

tokenized = combined.map(
    tokenize_batch,
    batched=True,
    batch_size=1000,
    remove_columns=['text'],
    desc="Tokenizing"
)

# 5. Train/val split
print("\n5. Creating train/val split (95/5)...")
val_size = int(len(tokenized) * 0.05)
train_size = len(tokenized) - val_size

train_ds = tokenized.select(range(train_size))
val_ds = tokenized.select(range(train_size, len(tokenized)))

print(f"   Train: {len(train_ds):,} samples")
print(f"   Val: {len(val_ds):,} samples")

# 6. Save
print("\n6. Saving...")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

train_path = OUTPUT_PATH / 'train'
val_path = OUTPUT_PATH / 'validation'

train_ds.save_to_disk(str(train_path))
val_ds.save_to_disk(str(val_path))

print(f"   ✓ Saved to: {OUTPUT_PATH}")

# 7. Metadata
metadata = {
    'total_samples': len(combined),
    'train_samples': len(train_ds),
    'val_samples': len(val_ds),
    'max_seq_length': MAX_SEQ_LENGTH,
    'tokenizer': 'gpt2',
    'vocab_size': tokenizer.vocab_size,
    'source_distribution': dict(Counter(combined['source_domain'])),
}

with open(OUTPUT_PATH / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

# 8. Statistics
print("\n" + "="*70)
print("COMPLETE!")
print("="*70)
print(f"\nDataset ready at: {OUTPUT_PATH}")
print(f"  Train: {len(train_ds):,} samples")
print(f"  Val: {len(val_ds):,} samples")
print(f"  Max length: {MAX_SEQ_LENGTH} tokens")

# Analyze token usage
lengths = [sum(x) for x in train_ds['attention_mask'][:1000]]
print(f"\nToken statistics (sample):")
print(f"  Mean length: {np.mean(lengths):.1f} tokens")
print(f"  Median: {np.median(lengths):.0f} tokens")

print(f"\nNext step:")
print(f"  python train_6x6_experts.py")
