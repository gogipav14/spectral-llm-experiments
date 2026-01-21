"""
Prepare training data from already-tokenized domain datasets
"""

from datasets import load_from_disk, concatenate_datasets
from pathlib import Path
from collections import Counter
import json

# Paths
DATA_PATH = Path('data/preprocessed')
OUTPUT_PATH = Path('data/preprocessed/training_ready')
DOMAINS = ['M1_logic', 'M2_epistemic', 'M3_time', 'M4_causal', 'M5_domain', 'M6_ethics']

print("="*70)
print("PREPARING TRAINING DATA")
print("="*70)

# Load all domain datasets
print("\nLoading domain datasets...")
datasets = []
total = 0

for domain in DOMAINS:
    path = DATA_PATH / domain / 'dataset_arrow'
    ds = load_from_disk(str(path))

    # Add metadata columns
    ds = ds.add_column('source_domain', [domain] * len(ds))
    ds = ds.add_column('is_domain_specific', [True] * len(ds))

    datasets.append(ds)
    total += len(ds)
    print(f"  ✓ {domain:15s}: {len(ds):7,} samples")

# Combine
print(f"\nCombining {len(datasets)} datasets...")
combined = concatenate_datasets(datasets)
print(f"  Total: {len(combined):,} samples")

# Shuffle
print("\nShuffling...")
combined = combined.shuffle(seed=42)

# Train/val split (95/5)
print("\nCreating train/val split...")
val_size = int(len(combined) * 0.05)
train_size = len(combined) - val_size

train_ds = combined.select(range(train_size))
val_ds = combined.select(range(train_size, len(combined)))

print(f"  Train: {len(train_ds):,} samples ({100*len(train_ds)/len(combined):.1f}%)")
print(f"  Val:   {len(val_ds):,} samples ({100*len(val_ds)/len(combined):.1f}%)")

# Save
print("\nSaving datasets...")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

train_path = OUTPUT_PATH / 'train'
val_path = OUTPUT_PATH / 'validation'

train_ds.save_to_disk(str(train_path))
val_ds.save_to_disk(str(val_path))

print(f"  ✓ Train saved to: {train_path}")
print(f"  ✓ Val saved to: {val_path}")

# Metadata
metadata = {
    'total_samples': len(combined),
    'train_samples': len(train_ds),
    'val_samples': len(val_ds),
    'seq_length': len(train_ds[0]['input_ids']),
    'vocab_size': 50257,  # GPT-2
    'source_distribution': dict(Counter(combined['source_domain'])),
}

metadata_path = OUTPUT_PATH / 'metadata.json'
with open(metadata_path, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"  ✓ Metadata saved to: {metadata_path}")

# Summary
print("\n" + "="*70)
print("DATASET PREPARATION COMPLETE")
print("="*70)

print(f"\nLocation: {OUTPUT_PATH}/")
print(f"  - train/ ({len(train_ds):,} samples)")
print(f"  - validation/ ({len(val_ds):,} samples)")
print(f"  - metadata.json")

print(f"\nDataset details:")
print(f"  Sequence length: {metadata['seq_length']} tokens")
print(f"  Vocab size: {metadata['vocab_size']:,}")

print(f"\nSource distribution:")
for source, count in sorted(metadata['source_distribution'].items(), key=lambda x: -x[1]):
    pct = 100 * count / len(combined)
    print(f"  {source:15s}: {count:7,} ({pct:4.1f}%)")

print(f"\nTo load in training:")
print(f"  from datasets import load_from_disk")
print(f"  train = load_from_disk('{train_path}')")
print(f"  val = load_from_disk('{val_path}')")

print(f"\nReady to train! Run:")
print(f"  python train_6x6_experts.py")
