"""
Add diverse datasets: OpenOrca + C4 (with domain priority)

Uses C4 instead of Wikipedia (more reliable)
"""

import numpy as np
from datasets import load_dataset, load_from_disk, concatenate_datasets, Dataset
from transformers import GPT2TokenizerFast
from pathlib import Path
from collections import Counter
import json
from tqdm import tqdm


# Configuration
DOMAIN_DATA_PATH = Path('data/preprocessed/training_ready')
OUTPUT_PATH = Path('data/preprocessed/training_ready_diverse')
SEQ_LENGTH = 128
TOKENIZER = 'gpt2'
DOMAIN_WEIGHT = 2.0  # Domain samples appear 2x as often

# Diverse sources
DIVERSE_SOURCES = [
    {
        'name': 'c4',
        'dataset': 'c4',
        'subset': 'en',
        'split': 'train',
        'samples': 100_000,
        'text_field': 'text',
        'description': 'Common Crawl (web text)'
    },
    {
        'name': 'openorca',
        'dataset': 'Open-Orca/OpenOrca',
        'split': 'train',
        'samples': 100_000,
        'text_field': ['system_prompt', 'question', 'response'],
        'description': 'Reasoning chains'
    },
]


print("="*70)
print("ADDING DIVERSE DATA: OpenOrca + C4")
print("="*70)

# 1. Load domain data
print("\n1. Loading domain data...")
train_ds = load_from_disk(str(DOMAIN_DATA_PATH / 'train'))
val_ds = load_from_disk(str(DOMAIN_DATA_PATH / 'validation'))
domain_ds = concatenate_datasets([train_ds, val_ds])
print(f"   ✓ {len(domain_ds):,} samples")

# 2. Load tokenizer
print("\n2. Loading tokenizer...")
tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"   ✓ GPT-2 (vocab: {tokenizer.vocab_size:,})")

# 3. Download and tokenize diverse data
print("\n3. Downloading and tokenizing diverse data...")

diverse_datasets = []

for source in DIVERSE_SOURCES:
    name = source['name']
    print(f"\n   {name.upper()}: {source['description']}")
    print(f"   Downloading {source['samples']:,} samples...")

    try:
        # Load dataset with special handling for C4
        if source['name'] == 'c4':
            # Use new C4 loading method (no subset needed)
            ds = load_dataset('allenai/c4', 'en', split='train', streaming=True)
        elif 'subset' in source:
            ds = load_dataset(source['dataset'], source['subset'],
                            split=source['split'], streaming=True)
        else:
            ds = load_dataset(source['dataset'], split=source['split'], streaming=True)

        # Process samples
        samples = []
        text_field = source['text_field']

        pbar = tqdm(total=source['samples'], desc=f"   {name}")
        for i, example in enumerate(ds):
            if i >= source['samples']:
                break

            # Extract text
            if isinstance(text_field, list):
                text_parts = []
                for field in text_field:
                    if field in example and example[field]:
                        text_parts.append(str(example[field]))
                text = ' '.join(text_parts)
            else:
                text = example.get(text_field, '')

            if not text or len(text.strip()) < 10:
                continue

            # Tokenize
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=SEQ_LENGTH,
                padding='max_length',
                return_tensors='np'
            )

            labels = tokenized['input_ids'][0].copy()
            labels[tokenized['attention_mask'][0] == 0] = -100

            samples.append({
                'input_ids': tokenized['input_ids'][0],
                'attention_mask': tokenized['attention_mask'][0],
                'labels': labels,
                'source_domain': name,
                'is_domain_specific': False
            })

            pbar.update(1)

        pbar.close()

        ds_processed = Dataset.from_list(samples)
        diverse_datasets.append(ds_processed)
        print(f"   ✓ {len(ds_processed):,} samples tokenized")

    except Exception as e:
        print(f"   ✗ Failed: {e}")
        continue

if not diverse_datasets:
    print("\n✗ No diverse data loaded! Using domain only.")
    combined = domain_ds
else:
    diverse_ds = concatenate_datasets(diverse_datasets)
    print(f"\n✓ Total diverse samples: {len(diverse_ds):,}")

    # 4. Apply domain priority (2x)
    print(f"\n4. Applying domain priority ({DOMAIN_WEIGHT}x)...")
    domain_replicated = concatenate_datasets([domain_ds, domain_ds])  # 2x
    combined = concatenate_datasets([domain_replicated, diverse_ds])

    n_domain = sum(combined['is_domain_specific'])
    n_diverse = len(combined) - n_domain

    print(f"   Domain instances: {n_domain:,} ({100*n_domain/len(combined):.1f}%)")
    print(f"   Diverse instances: {n_diverse:,} ({100*n_diverse/len(combined):.1f}%)")
    print(f"   Effective priority: {n_domain/n_diverse:.2f}x")

# 5. Shuffle
print(f"\n5. Shuffling {len(combined):,} samples...")
combined = combined.shuffle(seed=42)

# 6. Train/val split
print("\n6. Creating train/val split...")
val_size = int(len(combined) * 0.05)
train_size = len(combined) - val_size
train_final = combined.select(range(train_size))
val_final = combined.select(range(train_size, len(combined)))
print(f"   Train: {len(train_final):,}")
print(f"   Val: {len(val_final):,}")

# 7. Save
print(f"\n7. Saving to {OUTPUT_PATH}...")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

train_final.save_to_disk(str(OUTPUT_PATH / 'train'))
val_final.save_to_disk(str(OUTPUT_PATH / 'validation'))

# Metadata
metadata = {
    'total_samples': len(combined),
    'train_samples': len(train_final),
    'val_samples': len(val_final),
    'seq_length': SEQ_LENGTH,
    'vocab_size': 50257,
    'domain_weight': DOMAIN_WEIGHT,
    'source_distribution': dict(Counter(combined['source_domain'])),
}

with open(OUTPUT_PATH / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"   ✓ Saved")

# 8. Summary
print("\n" + "="*70)
print("COMPLETE!")
print("="*70)

print(f"\nFinal dataset: {OUTPUT_PATH}")
print(f"  Train: {len(train_final):,} samples")
print(f"  Val: {len(val_final):,} samples")

print(f"\nSource distribution:")
for source, count in sorted(Counter(combined['source_domain']).items(), key=lambda x: -x[1]):
    pct = 100 * count / len(combined)
    print(f"  {source:20s}: {count:8,} ({pct:5.1f}%)")

print(f"\nReady to train!")
print(f"  python train_6x6_experts.py")
