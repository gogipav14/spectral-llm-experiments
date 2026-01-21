"""
Add diverse datasets to existing domain data with priority weighting

Strategy:
  1. Load existing domain data (489k samples)
  2. Download and tokenize diverse data (Wikipedia, etc.)
  3. Apply priority: Domain samples appear more frequently in training
  4. Save combined dataset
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
SEQ_LENGTH = 128  # Match domain data
TOKENIZER = 'gpt2'

# Priority settings
DOMAIN_WEIGHT = 2.0  # Domain samples appear 2x as often as diverse samples

# Diverse sources to add
DIVERSE_SOURCES = [
    {
        'name': 'wikipedia',
        'dataset': 'wikipedia',
        'subset': '20220301.en',
        'split': 'train',
        'samples': 100_000,
        'text_field': 'text',
        'description': 'General knowledge'
    },
    {
        'name': 'openorca',
        'dataset': 'Open-Orca/OpenOrca',
        'split': 'train',
        'samples': 100_000,
        'text_field': ['system_prompt', 'question', 'response'],
        'description': 'Reasoning chains'
    },
    # Add more sources here if desired
]


def load_existing_domain_data():
    """Load already-prepared domain datasets."""
    print("="*70)
    print("LOADING EXISTING DOMAIN DATA")
    print("="*70)

    train_path = DOMAIN_DATA_PATH / 'train'
    val_path = DOMAIN_DATA_PATH / 'validation'

    if not train_path.exists():
        raise FileNotFoundError(
            f"Domain data not found at {train_path}\n"
            "Please run prepare_training_data_final.py first"
        )

    print(f"\nLoading from: {DOMAIN_DATA_PATH}")
    train_ds = load_from_disk(str(train_path))
    val_ds = load_from_disk(str(val_path))

    print(f"  Train: {len(train_ds):,} samples")
    print(f"  Val: {len(val_ds):,} samples")
    print(f"  Total: {len(train_ds) + len(val_ds):,} samples")

    # Combine for now (we'll re-split later)
    combined = concatenate_datasets([train_ds, val_ds])

    # Verify structure
    print(f"\nDataset structure:")
    print(f"  Columns: {combined.column_names}")
    print(f"  Sequence length: {len(combined[0]['input_ids'])}")

    return combined


def download_and_tokenize_diverse(source_config, tokenizer):
    """
    Download and tokenize a diverse dataset.

    Args:
        source_config: Configuration dict for the source
        tokenizer: GPT2 tokenizer

    Returns:
        Tokenized dataset
    """
    name = source_config['name']
    dataset_name = source_config['dataset']
    subset = source_config.get('subset')
    split = source_config['split']
    n_samples = source_config['samples']
    text_field = source_config['text_field']
    description = source_config['description']

    print(f"\n{name.upper()}: {description}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Target: {n_samples:,} samples")

    try:
        # Load dataset (streaming to avoid loading everything)
        print(f"  Downloading...")
        if subset:
            ds = load_dataset(dataset_name, subset, split=split, streaming=True)
        else:
            ds = load_dataset(dataset_name, split=split, streaming=True)

        # Extract and tokenize samples
        print(f"  Processing samples...")
        samples = []

        for i, example in enumerate(tqdm(ds, total=n_samples, desc=f"  {name}")):
            if i >= n_samples:
                break

            # Extract text
            if isinstance(text_field, list):
                # Multiple fields - concatenate
                text_parts = []
                for field in text_field:
                    if field in example and example[field]:
                        text_parts.append(str(example[field]))
                text = ' '.join(text_parts)
            else:
                # Single field
                text = example.get(text_field, '')

            if not text or len(text.strip()) < 10:
                continue  # Skip empty/too short

            # Tokenize
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=SEQ_LENGTH,
                padding='max_length',
                return_tensors='np'
            )

            # Create labels
            labels = tokenized['input_ids'][0].copy()
            labels[tokenized['attention_mask'][0] == 0] = -100

            samples.append({
                'input_ids': tokenized['input_ids'][0],
                'attention_mask': tokenized['attention_mask'][0],
                'labels': labels,
                'source_domain': name,
                'is_domain_specific': False
            })

        print(f"  ✓ Processed {len(samples):,} samples")

        # Convert to dataset
        return Dataset.from_list(samples)

    except Exception as e:
        print(f"  ✗ Failed to load {name}: {e}")
        return None


def apply_priority_weighting(domain_ds, diverse_ds, domain_weight=2.0):
    """
    Apply priority weighting by repeating domain samples.

    Args:
        domain_ds: Domain dataset
        diverse_ds: Diverse dataset
        domain_weight: How many times more often domain samples should appear

    Returns:
        Balanced dataset with priority applied
    """
    print("\n" + "="*70)
    print("APPLYING PRIORITY WEIGHTING")
    print("="*70)

    print(f"\nDomain weight: {domain_weight}x")
    print(f"  Domain samples: {len(domain_ds):,}")
    print(f"  Diverse samples: {len(diverse_ds):,}")

    if domain_weight > 1.0:
        # Calculate repetitions needed
        n_repetitions = int(domain_weight)
        print(f"\nReplicating domain data {n_repetitions}x...")

        # Replicate domain data
        domain_datasets = [domain_ds] * n_repetitions
        domain_replicated = concatenate_datasets(domain_datasets)

        print(f"  Domain samples after replication: {len(domain_replicated):,}")
    else:
        domain_replicated = domain_ds

    # Combine
    print(f"\nCombining datasets...")
    combined = concatenate_datasets([domain_replicated, diverse_ds])

    # Shuffle
    print(f"Shuffling...")
    combined = combined.shuffle(seed=42)

    # Statistics
    n_domain = sum(combined['is_domain_specific'])
    n_diverse = len(combined) - n_domain

    print(f"\nFinal composition:")
    print(f"  Total samples: {len(combined):,}")
    print(f"  Domain instances: {n_domain:,} ({100*n_domain/len(combined):.1f}%)")
    print(f"  Diverse instances: {n_diverse:,} ({100*n_diverse/len(combined):.1f}%)")
    print(f"  Effective domain priority: {n_domain/n_diverse:.2f}x")

    return combined


def create_train_val_split(dataset, val_fraction=0.05):
    """Split into train and validation."""
    print("\n" + "="*70)
    print("CREATING TRAIN/VAL SPLIT")
    print("="*70)

    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size

    train_ds = dataset.select(range(train_size))
    val_ds = dataset.select(range(train_size, len(dataset)))

    print(f"\nTrain: {len(train_ds):,} samples ({100*len(train_ds)/len(dataset):.1f}%)")
    print(f"Val:   {len(val_ds):,} samples ({100*len(val_ds)/len(dataset):.1f}%)")

    return train_ds, val_ds


def save_datasets(train_ds, val_ds, output_path):
    """Save final datasets."""
    print("\n" + "="*70)
    print("SAVING DATASETS")
    print("="*70)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save train
    train_path = output_path / 'train'
    print(f"\nSaving train to: {train_path}")
    train_ds.save_to_disk(str(train_path))
    print(f"  ✓ {len(train_ds):,} samples")

    # Save val
    val_path = output_path / 'validation'
    print(f"\nSaving validation to: {val_path}")
    val_ds.save_to_disk(str(val_path))
    print(f"  ✓ {len(val_ds):,} samples")

    # Metadata
    combined = concatenate_datasets([train_ds, val_ds])
    source_dist = dict(Counter(combined['source_domain']))

    metadata = {
        'total_samples': len(combined),
        'train_samples': len(train_ds),
        'val_samples': len(val_ds),
        'seq_length': SEQ_LENGTH,
        'vocab_size': 50257,
        'domain_weight': DOMAIN_WEIGHT,
        'domain_samples': sum(combined['is_domain_specific']),
        'diverse_samples': len(combined) - sum(combined['is_domain_specific']),
        'source_distribution': source_dist,
    }

    metadata_path = output_path / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\n✓ Metadata saved to: {metadata_path}")


def main():
    """Main pipeline."""
    print("="*70)
    print("ADDING DIVERSE DATA WITH PRIORITY WEIGHTING")
    print("="*70)

    print(f"\nConfiguration:")
    print(f"  Domain weight: {DOMAIN_WEIGHT}x (domain samples appear {DOMAIN_WEIGHT}x more often)")
    print(f"  Sequence length: {SEQ_LENGTH} tokens")
    print(f"  Output: {OUTPUT_PATH}")

    print(f"\nDiverse sources to add:")
    total_diverse = 0
    for source in DIVERSE_SOURCES:
        print(f"  - {source['name']:15s}: {source['samples']:6,} samples - {source['description']}")
        total_diverse += source['samples']
    print(f"  {'Total diverse':15s}: {total_diverse:6,} samples")

    # Confirm
    print("\n" + "="*70)
    response = input("Continue? [Y/n]: ").strip().lower()
    if response and response not in ['y', 'yes']:
        print("Aborted.")
        return

    # 1. Load existing domain data
    domain_ds = load_existing_domain_data()

    # 2. Load tokenizer
    print("\n" + "="*70)
    print("LOADING TOKENIZER")
    print("="*70)
    tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"  ✓ {TOKENIZER} (vocab: {tokenizer.vocab_size:,})")

    # 3. Download and tokenize diverse datasets
    print("\n" + "="*70)
    print("DOWNLOADING AND TOKENIZING DIVERSE DATA")
    print("="*70)

    diverse_datasets = []
    for source_config in DIVERSE_SOURCES:
        ds = download_and_tokenize_diverse(source_config, tokenizer)
        if ds is not None:
            diverse_datasets.append(ds)

    if not diverse_datasets:
        print("\n⚠️  No diverse datasets loaded!")
        print("Continuing with domain data only...")
        diverse_ds = None
    else:
        diverse_ds = concatenate_datasets(diverse_datasets)
        print(f"\n✓ Total diverse samples: {len(diverse_ds):,}")

    # 4. Apply priority weighting
    if diverse_ds is not None:
        combined = apply_priority_weighting(domain_ds, diverse_ds, DOMAIN_WEIGHT)
    else:
        combined = domain_ds

    # 5. Train/val split
    train_ds, val_ds = create_train_val_split(combined, val_fraction=0.05)

    # 6. Save
    save_datasets(train_ds, val_ds, OUTPUT_PATH)

    # 7. Summary
    print("\n" + "="*70)
    print("COMPLETE!")
    print("="*70)

    print(f"\nFinal dataset saved to: {OUTPUT_PATH}")
    print(f"  Train: {len(train_ds):,} samples")
    print(f"  Val: {len(val_ds):,} samples")

    # Analyze composition
    combined = concatenate_datasets([train_ds, val_ds])
    source_dist = Counter(combined['source_domain'])

    print(f"\nSource distribution:")
    for source, count in sorted(source_dist.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(combined)
        is_domain = 'domain' if source.startswith('M') else 'diverse'
        print(f"  {source:20s}: {count:8,} ({pct:5.1f}%) [{is_domain}]")

    n_domain_instances = sum(combined['is_domain_specific'])
    n_diverse_instances = len(combined) - n_domain_instances

    print(f"\nPriority weighting result:")
    print(f"  Domain instances: {n_domain_instances:,} ({100*n_domain_instances/len(combined):.1f}%)")
    print(f"  Diverse instances: {n_diverse_instances:,} ({100*n_diverse_instances/len(combined):.1f}%)")
    print(f"  Actual domain priority: {n_domain_instances/n_diverse_instances:.2f}x")

    print(f"\nTo use in training:")
    print(f"  from datasets import load_from_disk")
    print(f"  train = load_from_disk('{OUTPUT_PATH}/train')")
    print(f"  val = load_from_disk('{OUTPUT_PATH}/validation')")

    print(f"\nReady to train with priority-weighted diverse data!")


if __name__ == "__main__":
    main()
