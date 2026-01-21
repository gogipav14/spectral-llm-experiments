"""
Prepare Training Data for 6x6 Expert System

Loads domain-specific datasets, optionally adds diverse data,
tokenizes everything, and saves ready-to-train format.
"""

import numpy as np
from datasets import load_from_disk, concatenate_datasets, Dataset
from transformers import GPT2TokenizerFast
from pathlib import Path
from collections import defaultdict, Counter
import json
from tqdm import tqdm


# Configuration
DOMAIN_DATA_PATH = Path('data/preprocessed')
OUTPUT_PATH = Path('data/preprocessed/training_ready')
MAX_SEQ_LENGTH = 512
TOKENIZER_NAME = 'gpt2'

# Domain datasets to load
DOMAIN_DATASETS = [
    'M1_logic',
    'M2_epistemic',
    'M3_time',
    'M4_causal',
    'M5_domain',
    'M6_ethics'
]


def load_tokenizer():
    """Load GPT-2 tokenizer."""
    print("Loading tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER_NAME)

    # Set padding token (GPT-2 doesn't have one by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Tokenizer: {TOKENIZER_NAME}")
    print(f"  Vocab size: {tokenizer.vocab_size:,}")
    print(f"  PAD token: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    print(f"  EOS token: {tokenizer.eos_token} (ID: {tokenizer.eos_token_id})")

    return tokenizer


def load_domain_datasets():
    """Load all preprocessed domain datasets."""
    print("\n" + "="*70)
    print("LOADING DOMAIN DATASETS")
    print("="*70)

    datasets = []
    total_samples = 0

    for domain_name in DOMAIN_DATASETS:
        dataset_path = DOMAIN_DATA_PATH / domain_name / 'dataset_arrow'

        if not dataset_path.exists():
            print(f"\n⚠️  {domain_name}: Not found at {dataset_path}")
            print(f"   Skipping...")
            continue

        print(f"\n{domain_name}:")
        ds = load_from_disk(str(dataset_path))

        # Add metadata
        ds = ds.map(
            lambda x: {
                'source_domain': domain_name,
                'is_domain_specific': True
            },
            desc=f"Adding metadata to {domain_name}"
        )

        datasets.append(ds)
        total_samples += len(ds)
        print(f"  ✓ Loaded {len(ds):,} samples")

    if not datasets:
        raise ValueError("No domain datasets found!")

    # Concatenate
    combined = concatenate_datasets(datasets)

    print(f"\n{'='*70}")
    print(f"Total domain samples: {total_samples:,}")
    print(f"Combined dataset: {len(combined):,} samples")
    print("="*70)

    return combined


def add_diverse_data(domain_dataset, n_samples=100_000):
    """
    Optionally add diverse data (Wikipedia as default).

    Args:
        domain_dataset: Existing domain dataset
        n_samples: Number of diverse samples to add

    Returns:
        Combined dataset
    """
    print("\n" + "="*70)
    print(f"ADDING DIVERSE DATA ({n_samples:,} samples)")
    print("="*70)

    try:
        from datasets import load_dataset

        # Try loading Wikipedia
        print("\nLoading Wikipedia...")
        wiki = load_dataset(
            'wikipedia',
            '20220301.en',
            split='train',
            streaming=True  # Stream to avoid loading all at once
        )

        # Take samples
        print(f"Extracting {n_samples:,} samples...")
        samples = []

        for i, example in enumerate(tqdm(wiki, total=n_samples, desc="Wikipedia")):
            if i >= n_samples:
                break

            samples.append({
                'text': example['text'],
                'source_domain': 'wikipedia',
                'is_domain_specific': False
            })

        # Convert to dataset
        diverse_ds = Dataset.from_list(samples)

        print(f"\n✓ Loaded {len(diverse_ds):,} Wikipedia samples")

        # Combine with domain data
        combined = concatenate_datasets([domain_dataset, diverse_ds])

        print(f"\nCombined dataset:")
        print(f"  Domain: {len(domain_dataset):,} samples")
        print(f"  Diverse: {len(diverse_ds):,} samples")
        print(f"  Total: {len(combined):,} samples")

        return combined

    except Exception as e:
        print(f"\n⚠️  Failed to load diverse data: {e}")
        print("Continuing with domain data only...")
        return domain_dataset


def tokenize_dataset(dataset, tokenizer, max_length=512):
    """
    Tokenize dataset for training.

    Args:
        dataset: HuggingFace dataset
        tokenizer: Tokenizer
        max_length: Maximum sequence length

    Returns:
        Tokenized dataset
    """
    print("\n" + "="*70)
    print("TOKENIZING DATASET")
    print("="*70)

    print(f"\nMax sequence length: {max_length}")
    print(f"Tokenizing {len(dataset):,} samples...")

    def tokenize_function(examples):
        """Tokenize a batch of examples."""
        # Tokenize
        tokenized = tokenizer(
            examples['text'],
            truncation=True,
            max_length=max_length,
            padding='max_length',
            return_tensors='np'
        )

        # Create labels (shift input_ids by 1 for next-token prediction)
        labels = tokenized['input_ids'].copy()

        # Mask padding tokens in labels (-100 is ignored in loss)
        labels[tokenized['attention_mask'] == 0] = -100

        return {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels': labels
        }

    # Tokenize in batches
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        batch_size=1000,
        remove_columns=['text'],  # Remove raw text to save space
        desc="Tokenizing"
    )

    # Analyze token lengths
    print("\nAnalyzing token lengths...")
    lengths = [sum(x) for x in tokenized_dataset['attention_mask']]

    print(f"  Mean length: {np.mean(lengths):.1f} tokens")
    print(f"  Median length: {np.median(lengths):.1f} tokens")
    print(f"  Max length: {np.max(lengths)} tokens")
    print(f"  Samples at max: {sum(l == max_length for l in lengths):,} ({100*sum(l == max_length for l in lengths)/len(lengths):.1f}%)")

    return tokenized_dataset


def create_train_val_split(dataset, val_fraction=0.05, seed=42):
    """Split into train and validation sets."""
    print("\n" + "="*70)
    print("CREATING TRAIN/VAL SPLIT")
    print("="*70)

    print(f"\nValidation fraction: {val_fraction:.1%}")
    print(f"Seed: {seed}")

    # Shuffle first
    dataset = dataset.shuffle(seed=seed)

    # Split
    val_size = int(len(dataset) * val_fraction)
    train_size = len(dataset) - val_size

    train_dataset = dataset.select(range(train_size))
    val_dataset = dataset.select(range(train_size, len(dataset)))

    print(f"\nTrain samples: {len(train_dataset):,} ({100*len(train_dataset)/len(dataset):.1f}%)")
    print(f"Val samples:   {len(val_dataset):,} ({100*len(val_dataset)/len(dataset):.1f}%)")

    return train_dataset, val_dataset


def analyze_dataset(dataset):
    """Analyze dataset composition."""
    print("\n" + "="*70)
    print("DATASET ANALYSIS")
    print("="*70)

    # Count by source
    source_counts = Counter(dataset['source_domain'])

    print("\nSource distribution:")
    for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(dataset)
        print(f"  {source:20s}: {count:7,} samples ({pct:5.1f}%)")

    # Domain vs diverse
    n_domain = sum(dataset['is_domain_specific'])
    n_diverse = len(dataset) - n_domain

    print(f"\nData type:")
    print(f"  Domain-specific: {n_domain:,} ({100*n_domain/len(dataset):.1f}%)")
    print(f"  Diverse:         {n_diverse:,} ({100*n_diverse/len(dataset):.1f}%)")

    # Token statistics (if tokenized)
    if 'input_ids' in dataset.column_names:
        print(f"\nTokenization:")
        lengths = [sum(x) for x in dataset['attention_mask']]
        print(f"  Total tokens: {sum(lengths):,}")
        print(f"  Avg tokens/sample: {np.mean(lengths):.1f}")
        print(f"  Total tokens (train): ~{sum(lengths):,}")


def save_dataset(train_dataset, val_dataset, output_path, metadata):
    """Save processed datasets."""
    print("\n" + "="*70)
    print("SAVING DATASETS")
    print("="*70)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save train
    train_path = output_path / 'train'
    print(f"\nSaving train set to: {train_path}")
    train_dataset.save_to_disk(str(train_path))
    print(f"  ✓ Saved {len(train_dataset):,} samples")

    # Save validation
    val_path = output_path / 'validation'
    print(f"\nSaving validation set to: {val_path}")
    val_dataset.save_to_disk(str(val_path))
    print(f"  ✓ Saved {len(val_dataset):,} samples")

    # Save metadata
    metadata_path = output_path / 'metadata.json'
    print(f"\nSaving metadata to: {metadata_path}")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved metadata")

    print(f"\n{'='*70}")
    print("DATASETS SAVED")
    print("="*70)
    print(f"\nLocation: {output_path}")
    print(f"  - train/")
    print(f"  - validation/")
    print(f"  - metadata.json")


def main():
    """Main data preparation pipeline."""
    print("="*70)
    print("PREPARING TRAINING DATA FOR 6x6 EXPERT SYSTEM")
    print("="*70)

    # Load tokenizer
    tokenizer = load_tokenizer()

    # Load domain datasets
    domain_dataset = load_domain_datasets()

    # Ask about diverse data
    print("\n" + "="*70)
    print("Would you like to add diverse data? (Recommended)")
    print("This will download ~100k Wikipedia samples (~500MB)")
    response = input("Add diverse data? [y/N]: ").strip().lower()

    if response in ['y', 'yes']:
        print("\nHow many diverse samples? (default: 100000)")
        n_samples = input("Number of samples [100000]: ").strip()
        n_samples = int(n_samples) if n_samples else 100_000

        dataset = add_diverse_data(domain_dataset, n_samples=n_samples)
    else:
        print("\nUsing domain data only...")
        dataset = domain_dataset

    # Shuffle
    print("\nShuffling dataset...")
    dataset = dataset.shuffle(seed=42)

    # Analyze before tokenization
    analyze_dataset(dataset)

    # Tokenize
    tokenized_dataset = tokenize_dataset(dataset, tokenizer, max_length=MAX_SEQ_LENGTH)

    # Train/val split
    train_dataset, val_dataset = create_train_val_split(
        tokenized_dataset,
        val_fraction=0.05,
        seed=42
    )

    # Create metadata
    metadata = {
        'total_samples': len(dataset),
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'max_seq_length': MAX_SEQ_LENGTH,
        'tokenizer': TOKENIZER_NAME,
        'vocab_size': tokenizer.vocab_size,
        'source_distribution': dict(Counter(dataset['source_domain'])),
        'domain_specific': sum(dataset['is_domain_specific']),
        'diverse': len(dataset) - sum(dataset['is_domain_specific']),
    }

    # Save
    save_dataset(train_dataset, val_dataset, OUTPUT_PATH, metadata)

    # Final summary
    print("\n" + "="*70)
    print("DATA PREPARATION COMPLETE")
    print("="*70)

    print(f"\nDatasets ready for training:")
    print(f"  Location: {OUTPUT_PATH}")
    print(f"  Train: {len(train_dataset):,} samples")
    print(f"  Val: {len(val_dataset):,} samples")
    print(f"  Max seq length: {MAX_SEQ_LENGTH}")

    print(f"\nTo load in training:")
    print(f"  from datasets import load_from_disk")
    print(f"  train_ds = load_from_disk('{OUTPUT_PATH}/train')")
    print(f"  val_ds = load_from_disk('{OUTPUT_PATH}/validation')")

    print(f"\nNext step:")
    print(f"  python train_6x6_experts.py")


if __name__ == "__main__":
    main()
