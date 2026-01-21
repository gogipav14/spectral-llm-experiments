"""
Create Balanced Training Dataset

Mix domain-specific datasets (489k samples) with diverse general datasets
to create a balanced training corpus that maintains expert specialization
while improving general capability.

Strategy:
  - Core: 489k domain-specific samples (maintains specialization)
  - Diverse: ~500k general samples (improves generalization)
  - Total: ~1M samples (balanced 50/50 split)
"""

import numpy as np
from datasets import load_dataset, load_from_disk, concatenate_datasets
from pathlib import Path
from collections import defaultdict


# Configuration
DOMAIN_SPECIFIC_PATH = 'data/preprocessed'
OUTPUT_PATH = 'data/preprocessed/balanced_training'

# Domain-specific datasets (already preprocessed)
DOMAIN_DATASETS = {
    'M1_logic': 50_270,
    'M2_epistemic': 100_000,
    'M3_time': 100_000,
    'M4_causal': 90_044,
    'M5_domain': 68_893,
    'M6_ethics': 80_000,
}
DOMAIN_TOTAL = sum(DOMAIN_DATASETS.values())  # 489,207


# Diverse datasets to add
DIVERSE_SOURCES = {
    # High-quality instruction/conversation data
    'openhermes': {
        'source': 'teknium/OpenHermes-2.5',
        'samples': 100_000,
        'fields': ['conversations'],
        'description': 'High-quality multi-turn conversations'
    },

    # Code data (complements Logic/Causal)
    'python_code': {
        'source': 'bigcode/the-stack',
        'subset': 'data/python',
        'samples': 50_000,
        'fields': ['content'],
        'description': 'Python code samples'
    },

    # General knowledge (complements Domain/Epistemic)
    'wikipedia': {
        'source': 'wikipedia',
        'subset': '20220301.en',
        'samples': 100_000,
        'fields': ['text'],
        'description': 'Wikipedia articles'
    },

    # Reasoning chains (complements Logic/Causal)
    'orca': {
        'source': 'Open-Orca/OpenOrca',
        'samples': 100_000,
        'fields': ['system_prompt', 'question', 'response'],
        'description': 'Step-by-step reasoning'
    },

    # Books/long-form (complements all domains)
    'books': {
        'source': 'the_pile_books3',
        'samples': 50_000,
        'fields': ['text'],
        'description': 'Book excerpts'
    },

    # Scientific papers (complements Epistemic/Domain)
    'arxiv': {
        'source': 'scientific_papers',
        'subset': 'arxiv',
        'samples': 50_000,
        'fields': ['article'],
        'description': 'ArXiv papers'
    },

    # Dialogue (complements Temporal/Ethics)
    'dailydialog': {
        'source': 'daily_dialog',
        'samples': 50_000,
        'fields': ['dialog'],
        'description': 'Daily conversations'
    },
}
DIVERSE_TOTAL = sum(ds['samples'] for ds in DIVERSE_SOURCES.values())


def load_domain_datasets():
    """Load all domain-specific datasets."""
    print("="*70)
    print("LOADING DOMAIN-SPECIFIC DATASETS")
    print("="*70)

    datasets = []

    for domain_name, expected_samples in DOMAIN_DATASETS.items():
        dataset_path = Path(DOMAIN_SPECIFIC_PATH) / domain_name / 'dataset_arrow'

        if not dataset_path.exists():
            print(f"  ⚠️  {domain_name}: Not found at {dataset_path}")
            continue

        print(f"\n  Loading {domain_name}...")
        ds = load_from_disk(str(dataset_path))

        # Add domain label
        ds = ds.add_column('source_domain', [domain_name] * len(ds))
        ds = ds.add_column('is_domain_specific', [True] * len(ds))

        datasets.append(ds)
        print(f"    ✓ Loaded {len(ds):,} samples (expected {expected_samples:,})")

    # Concatenate all domain datasets
    combined = concatenate_datasets(datasets)

    print(f"\n{'='*70}")
    print(f"Total domain-specific samples: {len(combined):,}")
    print(f"Expected: {DOMAIN_TOTAL:,}")
    print("="*70)

    return combined


def load_diverse_dataset(config, max_samples):
    """
    Load and preprocess a diverse dataset.

    Args:
        config: Dataset configuration dict
        max_samples: Maximum samples to load

    Returns:
        Processed dataset
    """
    source = config['source']
    subset = config.get('subset')
    fields = config['fields']

    print(f"\n  Loading {source}...")

    try:
        # Load dataset
        if subset:
            ds = load_dataset(source, subset, split='train', streaming=True)
        else:
            ds = load_dataset(source, split='train', streaming=True)

        # Take samples
        ds = ds.take(max_samples)

        # Convert to list (from streaming)
        samples = []
        for i, example in enumerate(ds):
            if i >= max_samples:
                break

            # Extract text from fields
            text_parts = []
            for field in fields:
                if field in example:
                    value = example[field]
                    if isinstance(value, list):
                        text_parts.extend([str(v) for v in value])
                    else:
                        text_parts.append(str(value))

            text = ' '.join(text_parts)

            samples.append({
                'text': text,
                'source_domain': source,
                'is_domain_specific': False
            })

            if (i + 1) % 10000 == 0:
                print(f"    Progress: {i+1:,}/{max_samples:,}")

        print(f"    ✓ Loaded {len(samples):,} samples")

        # Convert to HuggingFace dataset
        from datasets import Dataset
        return Dataset.from_list(samples)

    except Exception as e:
        print(f"    ✗ Failed to load {source}: {e}")
        return None


def load_all_diverse_datasets():
    """Load all diverse datasets."""
    print("\n" + "="*70)
    print("LOADING DIVERSE DATASETS")
    print("="*70)

    datasets = []

    for name, config in DIVERSE_SOURCES.items():
        max_samples = config['samples']
        description = config['description']

        print(f"\n{name}: {description}")
        ds = load_diverse_dataset(config, max_samples)

        if ds is not None:
            datasets.append(ds)

    # Concatenate all diverse datasets
    if datasets:
        combined = concatenate_datasets(datasets)
        print(f"\n{'='*70}")
        print(f"Total diverse samples: {len(combined):,}")
        print(f"Target: {DIVERSE_TOTAL:,}")
        print("="*70)
        return combined
    else:
        print("\n⚠️  No diverse datasets loaded!")
        return None


def create_balanced_dataset():
    """Create balanced training dataset."""
    print("\n" + "="*70)
    print("CREATING BALANCED TRAINING DATASET")
    print("="*70)

    # Load domain-specific datasets
    domain_ds = load_domain_datasets()

    # Load diverse datasets
    diverse_ds = load_all_diverse_datasets()

    if diverse_ds is None:
        print("\n⚠️  Using only domain-specific data")
        final_ds = domain_ds
    else:
        # Combine
        final_ds = concatenate_datasets([domain_ds, diverse_ds])

    # Shuffle
    print(f"\nShuffling {len(final_ds):,} samples...")
    final_ds = final_ds.shuffle(seed=42)

    # Add indices
    final_ds = final_ds.add_column('sample_id', list(range(len(final_ds))))

    # Statistics
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)

    n_domain = sum(1 for x in final_ds if x['is_domain_specific'])
    n_diverse = len(final_ds) - n_domain

    print(f"\nTotal samples: {len(final_ds):,}")
    print(f"  Domain-specific: {n_domain:,} ({100*n_domain/len(final_ds):.1f}%)")
    print(f"  Diverse:         {n_diverse:,} ({100*n_diverse/len(final_ds):.1f}%)")

    # Source breakdown
    print(f"\nSource breakdown:")
    source_counts = defaultdict(int)
    for example in final_ds:
        source_counts[example['source_domain']] += 1

    for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        pct = 100 * count / len(final_ds)
        print(f"  {source:20s}: {count:7,} ({pct:5.2f}%)")

    return final_ds


def save_dataset(dataset, output_path):
    """Save processed dataset."""
    print(f"\n{'='*70}")
    print("SAVING DATASET")
    print("="*70)

    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save as Arrow format (efficient)
    arrow_path = output_path / 'dataset_arrow'
    print(f"\nSaving to: {arrow_path}")
    dataset.save_to_disk(str(arrow_path))

    print(f"✓ Saved {len(dataset):,} samples")

    # Save metadata
    metadata = {
        'total_samples': len(dataset),
        'domain_specific': sum(1 for x in dataset if x['is_domain_specific']),
        'diverse': sum(1 for x in dataset if not x['is_domain_specific']),
        'sources': dict(sorted(
            defaultdict(int,
                (example['source_domain'], 1)
                for example in dataset
            ).items()
        ))
    }

    import json
    metadata_path = output_path / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"✓ Saved metadata to: {metadata_path}")


def create_simple_fallback():
    """
    Simple fallback: Just combine domain datasets if diverse loading fails.
    """
    print("\n" + "="*70)
    print("SIMPLE FALLBACK: DOMAIN DATASETS ONLY")
    print("="*70)

    datasets = []

    for domain_name in DOMAIN_DATASETS.keys():
        dataset_path = Path(DOMAIN_SPECIFIC_PATH) / domain_name / 'dataset_arrow'

        if dataset_path.exists():
            ds = load_from_disk(str(dataset_path))
            ds = ds.add_column('source_domain', [domain_name] * len(ds))
            ds = ds.add_column('is_domain_specific', [True] * len(ds))
            datasets.append(ds)
            print(f"  ✓ {domain_name}: {len(ds):,} samples")

    combined = concatenate_datasets(datasets)
    combined = combined.shuffle(seed=42)
    combined = combined.add_column('sample_id', list(range(len(combined))))

    print(f"\nTotal: {len(combined):,} samples (domain-specific only)")

    return combined


if __name__ == "__main__":
    print("="*70)
    print("BALANCED TRAINING DATASET CREATION")
    print("="*70)
    print(f"\nTarget composition:")
    print(f"  Domain-specific: {DOMAIN_TOTAL:,} samples (50%)")
    print(f"  Diverse sources: {DIVERSE_TOTAL:,} samples (50%)")
    print(f"  Total:           {DOMAIN_TOTAL + DIVERSE_TOTAL:,} samples")

    print("\nDiverse sources:")
    for name, config in DIVERSE_SOURCES.items():
        print(f"  - {name:15s}: {config['samples']:6,} samples - {config['description']}")

    print("\n" + "="*70)
    input("Press Enter to continue or Ctrl+C to abort...")

    try:
        # Create balanced dataset
        dataset = create_balanced_dataset()
    except Exception as e:
        print(f"\n⚠️  Error creating balanced dataset: {e}")
        print("Falling back to domain-specific only...")
        dataset = create_simple_fallback()

    # Save
    save_dataset(dataset, OUTPUT_PATH)

    print("\n" + "="*70)
    print("COMPLETE")
    print("="*70)
    print(f"\nBalanced training dataset ready at:")
    print(f"  {OUTPUT_PATH}/dataset_arrow")
    print(f"\nTo use in training:")
    print(f"  dataset = load_from_disk('{OUTPUT_PATH}/dataset_arrow')")
    print(f"\nNext step:")
    print(f"  python train_6x6_experts.py")
