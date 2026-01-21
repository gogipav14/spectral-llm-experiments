"""
Search for large, working datasets for each mother layer.
"""

from datasets import load_dataset

# Large dataset candidates for each domain
candidates = {
    'Logic': [
        ('openai/gsm8k', 'main'),
        ('allenai/ai2_arc', 'ARC-Challenge'),
        ('allenai/ai2_arc', 'ARC-Easy'),
        ('google/boolq', None),
        ('lighteval/MATH', 'all'),
        ('deepmind/code_contests', None),
    ],
    'Epistemic': [
        ('facebook/anli', None),
        ('nyu-mll/multi_nli', None),
        ('stanfordnlp/snli', None),
        ('google-research-datasets/natural_questions', None),
        ('yelp_review_full', None),
        ('ag_news', None),
    ],
    'Time': [
        ('ucinlp/drop', None),
        ('rajpurkar/squad', None),
        ('rajpurkar/squad_v2', None),
        ('tau/commonsense_qa', None),
        ('Rowan/hellaswag', None),
    ],
    'Causal': [
        ('super_glue', 'copa'),
        ('Rowan/hellaswag', None),
        ('winogrande', 'winogrande_xl'),
        ('piqa', None),
    ],
    'Domain': [
        ('cais/mmlu', 'all'),
        ('lighteval/MATH', 'all'),
        ('openai/gsm8k', 'main'),
        ('allenai/sciq', None),
        ('ybisk/piqa', None),
        ('tau/commonsense_qa', None),
    ],
    'Ethics': [
        ('Anthropic/hh-rlhf', None),
        ('OpenAssistant/oasst1', None),
        ('PKU-Alignment/PKU-SafeRLHF', None),
        ('HuggingFaceH4/ultrafeedback_binarized', None),
        ('argilla/ultrafeedback-binarized-preferences', None),
    ],
}

print("=" * 70)
print("SEARCHING FOR LARGE DATASETS")
print("=" * 70)

all_found = {}

for domain, datasets in candidates.items():
    print(f"\n{domain}:")
    print("-" * 70)
    found = []

    for name, config in datasets:
        try:
            config_str = f" (config: {config})" if config else ""
            print(f"  Testing {name}{config_str}...", end=" ")

            if config:
                ds = load_dataset(name, config)
            else:
                ds = load_dataset(name)

            # Try to get train split
            if 'train' in ds:
                size = len(ds['train'])
                split_used = 'train'
            elif 'validation' in ds:
                size = len(ds['validation'])
                split_used = 'validation'
            else:
                split_name = list(ds.keys())[0]
                size = len(ds[split_name])
                split_used = split_name

            print(f"✓ {size:,} samples (split: {split_used})")
            found.append((name, config, size, split_used))
        except Exception as e:
            error_msg = str(e)[:80]
            print(f"✗ FAILED: {error_msg}")

    all_found[domain] = found

# Summary
print("\n" + "=" * 70)
print("SUMMARY - AVAILABLE LARGE DATASETS")
print("=" * 70)

for domain, found in all_found.items():
    total_samples = sum(size for _, _, size, _ in found)
    print(f"\n{domain}: {len(found)} datasets, {total_samples:,} total samples")
    for name, config, size, split in found:
        config_str = f" (config: {config})" if config else ""
        print(f"  - {name}{config_str}: {size:,} samples")
