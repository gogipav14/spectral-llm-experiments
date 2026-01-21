"""
Search for working temporal reasoning and ethics datasets.
"""

from datasets import load_dataset

# Test potential temporal datasets
temporal_candidates = [
    ('ucinlp/drop', None),  # Discrete Reasoning Over Paragraphs (has temporal elements)
    ('numglue', None),  # Numerical reasoning
    ('allenai/timedi', None),  # TimeBank/TimeML
    ('kiddothe2b/multilingual_time_expressions', None),
    ('joelito/temporal_questions', None),
]

# Test potential ethics datasets
ethics_candidates = [
    ('HannahRoseKirk/prism-alignment', 'survey'),  # Already know this works
    ('Anthropic/hh-rlhf', None),  # Helpful/Harmless Human Feedback
    ('allenai/scruples', None),  # Moral reasoning
    ('CrowS-Pairs/crows_pairs', None),  # Bias eval
    ('jinaai/code_exercises', None),  # May have ethical components
]

print("=" * 70)
print("SEARCHING FOR TEMPORAL REASONING DATASETS")
print("=" * 70)

temporal_found = []
for name, config in temporal_candidates:
    try:
        config_str = f" (config: {config})" if config else ""
        print(f"\nTesting {name}{config_str}...")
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

        print(f"  ✓ SUCCESS: {size:,} samples (split: {split_used})")
        temporal_found.append((name, config, size))
    except Exception as e:
        print(f"  ✗ FAILED: {str(e)[:100]}")

print("\n" + "=" * 70)
print("SEARCHING FOR ETHICS DATASETS")
print("=" * 70)

ethics_found = []
for name, config in ethics_candidates:
    try:
        config_str = f" (config: {config})" if config else ""
        print(f"\nTesting {name}{config_str}...")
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

        print(f"  ✓ SUCCESS: {size:,} samples (split: {split_used})")
        ethics_found.append((name, config, size))
    except Exception as e:
        print(f"  ✗ FAILED: {str(e)[:100]}")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\nTemporal datasets found: {len(temporal_found)}")
for name, config, size in temporal_found:
    config_str = f" (config: {config})" if config else ""
    print(f"  - {name}{config_str}: {size:,} samples")

print(f"\nEthics datasets found: {len(ethics_found)}")
for name, config, size in ethics_found:
    config_str = f" (config: {config})" if config else ""
    print(f"  - {name}{config_str}: {size:,} samples")
