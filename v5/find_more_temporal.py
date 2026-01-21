"""
Search for more temporal and sequence-related datasets.
"""

from datasets import load_dataset

# More temporal/sequence candidates
candidates = [
    # Temporal
    ('tau/scrolls', 'qasper'),  # Long documents with temporal elements
    ('tau/scat', None),  # Scientific claim annotation (temporal aspects)
    ('tuetschek/e2e_nlg', None),  # Event ordering
    ('GEM/wiki_auto', None),  # Text simplification (sequence)
    ('SQuAD', 'plain_text'),  # Reading comprehension

    # Additional ethics
    ('hendrycks_ethics', None),  # Try without script
    ('PKU-Alignment/PKU-SafeRLHF', None),  # Safety alignment
    ('OpenAssistant/oasst1', None),  # Conversation with value alignment
    ('lmsys/chatbot_arena_conversations', None),  # Human preferences
]

print("=" * 70)
print("SEARCHING FOR ADDITIONAL DATASETS")
print("=" * 70)

found = []
for name, config in candidates:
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
        found.append((name, config, size, split_used))
    except Exception as e:
        error_msg = str(e)[:120]
        print(f"  ✗ FAILED: {error_msg}")

print("\n" + "=" * 70)
print(f"FOUND {len(found)} DATASETS")
print("=" * 70)
for name, config, size, split in found:
    config_str = f" (config: {config})" if config else ""
    print(f"  - {name}{config_str}: {size:,} samples (split: {split})")
