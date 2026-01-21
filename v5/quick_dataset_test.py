"""
Quick test of known large datasets.
"""

from datasets import load_dataset

# Known large, fast-loading datasets
tests = [
    # Logic/Math
    ('openai/gsm8k', 'main'),
    ('allenai/ai2_arc', 'ARC-Challenge'),
    ('allenai/ai2_arc', 'ARC-Easy'),
    ('google/boolq', None),
    ('winogrande', 'winogrande_xl'),
    ('piqa', None),

    # Epistemic/NLI
    ('facebook/anli', None),
    ('nyu-mll/multi_nli', None),
    ('stanfordnlp/snli', None),
    ('yelp_review_full', None),
    ('ag_news', None),

    # Q&A / Temporal
    ('ucinlp/drop', None),
    ('rajpurkar/squad', None),
    ('rajpurkar/squad_v2', None),
    ('Rowan/hellaswag', None),

    # Causal
    ('super_glue', 'copa'),
    ('winogrande', 'winogrande_xl'),

    # Domain/General
    ('allenai/sciq', None),
    ('tau/commonsense_qa', None),

    # Ethics
    ('Anthropic/hh-rlhf', None),
    ('OpenAssistant/oasst1', None),
    ('PKU-Alignment/PKU-SafeRLHF', None),
]

results = []

print("Testing datasets...")
for name, config in tests:
    try:
        config_str = f" ({config})" if config else ""

        if config:
            ds = load_dataset(name, config, trust_remote_code=False)
        else:
            ds = load_dataset(name, trust_remote_code=False)

        # Get train split size
        if 'train' in ds:
            size = len(ds['train'])
        elif 'validation' in ds:
            size = len(ds['validation'])
        else:
            size = len(ds[list(ds.keys())[0]])

        results.append((name, config, size))
        print(f"✓ {name}{config_str}: {size:,}")
    except Exception as e:
        print(f"✗ {name}{config_str}: {str(e)[:60]}")

print(f"\n\nFound {len(results)} working datasets:")
for name, config, size in sorted(results, key=lambda x: x[2], reverse=True):
    config_str = f" ({config})" if config else ""
    print(f"  {name}{config_str}: {size:,} samples")
