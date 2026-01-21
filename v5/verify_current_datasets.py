"""
Verify datasets that are currently referenced in domain_datasets.py
"""

from datasets import load_dataset

def test_dataset(name, config=None, split='train'):
    """Test loading a dataset."""
    try:
        if config:
            ds = load_dataset(name, config, split=split)
        else:
            ds = load_dataset(name, split=split)
        return True, len(ds), None
    except Exception as e:
        # Try validation split if train fails
        if split == 'train' and 'validation' in str(e):
            try:
                if config:
                    ds = load_dataset(name, config, split='validation')
                else:
                    ds = load_dataset(name, split='validation')
                return True, len(ds), f"Used validation split instead of train"
            except:
                pass
        return False, 0, str(e)

# Test all datasets currently referenced in code
datasets_to_test = {
    'M1_logic': [
        ('tasksource/proofwriter', None),
        ('tasksource/folio', None),
        ('google/boolq', None),
    ],
    'M2_epistemic': [
        ('nyu-mll/multi_nli', None),
        ('stanfordnlp/snli', None),
        ('truthfulqa/truthful_qa', 'generation'),
    ],
    'M3_time': [
        ('qwant-research/TIME-Lite', None),
        ('google-research-datasets/Temporal-NLI', None),
    ],
    'M4_causal': [
        ('super_glue', 'copa'),
        ('12ml/e-CARE', None),
        ('causal-nlp/CLadder', None),
    ],
    'M5_domain': [
        ('derek-thomas/ScienceQA', None),
        ('kmfoda/booksum', None),
        ('cais/mmlu', 'all'),
    ],
    'M6_ethics': [
        ('HannahRoseKirk/prism-alignment', 'survey'),
    ],
}

print("=" * 70)
print("VERIFYING CURRENT DATASET REFERENCES")
print("=" * 70)

for mother, datasets in datasets_to_test.items():
    print(f"\n{mother}:")
    for name, config in datasets:
        config_str = f" (config: {config})" if config else ""
        print(f"  Testing {name}{config_str}...")
        success, size, note = test_dataset(name, config)
        if success:
            note_str = f" [{note}]" if note else ""
            print(f"    ✓ {size:,} samples{note_str}")
        else:
            print(f"    ✗ FAILED: {note}")
