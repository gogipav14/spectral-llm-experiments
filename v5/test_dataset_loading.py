"""
Test loading all datasets for the 6-mother architecture to verify availability.
"""

from datasets import load_dataset
from domain_config import DOMAIN_CONFIGS

def test_dataset_load(dataset_name, config_name=None, split='train'):
    """Test if a dataset can be loaded."""
    try:
        if config_name:
            ds = load_dataset(dataset_name, config_name, split=split)
        else:
            ds = load_dataset(dataset_name, split=split)
        return True, len(ds), None
    except Exception as e:
        return False, 0, str(e)

def main():
    print("=" * 70)
    print("DATASET AVAILABILITY CHECK")
    print("=" * 70)

    all_datasets = {
        'M1_logic': [
            ('Yale-LILY/folio', None),
            ('google/boolq', None),
        ],
        'M2_epistemic': [
            ('nyu-mll/multi_nli', None),
            ('stanfordnlp/snli', None),
            ('truthfulqa/truthful_qa', 'generation'),
            ('fever', 'v1.0'),
            ('allenai/scifact', None),
        ],
        'M3_time': [
            ('qwant-research/TIME-Lite', None),
            ('google-research-datasets/Temporal-NLI', None),
            ('SkitCon/torque-dataset', None),
        ],
        'M4_causal': [
            ('super_glue', 'copa'),
            ('12ml/e-CARE', None),
            ('causal-nlp/CLadder', None),
            ('LLDDSS/Causal3D_Dataset', None),
        ],
        'M5_domain': [
            ('derek-thomas/ScienceQA', None),
            ('kmfoda/booksum', None),
            ('cais/mmlu', 'all'),
            ('DFKI-SLT/cross_ner', 'conll2003'),
        ],
        'M6_ethics': [
            ('hendrycks/ethics', 'commonsense'),
            ('demelin/moral_stories', None),
            ('allenai/social_bias_frames', None),
            ('shivaniku/UniMoral', None),
            ('HannahRoseKirk/prism-alignment', 'survey'),
        ],
    }

    results = {}

    for mother_key, datasets in all_datasets.items():
        print(f"\n{mother_key}:")
        print("-" * 70)

        results[mother_key] = []

        for dataset_name, config_name in datasets:
            config_str = f" (config: {config_name})" if config_name else ""
            print(f"\n  Testing {dataset_name}{config_str}...")

            success, size, error = test_dataset_load(dataset_name, config_name)

            if success:
                print(f"    ✓ SUCCESS: {size:,} samples")
                results[mother_key].append({
                    'name': dataset_name,
                    'config': config_name,
                    'status': 'success',
                    'size': size
                })
            else:
                print(f"    ✗ FAILED: {error}")
                results[mother_key].append({
                    'name': dataset_name,
                    'config': config_name,
                    'status': 'failed',
                    'error': error
                })

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for mother_key, dataset_results in results.items():
        total = len(dataset_results)
        successful = sum(1 for r in dataset_results if r['status'] == 'success')
        failed = total - successful

        status_symbol = "✓" if failed == 0 else "⚠"
        print(f"\n{status_symbol} {mother_key}: {successful}/{total} datasets available")

        if failed > 0:
            print(f"  Failed datasets:")
            for r in dataset_results:
                if r['status'] == 'failed':
                    config_str = f" (config: {r['config']})" if r['config'] else ""
                    print(f"    - {r['name']}{config_str}")

    # Overall status
    total_datasets = sum(len(r) for r in results.values())
    total_successful = sum(sum(1 for d in r if d['status'] == 'success') for r in results.values())
    total_failed = total_datasets - total_successful

    print(f"\n{'=' * 70}")
    print(f"OVERALL: {total_successful}/{total_datasets} datasets available")
    print(f"  ✓ Success: {total_successful}")
    print(f"  ✗ Failed: {total_failed}")

    if total_failed > 0:
        print(f"\n⚠ {total_failed} datasets need to be replaced with working alternatives")
    else:
        print(f"\n✓ All datasets are available and ready for preprocessing!")

if __name__ == "__main__":
    main()
