"""
Pre-tokenize all domain datasets for the 6 Mother Layers.

This script:
1. Loads all domain-specific datasets
2. Tokenizes them in parallel using HuggingFace's map() with multiprocessing
3. Saves preprocessed datasets to disk cache
4. Can be run once and reused for all training

Usage:
    python preprocess_domains.py --all                    # Process all 6 datasets
    python preprocess_domains.py --mothers M1_logic M2_epistemic  # Specific datasets
    python preprocess_domains.py --target-samples 50000   # Custom sample count
"""

import argparse
import time
from pathlib import Path
import multiprocessing as mp

from domain_datasets import load_domain_dataset
from domain_config import DOMAIN_CONFIGS


def preprocess_dataset(mother_key: str, target_samples: int = 10000, use_cache: bool = True, num_proc: int = None):
    """
    Preprocess a single domain dataset with parallelization.

    Args:
        mother_key: Key for the mother layer (e.g., 'M1_logic')
        target_samples: Target number of samples to generate
        use_cache: Whether to use cached data if available
        num_proc: Number of processes for parallel tokenization (None = auto)

    Returns:
        Success status and dataset size
    """
    print(f"\n{'='*70}")
    print(f"PREPROCESSING {mother_key}")
    print(f"{'='*70}")

    start_time = time.time()

    try:
        # Load and preprocess dataset
        # The load_domain_dataset function already handles:
        # - Loading from HuggingFace
        # - Parallel tokenization via .map()
        # - Mixing datasets
        # - Caching to disk
        dataset = load_domain_dataset(
            mother_key,
            target_samples=target_samples,
            use_cache=use_cache
        )

        elapsed = time.time() - start_time
        dataset_size = len(dataset.dataset)

        print(f"\n✓ {mother_key} preprocessed successfully")
        print(f"  Samples: {dataset_size:,}")
        print(f"  Time: {elapsed:.2f}s")
        print(f"  Cache location: {dataset.cache_dir}")

        return True, dataset_size

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n✗ {mother_key} preprocessing failed")
        print(f"  Error: {e}")
        print(f"  Time: {elapsed:.2f}s")

        import traceback
        traceback.print_exc()

        return False, 0


def preprocess_all_datasets(
    mother_keys: list = None,
    target_samples: int = 10000,
    use_cache: bool = True,
    force_rebuild: bool = False
):
    """
    Preprocess all domain datasets.

    Args:
        mother_keys: List of mother keys to process (None = all)
        target_samples: Target samples per dataset
        use_cache: Whether to use cached data
        force_rebuild: If True, ignore cache and rebuild all datasets
    """
    if mother_keys is None:
        mother_keys = list(DOMAIN_CONFIGS.keys())

    print("=" * 70)
    print("DOMAIN DATASET PREPROCESSING")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Datasets to process: {len(mother_keys)}")
    print(f"  Target samples per dataset: {target_samples:,}")
    print(f"  Use cache: {not force_rebuild}")
    print(f"  Available CPU cores: {mp.cpu_count()}")

    overall_start = time.time()
    results = {}

    for i, mother_key in enumerate(mother_keys, 1):
        print(f"\n[{i}/{len(mother_keys)}] Processing {mother_key}...")

        success, dataset_size = preprocess_dataset(
            mother_key,
            target_samples=target_samples,
            use_cache=(use_cache and not force_rebuild)
        )

        results[mother_key] = {
            'success': success,
            'size': dataset_size
        }

    # Summary
    overall_elapsed = time.time() - overall_start

    print("\n" + "=" * 70)
    print("PREPROCESSING SUMMARY")
    print("=" * 70)

    successful = sum(1 for r in results.values() if r['success'])
    failed = len(results) - successful
    total_samples = sum(r['size'] for r in results.values())

    print(f"\nResults:")
    print(f"  ✓ Successful: {successful}/{len(results)}")
    print(f"  ✗ Failed: {failed}/{len(results)}")
    print(f"  Total samples: {total_samples:,}")
    print(f"  Total time: {overall_elapsed:.2f}s ({overall_elapsed/60:.2f} min)")

    print(f"\nPer-dataset breakdown:")
    for mother_key, result in results.items():
        status = "✓" if result['success'] else "✗"
        size_str = f"{result['size']:,}" if result['success'] else "N/A"
        config = DOMAIN_CONFIGS[mother_key]
        print(f"  {status} {mother_key:15s} ({config['name']:12s}): {size_str:>10s} samples")

    if failed > 0:
        print(f"\n⚠ Warning: {failed} dataset(s) failed to preprocess")
        print("  Check error messages above for details")
    else:
        print(f"\n✓ All datasets preprocessed successfully!")

    return results


def check_cache_status():
    """Check which datasets are already cached (Arrow format)."""
    print("=" * 70)
    print("CACHE STATUS (Arrow Format)")
    print("=" * 70)

    cache_base = Path("./data/preprocessed")

    total_size_mb = 0
    cached_count = 0

    for mother_key, config in DOMAIN_CONFIGS.items():
        cache_path = cache_base / mother_key / "dataset_arrow"
        status = "✓ CACHED" if cache_path.exists() else "✗ NOT CACHED"

        if cache_path.exists():
            # Calculate total size of Arrow cache directory
            import os
            size_mb = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(cache_path)
                for filename in filenames
            ) / (1024 * 1024)
            total_size_mb += size_mb
            cached_count += 1
            print(f"  {status:15s} {mother_key:15s} ({config['name']:12s}) - {size_mb:>8.2f} MB")
        else:
            print(f"  {status:15s} {mother_key:15s} ({config['name']:12s})")

    if cached_count > 0:
        print(f"\n  Total cached: {cached_count}/{len(DOMAIN_CONFIGS)} datasets")
        print(f"  Total size: {total_size_mb:.2f} MB ({total_size_mb/1024:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(
        description="Pre-tokenize all domain datasets for 6-mother architecture"
    )

    parser.add_argument(
        '--all',
        action='store_true',
        help='Process all 6 domain datasets'
    )

    parser.add_argument(
        '--mothers',
        nargs='+',
        choices=list(DOMAIN_CONFIGS.keys()),
        help='Specific mother datasets to process (e.g., M1_logic M2_epistemic)'
    )

    parser.add_argument(
        '--target-samples',
        type=int,
        default=10000,
        help='Target number of samples per dataset (default: 10000)'
    )

    parser.add_argument(
        '--force-rebuild',
        action='store_true',
        help='Force rebuild all datasets, ignoring cache'
    )

    parser.add_argument(
        '--check-cache',
        action='store_true',
        help='Check cache status and exit'
    )

    args = parser.parse_args()

    # Check cache status if requested
    if args.check_cache:
        check_cache_status()
        return

    # Determine which datasets to process
    if args.all:
        mother_keys = list(DOMAIN_CONFIGS.keys())
    elif args.mothers:
        mother_keys = args.mothers
    else:
        # Default: show help and cache status
        parser.print_help()
        print("\n")
        check_cache_status()
        return

    # Preprocess datasets
    results = preprocess_all_datasets(
        mother_keys=mother_keys,
        target_samples=args.target_samples,
        use_cache=True,
        force_rebuild=args.force_rebuild
    )

    # Exit with error code if any failed
    failed = sum(1 for r in results.values() if not r['success'])
    exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
