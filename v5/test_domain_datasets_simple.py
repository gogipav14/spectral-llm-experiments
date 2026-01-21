"""
Simple test of domain dataset loaders (M1 only for quick verification)
"""

from domain_datasets import load_domain_dataset

print("=" * 70)
print("TESTING M1_logic (Logic Dataset)")
print("=" * 70)
print()

try:
    # Test M1_logic first
    print("Loading M1_logic dataset...")
    dataset = load_domain_dataset('M1_logic', use_cache=False)

    print(f"\n✓ Successfully loaded {len(dataset.dataset)} samples")

    # Show a sample
    if len(dataset.dataset) > 0:
        sample = dataset.dataset[0]
        print(f"\nSample (first few tokens):")
        print(f"  input_ids: {sample['input_ids'][:20]}...")
        print(f"  attention_mask: {sample['attention_mask'][:20]}...")
        print(f"  labels: {sample['labels'][:20]}...")

    print()
    print("=" * 70)
    print("✓ TEST PASSED")
    print("=" * 70)

except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    print()
    print("=" * 70)
    print("✗ TEST FAILED")
    print("=" * 70)
