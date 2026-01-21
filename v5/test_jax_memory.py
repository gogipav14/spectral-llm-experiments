"""
Test script to verify JAX can access shared GPU memory.

This script tests whether JAX can access the full 39.9GB GPU memory
(8GB dedicated VRAM + 31.9GB shared memory) on RTX 5060.

Usage:
    python test_jax_memory.py
"""

import os
import sys

# Configure JAX memory settings BEFORE importing JAX
# This should allow JAX to access shared GPU memory
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'  # Use 90% of available GPU memory
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'  # Don't preallocate all memory upfront
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'  # Use platform allocator

print("=" * 70)
print("JAX GPU MEMORY ACCESS TEST")
print("=" * 70)
print()

print("[1/5] Environment variables set:")
print(f"  XLA_PYTHON_CLIENT_MEM_FRACTION = {os.environ.get('XLA_PYTHON_CLIENT_MEM_FRACTION')}")
print(f"  XLA_PYTHON_CLIENT_PREALLOCATE = {os.environ.get('XLA_PYTHON_CLIENT_PREALLOCATE')}")
print(f"  XLA_PYTHON_CLIENT_ALLOCATOR = {os.environ.get('XLA_PYTHON_CLIENT_ALLOCATOR')}")
print()

# Now import JAX
import jax
import jax.numpy as jnp
import numpy as np

print("[2/5] JAX imported successfully")
print(f"  JAX version: {jax.__version__}")
print(f"  Default backend: {jax.default_backend()}")
print()

print("[3/5] Checking available devices:")
devices = jax.devices()
print(f"  Total devices: {len(devices)}")
for i, device in enumerate(devices):
    print(f"  Device {i}: {device}")
    print(f"    - Platform: {device.platform}")
    print(f"    - Device kind: {device.device_kind}")
print()

# Check if GPU is available
gpus = [d for d in devices if d.platform == 'gpu']
if not gpus:
    print("✗ ERROR: No GPU devices found!")
    print("  JAX is running on CPU only.")
    sys.exit(1)

print(f"✓ Found {len(gpus)} GPU device(s)")
print()

print("[4/5] Testing memory allocation:")
print("  Attempting to allocate arrays of increasing sizes...")
print()

# Test memory allocation with increasingly large arrays
test_sizes_gb = [0.5, 1.0, 2.0, 4.0, 8.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
max_allocated_gb = 0
allocated_arrays = []

for size_gb in test_sizes_gb:
    try:
        # Calculate number of float32 elements for desired GB
        # float32 = 4 bytes, so 1GB = 1024^3 / 4 elements
        num_elements = int((size_gb * 1024**3) / 4)

        print(f"  Allocating {size_gb:.1f} GB array... ", end='', flush=True)

        # Allocate on GPU
        arr = jnp.ones(num_elements, dtype=jnp.float32)

        # Force computation to actually allocate memory
        _ = arr.block_until_ready()

        allocated_arrays.append(arr)  # Keep reference to prevent deallocation
        max_allocated_gb = size_gb

        print(f"✓ Success (cumulative: {sum(test_sizes_gb[:test_sizes_gb.index(size_gb)+1]):.1f} GB)")

    except Exception as e:
        print(f"✗ Failed")
        print(f"    Error: {type(e).__name__}: {str(e)[:100]}")
        break

print()
print(f"✓ Maximum successfully allocated: {max_allocated_gb:.1f} GB")
print(f"✓ Total memory allocated: {sum([test_sizes_gb[i] for i in range(test_sizes_gb.index(max_allocated_gb)+1)]):.1f} GB")
print()

print("[5/5] Memory Access Summary:")
print()

if max_allocated_gb < 8.0:
    print("✗ PROBLEM: Could only allocate <8GB")
    print("  Status: JAX is NOT accessing shared GPU memory")
    print("  It can only see the 8GB dedicated VRAM")
    print()
    print("Recommendation:")
    print("  - Check GPU driver settings")
    print("  - Verify Windows/BIOS allows GPU shared memory access")
    print("  - Try different XLA environment variables")

elif max_allocated_gb < 20.0:
    print("⚠ PARTIAL: Allocated 8-20GB")
    print("  Status: JAX may be accessing SOME shared memory")
    print("  Expected: Should be able to access up to ~36GB (90% of 39.9GB)")
    print()
    print("Recommendation:")
    print("  - May need additional driver/system configuration")
    print("  - Check if other processes are using GPU memory")

else:
    print("✓ SUCCESS: Allocated >20GB")
    print("  Status: JAX IS accessing shared GPU memory!")
    print(f"  Available memory: {max_allocated_gb:.1f}+ GB")
    print()
    print("Next steps:")
    print("  - Training with larger batch sizes should work")
    print("  - Try batch_size=16-32 without gradient accumulation")
    print("  - Model + optimizer + activations should easily fit")

print()
print("=" * 70)
print("TEST COMPLETE")
print("=" * 70)
