"""
Detailed GPU memory test with nvidia-smi tracking.

This script monitors GPU memory allocation and reports detailed stats.
"""

import os
import sys
import subprocess
import time

# Configure JAX memory settings BEFORE importing JAX
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.9'
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

def get_gpu_memory():
    """Query nvidia-smi for current GPU memory usage."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True
        )
        if result.returncode == 0:
            used, total = map(int, result.stdout.strip().split(','))
            return used, total
        else:
            return None, None
    except Exception as e:
        return None, None

print("=" * 70)
print("DETAILED GPU MEMORY TEST")
print("=" * 70)
print()

# Check baseline GPU memory
print("[1/5] Checking baseline GPU memory usage...")
used_baseline, total_mem = get_gpu_memory()
if used_baseline is not None:
    print(f"  Total GPU Memory: {total_mem} MB")
    print(f"  Used (baseline): {used_baseline} MB")
    print(f"  Free (baseline): {total_mem - used_baseline} MB")
else:
    print("  WARNING: Could not query GPU memory via nvidia-smi")
print()

# Import JAX
print("[2/5] Importing JAX with memory configuration...")
import jax
import jax.numpy as jnp

print(f"  JAX version: {jax.__version__}")
print(f"  Backend: {jax.default_backend()}")

devices = jax.devices()
print(f"  Devices: {[str(d) for d in devices]}")
print()

# Check memory after JAX init
print("[3/5] Memory after JAX initialization...")
used_after_jax, _ = get_gpu_memory()
if used_after_jax is not None:
    print(f"  Used: {used_after_jax} MB")
    print(f"  Delta from baseline: +{used_after_jax - used_baseline} MB")
print()

# Test allocations with monitoring
print("[4/5] Testing incremental allocations...")
print()

test_sizes_gb = [0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0]
allocated_arrays = []
max_allocated = 0

for size_gb in test_sizes_gb:
    try:
        num_elements = int((size_gb * 1024**3) / 4)  # float32 = 4 bytes

        print(f"  Allocating {size_gb:.1f} GB... ", end='', flush=True)

        # Allocate
        arr = jnp.ones(num_elements, dtype=jnp.float32)
        _ = arr.block_until_ready()

        # Check memory
        used_now, _ = get_gpu_memory()

        allocated_arrays.append(arr)
        max_allocated = size_gb
        cumulative = sum([test_sizes_gb[i] for i in range(len(allocated_arrays))])

        if used_now is not None:
            print(f"✓ GPU mem: {used_now} MB (cumulative alloc: {cumulative:.1f} GB)")
        else:
            print(f"✓ Success (cumulative: {cumulative:.1f} GB)")

        time.sleep(0.1)  # Small delay for stability

    except Exception as e:
        print(f"✗ Failed")
        print(f"    Error: {type(e).__name__}")
        print(f"    Message: {str(e)[:200]}")

        # Check memory at failure
        used_fail, _ = get_gpu_memory()
        if used_fail is not None:
            print(f"    GPU memory at failure: {used_fail} MB")
        break

print()
print("[5/5] Summary:")
print(f"  Maximum single allocation: {max_allocated:.1f} GB")
print(f"  Total allocated arrays: {len(allocated_arrays)}")
print(f"  Cumulative allocation: {sum([test_sizes_gb[i] for i in range(len(allocated_arrays))]):.1f} GB")

# Final memory check
used_final, _ = get_gpu_memory()
if used_final is not None:
    print(f"  Final GPU usage: {used_final} MB ({used_final / 1024:.2f} GB)")
    print(f"  Peak increase from baseline: +{used_final - used_baseline} MB")

print()

# Assess result
cumulative_gb = sum([test_sizes_gb[i] for i in range(len(allocated_arrays))])

if cumulative_gb < 8:
    print("❌ CRITICAL: Less than 8GB allocated")
    print("   JAX cannot access shared memory")
    print("   Training will OOM on RTX 5060 (8GB VRAM)")
elif cumulative_gb < 15:
    print("⚠ WARNING: 8-15GB allocated")
    print("   Limited shared memory access")
    print("   Training may still OOM with larger batches")
elif cumulative_gb < 25:
    print("✓ GOOD: 15-25GB allocated")
    print("   Partial shared memory access")
    print("   Training should work with batch_size=4-8")
else:
    print("✅ EXCELLENT: 25GB+ allocated")
    print("   Full shared memory access")
    print("   Training should work with batch_size=16+")

print()
print("=" * 70)
