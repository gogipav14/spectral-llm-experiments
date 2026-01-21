"""
Benchmark: JAX/GPU vs NumPy/CPU vs OpenVINO/NPU
================================================

Compares inference performance across three backends:
1. JAX/GPU - Float32 on CUDA
2. NumPy/CPU - INT8/16 on CPU
3. OpenVINO/NPU - INT8/16 on Intel NPU (or CPU fallback)

Tests Phase 1 (4 ops), Phase 2 (16 ops), Phase 3 (10 ops).
"""

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np
import time
from typing import Dict, List, Tuple
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime

# JAX imports
import jax
import jax.numpy as jnp

# Local imports
from npu_inference import (
    PHASE1_MASKS, PHASE2_MASKS, PHASE3_MASKS,
    PHASE1_OP_NAMES, PHASE2_OP_NAMES, PHASE3_OP_NAMES,
    boolean_fourier_basis_2var_int,
    boolean_fourier_basis_3var_int,
    apply_mask_int,
    infer_all_phase1, infer_all_phase2, infer_all_phase3,
)


@dataclass
class BenchmarkResult:
    backend: str
    phase: str
    batch_size: int
    n_bits: int
    n_ops: int
    total_time_ms: float
    per_op_time_ms: float
    throughput_mops: float  # Million operations per second
    memory_mb: float


# =============================================================================
# JAX/GPU Implementation
# =============================================================================

@jax.jit
def jax_boolean_fourier_2var(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """JAX: 4-dim Boolean Fourier basis."""
    ones = jnp.ones_like(a)
    ab = a * b
    return jnp.stack([ones, a, b, ab], axis=-1)


@jax.jit
def jax_boolean_fourier_3var(
    a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray
) -> jnp.ndarray:
    """JAX: 8-dim Boolean Fourier basis."""
    ones = jnp.ones_like(a)
    ab, ac, bc = a * b, a * c, b * c
    abc = a * b * c
    return jnp.stack([ones, a, b, c, ab, ac, bc, abc], axis=-1)


@jax.jit
def jax_apply_mask(basis: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
    """JAX: Apply mask and sign output."""
    output = jnp.sum(basis * mask, axis=-1)
    output = jnp.sign(output)
    return jnp.where(output == 0, 1.0, output)


def jax_infer_all_phase1(a: jnp.ndarray, b: jnp.ndarray, masks: jnp.ndarray) -> List[jnp.ndarray]:
    """JAX: Run all Phase 1 operations."""
    basis = jax_boolean_fourier_2var(a, b)
    return [jax_apply_mask(basis, masks[i]) for i in range(4)]


def jax_infer_all_phase2(a: jnp.ndarray, b: jnp.ndarray, masks: jnp.ndarray) -> List[jnp.ndarray]:
    """JAX: Run all Phase 2 operations."""
    basis = jax_boolean_fourier_2var(a, b)
    return [jax_apply_mask(basis, masks[i]) for i in range(16)]


def jax_infer_all_phase3(
    a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray, masks: jnp.ndarray
) -> List[jnp.ndarray]:
    """JAX: Run all Phase 3 operations."""
    basis = jax_boolean_fourier_3var(a, b, c)
    return [jax_apply_mask(basis, masks[i]) for i in range(10)]


# Vectorized version for better GPU utilization
@jax.jit
def jax_infer_all_phase1_vectorized(a: jnp.ndarray, b: jnp.ndarray, masks: jnp.ndarray) -> jnp.ndarray:
    """JAX: All Phase 1 ops in single vectorized call."""
    basis = jax_boolean_fourier_2var(a, b)  # [batch, n_bits, 4]
    # masks: [4, 4] -> broadcast multiply
    outputs = jnp.sum(basis[:, :, None, :] * masks[None, None, :, :], axis=-1)  # [batch, n_bits, 4]
    outputs = jnp.sign(outputs)
    return jnp.where(outputs == 0, 1.0, outputs)


@jax.jit
def jax_infer_all_phase3_vectorized(
    a: jnp.ndarray, b: jnp.ndarray, c: jnp.ndarray, masks: jnp.ndarray
) -> jnp.ndarray:
    """JAX: All Phase 3 ops in single vectorized call."""
    basis = jax_boolean_fourier_3var(a, b, c)  # [batch, n_bits, 8]
    outputs = jnp.sum(basis[:, :, None, :] * masks[None, None, :, :], axis=-1)  # [batch, n_bits, 10]
    outputs = jnp.sign(outputs)
    return jnp.where(outputs == 0, 1.0, outputs)


# =============================================================================
# OpenVINO/NPU Implementation
# =============================================================================

def get_openvino_device():
    """Get available OpenVINO device (NPU preferred, fallback to CPU)."""
    try:
        import openvino as ov
        core = ov.Core()
        devices = core.available_devices

        if 'NPU' in devices:
            return 'NPU'
        elif 'GPU' in devices:
            return 'GPU'
        else:
            return 'CPU'
    except Exception as e:
        print(f"OpenVINO device detection failed: {e}")
        return None


def create_openvino_phase1_model(batch_size: int = 1000, n_bits: int = 64):
    """Create OpenVINO model for Phase 1 inference with fixed batch size."""
    try:
        import openvino as ov
        import openvino.runtime.opset14 as ops

        # Fixed-size parameters for NPU compatibility
        a_param = ops.parameter([batch_size, n_bits], np.float32, name="a")
        b_param = ops.parameter([batch_size, n_bits], np.float32, name="b")

        # Basis computation - use broadcast-friendly approach
        # ab = a * b (element-wise)
        ab = ops.multiply(a_param, b_param)

        # Create ones with matching shape
        ones = ops.constant(np.ones((batch_size, n_bits), dtype=np.float32))

        # Stack basis [batch, n_bits, 4]
        basis = ops.concat([
            ops.unsqueeze(ones, np.int64(2)),
            ops.unsqueeze(a_param, np.int64(2)),
            ops.unsqueeze(b_param, np.int64(2)),
            ops.unsqueeze(ab, np.int64(2))
        ], axis=2)

        # Apply all masks and stack outputs
        outputs = []
        for i in range(4):
            mask_i = ops.constant(PHASE1_MASKS[i].astype(np.float32))
            masked = ops.multiply(basis, mask_i)
            summed = ops.reduce_sum(masked, np.array([2]), keep_dims=False)
            signed = ops.sign(summed)
            outputs.append(signed)

        # Stack outputs [batch, n_bits, 4]
        all_outputs = ops.concat([ops.unsqueeze(o, np.int64(2)) for o in outputs], axis=2)

        model = ov.Model([all_outputs], [a_param, b_param], "phase1")
        return model, batch_size, n_bits

    except Exception as e:
        print(f"Failed to create OpenVINO model: {e}")
        return None, None, None


def openvino_infer_phase1(a: np.ndarray, b: np.ndarray, compiled_model, infer_request):
    """Run Phase 1 inference on OpenVINO."""
    infer_request.infer({0: a.astype(np.float32), 1: b.astype(np.float32)})
    return infer_request.get_output_tensor(0).data


# =============================================================================
# Benchmark Runner
# =============================================================================

def benchmark_jax_gpu(
    batch_size: int,
    n_bits: int,
    n_warmup: int = 5,
    n_runs: int = 20,
    phase: str = "phase1"
) -> BenchmarkResult:
    """Benchmark JAX/GPU inference."""
    rng = jax.random.PRNGKey(42)

    # Generate data
    if phase == "phase1":
        a = jax.random.choice(rng, jnp.array([-1.0, 1.0]), (batch_size, n_bits))
        b = jax.random.choice(rng, jnp.array([-1.0, 1.0]), (batch_size, n_bits))
        masks = jnp.array(PHASE1_MASKS, dtype=jnp.float32)
        n_ops = 4
    elif phase == "phase3":
        keys = jax.random.split(rng, 3)
        a = jax.random.choice(keys[0], jnp.array([-1.0, 1.0]), (batch_size, n_bits))
        b = jax.random.choice(keys[1], jnp.array([-1.0, 1.0]), (batch_size, n_bits))
        c = jax.random.choice(keys[2], jnp.array([-1.0, 1.0]), (batch_size, n_bits))
        masks = jnp.array(PHASE3_MASKS, dtype=jnp.float32)
        n_ops = 10
    else:
        raise ValueError(f"Unknown phase: {phase}")

    # Warmup
    for _ in range(n_warmup):
        if phase == "phase1":
            _ = jax_infer_all_phase1_vectorized(a, b, masks).block_until_ready()
        else:
            _ = jax_infer_all_phase3_vectorized(a, b, c, masks).block_until_ready()

    # Timed runs
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        if phase == "phase1":
            result = jax_infer_all_phase1_vectorized(a, b, masks).block_until_ready()
        else:
            result = jax_infer_all_phase3_vectorized(a, b, c, masks).block_until_ready()
        end = time.perf_counter()
        times.append((end - start) * 1000)

    avg_time = np.mean(times)
    total_ops = batch_size * n_bits * n_ops
    throughput = (total_ops / avg_time) / 1000  # Million ops per second

    return BenchmarkResult(
        backend="JAX/GPU",
        phase=phase,
        batch_size=batch_size,
        n_bits=n_bits,
        n_ops=n_ops,
        total_time_ms=avg_time,
        per_op_time_ms=avg_time / n_ops,
        throughput_mops=throughput,
        memory_mb=0.0  # Could measure with jax.device_memory_info
    )


def benchmark_numpy_cpu(
    batch_size: int,
    n_bits: int,
    n_warmup: int = 5,
    n_runs: int = 20,
    phase: str = "phase1"
) -> BenchmarkResult:
    """Benchmark NumPy/CPU (INT8) inference."""
    rng = np.random.default_rng(42)

    # Generate data
    a = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.int8)
    b = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.int8)

    if phase == "phase1":
        n_ops = 4
        infer_fn = lambda: infer_all_phase1(a, b)
    elif phase == "phase3":
        c = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.int8)
        n_ops = 10
        infer_fn = lambda: infer_all_phase3(a, b, c)
    else:
        raise ValueError(f"Unknown phase: {phase}")

    # Warmup
    for _ in range(n_warmup):
        _ = infer_fn()

    # Timed runs
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        result = infer_fn()
        end = time.perf_counter()
        times.append((end - start) * 1000)

    avg_time = np.mean(times)
    total_ops = batch_size * n_bits * n_ops
    throughput = (total_ops / avg_time) / 1000

    return BenchmarkResult(
        backend="NumPy/CPU (INT8)",
        phase=phase,
        batch_size=batch_size,
        n_bits=n_bits,
        n_ops=n_ops,
        total_time_ms=avg_time,
        per_op_time_ms=avg_time / n_ops,
        throughput_mops=throughput,
        memory_mb=0.0
    )


def benchmark_openvino(
    batch_size: int,
    n_bits: int,
    n_warmup: int = 5,
    n_runs: int = 20,
    phase: str = "phase1",
    device: str = "CPU"
) -> BenchmarkResult:
    """Benchmark OpenVINO inference."""
    try:
        import openvino as ov

        core = ov.Core()

        # Create and compile model with specified batch size
        model, model_batch_size, model_n_bits = create_openvino_phase1_model(
            batch_size=batch_size, n_bits=n_bits
        )
        if model is None:
            return None

        compiled = core.compile_model(model, device)
        infer_request = compiled.create_infer_request()

        # Generate data matching model's fixed batch size
        rng = np.random.default_rng(42)
        a = (2 * rng.integers(0, 2, (model_batch_size, model_n_bits)) - 1).astype(np.float32)
        b = (2 * rng.integers(0, 2, (model_batch_size, model_n_bits)) - 1).astype(np.float32)

        n_ops = 4

        # Warmup
        for _ in range(n_warmup):
            _ = openvino_infer_phase1(a, b, compiled, infer_request)

        # Timed runs
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            result = openvino_infer_phase1(a, b, compiled, infer_request)
            end = time.perf_counter()
            times.append((end - start) * 1000)

        avg_time = np.mean(times)
        total_ops = model_batch_size * model_n_bits * n_ops
        throughput = (total_ops / avg_time) / 1000

        return BenchmarkResult(
            backend=f"OpenVINO/{device}",
            phase=phase,
            batch_size=model_batch_size,
            n_bits=model_n_bits,
            n_ops=n_ops,
            total_time_ms=avg_time,
            per_op_time_ms=avg_time / n_ops,
            throughput_mops=throughput,
            memory_mb=0.0
        )

    except Exception as e:
        print(f"OpenVINO benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# =============================================================================
# Main Benchmark Suite
# =============================================================================

def run_full_benchmark():
    """Run complete benchmark suite."""
    print("=" * 70)
    print("BENCHMARK: JAX/GPU vs NumPy/CPU vs OpenVINO")
    print("=" * 70)

    # Detect devices
    print("\nDevice Detection:")
    print(f"  JAX devices: {jax.devices()}")

    ov_device = get_openvino_device()
    print(f"  OpenVINO device: {ov_device}")

    # Benchmark configurations
    configs = [
        (1000, 64),    # Small
        (10000, 64),   # Medium
        (100000, 64),  # Large
        (10000, 256),  # Wide bits
    ]

    results = []

    for batch_size, n_bits in configs:
        print(f"\n{'─'*60}")
        print(f"Batch={batch_size}, Bits={n_bits}")
        print(f"{'─'*60}")

        # Phase 1
        print("\nPhase 1 (4 ops, 4-dim basis):")

        # JAX/GPU
        try:
            r = benchmark_jax_gpu(batch_size, n_bits, phase="phase1")
            print(f"  JAX/GPU:     {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)
        except Exception as e:
            print(f"  JAX/GPU:     FAILED ({e})")

        # NumPy/CPU
        r = benchmark_numpy_cpu(batch_size, n_bits, phase="phase1")
        print(f"  NumPy/CPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
        results.append(r)

        # OpenVINO
        if ov_device:
            r = benchmark_openvino(batch_size, n_bits, phase="phase1", device=ov_device)
            if r:
                print(f"  OpenVINO/{ov_device}: {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

        # Phase 3
        print("\nPhase 3 (10 ops, 8-dim basis):")

        # JAX/GPU
        try:
            r = benchmark_jax_gpu(batch_size, n_bits, phase="phase3")
            print(f"  JAX/GPU:     {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)
        except Exception as e:
            print(f"  JAX/GPU:     FAILED ({e})")

        # NumPy/CPU
        r = benchmark_numpy_cpu(batch_size, n_bits, phase="phase3")
        print(f"  NumPy/CPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
        results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Find best configs
    jax_results = [r for r in results if r.backend == "JAX/GPU"]
    numpy_results = [r for r in results if "NumPy" in r.backend]

    if jax_results and numpy_results:
        jax_best = max(jax_results, key=lambda x: x.throughput_mops)
        numpy_best = max(numpy_results, key=lambda x: x.throughput_mops)

        print(f"\nPeak Throughput:")
        print(f"  JAX/GPU:   {jax_best.throughput_mops:.2f} MOps/s (batch={jax_best.batch_size})")
        print(f"  NumPy/CPU: {numpy_best.throughput_mops:.2f} MOps/s (batch={numpy_best.batch_size})")
        print(f"  Speedup:   {jax_best.throughput_mops / numpy_best.throughput_mops:.2f}x")

    # Memory footprint
    print("\nMemory Footprint (Mask ROM):")
    print(f"  Phase 1: {PHASE1_MASKS.nbytes} bytes (4 masks × 4 coefficients)")
    print(f"  Phase 2: {PHASE2_MASKS.nbytes} bytes (16 masks × 4 coefficients)")
    print(f"  Phase 3: {PHASE3_MASKS.nbytes} bytes (10 masks × 8 coefficients)")
    print(f"  Total:   {PHASE1_MASKS.nbytes + PHASE2_MASKS.nbytes + PHASE3_MASKS.nbytes} bytes")

    # Save results
    checkpoint_dir = Path("v6/checkpoints/benchmark")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    results_dict = {
        'timestamp': datetime.now().isoformat(),
        'jax_devices': [str(d) for d in jax.devices()],
        'openvino_device': ov_device,
        'results': [
            {
                'backend': r.backend,
                'phase': r.phase,
                'batch_size': r.batch_size,
                'n_bits': r.n_bits,
                'n_ops': r.n_ops,
                'total_time_ms': r.total_time_ms,
                'throughput_mops': r.throughput_mops,
            }
            for r in results
        ]
    }

    results_path = checkpoint_dir / "benchmark_results.json"
    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    run_full_benchmark()
