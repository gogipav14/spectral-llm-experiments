"""
Windows NPU Benchmark: NumPy/CPU vs OpenVINO/CPU vs OpenVINO/NPU
================================================================

No JAX dependency - runs on Windows with Intel NPU support.

Compare with WSL2 JAX/GPU result: 10,959 MOps/s peak
"""

import numpy as np
import time
from typing import List
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime


@dataclass
class BenchmarkResult:
    backend: str
    phase: str
    batch_size: int
    n_bits: int
    n_ops: int
    total_time_ms: float
    per_op_time_ms: float
    throughput_mops: float


# =============================================================================
# Ternary Mask ROM (160 bytes total)
# =============================================================================

# Phase 1: 4 masks x 4 coefficients = 16 bytes
PHASE1_MASKS = np.array([
    [0, 0, 0, 1],      # XOR: ab
    [1, 1, 1, -1],     # AND: 1+a+b-ab (scaled)
    [-1, 1, 1, 1],     # OR: -1+a+b+ab (scaled)
    [-1, -1, 1, -1],   # IMPLIES: -1-a+b-ab (scaled)
], dtype=np.int8)

PHASE1_OP_NAMES = ['XOR', 'AND', 'OR', 'IMPLIES']

# Phase 3: 10 masks x 8 coefficients = 80 bytes
PHASE3_MASKS = np.array([
    [-1, 0, 0, 0, 0, 0, 0, 1],      # parity_3
    [-1, 0, 1, 1, 0, 0, 0, -1],     # majority_3
    [-1, 0, 0, 1, 0, 1, 1, 1],      # and_3
    [-1, 1, 1, 1, -1, -1, -1, 1],   # or_3
    [-1, 0, 0, 0, 0, 0, 0, 1],      # xor_ab_xor_c
    [-1, 0, 0, 1, -1, 1, 1, 0],     # and_ab_or_c
    [-1, 0, 1, 1, 1, 0, -1, -1],    # or_ab_and_c
    [-1, 0, -1, 1, 0, 1, 0, 1],     # implies_ab_c
    [-1, -1, 0, 1, 0, 1, 1, -1],    # xor_and_ab_c
    [-1, 0, 0, 1, 1, 0, 0, -1],     # and_xor_ab_c
], dtype=np.int8)

PHASE3_OP_NAMES = [
    'parity_3', 'majority_3', 'and_3', 'or_3', 'xor_ab_xor_c',
    'and_ab_or_c', 'or_ab_and_c', 'implies_ab_c', 'xor_and_ab_c', 'and_xor_ab_c'
]


# =============================================================================
# NumPy INT8 Implementation
# =============================================================================

def boolean_fourier_basis_2var_int(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """INT8 Boolean Fourier basis: [1, a, b, ab]"""
    ones = np.ones_like(a)
    ab = a * b
    return np.stack([ones, a, b, ab], axis=-1).astype(np.int16)


def boolean_fourier_basis_3var_int(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> np.ndarray:
    """INT8 Boolean Fourier basis: [1, a, b, c, ab, ac, bc, abc]"""
    ones = np.ones_like(a)
    ab, ac, bc = a * b, a * c, b * c
    abc = a * b * c
    return np.stack([ones, a, b, c, ab, ac, bc, abc], axis=-1).astype(np.int16)


def apply_mask_int(basis: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply ternary mask and sign output."""
    masked = basis * mask.astype(np.int16)
    output = np.sum(masked, axis=-1)
    return np.sign(output).astype(np.int8)


def infer_all_phase1(a: np.ndarray, b: np.ndarray) -> List[np.ndarray]:
    """Run all Phase 1 operations."""
    basis = boolean_fourier_basis_2var_int(a, b)
    return [apply_mask_int(basis, PHASE1_MASKS[i]) for i in range(4)]


def infer_all_phase3(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> List[np.ndarray]:
    """Run all Phase 3 operations."""
    basis = boolean_fourier_basis_3var_int(a, b, c)
    return [apply_mask_int(basis, PHASE3_MASKS[i]) for i in range(10)]


# =============================================================================
# OpenVINO Implementation
# =============================================================================

def get_openvino_devices():
    """Get all available OpenVINO devices."""
    try:
        import openvino as ov
        core = ov.Core()
        return core.available_devices
    except Exception as e:
        print(f"OpenVINO detection failed: {e}")
        return []


def create_openvino_phase1_model(batch_size: int, n_bits: int):
    """Create OpenVINO model for Phase 1 inference."""
    try:
        import openvino as ov
        # Use runtime.opset14 for cross-platform compatibility
        import openvino.runtime.opset14 as ops

        # Fixed-size parameters for NPU compatibility
        a_param = ops.parameter([batch_size, n_bits], np.float32, name="a")
        b_param = ops.parameter([batch_size, n_bits], np.float32, name="b")

        # Basis computation
        ab = ops.multiply(a_param, b_param)
        ones = ops.constant(np.ones((batch_size, n_bits), dtype=np.float32))

        # Stack basis [batch, n_bits, 4]
        basis = ops.concat([
            ops.unsqueeze(ones, np.int64(2)),
            ops.unsqueeze(a_param, np.int64(2)),
            ops.unsqueeze(b_param, np.int64(2)),
            ops.unsqueeze(ab, np.int64(2))
        ], axis=2)

        # Apply all masks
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
        import traceback
        traceback.print_exc()
        return None, None, None


# =============================================================================
# Benchmark Functions
# =============================================================================

def benchmark_numpy_cpu(
    batch_size: int,
    n_bits: int,
    n_warmup: int = 5,
    n_runs: int = 20,
    phase: str = "phase1"
) -> BenchmarkResult:
    """Benchmark NumPy/CPU (INT8) inference."""
    rng = np.random.default_rng(42)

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
    )


def benchmark_openvino(
    batch_size: int,
    n_bits: int,
    device: str,
    n_warmup: int = 5,
    n_runs: int = 20,
    phase: str = "phase1"
) -> BenchmarkResult:
    """Benchmark OpenVINO inference on specified device."""
    try:
        import openvino as ov

        core = ov.Core()

        # Create model
        model, model_batch_size, model_n_bits = create_openvino_phase1_model(
            batch_size=batch_size, n_bits=n_bits
        )
        if model is None:
            return None

        # Compile for target device
        compiled = core.compile_model(model, device)
        infer_request = compiled.create_infer_request()

        # Generate data
        rng = np.random.default_rng(42)
        a = (2 * rng.integers(0, 2, (model_batch_size, model_n_bits)) - 1).astype(np.float32)
        b = (2 * rng.integers(0, 2, (model_batch_size, model_n_bits)) - 1).astype(np.float32)

        n_ops = 4

        def infer():
            infer_request.infer({"a": a, "b": b})
            return infer_request.get_output_tensor(0).data

        # Warmup
        for _ in range(n_warmup):
            _ = infer()

        # Timed runs
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            result = infer()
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
        )

    except Exception as e:
        print(f"OpenVINO/{device} benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return None


# =============================================================================
# Main Benchmark
# =============================================================================

def run_windows_benchmark():
    """Run Windows benchmark: NumPy vs OpenVINO CPU vs OpenVINO NPU."""
    print("=" * 70)
    print("WINDOWS NPU BENCHMARK")
    print("NumPy/CPU vs OpenVINO/CPU vs OpenVINO/NPU")
    print("=" * 70)

    # Reference from WSL2
    print("\nReference (from WSL2 JAX/GPU): 10,959 MOps/s peak")

    # Detect devices
    devices = get_openvino_devices()
    print(f"\nOpenVINO devices: {devices}")

    has_npu = 'NPU' in devices
    if not has_npu:
        print("WARNING: NPU not detected! Running CPU-only benchmark.")

    # Benchmark configurations
    configs = [
        (1000, 64),
        (10000, 64),
        (100000, 64),
    ]

    results = []

    for batch_size, n_bits in configs:
        print(f"\n{'─'*60}")
        print(f"Batch={batch_size}, Bits={n_bits}")
        print(f"{'─'*60}")

        # NumPy/CPU
        r = benchmark_numpy_cpu(batch_size, n_bits, phase="phase1")
        print(f"  NumPy/CPU:     {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
        results.append(r)

        # OpenVINO/CPU
        r = benchmark_openvino(batch_size, n_bits, device="CPU", phase="phase1")
        if r:
            print(f"  OpenVINO/CPU:  {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # OpenVINO/NPU
        if has_npu:
            r = benchmark_openvino(batch_size, n_bits, device="NPU", phase="phase1")
            if r:
                print(f"  OpenVINO/NPU:  {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    numpy_results = [r for r in results if "NumPy" in r.backend]
    cpu_results = [r for r in results if r.backend == "OpenVINO/CPU"]
    npu_results = [r for r in results if r.backend == "OpenVINO/NPU"]

    numpy_best = max(numpy_results, key=lambda x: x.throughput_mops) if numpy_results else None
    cpu_best = max(cpu_results, key=lambda x: x.throughput_mops) if cpu_results else None
    npu_best = max(npu_results, key=lambda x: x.throughput_mops) if npu_results else None

    print(f"\nPeak Throughput:")
    if numpy_best:
        print(f"  NumPy/CPU:     {numpy_best.throughput_mops:8.2f} MOps/s")
    if cpu_best:
        print(f"  OpenVINO/CPU:  {cpu_best.throughput_mops:8.2f} MOps/s")
    if npu_best:
        print(f"  OpenVINO/NPU:  {npu_best.throughput_mops:8.2f} MOps/s")
    print(f"  JAX/GPU (ref): 10,959.40 MOps/s (from WSL2)")

    if numpy_best and cpu_best:
        print(f"\n  CPU speedup vs NumPy: {cpu_best.throughput_mops / numpy_best.throughput_mops:.2f}x")
    if numpy_best and npu_best:
        print(f"  NPU speedup vs NumPy: {npu_best.throughput_mops / numpy_best.throughput_mops:.2f}x")
    if cpu_best and npu_best:
        print(f"  NPU speedup vs CPU:   {npu_best.throughput_mops / cpu_best.throughput_mops:.2f}x")

    # Memory footprint
    print("\nMemory Footprint (Mask ROM):")
    print(f"  Phase 1: {PHASE1_MASKS.nbytes} bytes")
    print(f"  Phase 3: {PHASE3_MASKS.nbytes} bytes")
    print(f"  Total:   {PHASE1_MASKS.nbytes + PHASE3_MASKS.nbytes} bytes")

    # Save results
    results_dict = {
        'timestamp': datetime.now().isoformat(),
        'platform': 'Windows',
        'devices': devices,
        'jax_gpu_reference_mops': 10959.40,
        'results': [
            {
                'backend': r.backend,
                'phase': r.phase,
                'batch_size': r.batch_size,
                'n_bits': r.n_bits,
                'total_time_ms': r.total_time_ms,
                'throughput_mops': r.throughput_mops,
            }
            for r in results
        ]
    }

    # Save to current directory (Windows may not have v6/checkpoints)
    results_path = Path("benchmark_windows_results.json")
    with open(results_path, 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"\nResults saved to {results_path}")

    return results


if __name__ == "__main__":
    run_windows_benchmark()
