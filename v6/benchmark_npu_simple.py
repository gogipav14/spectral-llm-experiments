"""
Simple NPU Benchmark (No JAX required)
======================================

Loads pre-exported ONNX models and runs on NPU via OpenVINO.

Files needed (copy from WSL2):
  - phase1_b100_n64.onnx
  - phase1_b500_n64.onnx
  - phase1_b1000_n64.onnx
  - phase1_b5000_n64.onnx
  - phase1_b10000_n64.onnx

Run: python benchmark_npu_simple.py
"""

import numpy as np
import time
from dataclasses import dataclass
import json
from datetime import datetime
import os


@dataclass
class BenchmarkResult:
    backend: str
    batch_size: int
    n_bits: int
    total_time_ms: float
    throughput_mops: float


def get_devices():
    """Get available OpenVINO devices."""
    try:
        import openvino as ov
        return ov.Core().available_devices
    except:
        return []


def benchmark_onnx(onnx_path: str, batch_size: int, n_bits: int, device: str,
                   n_warmup: int = 10, n_runs: int = 50) -> BenchmarkResult:
    """Benchmark ONNX model on specified device."""
    try:
        import openvino as ov

        core = ov.Core()
        model = core.read_model(onnx_path)
        compiled = core.compile_model(model, device)
        infer_request = compiled.create_infer_request()

        # Generate test data
        rng = np.random.default_rng(42)
        a = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)
        b = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)

        n_ops = 4

        def infer():
            # jax2onnx uses in_0, in_1 as input names
            infer_request.infer({'in_0': a, 'in_1': b})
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
        total_ops = batch_size * n_bits * n_ops
        throughput = (total_ops / avg_time) / 1000

        return BenchmarkResult(
            backend=f"ONNX→OpenVINO/{device}",
            batch_size=batch_size,
            n_bits=n_bits,
            total_time_ms=avg_time,
            throughput_mops=throughput,
        )

    except Exception as e:
        print(f"  {device} FAILED: {e}")
        return None


def benchmark_numpy(batch_size: int, n_bits: int, n_warmup: int = 5, n_runs: int = 20):
    """NumPy baseline."""
    MASKS = np.array([
        [0, 0, 0, 1],
        [1, 1, 1, -1],
        [-1, 1, 1, 1],
        [-1, -1, 1, -1],
    ], dtype=np.float32)

    rng = np.random.default_rng(42)
    a = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)
    b = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)

    def infer():
        ones = np.ones_like(a)
        ab = a * b
        basis = np.stack([ones, a, b, ab], axis=-1)
        outputs = np.einsum('bni,oi->bno', basis, MASKS)
        outputs = np.sign(outputs)
        outputs = np.where(outputs == 0, 1.0, outputs)
        return outputs

    for _ in range(n_warmup):
        _ = infer()

    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        _ = infer()
        end = time.perf_counter()
        times.append((end - start) * 1000)

    avg_time = np.mean(times)
    total_ops = batch_size * n_bits * 4
    throughput = (total_ops / avg_time) / 1000

    return BenchmarkResult(
        backend="NumPy/CPU",
        batch_size=batch_size,
        n_bits=n_bits,
        total_time_ms=avg_time,
        throughput_mops=throughput,
    )


def run_benchmark():
    """Run NPU benchmark with pre-exported ONNX models."""
    print("=" * 70)
    print("NPU BENCHMARK (Pre-exported ONNX)")
    print("=" * 70)

    devices = get_devices()
    print(f"\nOpenVINO devices: {devices}")

    has_npu = 'NPU' in devices
    if not has_npu:
        print("WARNING: NPU not detected!")

    # Test configs
    configs = [
        (100, 64),
        (500, 64),
        (1000, 64),
        (5000, 64),
        (10000, 64),
    ]

    results = []

    for batch_size, n_bits in configs:
        onnx_path = f"phase1_b{batch_size}_n{n_bits}.onnx"

        print(f"\n{'─'*60}")
        print(f"Batch={batch_size}, Bits={n_bits}")
        print(f"{'─'*60}")

        if not os.path.exists(onnx_path):
            print(f"  [SKIP] {onnx_path} not found")
            continue

        # NumPy baseline
        r = benchmark_numpy(batch_size, n_bits)
        if r:
            print(f"  NumPy/CPU:           {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # OpenVINO CPU
        r = benchmark_onnx(onnx_path, batch_size, n_bits, "CPU")
        if r:
            print(f"  ONNX→OpenVINO/CPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # OpenVINO NPU
        if has_npu:
            r = benchmark_onnx(onnx_path, batch_size, n_bits, "NPU")
            if r:
                print(f"  ONNX→OpenVINO/NPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    numpy_results = [r for r in results if r.backend == "NumPy/CPU"]
    cpu_results = [r for r in results if "CPU" in r.backend and "NumPy" not in r.backend]
    npu_results = [r for r in results if "NPU" in r.backend]

    if numpy_results:
        best = max(numpy_results, key=lambda x: x.throughput_mops)
        print(f"  NumPy/CPU peak:          {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if cpu_results:
        best = max(cpu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX→OpenVINO/CPU peak:  {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if npu_results:
        best = max(npu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX→OpenVINO/NPU peak:  {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    print(f"  JAX/GPU (WSL2 ref):      10,959.40 MOps/s")

    # Speedups
    if numpy_results and npu_results:
        numpy_best = max(numpy_results, key=lambda x: x.throughput_mops)
        npu_best = max(npu_results, key=lambda x: x.throughput_mops)
        print(f"\n  NPU vs NumPy speedup: {npu_best.throughput_mops / numpy_best.throughput_mops:.2f}x")

    # Save
    results_dict = {
        'timestamp': datetime.now().isoformat(),
        'devices': devices,
        'results': [
            {'backend': r.backend, 'batch_size': r.batch_size, 'throughput_mops': r.throughput_mops}
            for r in results
        ]
    }

    with open('benchmark_npu_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"\nResults saved to benchmark_npu_results.json")

    return results


if __name__ == "__main__":
    run_benchmark()
