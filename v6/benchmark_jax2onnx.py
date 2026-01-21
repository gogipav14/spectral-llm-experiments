"""
NPU Benchmark via JAX → ONNX
============================

Uses jax2onnx to export JAX model to ONNX for NPU execution.
This preserves the exact JAX semantics while enabling NPU acceleration.

Requirements:
  pip install jax jaxlib jax2onnx onnx openvino
"""

import numpy as np
import time
from dataclasses import dataclass
import json
from pathlib import Path
from datetime import datetime
import tempfile
import os


@dataclass
class BenchmarkResult:
    backend: str
    batch_size: int
    n_bits: int
    n_ops: int
    total_time_ms: float
    throughput_mops: float


# Ternary Mask ROM
PHASE1_MASKS = np.array([
    [0, 0, 0, 1],      # XOR
    [1, 1, 1, -1],     # AND
    [-1, 1, 1, 1],     # OR
    [-1, -1, 1, -1],   # IMPLIES
], dtype=np.float32)

PHASE1_OP_NAMES = ['XOR', 'AND', 'OR', 'IMPLIES']


def create_jax_model():
    """Create JAX function for Boolean Fourier inference."""
    import jax.numpy as jnp

    masks = jnp.array(PHASE1_MASKS)

    def boolean_fourier_phase1(a, b):
        """
        Boolean Fourier inference for all 4 Phase 1 ops.

        a, b: [batch, n_bits] in {-1, +1}
        returns: [batch, n_bits, 4] - output for all 4 ops
        """
        # Compute basis: [1, a, b, ab]
        ones = jnp.ones_like(a)
        ab = a * b
        basis = jnp.stack([ones, a, b, ab], axis=-1)  # [batch, n_bits, 4]

        # Apply all masks: basis [batch, n_bits, 4] @ masks.T [4, 4] -> [batch, n_bits, 4]
        # Each output channel is sum(basis * mask_i)
        outputs = jnp.einsum('bni,oi->bno', basis, masks)  # [batch, n_bits, 4]

        # Sign with tie-breaker
        outputs = jnp.sign(outputs)
        outputs = jnp.where(outputs == 0, 1.0, outputs)

        return outputs

    return boolean_fourier_phase1


def export_to_onnx(batch_size: int, n_bits: int, output_path: str):
    """Export JAX model to ONNX."""
    try:
        import jax
        import jax.numpy as jnp
        from jax2onnx import to_onnx

        # Create the model function
        model_fn = create_jax_model()

        # Create example inputs for tracing
        example_a = jnp.ones((batch_size, n_bits), dtype=jnp.float32)
        example_b = jnp.ones((batch_size, n_bits), dtype=jnp.float32)

        # Export to ONNX
        onnx_model = to_onnx(
            model_fn,
            [example_a, example_b],
            input_names=['a', 'b'],
            output_names=['output']
        )

        # Save
        import onnx
        onnx.save(onnx_model, output_path)

        print(f"  Exported ONNX model to {output_path}")
        return True

    except Exception as e:
        print(f"Failed to export to ONNX: {e}")
        import traceback
        traceback.print_exc()
        return False


def benchmark_onnx_openvino(
    onnx_path: str,
    batch_size: int,
    n_bits: int,
    device: str,
    n_warmup: int = 10,
    n_runs: int = 50
) -> BenchmarkResult:
    """Benchmark ONNX model via OpenVINO."""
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
            infer_request.infer({'a': a, 'b': b})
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
            backend=f"JAX→ONNX→OpenVINO/{device}",
            batch_size=batch_size,
            n_bits=n_bits,
            n_ops=n_ops,
            total_time_ms=avg_time,
            throughput_mops=throughput,
        )

    except Exception as e:
        print(f"OpenVINO/{device} benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def benchmark_jax_cpu(batch_size: int, n_bits: int, n_warmup: int = 10, n_runs: int = 50):
    """Benchmark JAX on CPU."""
    try:
        import jax
        import jax.numpy as jnp

        # Force CPU
        jax.config.update('jax_platform_name', 'cpu')

        model_fn = create_jax_model()
        model_fn = jax.jit(model_fn)

        # Generate data
        rng = np.random.default_rng(42)
        a = jnp.array((2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32))
        b = jnp.array((2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32))

        # Warmup
        for _ in range(n_warmup):
            _ = model_fn(a, b).block_until_ready()

        # Timed
        times = []
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = model_fn(a, b).block_until_ready()
            end = time.perf_counter()
            times.append((end - start) * 1000)

        avg_time = np.mean(times)
        total_ops = batch_size * n_bits * 4
        throughput = (total_ops / avg_time) / 1000

        return BenchmarkResult(
            backend="JAX/CPU",
            batch_size=batch_size,
            n_bits=n_bits,
            n_ops=4,
            total_time_ms=avg_time,
            throughput_mops=throughput,
        )
    except Exception as e:
        print(f"JAX/CPU benchmark failed: {e}")
        return None


def benchmark_numpy(batch_size: int, n_bits: int, n_warmup: int = 5, n_runs: int = 20):
    """NumPy baseline."""
    rng = np.random.default_rng(42)
    a = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)
    b = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)

    def infer():
        ones = np.ones_like(a)
        ab = a * b
        basis = np.stack([ones, a, b, ab], axis=-1)
        outputs = np.einsum('bni,oi->bno', basis, PHASE1_MASKS)
        outputs = np.sign(outputs)
        outputs = np.where(outputs == 0, 1.0, outputs)
        return outputs

    # Warmup
    for _ in range(n_warmup):
        _ = infer()

    # Timed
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
        n_ops=4,
        total_time_ms=avg_time,
        throughput_mops=throughput,
    )


def get_devices():
    """Get available OpenVINO devices."""
    try:
        import openvino as ov
        return ov.Core().available_devices
    except:
        return []


def run_benchmark():
    """Run JAX→ONNX→NPU benchmark."""
    print("=" * 70)
    print("NPU BENCHMARK (JAX → ONNX → OpenVINO)")
    print("=" * 70)

    devices = get_devices()
    print(f"\nOpenVINO devices: {devices}")

    has_npu = 'NPU' in devices
    has_jax = False

    try:
        import jax
        has_jax = True
        print(f"JAX available: {jax.devices()}")
    except:
        print("JAX not available (expected on Windows)")

    # Test configurations
    configs = [
        (100, 64),
        (500, 64),
        (1000, 64),
        (5000, 64),
        (10000, 64),
    ]

    results = []

    for batch_size, n_bits in configs:
        print(f"\n{'─'*60}")
        print(f"Batch={batch_size}, Bits={n_bits}")
        print(f"{'─'*60}")

        # NumPy baseline
        r = benchmark_numpy(batch_size, n_bits)
        if r:
            print(f"  NumPy/CPU:                 {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # JAX CPU (if available)
        if has_jax:
            r = benchmark_jax_cpu(batch_size, n_bits)
            if r:
                print(f"  JAX/CPU:                   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

        # Export to ONNX (once per config)
        onnx_path = f"phase1_b{batch_size}_n{n_bits}.onnx"

        if has_jax:
            exported = export_to_onnx(batch_size, n_bits, onnx_path)
        else:
            # On Windows without JAX, check if ONNX already exists
            exported = os.path.exists(onnx_path)
            if not exported:
                print(f"  [Skip ONNX - need to export from WSL2 first]")
                continue

        if exported or os.path.exists(onnx_path):
            # OpenVINO CPU
            r = benchmark_onnx_openvino(onnx_path, batch_size, n_bits, "CPU")
            if r:
                print(f"  JAX→ONNX→OpenVINO/CPU:     {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

            # OpenVINO NPU
            if has_npu:
                r = benchmark_onnx_openvino(onnx_path, batch_size, n_bits, "NPU")
                if r:
                    print(f"  JAX→ONNX→OpenVINO/NPU:     {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                    results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    numpy_results = [r for r in results if r.backend == "NumPy/CPU"]
    cpu_results = [r for r in results if "OpenVINO/CPU" in r.backend]
    npu_results = [r for r in results if "NPU" in r.backend]

    if numpy_results:
        best = max(numpy_results, key=lambda x: x.throughput_mops)
        print(f"  NumPy/CPU peak:            {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if cpu_results:
        best = max(cpu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX→OpenVINO/CPU peak:    {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if npu_results:
        best = max(npu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX→OpenVINO/NPU peak:    {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    print(f"  JAX/GPU (WSL2 reference):  10,959.40 MOps/s")

    # Save results
    results_dict = {
        'timestamp': datetime.now().isoformat(),
        'devices': devices,
        'results': [
            {
                'backend': r.backend,
                'batch_size': r.batch_size,
                'throughput_mops': r.throughput_mops,
            }
            for r in results
        ]
    }

    with open('benchmark_jax2onnx_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"\nResults saved to benchmark_jax2onnx_results.json")

    return results


if __name__ == "__main__":
    run_benchmark()
