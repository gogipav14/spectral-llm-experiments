"""
NPU Benchmark via ONNX
======================

Uses ONNX format for better NPU compatibility.
NPUs have optimized paths for standard ONNX operations.

Requirements: pip install onnx onnxruntime openvino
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


def create_onnx_model(batch_size: int, n_bits: int, output_path: str):
    """Create ONNX model for Boolean Fourier inference."""
    try:
        import onnx
        from onnx import helper, TensorProto, numpy_helper

        # Input tensors
        a_input = helper.make_tensor_value_info('a', TensorProto.FLOAT, [batch_size, n_bits])
        b_input = helper.make_tensor_value_info('b', TensorProto.FLOAT, [batch_size, n_bits])

        # Output tensor - all 4 operations stacked
        output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch_size, n_bits, 4])

        # Constants
        ones_data = np.ones((batch_size, n_bits), dtype=np.float32)
        ones_tensor = numpy_helper.from_array(ones_data, name='ones_const')

        # Masks as constants [4, 4] -> will broadcast
        masks_tensor = numpy_helper.from_array(PHASE1_MASKS, name='masks_const')

        # Zero constant for sign comparison
        zero_tensor = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name='zero_const')
        one_tensor = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name='one_const')
        neg_one_tensor = numpy_helper.from_array(np.array([-1.0], dtype=np.float32), name='neg_one_const')

        nodes = []

        # Compute ab = a * b
        nodes.append(helper.make_node('Mul', ['a', 'b'], ['ab']))

        # Stack basis: [batch, n_bits, 4] = [1, a, b, ab]
        # First unsqueeze each to [batch, n_bits, 1]
        nodes.append(helper.make_node('Unsqueeze', ['ones_const'], ['ones_3d'], axes=[2]))
        nodes.append(helper.make_node('Unsqueeze', ['a'], ['a_3d'], axes=[2]))
        nodes.append(helper.make_node('Unsqueeze', ['b'], ['b_3d'], axes=[2]))
        nodes.append(helper.make_node('Unsqueeze', ['ab'], ['ab_3d'], axes=[2]))

        # Concat to [batch, n_bits, 4]
        nodes.append(helper.make_node('Concat', ['ones_3d', 'a_3d', 'b_3d', 'ab_3d'], ['basis'], axis=2))

        # Apply all masks at once: basis [batch, n_bits, 4] * masks [4, 4] via broadcasting
        # We need to reshape masks to [1, 1, 4, 4] and basis to [batch, n_bits, 4, 1]
        # Then matmul gives [batch, n_bits, 4, 4], sum over last dim

        # Simpler approach: loop over ops
        op_outputs = []
        for i in range(4):
            mask_name = f'mask_{i}'
            # Extract mask[i] as [4]
            mask_i = numpy_helper.from_array(PHASE1_MASKS[i:i+1, :].reshape(1, 1, 4), name=mask_name)

            # Multiply basis [batch, n_bits, 4] * mask [1, 1, 4] -> [batch, n_bits, 4]
            nodes.append(helper.make_node('Mul', ['basis', mask_name], [f'masked_{i}']))

            # Sum over last axis -> [batch, n_bits]
            nodes.append(helper.make_node('ReduceSum', [f'masked_{i}'], [f'summed_{i}'], axes=[2], keepdims=0))

            # Sign function: use Greater/Less + Where
            # sign(x) = 1 if x > 0, -1 if x < 0, 1 if x == 0 (tie-breaker)
            nodes.append(helper.make_node('Greater', [f'summed_{i}', 'zero_const'], [f'pos_{i}']))
            nodes.append(helper.make_node('Less', [f'summed_{i}', 'zero_const'], [f'neg_{i}']))

            # Where(pos, 1, Where(neg, -1, 1))
            nodes.append(helper.make_node('Where', [f'neg_{i}', 'neg_one_const', 'one_const'], [f'inner_{i}']))
            nodes.append(helper.make_node('Where', [f'pos_{i}', 'one_const', f'inner_{i}'], [f'signed_{i}']))

            # Unsqueeze to [batch, n_bits, 1]
            nodes.append(helper.make_node('Unsqueeze', [f'signed_{i}'], [f'out_{i}'], axes=[2]))
            op_outputs.append(f'out_{i}')

        # Concat all outputs to [batch, n_bits, 4]
        nodes.append(helper.make_node('Concat', op_outputs, ['output'], axis=2))

        # Build graph
        initializers = [ones_tensor, zero_tensor, one_tensor, neg_one_tensor]
        for i in range(4):
            mask_i = numpy_helper.from_array(PHASE1_MASKS[i:i+1, :].reshape(1, 1, 4), name=f'mask_{i}')
            initializers.append(mask_i)

        graph = helper.make_graph(
            nodes,
            'BooleanFourierPhase1',
            [a_input, b_input],
            [output],
            initializers
        )

        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
        model.ir_version = 8

        # Validate and save
        onnx.checker.check_model(model)
        onnx.save(model, output_path)

        return True

    except Exception as e:
        print(f"Failed to create ONNX model: {e}")
        import traceback
        traceback.print_exc()
        return False


def benchmark_onnx_openvino(
    batch_size: int,
    n_bits: int,
    device: str,
    n_warmup: int = 10,
    n_runs: int = 50
) -> BenchmarkResult:
    """Benchmark ONNX model via OpenVINO on specified device."""
    try:
        import openvino as ov

        # Create temp ONNX file
        with tempfile.NamedTemporaryFile(suffix='.onnx', delete=False) as f:
            onnx_path = f.name

        # Create ONNX model
        if not create_onnx_model(batch_size, n_bits, onnx_path):
            return None

        # Load via OpenVINO
        core = ov.Core()
        model = core.read_model(onnx_path)

        # Compile for target device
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

        # Cleanup
        os.unlink(onnx_path)

        avg_time = np.mean(times)
        std_time = np.std(times)
        total_ops = batch_size * n_bits * n_ops
        throughput = (total_ops / avg_time) / 1000

        return BenchmarkResult(
            backend=f"ONNX+OpenVINO/{device}",
            batch_size=batch_size,
            n_bits=n_bits,
            n_ops=n_ops,
            total_time_ms=avg_time,
            throughput_mops=throughput,
        )

    except Exception as e:
        print(f"ONNX+OpenVINO/{device} benchmark failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def benchmark_numpy(batch_size: int, n_bits: int, n_warmup: int = 5, n_runs: int = 20):
    """NumPy baseline."""
    rng = np.random.default_rng(42)
    a = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)
    b = (2 * rng.integers(0, 2, (batch_size, n_bits)) - 1).astype(np.float32)

    def infer():
        ones = np.ones_like(a)
        ab = a * b
        basis = np.stack([ones, a, b, ab], axis=-1)  # [batch, n_bits, 4]
        results = []
        for i in range(4):
            masked = basis * PHASE1_MASKS[i]
            summed = np.sum(masked, axis=-1)
            signed = np.sign(summed)
            signed = np.where(signed == 0, 1.0, signed)
            results.append(signed)
        return np.stack(results, axis=-1)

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


def run_npu_benchmark():
    """Run ONNX-based NPU benchmark."""
    print("=" * 70)
    print("NPU BENCHMARK (ONNX-based)")
    print("=" * 70)

    devices = get_devices()
    print(f"\nOpenVINO devices: {devices}")

    has_npu = 'NPU' in devices
    if not has_npu:
        print("WARNING: NPU not detected!")

    # Test configurations - smaller batches for NPU
    configs = [
        (100, 64),     # Very small
        (500, 64),     # Small
        (1000, 64),    # Medium
        (5000, 64),    # Larger
        (10000, 64),   # Large (may fail on NPU)
    ]

    results = []

    for batch_size, n_bits in configs:
        print(f"\n{'─'*60}")
        print(f"Batch={batch_size}, Bits={n_bits}")
        print(f"{'─'*60}")

        # NumPy baseline
        r = benchmark_numpy(batch_size, n_bits)
        if r:
            print(f"  NumPy/CPU:           {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # OpenVINO CPU
        r = benchmark_onnx_openvino(batch_size, n_bits, "CPU")
        if r:
            print(f"  ONNX+OpenVINO/CPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
            results.append(r)

        # OpenVINO NPU
        if has_npu:
            r = benchmark_onnx_openvino(batch_size, n_bits, "NPU")
            if r:
                print(f"  ONNX+OpenVINO/NPU:   {r.total_time_ms:8.3f} ms  ({r.throughput_mops:8.2f} MOps/s)")
                results.append(r)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    numpy_results = [r for r in results if "NumPy" in r.backend]
    cpu_results = [r for r in results if "CPU" in r.backend and "NumPy" not in r.backend]
    npu_results = [r for r in results if "NPU" in r.backend]

    if numpy_results:
        best = max(numpy_results, key=lambda x: x.throughput_mops)
        print(f"  NumPy/CPU peak:          {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if cpu_results:
        best = max(cpu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX+OpenVINO/CPU peak:  {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    if npu_results:
        best = max(npu_results, key=lambda x: x.throughput_mops)
        print(f"  ONNX+OpenVINO/NPU peak:  {best.throughput_mops:8.2f} MOps/s (batch={best.batch_size})")

    print(f"  JAX/GPU (reference):     10,959.40 MOps/s")

    # Speedups
    if numpy_results and cpu_results:
        numpy_best = max(numpy_results, key=lambda x: x.throughput_mops)
        cpu_best = max(cpu_results, key=lambda x: x.throughput_mops)
        print(f"\n  OpenVINO/CPU vs NumPy: {cpu_best.throughput_mops / numpy_best.throughput_mops:.2f}x")

    if numpy_results and npu_results:
        numpy_best = max(numpy_results, key=lambda x: x.throughput_mops)
        npu_best = max(npu_results, key=lambda x: x.throughput_mops)
        print(f"  OpenVINO/NPU vs NumPy: {npu_best.throughput_mops / numpy_best.throughput_mops:.2f}x")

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

    with open('benchmark_npu_onnx_results.json', 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"\nResults saved to benchmark_npu_onnx_results.json")

    return results


if __name__ == "__main__":
    run_npu_benchmark()
