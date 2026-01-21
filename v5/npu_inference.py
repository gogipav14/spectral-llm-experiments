"""
Inference on Intel NPU via OpenVINO.

Deploys the Lattice Mother Layer Architecture on Intel Ultra 5 225F NPU
for low-power, low-latency inference.

Usage:
    python npu_inference.py --model ./npu_model/ir --device NPU --benchmark
"""

try:
    from openvino.runtime import Core, get_version
    OPENVINO_AVAILABLE = True
except ImportError:
    print("WARNING: OpenVINO not available")
    OPENVINO_AVAILABLE = False

import numpy as np
import time
from pathlib import Path
import json
import argparse
import matplotlib.pyplot as plt

from config import DEPLOYMENT_CONFIG


class LatticeLLMDeployer:
    """
    Wrapper for running Lattice model on Intel NPU.

    Features:
    - Load OpenVINO IR model
    - Compile for NPU device
    - Run inference with latency measurement
    - Benchmark performance
    """

    def __init__(self, ir_model_dir, device='NPU', fallback='CPU'):
        """
        Initialize NPU inference engine.

        Args:
            ir_model_dir: Path to OpenVINO IR directory
            device: Target device ('NPU', 'CPU', 'GPU')
            fallback: Fallback device if primary unavailable
        """

        if not OPENVINO_AVAILABLE:
            raise ImportError("OpenVINO not available. Install: pip install openvino")

        print("=" * 70)
        print("PHASE 7: NPU INFERENCE")
        print("=" * 70)
        print()

        self.device = device
        self.fallback = fallback

        # Initialize OpenVINO Core
        self.core = Core()
        print(f"OpenVINO version: {get_version()}")
        print(f"Available devices: {self.core.available_devices}")

        # Load model
        self._load_model(ir_model_dir)

        # Compile for device
        self._compile_model()

        print()
        print("✓ Deployer initialized and ready for inference")

    def _load_model(self, ir_model_dir):
        """Load IR model from directory."""

        print(f"\n[1/2] Loading model from: {ir_model_dir}")

        # Find .xml file
        ir_path = Path(ir_model_dir)

        xml_files = list(ir_path.glob('*.xml'))
        if not xml_files:
            raise FileNotFoundError(f"No .xml file found in {ir_model_dir}")

        model_path = xml_files[0]
        print(f"  Model file: {model_path.name}")

        # Load model
        self.model = self.core.read_model(str(model_path))

        # Get input/output info
        self.input_layer = self.model.input(0)
        self.output_layer = self.model.output(0)

        print(f"  Input shape: {self.input_layer.shape}")
        print(f"  Output shape: {self.output_layer.shape}")

        self.input_name = self.input_layer.get_any_name()
        self.output_name = self.output_layer.get_any_name()

        print(f"  ✓ Model loaded successfully")

    def _compile_model(self):
        """Compile model for target device."""

        print(f"\n[2/2] Compiling for device: {self.device}")

        # Check if device is available
        available = self.core.available_devices

        if self.device not in available:
            print(f"  ⚠ {self.device} not available")
            print(f"  Available devices: {available}")

            if self.fallback in available:
                print(f"  Using fallback device: {self.fallback}")
                self.device = self.fallback
            else:
                print(f"  Using CPU as fallback")
                self.device = 'CPU'

        # Compile
        try:
            self.compiled_model = self.core.compile_model(self.model, self.device)
            print(f"  ✓ Model compiled for {self.device}")
        except Exception as e:
            print(f"  ✗ Compilation error: {e}")
            print(f"  Falling back to CPU")
            self.device = 'CPU'
            self.compiled_model = self.core.compile_model(self.model, self.device)

    def inference(self, input_tokens, verbose=True):
        """
        Run inference on NPU.

        Args:
            input_tokens: (batch, seq_len) array of token IDs
            verbose: Print timing info

        Returns:
            logits: (batch, seq_len, vocab_size) predictions
            latency_ms: Inference latency in milliseconds
        """

        # Ensure correct dtype
        input_tokens = np.array(input_tokens, dtype=np.int32)

        # Run inference
        start_time = time.perf_counter()
        output = self.compiled_model([input_tokens])[self.output_name]
        latency_ms = (time.perf_counter() - start_time) * 1000

        if verbose:
            print(f"Inference latency: {latency_ms:.2f}ms")

        return output, latency_ms

    def benchmark(
        self,
        batch_size=1,
        seq_len=128,
        num_runs=100,
        warmup_runs=10
    ):
        """
        Benchmark inference performance on NPU.

        Args:
            batch_size: Batch size for benchmark
            seq_len: Sequence length
            num_runs: Number of inference runs
            warmup_runs: Warmup runs before measurement

        Returns:
            results: Dict with benchmark results
        """

        print(f"\n{'='*70}")
        print(f"BENCHMARKING")
        print(f"{'='*70}")
        print(f"Configuration:")
        print(f"  Device: {self.device}")
        print(f"  Batch size: {batch_size}")
        print(f"  Sequence length: {seq_len}")
        print(f"  Warmup runs: {warmup_runs}")
        print(f"  Benchmark runs: {num_runs}")
        print()

        # Create dummy input
        dummy_input = np.random.randint(
            0, 30000, (batch_size, seq_len), dtype=np.int32
        )

        # Warmup
        print(f"[1/3] Warming up ({warmup_runs} runs)...")
        for i in range(warmup_runs):
            self.inference(dummy_input, verbose=False)
        print(f"  ✓ Warmup complete")

        # Benchmark
        print(f"\n[2/3] Benchmarking ({num_runs} runs)...")
        latencies = []

        for i in range(num_runs):
            _, latency = self.inference(dummy_input, verbose=False)
            latencies.append(latency)

            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{num_runs} runs...")

        latencies = np.array(latencies)

        # Compute statistics
        results = {
            'device': self.device,
            'batch_size': batch_size,
            'seq_len': seq_len,
            'num_runs': num_runs,
            'mean_latency_ms': float(np.mean(latencies)),
            'median_latency_ms': float(np.median(latencies)),
            'std_latency_ms': float(np.std(latencies)),
            'min_latency_ms': float(np.min(latencies)),
            'max_latency_ms': float(np.max(latencies)),
            'p50_latency_ms': float(np.percentile(latencies, 50)),
            'p95_latency_ms': float(np.percentile(latencies, 95)),
            'p99_latency_ms': float(np.percentile(latencies, 99)),
            'throughput_tokens_per_sec': batch_size * seq_len / (np.mean(latencies) / 1000),
        }

        # Print results
        print(f"\n[3/3] Results:")
        print(f"{'='*70}")
        print(f"  Mean latency:   {results['mean_latency_ms']:.2f}ms")
        print(f"  Median latency: {results['median_latency_ms']:.2f}ms")
        print(f"  Std deviation:  {results['std_latency_ms']:.2f}ms")
        print(f"  Min latency:    {results['min_latency_ms']:.2f}ms")
        print(f"  Max latency:    {results['max_latency_ms']:.2f}ms")
        print(f"  P95 latency:    {results['p95_latency_ms']:.2f}ms")
        print(f"  P99 latency:    {results['p99_latency_ms']:.2f}ms")
        print(f"  Throughput:     {results['throughput_tokens_per_sec']:.1f} tokens/s")
        print(f"{'='*70}")

        # Check targets
        target_latency = DEPLOYMENT_CONFIG['target_latency_ms']
        latency_status = "✓ PASS" if results['mean_latency_ms'] < target_latency else "✗ FAIL"
        print(f"\nLatency target (<{target_latency}ms): {latency_status} ({results['mean_latency_ms']:.2f}ms)")

        # Visualize
        self._plot_latency_distribution(latencies, results)

        return results

    def _plot_latency_distribution(self, latencies, results):
        """Plot latency distribution."""

        output_dir = Path('./outputs')
        output_dir.mkdir(parents=True, exist_ok=True)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Histogram
        ax1.hist(latencies, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
        ax1.axvline(results['mean_latency_ms'], color='red', linestyle='--',
                   label=f"Mean: {results['mean_latency_ms']:.2f}ms")
        ax1.axvline(results['p95_latency_ms'], color='orange', linestyle='--',
                   label=f"P95: {results['p95_latency_ms']:.2f}ms")
        ax1.set_xlabel('Latency (ms)')
        ax1.set_ylabel('Frequency')
        ax1.set_title(f'Latency Distribution ({self.device})')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: Timeline
        ax2.plot(latencies, color='steelblue', alpha=0.7)
        ax2.axhline(results['mean_latency_ms'], color='red', linestyle='--',
                   label=f"Mean: {results['mean_latency_ms']:.2f}ms")
        ax2.set_xlabel('Run Number')
        ax2.set_ylabel('Latency (ms)')
        ax2.set_title('Latency Over Time')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = output_dir / f'npu_benchmark_{self.device}.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Plot saved to {plot_path}")
        plt.close()


def run_benchmark_suite(ir_model_dir, device='NPU', output_dir='./outputs'):
    """
    Run comprehensive benchmark suite.

    Args:
        ir_model_dir: Path to IR model directory
        device: Target device
        output_dir: Output directory for results

    Returns:
        all_results: List of benchmark results
    """

    print("=" * 70)
    print("NPU BENCHMARK SUITE")
    print("=" * 70)
    print()

    # Initialize deployer
    deployer = LatticeLLMDeployer(ir_model_dir, device=device)

    # Benchmark configurations
    configs = DEPLOYMENT_CONFIG['benchmark_batch_sizes']
    seq_lengths = DEPLOYMENT_CONFIG['benchmark_seq_lengths']

    all_results = []

    # Run benchmarks
    for batch_size in configs:
        for seq_len in seq_lengths:
            print(f"\nBenchmark: batch_size={batch_size}, seq_len={seq_len}")
            print("-" * 70)

            results = deployer.benchmark(
                batch_size=batch_size,
                seq_len=seq_len,
                num_runs=DEPLOYMENT_CONFIG['benchmark_runs'],
                warmup_runs=DEPLOYMENT_CONFIG['warmup_runs']
            )

            all_results.append(results)

    # Save results
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    results_path = Path(output_dir) / f'benchmark_{device}.json'

    with open(results_path, 'w') as f:
        json.dump({
            'device': device,
            'results': all_results,
            'timestamp': str(np.datetime64('now'))
        }, f, indent=2)

    print(f"\n✓ Results saved to {results_path}")

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Deploy model on Intel NPU")
    parser.add_argument('--model', type=str, default='./npu_model/ir',
                       help='Path to OpenVINO IR model directory')
    parser.add_argument('--device', type=str, default='NPU',
                       choices=['NPU', 'CPU', 'GPU'],
                       help='Target device')
    parser.add_argument('--benchmark', action='store_true',
                       help='Run benchmark suite')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size for single inference test')
    parser.add_argument('--seq_len', type=int, default=128,
                       help='Sequence length for single inference test')

    args = parser.parse_args()

    if not OPENVINO_AVAILABLE:
        print("✗ OpenVINO not available")
        print("Install: pip install openvino")
        exit(1)

    if args.benchmark:
        # Run full benchmark suite
        results = run_benchmark_suite(
            ir_model_dir=args.model,
            device=args.device
        )

        print("\n" + "=" * 70)
        print("BENCHMARK SUITE COMPLETE")
        print("=" * 70)
        print("\n✓ Phase 7 complete!")
        print("\nAll phases of the Lattice Mother Layer Architecture are now implemented:")
        print("  ✓ Phase 1: Data preparation")
        print("  ✓ Phase 2: N-optimization")
        print("  ✓ Phase 3: JAX core modules")
        print("  ✓ Phase 4: Training")
        print("  ✓ Phase 5: Validation")
        print("  ✓ Phase 6: OpenVINO export")
        print("  ✓ Phase 7: NPU deployment")

    else:
        # Single inference test
        deployer = LatticeLLMDeployer(args.model, device=args.device)

        # Test inference
        dummy_input = np.random.randint(
            0, 30000, (args.batch_size, args.seq_len), dtype=np.int32
        )

        print("\nRunning test inference...")
        logits, latency = deployer.inference(dummy_input)

        print(f"\nTest complete:")
        print(f"  Output shape: {logits.shape}")
        print(f"  Latency: {latency:.2f}ms")

        print("\n✓ NPU inference working!")
        print(f"\nRun with --benchmark flag for full performance evaluation")
