"""
Compare Steering Loss Amplification Strategies
===============================================

Demonstrates the mathematical effects of different amplification modes.
"""

import numpy as np
import matplotlib.pyplot as plt

def compute_penalty(density, mode, weight=0.1, threshold=0.5):
    """Compute penalty for a given density under different modes"""
    if mode == 'linear':
        return weight * density
    elif mode == 'quadratic':
        return weight * (density ** 2)
    elif mode == 'exponential':
        return weight * (np.exp(2.0 * density) - 1.0)
    elif mode == 'threshold':
        violation = np.maximum(0.0, density - threshold)
        return weight * (violation ** 2)
    elif mode == 'sqrt':
        return weight * np.sqrt(density)
    elif mode == 'linear_10x':
        return 1.0 * density  # 10x stronger weight
    elif mode == 'linear_20x':
        return 2.0 * density  # 20x stronger weight


def main():
    print("=" * 70)
    print("STEERING LOSS AMPLIFICATION COMPARISON")
    print("=" * 70)

    # Test range of densities
    densities = np.linspace(0.0, 1.0, 100)

    # Compute penalties for each mode
    modes = {
        'linear (0.1)': 'linear',
        'linear (1.0) - 10x': 'linear_10x',
        'linear (2.0) - 20x': 'linear_20x',
        'quadratic': 'quadratic',
        'exponential': 'exponential',
        'threshold (0.5)': 'threshold',
        'sqrt': 'sqrt',
    }

    # Numerical comparison at key density values
    print("\nPenalty Comparison at Key Densities:")
    print("-" * 70)
    print(f"{'Density':<10} {'Linear':<12} {'10x':<12} {'Quadratic':<12} {'Exponential':<12} {'Threshold':<12}")
    print("-" * 70)

    test_densities = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for d in test_densities:
        linear = compute_penalty(d, 'linear')
        linear_10x = compute_penalty(d, 'linear_10x')
        quadratic = compute_penalty(d, 'quadratic')
        exponential = compute_penalty(d, 'exponential')
        threshold = compute_penalty(d, 'threshold')

        print(f"{d:<10.1f} {linear:<12.4f} {linear_10x:<12.4f} {quadratic:<12.4f} {exponential:<12.4f} {threshold:<12.4f}")

    # Gradient analysis (how much does penalty increase per density increase?)
    print("\n" + "=" * 70)
    print("GRADIENT ANALYSIS (Sensitivity to Density Changes)")
    print("=" * 70)
    print("\nGradient = dPenalty/dDensity at different densities:")
    print("-" * 70)
    print(f"{'Density':<10} {'Linear':<12} {'10x':<12} {'Quadratic':<12} {'Exponential':<12}")
    print("-" * 70)

    for d in test_densities:
        # Numerical gradient (finite difference)
        eps = 0.01
        grad_linear = (compute_penalty(d+eps, 'linear') - compute_penalty(d-eps, 'linear')) / (2*eps)
        grad_10x = (compute_penalty(d+eps, 'linear_10x') - compute_penalty(d-eps, 'linear_10x')) / (2*eps)
        grad_quad = (compute_penalty(d+eps, 'quadratic') - compute_penalty(d-eps, 'quadratic')) / (2*eps)
        grad_exp = (compute_penalty(d+eps, 'exponential') - compute_penalty(d-eps, 'exponential')) / (2*eps)

        print(f"{d:<10.1f} {grad_linear:<12.4f} {grad_10x:<12.4f} {grad_quad:<12.4f} {grad_exp:<12.4f}")

    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    print("""
1. **Start with Linear 10x (weight=1.0)**
   - Simple, predictable
   - 10x stronger than current (0.1)
   - Good baseline for experimentation

2. **Try Quadratic (weight=1.0) if Linear 10x insufficient**
   - Punishes high densities (>0.7) much harder
   - Gentler on already-sparse representations
   - Good for preventing density drift

3. **Use Exponential (weight=0.1-0.5) for aggressive sparsity**
   - Very strong penalty on high densities
   - Risk: may destabilize training if too strong
   - Start with low weight (0.1) and monitor

4. **Threshold mode (threshold=0.5, weight=1.0) for targeted optimization**
   - Only penalizes densities above 0.5
   - Prevents over-optimization of already-sparse reps
   - Good for fine-tuning after initial sparsity achieved

5. **Adaptive mode for automatic balancing**
   - Scales with CE loss magnitude
   - Ensures steering loss always has impact
   - No manual weight tuning needed

## Suggested Training Schedule:

Phase 1 (Epochs 1-2): Linear 10x (weight=1.0)
  → Establish baseline sparsity pressure

Phase 2 (Epoch 3): Quadratic (weight=1.0)
  → Push remaining dense representations toward sparsity

Phase 3 (Optional): Threshold (threshold=0.5, weight=2.0)
  → Fine-tune to get all densities below 0.5
""")

    print("\n" + "=" * 70)
    print("USAGE EXAMPLES")
    print("=" * 70)
    print("""
# In train_mothers_with_wht_steering.py, update:

## Example 1: Simple 10x amplification
steering_loss, density = compute_steering_loss(
    expert_outputs,
    steering_weight=1.0,  # 10x stronger
    mode='linear'
)

## Example 2: Quadratic penalty
steering_loss, density = compute_steering_loss(
    expert_outputs,
    steering_weight=1.0,
    mode='quadratic'
)

## Example 3: Adaptive (automatically scales)
steering_loss, density = compute_steering_loss(
    expert_outputs,
    steering_weight=0.5,  # Target: steering loss = 50% of CE loss
    mode='adaptive',
    adaptive_ce_loss=ce_loss
)

## Example 4: Threshold-based
steering_loss, density = compute_steering_loss(
    expert_outputs,
    steering_weight=2.0,
    mode='threshold',
    threshold=0.5  # Only penalize if density > 0.5
)
""")


if __name__ == "__main__":
    main()
