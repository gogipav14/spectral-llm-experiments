#!/bin/bash
# Quick 1000-step validation test

set -e

cd "$(dirname "$0")"

echo "================================================================================"
echo " 1000-STEP VALIDATION TEST"
echo " Phase 3: Variance Scaling + TinyStories + Warmup"
echo "================================================================================"
echo
echo "Configuration:"
echo "  - Model: 4 layers, 256 hidden dim, 4 heads"
echo "  - Data: TinyStories (5000 examples)"
echo "  - Training: 1000 steps, batch size 16"
echo "  - Optimization: Warmup 100 steps, peak LR 1e-3"
echo
echo "Expected results:"
echo "  - Initial gradient: <1"
echo "  - Loss: Decreasing"
echo "  - No explosions"
echo
echo "================================================================================"
echo

python3 train_minimal_tinystories.py \
    --hidden_dim 256 \
    --num_layers 4 \
    --num_heads 4 \
    --batch_size 16 \
    --seq_length 128 \
    --num_steps 1000 \
    --eval_every 250 \
    --log_every 50 \
    --max_examples 5000 \
    --peak_lr 1e-3 \
    --warmup_steps 100 \
    --seed 42

echo
echo "================================================================================"
echo " 1000-STEP TEST COMPLETE"
echo "================================================================================"
echo
echo "Check the output above. You should see:"
echo "  ✓ Gradients in 0.1-5 range (stable)"
echo "  ✓ Loss decreasing from ~7.0 to ~6.5"
echo "  ✓ Val perplexity going down"
echo
