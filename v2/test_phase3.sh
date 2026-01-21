#!/bin/bash
# Quick test of Phase 3: Variance Scaling + Real Data + Warmup

set -e

cd "$(dirname "$0")"

echo "================================================================================"
echo " PHASE 3 TEST: Variance Scaling + TinyStories + Warmup Schedule"
echo "================================================================================"
echo
echo "This test validates the Phase 3 mission requirements:"
echo "  1. Variance scaling (built into minimal_binary_llm.py)"
echo "  2. TinyStories data loader (from data_utils.py)"
echo "  3. Warmup schedule (optax.warmup_cosine_decay_schedule)"
echo
echo "Expected results:"
echo "  - Initial gradients: <1 (not 8.3M!)"
echo "  - Loss: DECREASES (actual learning)"
echo "  - Training: Stable"
echo
echo "================================================================================"
echo

# Quick test: 100 steps with 1000 examples
python3 train_minimal_tinystories.py \
    --hidden_dim 256 \
    --num_layers 4 \
    --num_heads 4 \
    --batch_size 16 \
    --seq_length 128 \
    --num_steps 100 \
    --eval_every 50 \
    --log_every 25 \
    --max_examples 1000 \
    --peak_lr 1e-3 \
    --warmup_steps 50

echo
echo "================================================================================"
echo " PHASE 3 TEST COMPLETE"
echo "================================================================================"
echo
echo "Check the output above for:"
echo "  ✓ Gradients in 0.1-10 range (not billions!)"
echo "  ✓ Loss decreasing over steps"
echo "  ✓ No explosions or NaN"
echo
echo "To run full training:"
echo "  python3 train_minimal_tinystories.py --num_steps 10000"
echo
