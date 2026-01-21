#!/bin/bash
# Quick test launcher for V2 (variance scaling fixed)

set -e

cd "$(dirname "$0")"

echo "================================================================================"
echo " V2: TESTING VARIANCE SCALING FIX"
echo "================================================================================"
echo
echo "This will run a quick 1000-example test to verify:"
echo "  1. Initial gradients < 100 (vs 330 billion before!)"
echo "  2. Gradients stay stable throughout training"
echo "  3. Loss decreases (actual learning)"
echo
echo "Expected: ~2-5 minutes on RTX 5060"
echo "================================================================================"
echo

# Run quick test
python3 train_fixed.py \
    --max_examples 1000 \
    --batch_size 4 \
    --seq_length 128 \
    --num_epochs 1 \
    --checkpoint_every 100 \
    --eval_every 50 \
    --log_file v2_test.log \
    --checkpoint_dir ./v2_test_checkpoints

echo
echo "================================================================================"
echo " TEST COMPLETE"
echo "================================================================================"
echo
echo "Check v2_test.log for gradient norms on first few steps."
echo "Expected: grad_norm < 100 (not billions!)"
echo
echo "To run full training:"
echo "  python3 train_fixed.py --batch_size 4 --seq_length 512"
echo
