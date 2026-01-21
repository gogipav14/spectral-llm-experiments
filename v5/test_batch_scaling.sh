#!/bin/bash
# Test batch size scaling to find optimal batch size for GPU utilization

echo "======================================================================="
echo "BATCH SIZE SCALING TEST"
echo "======================================================================="
echo ""

for bs in 1 2 4 8 16; do
    echo "----------------------------------------"
    echo "Testing batch_size=$bs"
    echo "----------------------------------------"

    # Update config.py with current batch size
    python3 -c "
import sys
sys.path.insert(0, '/home/gogip/Spectral-LLM/v5')
from config import CONFIG
CONFIG['batch_size'] = $bs
CONFIG['gradient_accumulation_steps'] = max(1, 32 // $bs)
print(f'  Micro-batch: {$bs}')
print(f'  Accumulation: {max(1, 32 // $bs)}')
print(f'  Effective batch: {$bs * max(1, 32 // $bs)}')
"

    # Run short training test
    timeout 120s python3 train.py --test --epochs 1 2>&1 | grep -E "(Loss|throughput|samples/sec|GPU)" | head -5

    # Check GPU utilization
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1 | \
        awk -v bs=$bs '{printf("  GPU util: %s%%, Memory: %s MB\n", $1, $2)}'

    echo ""
    sleep 2
done

echo "======================================================================="
echo "Test complete. Review results to find optimal batch size."
echo "======================================================================="
