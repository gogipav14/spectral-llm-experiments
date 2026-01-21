#!/bin/bash
# Monitor full training progress in real-time

echo "======================================================================"
echo " TRAINING MONITOR - MinimalBinaryLLM Full Training"
echo "======================================================================"
echo
echo "Monitoring training progress..."
echo "Press Ctrl+C to stop monitoring (training will continue)"
echo
echo "======================================================================"
echo

# Monitor the background process
# This will show all [Step X] log lines with loss and gradients
while true; do
    # Get the most recent log output
    # Filter for important lines: Step logs, evaluations, and completion
    tail -n 50 /tmp/training_output_*.log 2>/dev/null | \
        grep -E "\[Step [0-9]+\]|Evaluating|Val Loss|Perplexity|TRAINING COMPLETE|✓" | \
        tail -n 20

    echo "======================================================================"
    echo "Last update: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "======================================================================"

    sleep 30
done
