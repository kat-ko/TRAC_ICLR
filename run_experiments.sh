#!/bin/bash

# Lifelong RL Experiment Runner with Automatic Plotting
# This script runs multiple experiments sequentially with automatic plotting

echo "🚀 Starting Lifelong RL Experiments with Automatic Plotting"
echo "=========================================================="

# Configuration
SEEDS=(1001 1002 1003 1004 1005 1006 1007 1008 1009 1010)
NUM_CYCLES=6
EPISODES_PER_ENV=200
LEVEL_STEPS=30000
REPLAY_RATIO=50
OPTIMIZER="TRAC"

echo "Configuration:"
echo "  Seeds: ${SEEDS[*]}"
echo "  Cycles: $NUM_CYCLES"
echo "  Episodes per env: $EPISODES_PER_ENV"
echo "  Level steps: $LEVEL_STEPS"
echo "  Replay ratio: $REPLAY_RATIO"
echo "  Optimizer: $OPTIMIZER"
echo ""

# Create logs directory
mkdir -p logs

# Counter for progress
TOTAL=${#SEEDS[@]}
CURRENT=0
SUCCESSFUL=()
FAILED=()

# Run experiments
for seed in "${SEEDS[@]}"; do
    CURRENT=$((CURRENT + 1))
    
    echo "=========================================================="
    echo "📋 Progress: $CURRENT/$TOTAL - Running seed $seed"
    echo "=========================================================="
    
    # Run experiment with logging
    python vision_exp/train.py \
        --exp_name="atari" \
        --env_name="breakout" \
        --optimizer="$OPTIMIZER" \
        --warmstart_step=0 \
        --num_cycles=$NUM_CYCLES \
        --episodes_per_env=$EPISODES_PER_ENV \
        --level_steps=$LEVEL_STEPS \
        --replay_ratio=$REPLAY_RATIO \
        --seed=$seed \
        > logs/seed_${seed}.log 2>&1
    
    # Check if experiment was successful
    if [ $? -eq 0 ]; then
        echo "✅ Experiment $seed completed successfully!"
        SUCCESSFUL+=($seed)
        
        # Check if plot was generated
        PLOT_FILE=$(ls lifelong_rl_breakout_seed${seed}_*_TRAC.png 2>/dev/null | head -1)
        if [ -n "$PLOT_FILE" ]; then
            ABS_PATH=$(realpath "$PLOT_FILE")
            FILE_SIZE=$(stat -c%s "$PLOT_FILE")
            FILE_SIZE_KB=$((FILE_SIZE / 1024))
            echo "📊 Plot generated: $PLOT_FILE"
            echo "📁 Full path: $ABS_PATH"
            echo "📏 File size: ${FILE_SIZE_KB} KB"
        else
            echo "⚠️  No plot file found for seed $seed"
            echo "🔍 Searching for plot files..."
            ls -la lifelong_rl_breakout_seed${seed}_* 2>/dev/null || echo "No matching files found"
        fi
    else
        echo "❌ Experiment $seed failed!"
        FAILED+=($seed)
    fi
    
    # Brief pause between experiments
    if [ $CURRENT -lt $TOTAL ]; then
        echo "⏳ Waiting 10 seconds before next experiment..."
        sleep 10
    fi
done

# Summary
echo ""
echo "=========================================================="
echo "📊 EXPERIMENT SUMMARY"
echo "=========================================================="
echo "✅ Successful: ${#SUCCESSFUL[@]} experiments"
echo "❌ Failed: ${#FAILED[@]} experiments"

if [ ${#SUCCESSFUL[@]} -gt 0 ]; then
    echo "Successful seeds: ${SUCCESSFUL[*]}"
fi

if [ ${#FAILED[@]} -gt 0 ]; then
    echo "Failed seeds: ${FAILED[*]}"
fi

# Generate comparison plot if multiple successful experiments
if [ ${#SUCCESSFUL[@]} -gt 1 ]; then
    echo ""
    echo "📈 Generating comparison plot..."
    python -c "
import sys
sys.path.append('vision_exp')
from common.plotting import plot_comparison
plot_comparison(seeds=${SUCCESSFUL[*]}, num_cycles=$NUM_CYCLES, episodes_per_env=$EPISODES_PER_ENV, level_steps=$LEVEL_STEPS, update_steps=$REPLAY_RATIO, optimizer='$OPTIMIZER')
print('✅ Comparison plot generated successfully!')
"
fi

echo ""
echo "🎉 All experiments completed!"
echo "Check the generated plot files for results."
