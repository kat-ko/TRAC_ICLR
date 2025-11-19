#!/usr/bin/env python3
"""
Script to generate plots for experiments that didn't get automatic plots.

This script finds recent experiments and generates plots for them.
"""

import os
import glob
import sys
from pathlib import Path

# Add vision_exp to path
sys.path.append('vision_exp')
from common.plotting import plot_lifelong_rl


def find_recent_experiments():
    """Find recent experiments that might not have plots."""
    # Look for recent log directories
    pattern = "atari/logs/breakout/*/50/True/TRAC/20/seed_*"
    log_dirs = glob.glob(pattern)
    
    # Sort by modification time (most recent first)
    log_dirs.sort(key=os.path.getmtime, reverse=True)
    
    return log_dirs


def estimate_experiment_params(logdir):
    """Estimate experiment parameters from log directory path."""
    # Extract level_steps from path
    parts = logdir.split('/')
    level_steps = int(parts[3])  # atari/logs/breakout/{level_steps}/...
    
    # Estimate num_cycles and episodes_per_env based on level_steps
    if level_steps >= 50000:  # Large experiments
        num_cycles = 6
        episodes_per_env = 200
    elif level_steps >= 20000:  # Medium experiments
        num_cycles = 3
        episodes_per_env = 100
    elif level_steps >= 5000:  # Small experiments
        num_cycles = 2
        episodes_per_env = 50
    else:  # Very small experiments
        num_cycles = 1
        episodes_per_env = 20
    
    return num_cycles, episodes_per_env


def check_if_plot_exists(logdir):
    """Check if a plot already exists for this experiment."""
    # Extract seed from logdir
    import re
    seed_match = re.search(r'seed_(\d+)_', logdir)
    if not seed_match:
        return False
    
    seed = seed_match.group(1)
    
    # Look for existing plot
    plot_pattern = f"lifelong_rl_breakout_seed{seed}_*_TRAC.png"
    existing_plots = glob.glob(plot_pattern)
    
    return len(existing_plots) > 0


def generate_plot_for_experiment(logdir):
    """Generate a plot for a specific experiment."""
    print(f"\n{'='*60}")
    print(f"🎨 GENERATING PLOT FOR: {logdir}")
    print(f"{'='*60}")
    
    # Check if log.csv exists
    log_file = os.path.join(logdir, 'log.csv')
    if not os.path.exists(log_file):
        print(f"❌ Log file not found: {log_file}")
        return False
    
    # Estimate parameters
    num_cycles, episodes_per_env = estimate_experiment_params(logdir)
    print(f"🔧 Estimated parameters: {num_cycles} cycles, {episodes_per_env} episodes/env")
    
    try:
        # Generate plot
        fig, switch_points = plot_lifelong_rl(
            logdir=logdir,
            num_cycles=num_cycles,
            episodes_per_env=episodes_per_env,
            show_plot=False,
            save_plot=True
        )
        
        if fig is not None:
            print(f"✅ Plot generated successfully!")
            return True
        else:
            print(f"❌ Failed to generate plot")
            return False
            
    except Exception as e:
        print(f"❌ Error generating plot: {e}")
        return False


def main():
    """Main function to generate missing plots."""
    print("🔍 Finding recent experiments...")
    
    # Find recent experiments
    log_dirs = find_recent_experiments()
    print(f"📁 Found {len(log_dirs)} recent experiments")
    
    # Filter out experiments that already have plots
    missing_plots = []
    for logdir in log_dirs:
        if not check_if_plot_exists(logdir):
            missing_plots.append(logdir)
        else:
            print(f"✅ Plot already exists for: {logdir}")
    
    print(f"\n📊 Found {len(missing_plots)} experiments without plots")
    
    if not missing_plots:
        print("🎉 All experiments already have plots!")
        return
    
    # Generate plots for missing experiments
    successful = 0
    failed = 0
    
    for i, logdir in enumerate(missing_plots, 1):
        print(f"\n📋 Progress: {i}/{len(missing_plots)}")
        
        success = generate_plot_for_experiment(logdir)
        
        if success:
            successful += 1
        else:
            failed += 1
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 PLOT GENERATION SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successful: {successful} plots")
    print(f"❌ Failed: {failed} plots")
    print(f"📁 Total processed: {len(missing_plots)} experiments")


if __name__ == "__main__":
    main()

