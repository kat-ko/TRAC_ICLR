#!/usr/bin/env python3
"""
Script to run multiple lifelong RL experiments with automatic plotting.

This script runs experiments for multiple seeds and automatically generates plots
with seed and timestep information in the filename.
"""

import subprocess
import sys
import time
import os
from pathlib import Path


def run_experiment(seed, num_cycles=6, episodes_per_env=200, level_steps=30000, 
                  update_steps=50, optimizer="TRAC", exp_name="atari", env_name="breakout"):
    """
    Run a single experiment with automatic plotting.
    
    Args:
        seed: Random seed for the experiment
        num_cycles: Number of cycles through all environments
        episodes_per_env: Episodes per environment per cycle
        level_steps: Steps per environment
        update_steps: Replay ratio
        optimizer: Optimizer to use
        exp_name: Experiment name
        env_name: Environment name
    """
    print(f"\n{'='*60}")
    print(f"Starting experiment with seed {seed}")
    print(f"Configuration: {num_cycles} cycles, {episodes_per_env} episodes/env")
    print(f"{'='*60}")
    
    # Build command
    cmd = [
        "python", "vision_exp/train.py",
        "--exp_name", exp_name,
        "--env_name", env_name,
        "--optimizer", optimizer,
        "--warmstart_step", "0",
        "--num_cycles", str(num_cycles),
        "--episodes_per_env", str(episodes_per_env),
        "--level_steps", str(level_steps),
        "--replay_ratio", str(update_steps),
        "--seed", str(seed)
    ]
    
    # Run experiment
    start_time = time.time()
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        end_time = time.time()
        duration = end_time - start_time
        
        print(f"✅ Experiment {seed} completed successfully!")
        print(f"⏱️  Duration: {duration/60:.1f} minutes")
        
        # Check if plot was generated
        plot_pattern = f"lifelong_rl_{env_name}_seed{seed}_*_{optimizer}.png"
        plot_files = list(Path(".").glob(plot_pattern))
        if plot_files:
            plot_file = max(plot_files, key=lambda x: x.stat().st_mtime)  # Get most recent
            abs_path = plot_file.absolute()
            file_size = plot_file.stat().st_size / 1024  # KB
            print(f"📊 Plot generated: {plot_file.name}")
            print(f"📁 Full path: {abs_path}")
            print(f"📏 File size: {file_size:.1f} KB")
        else:
            print("⚠️  No plot file found")
            print(f"🔍 Searched for pattern: {plot_pattern}")
            print("📁 Current directory contents:")
            for item in Path(".").glob("*.png"):
                print(f"  - {item.name}")
            
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Experiment {seed} failed!")
        print(f"Error: {e}")
        if e.stdout:
            print(f"STDOUT: {e.stdout}")
        if e.stderr:
            print(f"STDERR: {e.stderr}")
        return False


def run_multiple_experiments(seeds, **kwargs):
    """
    Run multiple experiments sequentially.
    
    Args:
        seeds: List of seeds to run
        **kwargs: Additional arguments passed to run_experiment
    """
    print(f"🚀 Starting {len(seeds)} experiments")
    print(f"Seeds: {seeds}")
    print(f"Configuration: {kwargs}")
    
    successful = []
    failed = []
    
    for i, seed in enumerate(seeds, 1):
        print(f"\n📋 Progress: {i}/{len(seeds)}")
        
        success = run_experiment(seed, **kwargs)
        
        if success:
            successful.append(seed)
        else:
            failed.append(seed)
        
        # Brief pause between experiments
        if i < len(seeds):
            print("⏳ Waiting 10 seconds before next experiment...")
            time.sleep(10)
    
    # Summary
    print(f"\n{'='*60}")
    print("📊 EXPERIMENT SUMMARY")
    print(f"{'='*60}")
    print(f"✅ Successful: {len(successful)} experiments")
    print(f"❌ Failed: {len(failed)} experiments")
    
    if successful:
        print(f"Successful seeds: {successful}")
    if failed:
        print(f"Failed seeds: {failed}")
    
    # Generate comparison plot if multiple successful experiments
    if len(successful) > 1:
        print(f"\n📈 Generating comparison plot...")
        try:
            from vision_exp.common.plotting import plot_comparison
            plot_comparison(seeds=successful, **kwargs)
            print("✅ Comparison plot generated successfully!")
        except Exception as e:
            print(f"⚠️  Could not generate comparison plot: {e}")


def main():
    """Main function to run experiments."""
    # Configuration
    seeds = [1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010]
    
    # Experiment parameters
    experiment_config = {
        "num_cycles": 6,
        "episodes_per_env": 200,
        "level_steps": 30000,
        "update_steps": 50,
        "optimizer": "TRAC",
        "exp_name": "atari",
        "env_name": "breakout"
    }
    
    # Run experiments
    run_multiple_experiments(seeds, **experiment_config)


if __name__ == "__main__":
    main()
