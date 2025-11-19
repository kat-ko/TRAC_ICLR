#!/usr/bin/env python3
"""
Example script demonstrating how to use the lifelong RL plotting functions.

This script shows different ways to plot lifelong RL experiment results.
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from common.plotting import plot_lifelong_rl, plot_comparison


def example_plot_single_experiment():
    """Example: Plot a single lifelong RL experiment"""
    print("=== Plotting Single Experiment ===")
    
    # Plot the most recent experiment (automatically finds latest log)
    fig, switch_points = plot_lifelong_rl(
        exp_name='atari',
        env_name='breakout', 
        level_steps=30000,
        update_steps=50,
        storage_r=True,
        optimizer='TRAC',
        num_cycles=2,  # Based on our test run
        episodes_per_env=10,
        show_plot=True,
        save_plot=True
    )
    
    if fig is not None:
        print(f"Successfully plotted experiment with {len(switch_points)} environment switches")
    else:
        print("Failed to plot experiment")


def example_plot_specific_seed():
    """Example: Plot a specific experiment by seed"""
    print("\n=== Plotting Specific Seed ===")
    
    # Plot a specific seed (if it exists)
    fig, switch_points = plot_lifelong_rl(
        exp_name='atari',
        env_name='breakout',
        seed=2941,  # Specific seed
        level_steps=30000,
        update_steps=50,
        storage_r=True,
        optimizer='TRAC',
        num_cycles=2,
        episodes_per_env=10,
        show_plot=True,
        save_plot=True
    )
    
    if fig is not None:
        print(f"Successfully plotted seed 2941 with {len(switch_points)} environment switches")
    else:
        print("Failed to plot seed 2941")


def example_plot_comparison():
    """Example: Plot comparison between multiple runs"""
    print("\n=== Plotting Comparison ===")
    
    # Plot comparison between multiple seeds
    plot_comparison(
        exp_name='atari',
        env_name='breakout',
        seeds=[1328, 2941],  # Compare these two seeds
        level_steps=30000,
        update_steps=50,
        storage_r=True,
        optimizer='TRAC',
        num_cycles=2,
        episodes_per_env=10
    )


def example_plot_with_custom_logdir():
    """Example: Plot using a specific log directory"""
    print("\n=== Plotting with Custom Log Directory ===")
    
    # Specify exact log directory
    custom_logdir = "atari/logs/breakout/30000/50/True/TRAC/20/seed_2941_24-09-2025_22-28-31"
    
    if os.path.exists(custom_logdir):
        fig, switch_points = plot_lifelong_rl(
            logdir=custom_logdir,  # Use specific log directory
            num_cycles=2,
            episodes_per_env=10,
            show_plot=True,
            save_plot=True
        )
        
        if fig is not None:
            print(f"Successfully plotted custom logdir with {len(switch_points)} environment switches")
        else:
            print("Failed to plot custom logdir")
    else:
        print(f"Custom log directory not found: {custom_logdir}")


if __name__ == "__main__":
    print("Lifelong RL Plotting Examples")
    print("=" * 40)
    
    # Run examples
    example_plot_single_experiment()
    example_plot_specific_seed()
    example_plot_comparison()
    example_plot_with_custom_logdir()
    
    print("\nAll examples completed!")
