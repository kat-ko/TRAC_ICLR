import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import glob
from pathlib import Path


def read_lifelong_data(logdir):
    """
    Read CSV log and extract metrics for lifelong RL experiments
    
    Args:
        logdir: Path to the log directory containing log.csv
        
    Returns:
        tuple: (timesteps, rewards, episode_lengths, max_rewards, min_rewards)
    """
    log_file = os.path.join(logdir, 'log.csv')
    
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"Log file not found: {log_file}")
    
    data = pd.read_csv(log_file)
    
    # Extract key metrics
    timesteps = data['timesteps'].values
    rewards = data['mean_episode_rewards'].values
    episode_lengths = data['mean_episode_len'].values
    max_rewards = data['max_episode_rewards'].values
    min_rewards = data['min_episode_rewards'].values
    
    return timesteps, rewards, episode_lengths, max_rewards, min_rewards


def detect_environment_switches(timesteps, level_steps):
    """
    Detect when environment switches occur based on step intervals
    
    Args:
        timesteps: Array of timestep values
        level_steps: Expected steps per environment
        
    Returns:
        list: Indices where environment switches occur
    """
    switch_points = []
    current_steps = 0
    
    for i, step in enumerate(timesteps):
        if step >= current_steps + level_steps:
            switch_points.append(i)
            current_steps = step
    
    return switch_points


def get_environment_name(switch_index, num_cycles):
    """
    Get environment name based on switch index for labeling
    
    Args:
        switch_index: Index of the current switch
        num_cycles: Total number of cycles
        
    Returns:
        str: Environment name with cycle information
    """
    envs = ['Breakout', 'Asterix', 'SpaceInvaders']
    cycle = switch_index // 3
    env_idx = switch_index % 3
    return f"{envs[env_idx]}\n(Cycle {cycle + 1})"


def create_lifelong_plot(timesteps, rewards, episode_lengths, switch_points, 
                        num_cycles, episodes_per_env, title_suffix=""):
    """
    Create comprehensive lifelong RL plot with task transitions
    
    Args:
        timesteps: Array of timestep values
        rewards: Array of mean episode rewards
        episode_lengths: Array of mean episode lengths
        switch_points: List of indices where environment switches occur
        num_cycles: Number of cycles through all environments
        episodes_per_env: Episodes per environment per cycle
        title_suffix: Additional text for plot title
        
    Returns:
        matplotlib.figure.Figure: The created figure
    """
    # Set up the plotting style
    sns.set_theme(style="darkgrid")
    plt.style.use('seaborn-v0_8-darkgrid')
    
    # Create subplots
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12))
    
    # 1. Episode Rewards with Task Transitions
    ax1.plot(timesteps, rewards, 'b-', alpha=0.7, linewidth=1, label='Mean Episode Reward')
    ax1.set_ylabel('Mean Episode Reward', fontsize=12)
    ax1.set_title(f'Lifelong RL: Episode Rewards Across Task Switches{title_suffix}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Add vertical lines for environment switches
    for i, switch in enumerate(switch_points):
        if switch < len(timesteps):
            ax1.axvline(x=timesteps[switch], color='red', linestyle='--', alpha=0.7, linewidth=1.5)
            # Label the environment
            env_name = get_environment_name(i, num_cycles)
            ax1.text(timesteps[switch], ax1.get_ylim()[1]*0.9, 
                    env_name, rotation=90, fontsize=8, ha='right', va='top')
    
    # Add legend
    ax1.legend(loc='upper right')
    
    # 2. Episode Lengths (shows task-specific patterns)
    ax2.plot(timesteps, episode_lengths, 'g-', alpha=0.7, linewidth=1, label='Mean Episode Length')
    ax2.set_ylabel('Mean Episode Length', fontsize=12)
    ax2.set_title('Episode Lengths (Task-Specific Patterns)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add vertical lines for environment switches
    for i, switch in enumerate(switch_points):
        if switch < len(timesteps):
            ax2.axvline(x=timesteps[switch], color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    
    ax2.legend(loc='upper right')
    
    # 3. Learning Progress (smoothed rewards)
    window = min(50, len(rewards) // 10)  # Adaptive window size
    if window > 1:
        smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax3.plot(timesteps[window-1:], smoothed_rewards, 'purple', linewidth=2, label=f'Smoothed Rewards (window={window})')
    else:
        ax3.plot(timesteps, rewards, 'purple', linewidth=2, label='Episode Rewards')
    
    ax3.set_ylabel('Rewards', fontsize=12)
    ax3.set_xlabel('Timesteps', fontsize=12)
    ax3.set_title('Overall Learning Progress', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Add vertical lines for environment switches
    for i, switch in enumerate(switch_points):
        if switch < len(timesteps):
            ax3.axvline(x=timesteps[switch], color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    
    ax3.legend(loc='upper right')
    
    plt.tight_layout()
    return fig


def find_latest_log_directory(exp_name, env_name, level_steps, update_steps, storage_r, optimizer, env_seed):
    """
    Find the most recent log directory for given parameters
    
    Args:
        exp_name: Experiment name (e.g., "atari")
        env_name: Base environment name (e.g., "breakout")
        level_steps: Steps per environment
        update_steps: Replay ratio
        storage_r: Storage reset flag
        optimizer: Optimizer used ("TRAC" or "Adam")
        env_seed: Environment seed
        
    Returns:
        str: Path to the most recent log directory
    """
    root = f'{exp_name}/logs/{env_name}/{level_steps}/{update_steps}/{storage_r}/'
    optimizer_dir = f'{root}{optimizer}/{env_seed}/'
    
    if not os.path.exists(optimizer_dir):
        raise FileNotFoundError(f"Log directory not found: {optimizer_dir}")
    
    # Find all seed directories
    seed_dirs = glob.glob(os.path.join(optimizer_dir, 'seed_*'))
    
    if not seed_dirs:
        raise FileNotFoundError(f"No seed directories found in: {optimizer_dir}")
    
    # Return the most recent one (by modification time)
    latest_dir = max(seed_dirs, key=os.path.getmtime)
    return latest_dir


def plot_lifelong_rl(exp_name="atari", env_name="breakout", seed=None, 
                     num_cycles=6, episodes_per_env=200, 
                     level_steps=30000, update_steps=50, storage_r=True,
                     optimizer="TRAC", warmstart_step=0, 
                     logdir=None, save_plot=True, show_plot=True):
    """
    Plot lifelong RL experiment results with task switching visualization
    
    Args:
        exp_name: Experiment name (e.g., "atari")
        env_name: Base environment name (e.g., "breakout")
        seed: Random seed used (if None, will find latest)
        num_cycles: Number of cycles through all environments
        episodes_per_env: Episodes per environment per cycle
        level_steps: Steps per environment
        update_steps: Replay ratio
        storage_r: Storage reset flag
        optimizer: Optimizer used ("TRAC" or "Adam")
        warmstart_step: Warmstart step
        logdir: Direct path to log directory (overrides other parameters)
        save_plot: Whether to save the plot
        show_plot: Whether to display the plot
        
    Returns:
        tuple: (figure, switch_points)
    """
    # Find log directory
    if logdir is None:
        if seed is None:
            logdir = find_latest_log_directory(exp_name, env_name, level_steps, update_steps, storage_r, optimizer, 20)  # Default env_seed=20
        else:
            # Try to find specific seed directory
            root = f'{exp_name}/logs/{env_name}/{level_steps}/{update_steps}/{storage_r}/'
            if warmstart_step:
                logdir = f'{root}{optimizer}_warmstarted/{20}/seed_{seed}_*'  # env_seed=20
            else:
                logdir = f'{root}{optimizer}/{20}/seed_{seed}_*'  # env_seed=20
            
            # Find the actual directory
            matching_dirs = glob.glob(logdir)
            if not matching_dirs:
                raise FileNotFoundError(f"No log directory found for seed {seed}")
            logdir = matching_dirs[0]
    
    print(f"Reading data from: {logdir}")
    
    # Read data
    try:
        timesteps, rewards, episode_lengths, max_rewards, min_rewards = read_lifelong_data(logdir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return None, None
    
    # Detect environment switches
    switch_points = detect_environment_switches(timesteps, level_steps)
    
    print(f"Detected {len(switch_points)} environment switches")
    print(f"Total timesteps: {timesteps[-1] if len(timesteps) > 0 else 0}")
    print(f"Total episodes: {len(rewards)}")
    
    # Create title suffix
    title_suffix = f" ({num_cycles} cycles, {episodes_per_env} episodes/env)"
    
    # Create plot
    fig = create_lifelong_plot(timesteps, rewards, episode_lengths, switch_points, 
                              num_cycles, episodes_per_env, title_suffix)
    
    # Save plot
    if save_plot:
        # Extract seed and timesteps from logdir if available
        seed_info = "unknown"
        timesteps_info = "unknown"
        
        if logdir is not None:
            import re
            # Extract seed from logdir
            seed_match = re.search(r'seed_(\d+)_', logdir)
            if seed_match:
                seed_info = seed_match.group(1)
            
            # Get actual timesteps from data
            if len(timesteps) > 0:
                timesteps_info = f"{int(timesteps[-1])}steps"
        
        plot_file = f'lifelong_rl_{env_name}_seed{seed_info}_{num_cycles}cycles_{timesteps_info}_{optimizer}.png'
        
        # Debug output
        print(f"💾 Saving plot...")
        print(f"📝 Filename: {plot_file}")
        print(f"📊 Data points: {len(timesteps)} timesteps, {len(rewards)} episodes")
        print(f"🔄 Environment switches: {len(switch_points)}")
        
        # Save the plot
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        
        # Get absolute path and file info
        abs_path = os.path.abspath(plot_file)
        file_size = os.path.getsize(plot_file) / 1024  # KB
        
        print(f"✅ Plot saved successfully!")
        print(f"📁 Full path: {abs_path}")
        print(f"📏 File size: {file_size:.1f} KB")
        print(f"🎯 Resolution: 300 DPI")
    
    # Show plot
    if show_plot:
        plt.show()
    
    return fig, switch_points


def plot_comparison(exp_name="atari", env_name="breakout", seeds=[1328, 2941], 
                   num_cycles=6, episodes_per_env=200, 
                   level_steps=30000, update_steps=50, storage_r=True,
                   optimizer="TRAC", warmstart_step=0):
    """
    Plot comparison between multiple runs of the same experiment
    
    Args:
        exp_name: Experiment name
        env_name: Base environment name
        seeds: List of seeds to compare
        num_cycles: Number of cycles through all environments
        episodes_per_env: Episodes per environment per cycle
        level_steps: Steps per environment
        update_steps: Replay ratio
        storage_r: Storage reset flag
        optimizer: Optimizer used
        warmstart_step: Warmstart step
    """
    sns.set_theme(style="darkgrid")
    plt.figure(figsize=(15, 8))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple']
    
    for i, seed in enumerate(seeds):
        try:
            logdir = find_latest_log_directory(exp_name, env_name, level_steps, update_steps, storage_r, optimizer, 20)
            timesteps, rewards, episode_lengths, max_rewards, min_rewards = read_lifelong_data(logdir)
            
            # Smooth the data
            window = min(50, len(rewards) // 10)
            if window > 1:
                smoothed_rewards = np.convolve(rewards, np.ones(window)/window, mode='valid')
                plt.plot(timesteps[window-1:], smoothed_rewards, 
                        color=colors[i % len(colors)], alpha=0.7, 
                        label=f'Seed {seed}', linewidth=2)
            else:
                plt.plot(timesteps, rewards, 
                        color=colors[i % len(colors)], alpha=0.7, 
                        label=f'Seed {seed}', linewidth=2)
        except Exception as e:
            print(f"Warning: Could not plot seed {seed}: {e}")
    
    plt.xlabel('Timesteps', fontsize=12)
    plt.ylabel('Mean Episode Reward', fontsize=12)
    plt.title(f'Lifelong RL Comparison: {len(seeds)} Runs', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save comparison plot
    seeds_str = '_'.join(map(str, seeds))
    plot_file = f'lifelong_rl_comparison_{env_name}_seeds{seeds_str}_{len(seeds)}runs_{optimizer}.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Comparison plot saved as: {plot_file}")
    plt.show()
