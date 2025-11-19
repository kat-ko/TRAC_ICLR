# Sequential training script - trains on environments sequentially
# Switches: breakout -> asterix -> space_invaders every 200,000 timesteps

from common.env.procgen_wrappers import *
from common.env.atari_wrappers import *
from common.logger import Logger
from common.storage import Storage
from common.policy import CategoricalPolicy
from common.model import ImpalaModel
from agents.ppo import PPO as AGENT
from common import set_global_seeds, set_global_log_levels

import os, time, argparse
import sys
from procgen import ProcgenEnv
import random
import torch
import numpy as np
import gymnasium as gym
from pathlib import Path

# Add parent directory to path for trac import
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Sequential training - trains on environments sequentially with fixed timesteps per environment')
    parser.add_argument('--exp_name',         type=str, default = 'atari', help='experiment name, either procgen or atari')
    parser.add_argument('--seed',             type=int, default = random.randint(0,9999), help='Random generator seed')
    parser.add_argument('--log_level',        type=int, default = int(5), help='[10,20,30,40]')
    parser.add_argument('--optimizer',        type=str, default = 'TRAC', help='optimizer to use (TRAC or Adam)')
    parser.add_argument('--steps_per_env',    type=int, default = int(200000), help='Number of steps per environment (default: 200,000)')
    parser.add_argument('--num_cycles',        type=int, default = int(4), help='Number of cycles through all environments (default: 4)')
    parser.add_argument('--replay_ratio',     type=int, default = int(1000), help='Number of steps per update')
    parser.add_argument('--storage_r',        type=int, default = int(1), help='s1 or s2')
    parser.add_argument('--warmstart_step',   type=int, default = int(0), help='warmstart step')
    args = parser.parse_args()
    
    exp_name = args.exp_name
    seed = args.seed
    log_level = args.log_level
    optimizer = args.optimizer
    steps_per_env = args.steps_per_env
    num_cycles = args.num_cycles
    update_steps = args.replay_ratio
    storage_r = True if args.storage_r == 1 else 0
    warmstart_step = args.warmstart_step
    
    set_global_seeds(seed)
    set_global_log_levels(log_level)

    # Define environment sequence: breakout -> asterix -> space_invaders
    env_sequence = [
        ('breakout', 'MinAtar/Breakout-v1'),
        ('asterix', 'MinAtar/Asterix-v1'),
        ('space_invaders', 'MinAtar/SpaceInvaders-v1')
    ]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*70)
    print(f"Sequential Training Configuration")
    print("="*70)
    print(f"Environment Sequence: {' -> '.join([e[0] for e in env_sequence])}")
    print(f"Number of Cycles: {num_cycles}")
    print(f"Steps per Environment: {steps_per_env:,}")
    print(f"Total Steps: {steps_per_env * len(env_sequence) * num_cycles:,}")
    print(f"Seed: {seed}")
    print(f"Optimizer: {optimizer}")
    if warmstart_step > 0:
        print(f"Warmstart: Adam for {warmstart_step:,} steps, then switch to {optimizer}")
    else:
        print(f"Warmstart: Disabled (using {optimizer} from start)")
    print(f"Device: {device}")
    print("="*70)
    torch.set_num_threads(1)
    
    # Create first environment to get observation shape
    first_env_name = env_sequence[0][1]
    env = gym.make(first_env_name, render_mode="rgb_array")
    from common.env.minatar_wrappers import wrap_minatar
    env = wrap_minatar(env, first_env_name)
    obs, _ = env.reset()
    
    observation_shape = obs.shape
    in_channels = observation_shape[0]
    action_space = env.action_space

    # Setup logging directory
    root = f'{exp_name}/logs/sequential/'
    if warmstart_step > 0:
        logdir = f'{root}{optimizer}_warmstarted/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
    else:
        logdir = f'{root}{optimizer}/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
    Path(logdir).mkdir(parents=True, exist_ok=True)
    optimizer_log_file_path = os.path.join(logdir, f"sinit_{seed}.txt")
    
    logger = Logger(1, logdir)
    
    # Create model and policy
    if exp_name == 'procgen':
        model = ImpalaModel(in_channels=in_channels)
    elif exp_name == 'atari':
        # For MinAtar environments with padding: standardized to (6, 10, 10)
        # Flattened features after conv layers: 32*2*2=128
        model = ImpalaModel(in_channels=6, in_features=128)
    
    # For MinAtar with action masking: standardized to 6 actions
    action_size = 6 if exp_name == 'atari' else action_space.n
    policy = CategoricalPolicy(model, action_size)
    policy.to(device)

    hidden_state_dim = model.output_dim
    storage = Storage(observation_shape, hidden_state_dim, update_steps, 1, device)
    
    # Create agent with first environment (will be replaced in loop)
    agent = AGENT(env, policy, logger, storage, device, 1, update_steps)
    
    print('\nSTART SEQUENTIAL TRAINING...')
    print(f'Log directory: {logdir}\n')
    
    # Initialize optimizer
    if optimizer == "TRAC" and warmstart_step == 0:
        # Start with TRAC immediately if no warmstart
        from trac import start_trac
        agent.optimizer = start_trac(log_file=optimizer_log_file_path, Base=torch.optim.Adam)(
            agent.policy.parameters(), lr=agent.learning_rate)
        print(f"Initialized with TRAC optimizer from the start")
    else:
        # Start with Adam (will switch to TRAC at warmstart_step if warmstart is enabled)
        agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=agent.learning_rate, eps=1e-5)
        if warmstart_step > 0:
            print(f"Initialized with Adam optimizer (will switch to {optimizer} at step {warmstart_step:,})")
        else:
            print(f"Initialized with {optimizer} optimizer")
    
    steps_per_optimization = agent.n_steps
    expand = True if exp_name == "atari" else False
    
    global_step = 0
    env_episode_counts = {}  # Track episodes per environment (cumulative across all cycles)
    cycle_episode_counts = []  # Track episodes per cycle
    
    # Sequential training loop - cycle through environments multiple times
    for cycle in range(num_cycles):
        print("\n" + "="*70)
        print(f"STARTING CYCLE {cycle + 1}/{num_cycles}")
        print("="*70)
        
        cycle_episodes_start = logger.num_episodes
        
        # Loop through each environment in the sequence
        for env_idx, (env_key, env_full_name) in enumerate(env_sequence):
            print("\n" + "="*70)
            print(f"CYCLE {cycle + 1}/{num_cycles} - ENVIRONMENT {env_idx + 1}/{len(env_sequence)}: {env_key.upper()}")
            print("="*70)
        
            # Close previous environment
            if cycle > 0 or env_idx > 0:
                env.close()
            
            # Create new environment
            env = gym.make(env_full_name, render_mode="rgb_array")
            env = wrap_minatar(env, env_full_name)
            agent.env = env  # Update agent's environment
            
            # Reset for new environment
            hidden_state = np.zeros((agent.n_envs, storage.hidden_state_size))
            done = np.zeros(agent.n_envs)
            truncated = False
            obs, _ = env.reset()
            if expand:
                obs = np.expand_dims(obs, axis=0)
            
            # Track episodes for this environment
            episodes_at_env_start = logger.num_episodes
            batch_count = 0
            episodes_at_last_report = episodes_at_env_start
            env_steps = 0
            
            # Train on this environment for steps_per_env steps
            while env_steps < steps_per_env:
                # Check if we need to switch optimizer (warmstart)
                if warmstart_step > 0 and global_step == warmstart_step:
                    if optimizer == "TRAC":
                        from trac import start_trac
                        agent.optimizer = start_trac(log_file=optimizer_log_file_path, Base=torch.optim.Adam)(
                            agent.policy.parameters(), lr=agent.learning_rate)
                        print(f"\n{'='*70}")
                        print(f"WARMSTART: Switched to TRAC optimizer at step {global_step:,}")
                        print(f"{'='*70}\n")
                    else:
                        agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=agent.learning_rate, eps=1e-5)
                        print(f"\n{'='*70}")
                        print(f"WARMSTART: Switched to {optimizer} optimizer at step {global_step:,}")
                        print(f"{'='*70}\n")
                
                # Reset environment if needed (at start of batch)
                if env_steps == 0 or done or truncated:
                    obs, _ = env.reset()
                    if expand:
                        obs = np.expand_dims(obs, axis=0)
                
                agent.policy.eval()
                
                # Collect batch of steps
                for _ in range(steps_per_optimization):
                    if env_steps >= steps_per_env:
                        break
                        
                    act, log_prob_act, value, next_hidden_state = agent.predict(obs, hidden_state, done)
                    
                    if expand:
                        next_obs, rew, done, truncated, info = env.step(act[0])
                        storage.store(obs, hidden_state, act, np.array([rew]), np.array([done]), 
                                     np.array([info]), log_prob_act, value)
                        obs = np.expand_dims(next_obs, axis=0)
                    else:
                        next_obs, rew, done, info = env.step(act)
                        storage.store(obs, hidden_state, act, rew, done, info, log_prob_act, value)
                        obs = next_obs
                    
                    hidden_state = next_hidden_state
                    env_steps += 1
                    global_step += 1
                    
                    if done or truncated:
                        obs, _ = env.reset()
                        if expand:
                            obs = np.expand_dims(obs, axis=0)
                
                if env_steps >= steps_per_env:
                    break
                
                # Optimize
                _, _, last_val, hidden_state = agent.predict(obs, hidden_state, done)
                storage.store_last(obs, hidden_state, last_val)
                storage.compute_estimates(agent.gamma, agent.lmbda, agent.use_gae, agent.normalize_adv)
                summary = agent.optimize()
                
                agent.t += steps_per_optimization * agent.n_envs
                rew_batch, done_batch = storage.fetch_log_data()
                episodes_before = logger.num_episodes
                logger.feed(rew_batch, done_batch)
                episodes_after = logger.num_episodes
                episodes_in_batch = episodes_after - episodes_before
                logger.write_summary(summary)
                logger.dump()
                
                if storage_r:
                    storage.reset()
                
                batch_count += 1
                total_episodes = logger.num_episodes
                episodes_in_env = total_episodes - episodes_at_env_start
                
                # Show episode summary every 10 batches
                if batch_count % 10 == 0:
                    episodes_since_last = total_episodes - episodes_at_last_report
                    avg_episode_length = env_steps / episodes_in_env if episodes_in_env > 0 else 0
                    print(f"[Cycle {cycle + 1} - {env_key} - Batch {batch_count}] Steps: {env_steps:,}/{steps_per_env:,} | "
                          f"Episodes in {env_key}: {episodes_in_env:,} (+{episodes_since_last} since last) | "
                          f"Episodes in batch: {episodes_in_batch} | "
                          f"Avg length: {avg_episode_length:.1f} steps")
                    episodes_at_last_report = total_episodes
                
                # Progress update for this environment
                if env_steps % (steps_per_env // 10) == 0 or env_steps % 50000 == 0:
                    progress = (env_steps / steps_per_env) * 100
                    avg_episode_length = env_steps / episodes_in_env if episodes_in_env > 0 else 0
                    print(f"\n[Cycle {cycle + 1} - {env_key.upper()}] Progress: {env_steps:,}/{steps_per_env:,} steps ({progress:.1f}%)")
                    print(f"  Episodes in {env_key}: {episodes_in_env:,} | "
                          f"Episodes in last batch: {episodes_in_batch} | "
                          f"Avg episode length: {avg_episode_length:.1f} steps")
                    print(f"  Global steps: {global_step:,}\n")
            
            # Store episode count for this environment (cumulative across cycles)
            episodes_in_env = logger.num_episodes - episodes_at_env_start
            if env_key not in env_episode_counts:
                env_episode_counts[env_key] = 0
            env_episode_counts[env_key] += episodes_in_env
            
            print(f"\n{'='*70}")
            print(f"CYCLE {cycle + 1} - COMPLETED {env_key.upper()}")
            print(f"  Steps: {env_steps:,}/{steps_per_env:,}")
            print(f"  Episodes in this {env_key} instance: {episodes_in_env:,}")
            print(f"  Average episode length: {env_steps / episodes_in_env:.1f} steps" if episodes_in_env > 0 else "  No episodes completed")
            print(f"{'='*70}")
            
            if not storage_r:
                storage.reset()
        
        # Track episodes for this cycle
        cycle_episodes = logger.num_episodes - cycle_episodes_start
        cycle_episode_counts.append(cycle_episodes)
        
        print(f"\n{'='*70}")
        print(f"CYCLE {cycle + 1}/{num_cycles} COMPLETED")
        print(f"  Total episodes in cycle: {cycle_episodes:,}")
        print(f"{'='*70}")
    
    env.close()
    
    total_episodes = logger.num_episodes
    total_steps = global_step
    
    print("\n" + "="*70)
    print("SEQUENTIAL TRAINING COMPLETED!")
    print("="*70)
    print(f"Total cycles: {num_cycles}")
    print(f"Total steps: {total_steps:,}")
    print(f"Total episodes: {total_episodes:,}")
    print(f"\nEpisode counts per cycle:")
    for cycle_idx, count in enumerate(cycle_episode_counts):
        print(f"  Cycle {cycle_idx + 1}: {count:,} episodes")
    print(f"\nEpisode counts per environment (cumulative across all cycles):")
    for env_key, count in env_episode_counts.items():
        print(f"  {env_key}: {count:,} episodes")
    print(f"\nLog directory: {logdir}")
    print("="*70)
    
    # Optional: Generate a plot
    try:
        import matplotlib.pyplot as plt
        import pandas as pd
        
        log_file = os.path.join(logdir, 'log.csv')
        if os.path.exists(log_file):
            data = pd.read_csv(log_file)
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
            
            # Plot rewards with environment switches
            ax1.plot(data['timesteps'], data['mean_episode_rewards'], label='Mean Reward', linewidth=2)
            ax1.fill_between(data['timesteps'], 
                           data['min_episode_rewards'], 
                           data['max_episode_rewards'], 
                           alpha=0.3, label='Reward Range')
            
            # Add vertical lines for environment switches (all cycles)
            for cycle in range(num_cycles):
                for i in range(1, len(env_sequence)):
                    switch_step = cycle * len(env_sequence) * steps_per_env + i * steps_per_env
                    if switch_step <= total_steps:
                        ax1.axvline(x=switch_step, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
                        if cycle == 0:  # Only label first cycle to avoid clutter
                            ax1.text(switch_step, ax1.get_ylim()[1] * 0.9, 
                                    f'{env_sequence[i][0]}', 
                                    rotation=90, verticalalignment='top', fontsize=8)
                # Add cycle markers
                cycle_start = cycle * len(env_sequence) * steps_per_env
                if cycle > 0 and cycle_start <= total_steps:
                    ax1.axvline(x=cycle_start, color='blue', linestyle='-', linewidth=2, alpha=0.7)
                    ax1.text(cycle_start, ax1.get_ylim()[1] * 0.95, 
                            f'Cycle {cycle + 1}', 
                            rotation=90, verticalalignment='top', fontsize=9, color='blue', weight='bold')
            
            ax1.set_xlabel('Timesteps')
            ax1.set_ylabel('Episode Reward')
            title = f'Sequential Training ({num_cycles} cycles): '
            title += ' -> '.join([e[0] for e in env_sequence]) + f' (Seed {seed})'
            ax1.set_title(title)
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot episode lengths
            ax2.plot(data['timesteps'], data['mean_episode_len'], label='Mean Length', linewidth=2, color='orange')
            ax2.fill_between(data['timesteps'], 
                           data['min_episode_len'], 
                           data['max_episode_len'], 
                           alpha=0.3, label='Length Range', color='orange')
            
            # Add vertical lines for environment switches (all cycles)
            for cycle in range(num_cycles):
                for i in range(1, len(env_sequence)):
                    switch_step = cycle * len(env_sequence) * steps_per_env + i * steps_per_env
                    if switch_step <= total_steps:
                        ax2.axvline(x=switch_step, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
                # Add cycle markers
                cycle_start = cycle * len(env_sequence) * steps_per_env
                if cycle > 0 and cycle_start <= total_steps:
                    ax2.axvline(x=cycle_start, color='blue', linestyle='-', linewidth=2, alpha=0.7)
            
            ax2.set_xlabel('Timesteps')
            ax2.set_ylabel('Episode Length')
            ax2.set_title('Episode Length Over Time')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            plot_filename = f'sequential_{num_cycles}cycles_{steps_per_env}steps_seed{seed}_{optimizer}.png'
            plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
            print(f"\nPlot saved: {plot_filename}")
            plt.close()
            
    except Exception as e:
        print(f"Could not generate plot: {e}")

