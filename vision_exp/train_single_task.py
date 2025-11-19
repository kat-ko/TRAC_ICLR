# Single-task training script - trains on one environment until convergence
# No environment switching, just continuous training on a single task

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
    parser = argparse.ArgumentParser(description='Single-task training - train on one environment until convergence')
    parser.add_argument('--exp_name',         type=str, default = 'atari', help='experiment name, either procgen or atari')
    parser.add_argument('--env_name',         type=str, default = 'breakout', help='Environment: breakout, asterix, or space_invaders')
    parser.add_argument('--seed',             type=int, default = random.randint(0,9999), help='Random generator seed')
    parser.add_argument('--log_level',        type=int, default = int(5), help='[10,20,30,40]')
    parser.add_argument('--optimizer',        type=str, default = 'TRAC', help='optimizer to use (TRAC or Adam)')
    parser.add_argument('--total_steps',      type=int, default = int(1000000), help='Total number of training steps (default: 1M)')
    parser.add_argument('--replay_ratio',     type=int, default = int(1000), help='Number of steps per update')
    parser.add_argument('--storage_r',        type=int, default = int(1), help='s1 or s2')
    parser.add_argument('--warmstart_step',   type=int, default = int(0), help='warmstart step')
    args = parser.parse_args()
    
    exp_name = args.exp_name
    env_name = args.env_name
    seed = args.seed
    log_level = args.log_level
    optimizer = args.optimizer
    total_steps = args.total_steps
    update_steps = args.replay_ratio
    storage_r = True if args.storage_r == 1 else 0
    warmstart_step = args.warmstart_step
    
    set_global_seeds(seed)
    set_global_log_levels(log_level)

    # Define environment mappings
    env_set = {
        'breakout': 'MinAtar/Breakout-v1',
        'asterix': 'MinAtar/Asterix-v1',
        'space_invaders': 'MinAtar/SpaceInvaders-v1'
    }
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("="*60)
    print(f"Single-Task Training Configuration")
    print("="*60)
    print(f"Environment: {env_name}")
    print(f"Seed: {seed}")
    print(f"Optimizer: {optimizer}")
    print(f"Total Steps: {total_steps:,}")
    print(f"Device: {device}")
    print("="*60)
    torch.set_num_threads(1)
    
    # Create environment
    if exp_name == 'procgen':
        env = ProcgenEnv(num_envs=1,
                        env_name=env_name,
                        start_level=0,
                        num_levels=1,
                        distribution_mode='hard')
        env = VecExtractDictObs(env, "rgb")
        env = VecNormalize(env, ob=False)
        env = TransposeFrame(env)
        env = ScaledFloatFrame(env)
    else:
        if env_name not in env_set:
            raise ValueError(f"Environment '{env_name}' not found. Available: {list(env_set.keys())}")
        
        env_full_name = env_set[env_name]
        env = gym.make(env_full_name, render_mode="rgb_array")
        # Apply MinAtar wrappers for standardization
        from common.env.minatar_wrappers import wrap_minatar
        env = wrap_minatar(env, env_full_name)
        obs, _ = env.reset()
        
    observation_space = env.observation_space
    observation_shape = observation_space.shape
    if exp_name == "atari":
        observation_shape = obs.shape
    in_channels = observation_shape[0]
    action_space = env.action_space

    # Setup logging directory
    root = f'{exp_name}/logs/single_task/{env_name}/'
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
    
    agent = AGENT(env, policy, logger, storage, device, 1, update_steps)
    
    print('\nSTART TRAINING...')
    print(f'Training on {env_name} for {total_steps:,} steps')
    print(f'Log directory: {logdir}\n')
    
    # Single-task training - no environment switching
    steps_per_optimization = agent.n_steps
    hidden_state = np.zeros((agent.n_envs, storage.hidden_state_size))
    done = np.zeros(agent.n_envs)
    expand = True if exp_name == "atari" else False
    
    # Initialize optimizer
    agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=agent.learning_rate, eps=1e-5)
    
    global_step = 0
    truncated = False
    episodes_at_last_report = 0
    batch_count = 0
    obs, _ = env.reset()
    if expand:
        obs = np.expand_dims(obs, axis=0)
    
    # Training loop - single environment, no switching
    while global_step < total_steps:
        # Check if we need to switch optimizer (warmstart)
        if global_step == warmstart_step:
            if optimizer == "TRAC":
                from trac import start_trac
                agent.optimizer = start_trac(log_file=optimizer_log_file_path, Base=torch.optim.Adam)(
                    agent.policy.parameters(), lr=agent.learning_rate)
                print(f"Switched to TRAC optimizer at step {global_step}")
            else:
                agent.optimizer = torch.optim.Adam(agent.policy.parameters(), lr=agent.learning_rate, eps=1e-5)
        
        # Reset environment if needed (at start of batch)
        if global_step == 0 or done or truncated:
            obs, _ = env.reset()
            if expand:
                obs = np.expand_dims(obs, axis=0)
        
        agent.policy.eval()
        
        # Collect batch of steps
        for _ in range(steps_per_optimization):
            if global_step >= total_steps:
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
            global_step += 1
            
            if done or truncated:
                obs, _ = env.reset()
                if expand:
                    obs = np.expand_dims(obs, axis=0)
        
        if global_step >= total_steps:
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
        
        # Show episode summary every 10 batches
        if batch_count % 10 == 0:
            episodes_since_last = total_episodes - episodes_at_last_report
            avg_episode_length = global_step / total_episodes if total_episodes > 0 else 0
            print(f"[Batch {batch_count}] Steps: {global_step:,} | "
                  f"Total Episodes: {total_episodes:,} (+{episodes_since_last} since last report) | "
                  f"Episodes in batch: {episodes_in_batch} | "
                  f"Avg length: {avg_episode_length:.1f} steps")
            episodes_at_last_report = total_episodes
        
        # Major progress update with episode information
        if global_step % (total_steps // 10) == 0 or global_step % 50000 == 0:
            progress = (global_step / total_steps) * 100
            avg_episode_length = global_step / total_episodes if total_episodes > 0 else 0
            print(f"\n{'='*70}")
            print(f"Progress: {global_step:,}/{total_steps:,} steps ({progress:.1f}%)")
            print(f"Total Episodes: {total_episodes:,} | "
                  f"Episodes in last batch: {episodes_in_batch} | "
                  f"Avg episode length: {avg_episode_length:.1f} steps")
            print(f"{'='*70}\n")
    
    if not storage_r:
        storage.reset()
    
    env.close()
    
    total_episodes = logger.num_episodes
    avg_episode_length = global_step / total_episodes if total_episodes > 0 else 0
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print(f"Total steps: {global_step:,}")
    print(f"Total episodes: {total_episodes:,}")
    print(f"Average episode length: {avg_episode_length:.1f} steps")
    print(f"Log directory: {logdir}")
    print("="*60)
    
    # Optional: Generate a simple plot
    try:
        from common.plotting import read_lifelong_data
        import matplotlib.pyplot as plt
        import pandas as pd
        
        log_file = os.path.join(logdir, 'log.csv')
        if os.path.exists(log_file):
            data = pd.read_csv(log_file)
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            # Plot rewards
            ax1.plot(data['timesteps'], data['mean_episode_rewards'], label='Mean Reward', linewidth=2)
            ax1.fill_between(data['timesteps'], 
                           data['min_episode_rewards'], 
                           data['max_episode_rewards'], 
                           alpha=0.3, label='Reward Range')
            ax1.set_xlabel('Timesteps')
            ax1.set_ylabel('Episode Reward')
            ax1.set_title(f'Single-Task Training: {env_name.capitalize()} (Seed {seed})')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Plot episode lengths
            ax2.plot(data['timesteps'], data['mean_episode_len'], label='Mean Length', linewidth=2, color='orange')
            ax2.fill_between(data['timesteps'], 
                           data['min_episode_len'], 
                           data['max_episode_len'], 
                           alpha=0.3, label='Length Range', color='orange')
            ax2.set_xlabel('Timesteps')
            ax2.set_ylabel('Episode Length')
            ax2.set_title('Episode Length Over Time')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            plot_filename = f'single_task_{env_name}_seed{seed}_{total_steps}episodes_{optimizer}.png'
            plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
            print(f"Plot saved: {plot_filename}")
            plt.close()
            
    except Exception as e:
        print(f"Could not generate plot: {e}")

