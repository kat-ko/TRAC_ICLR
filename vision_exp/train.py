# Adapted from https://github.com/joonleesky/train-procgen-pytorch

from common.env.procgen_wrappers import *
from common.env.atari_wrappers import *
from common.logger import Logger
from common.storage import Storage
from common.policy import CategoricalPolicy
from common.model import ImpalaModel
from agents.ppo import PPO as AGENT
from common import set_global_seeds, set_global_log_levels

import os, time, argparse
from procgen import ProcgenEnv
import random
import torch
import numpy as np
import gymnasium as gym
from pathlib import Path

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_name',         type=str, default = 'procgen', help='experiment name, either procgen or atari')
    parser.add_argument('--env_name',         type=str, default = 'starpilot', help='environment ID')
    parser.add_argument('--seed',             type=int, default = random.randint(0,9999), help='Random generator seed')
    parser.add_argument('--log_level',        type=int, default = int(5), help='[10,20,30,40]')
    parser.add_argument('--optimizer',        type=str, default = 'TRAC', help='optimizer to use')
    parser.add_argument('--env_seed',         type=int, default = int(20), help='Environment')
    parser.add_argument('--level_steps',      type=int, default = int(2000000), help='Number of steps per task')
    parser.add_argument('--replay_ratio',     type=int, default = int(1000), help='Number of steps per update')
    parser.add_argument('--max_levels',       type=int, default = int(45), help='Number of distribution shifts')
    parser.add_argument('--storage_r',        type=int, default = int(1), help='s1 or s2')
    parser.add_argument('--warmstart_step',  type=int, default = int(0), help='warmstart step')
    parser.add_argument('--num_cycles',       type=int, default = int(6), help='Number of cycles through all environments')
    parser.add_argument('--episodes_per_env', type=int, default = int(200), help='Number of episodes per environment per cycle')
    args = parser.parse_args()
    
    exp_name = args.exp_name
    env_name = args.env_name
    start_level = args.env_seed
    num_levels = args.max_levels
    seed = args.seed
    log_level = args.log_level
    optimizer = args.optimizer
    env_seed = args.env_seed
    level_steps = args.level_steps
    update_steps = args.replay_ratio
    max_levels = args.max_levels
    num_cycles = args.num_cycles
    episodes_per_env = args.episodes_per_env
    num_timesteps = level_steps * max_levels
    storage_r = True if args.storage_r == 1 else 0
    warmstart_step = args.warmstart_step
    set_global_seeds(seed)
    set_global_log_levels(log_level)

    # define for atari key: ["Breakout", "Asterix", "SpaceInvaders"] 
    # Using padding/masking approach: standardize to (6, 10, 10) input and 6 actions output
    env_set = {
        'breakout': ['MinAtar/Breakout-v1'],
        'asterix': ['MinAtar/Asterix-v1'],
        'space_invaders': ['MinAtar/SpaceInvaders-v1']
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("using device: " + str(device))
    torch.set_num_threads(1)
    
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
            raise ValueError(f"Environment '{env_name}' not found in env_set. Available: {list(env_set.keys())}")
        # For lifelong learning, we'll create the first environment to get the observation shape
        first_env_name = list(env_set.values())[0][0]
        env = gym.make(first_env_name, render_mode="rgb_array")
        # Apply MinAtar wrappers for standardization
        from common.env.minatar_wrappers import wrap_minatar
        env = wrap_minatar(env, first_env_name)
        obs, _ = env.reset()
        # obs is already in (6, 10, 10) format from wrapper
        
    observation_space = env.observation_space
    observation_shape = observation_space.shape
    if exp_name == "atari":
        observation_shape = obs.shape
    in_channels = observation_shape[0]
    action_space = env.action_space

    root = f'{args.exp_name}/logs/{args.env_name}/{level_steps}/{update_steps}/{storage_r}/'
    if warmstart_step:
        logdir = f'{root}{optimizer}_warmstarted/{env_seed}/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
    else:
        logdir = f'{root}{optimizer}/{env_seed}/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
    Path(logdir).mkdir(parents=True, exist_ok=True)
    optimizer_log_file_path = os.path.join(logdir, f"sinit_{seed}.txt")
    logger = Logger(1, logdir)
    if args.exp_name == 'procgen':
        model = ImpalaModel(in_channels=in_channels)
    elif args.exp_name == 'atari':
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
    if exp_name == 'procgen':
        env_generator = AGENT.environment_generator_procgen(env_name, max_levels, seed=env_seed)
    else:
        # For lifelong learning: use all three MinAtar environments with cycling
        all_env_names = [env_set[key][0] for key in env_set.keys()]
        if num_cycles > 1:
            # Use cycling generator for multiple cycles
            env_generator = AGENT.environment_generator_atari_cycling(all_env_names, num_cycles)
            # Calculate steps per environment based on episodes
            # Based on test observations: MinAtar episodes are typically 100-200 steps
            avg_episode_length = 150  # Adjusted based on actual observations
            level_steps = episodes_per_env * avg_episode_length
            print(f"Cycling mode: {num_cycles} cycles, {episodes_per_env} episodes per env, ~{level_steps} steps per env")
        else:
            # Use regular generator for single pass
            env_generator = AGENT.environment_generator_atari(all_env_names)

    print('START TRAINING with ' + str(optimizer) + '...')
    agent.train_seq(env_generator, optimizer_log_file_path=optimizer_log_file_path, exp_name=exp_name,total_steps_per_level=level_steps, optimizer=optimizer, storage_r=storage_r, warmstart=warmstart_step)
    
    # Automatic plotting after training completion
    if exp_name == 'atari':
        print('\n' + '='*60)
        print('🎨 GENERATING AUTOMATIC PLOT')
        print('='*60)
        try:
            from common.plotting import plot_lifelong_rl
            import time
            import glob
            
            # Get the actual log directory that was created
            if warmstart_step:
                actual_logdir = f'{root}{optimizer}_warmstarted/{env_seed}/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
            else:
                actual_logdir = f'{root}{optimizer}/{env_seed}/seed_{seed}_{time.strftime("%d-%m-%Y_%H-%M-%S")}'
            
            # Find the most recent log directory (in case of timing issues)
            pattern = f'{root}{optimizer}/{env_seed}/seed_{seed}_*'
            matching_dirs = glob.glob(pattern)
            if matching_dirs:
                actual_logdir = max(matching_dirs, key=os.path.getmtime)
                print(f'📁 Using log directory: {actual_logdir}')
            else:
                print(f'⚠️  No matching directories found for pattern: {pattern}')
                print(f'📁 Using constructed path: {actual_logdir}')
            
            # Check if log directory exists
            if not os.path.exists(actual_logdir):
                print(f'❌ Log directory does not exist: {actual_logdir}')
                print('Available directories:')
                parent_dir = os.path.dirname(actual_logdir)
                if os.path.exists(parent_dir):
                    for item in os.listdir(parent_dir):
                        print(f'  - {item}')
                print('💡 Skipping plot generation due to missing log directory')
            else:
                # Check if log.csv exists
                log_file = os.path.join(actual_logdir, 'log.csv')
                if not os.path.exists(log_file):
                    print(f'❌ Log file does not exist: {log_file}')
                    print('💡 Skipping plot generation due to missing log file')
                else:
                    print(f'📊 Log file found: {log_file}')
                    if num_cycles > 1:
                        print(f'🔧 Plot parameters: {num_cycles} cycles, {episodes_per_env} episodes/env')
                    else:
                        print(f'🔧 Plot parameters: Single pass through environments')
                    
                    # Generate plot
                    print('🎨 Generating plot...')
                    fig, switch_points = plot_lifelong_rl(
                        logdir=actual_logdir,
                        num_cycles=num_cycles,
                        episodes_per_env=episodes_per_env,
                        show_plot=False,  # Don't show plot in terminal
                        save_plot=True
                    )
                    
                    if fig is not None:
                        print(f'✅ Plot generated successfully!')
                        print(f'🔄 Environment switches detected: {len(switch_points)}')
                        
                        # Find the generated plot file
                        import glob
                        plot_pattern = f'lifelong_rl_breakout_seed{seed}_*_{optimizer}.png'
                        plot_files = glob.glob(plot_pattern)
                        if plot_files:
                            plot_file = max(plot_files, key=os.path.getmtime)  # Get most recent
                            abs_path = os.path.abspath(plot_file)
                            print(f'📁 Plot saved to: {abs_path}')
                            print(f'📏 File size: {os.path.getsize(plot_file) / 1024:.1f} KB')
                        else:
                            print('⚠️  Plot file not found in expected location')
                    else:
                        print('❌ Failed to generate plot')
                
        except Exception as e:
            print(f'❌ Error generating automatic plot: {e}')
            import traceback
            traceback.print_exc()
            print('💡 You can generate plots manually using the plotting module')
        
        print('='*60)
    