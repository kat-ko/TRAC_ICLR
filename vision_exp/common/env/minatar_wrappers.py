import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch

class MinAtarPaddingWrapper(gym.ObservationWrapper):
    """
    Wrapper for MinAtar environments that standardizes observation space to (6, 10, 10).
    Pads channels to 6 if needed.
    """
    def __init__(self, env):
        super().__init__(env)
        # Standardize to 6 channels, 10x10
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(6, 10, 10), dtype=np.float32
        )
        
    def observation(self, obs):
        # obs shape: (10, 10, channels)
        # Convert to (channels, 10, 10)
        if len(obs.shape) == 3:
            obs = np.transpose(obs, (2, 0, 1))
        
        # Pad channels to 6 if needed
        if obs.shape[0] < 6:
            padding = np.zeros((6 - obs.shape[0], 10, 10), dtype=obs.dtype)
            obs = np.concatenate([obs, padding], axis=0)
        
        return obs.astype(np.float32)

class MinAtarActionMaskingWrapper(gym.ActionWrapper):
    """
    Wrapper for MinAtar environments that standardizes action space to 6 actions.
    Masks invalid actions based on the specific game.
    """
    def __init__(self, env, game_name):
        super().__init__(env)
        
        # Standardize to 6 actions
        self.action_space = spaces.Discrete(6)
        
        # Define action masks for each game
        self.action_masks = {
            'Breakout': [True, True, False, False, False, False],  # left, right, no-op, fire, up, down
            'Asterix': [True, True, True, True, True, False],      # left, right, up, down, fire, no-op
            'SpaceInvaders': [True, True, True, False, False, False]  # left, right, fire, no-op, up, down
        }
        
        # Extract game name from environment name
        if 'Breakout' in game_name:
            self.game_type = 'Breakout'
        elif 'Asterix' in game_name:
            self.game_type = 'Asterix'
        elif 'SpaceInvaders' in game_name:
            self.game_type = 'SpaceInvaders'
        else:
            self.game_type = 'Breakout'  # default
            
        self.valid_actions = self.action_masks[self.game_type]
        
    def action(self, action):
        # Map standardized action to original action space
        if self.game_type == 'Breakout':
            # Breakout: action_set=[0, 1, 3] -> 0=no-op, 1=left, 3=right
            # Map to indices: 0->1, 1->2 (which corresponds to action 3)
            action_map = {0: 1, 1: 2, 2: 0, 3: 0, 4: 0, 5: 0}
        elif self.game_type == 'Asterix':
            # Asterix: action_set=[0, 1, 2, 3, 4] -> 0=no-op, 1=left, 2=right, 3=up, 4=down
            # Map to indices: 0->1, 1->2, 2->3, 3->4, 4->0
            action_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 0, 5: 0}
        elif self.game_type == 'SpaceInvaders':
            # SpaceInvaders: action_set=[0, 1, 3, 5] -> 0=no-op, 1=left, 3=right, 5=fire
            # Map to indices: 0->1, 1->2 (which corresponds to action 3), 2->3 (which corresponds to action 5)
            action_map = {0: 1, 1: 2, 2: 3, 3: 0, 4: 0, 5: 0}
        else:
            action_map = {i: 0 for i in range(6)}  # default to no-op
            
        # Only return valid actions
        if self.valid_actions[action]:
            return action_map[action]
        else:
            return 0  # no-op for invalid actions
    
    def get_action_mask(self):
        """Return boolean mask for valid actions"""
        return np.array(self.valid_actions, dtype=bool)

def wrap_minatar(env, game_name):
    """Apply all MinAtar wrappers for standardization"""
    env = MinAtarPaddingWrapper(env)
    env = MinAtarActionMaskingWrapper(env, game_name)
    return env
