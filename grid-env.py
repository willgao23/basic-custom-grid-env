from typing import Optional
import gymnasium as gym
from gymnasium import spaces, utils
from gymnasium.envs.toy_text.utils import categorical_sample
import numpy as np
import pprint

NORTH, EAST, SOUTH, WEST = 0, 1, 2, 3


def get_next_state(s, a, nS):
    """
    Helper function that returns the next state in a 2D grid based on the current state and action
    """
    next_s = s
    row_amt = np.sqrt(nS)
    if a == NORTH:
        next_s = np.clip(int(s - row_amt), 0, nS - 1)
    elif a == SOUTH:
        next_s = np.clip(int(s + row_amt), 0, nS - 1)
    elif a == WEST:
        next_s = np.clip(s - 1, 0, nS - 1)
    else:
        next_s = np.clip(s + 1, 0, nS - 1)
    return next_s


def get_reward(next_state, nS):
    return 1.0 if next_state == nS - 1 else 0


def is_terminal(next_state, nS):
    return next_state == nS - 1


class GridEnv(gym.Env):
    def __init__(self, size=4):
        self.shape = (size, size)
        self.start_state_index = 0
        self.nS = nS = np.prod(self.shape)
        self.nA = nA = 4

        self.P = {}
        for s in range(nS):
            self.P[s] = {}
            for a in range(nA):
                next_state = get_next_state(s, a, nS)
                reward = get_reward(next_state, nS)
                terminal = is_terminal(next_state, nS)
                self.P[s][a] = [(1.0, next_state, reward, terminal)]

        self.action_space = spaces.Discrete(nA)
        self.observation_space = spaces.Discrete(nS)

    def step(self, action):
        if np.isnan(action):
            return self.s, 0.0, True, True, {"success": False}

        action = round(action)

        if not self.action_space.contains(action):
            return self.s, 0.0, True, True, {}

        p, s, r, terminated = self.P[self.s][action][0]
        self.s = s
        info = {}
        if terminated and (self.s in [0, self.nS - 1]):
            info["success"] = True
        else:
            info["success"] = False

        return int(s), r, terminated, False, info

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super.reset(seed=seed)
        self.s = 0
        return


if __name__ == "__main__":
    print("Testing Basic Grid Env")
    env = GridEnv()
    pprint.pprint(env.P)
