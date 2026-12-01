import gymnasium as gym
import numpy as np
from numpy import ndarray
from typing import List, Tuple, Dict, Optional
from scipy.stats import norm, uniform

class ContinuousBanditEnv(gym.Env):
    def __init__(self, render_mode: str = None):
        super().__init__()

        self.fixed_points: List[float] = [0.1, 0.5, 0.9]
        self.fixed_means: List[float] = [2.0, 1.6, 0.0]
        self.fixed_stds: List[float] = [0.5, 0.2, 1.0]

        self.observation_space = gym.spaces.Discrete(1)
        self.action_space = gym.spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)

    def interpolate(self, fixed_points: List[float], fixed_values: List[float], point: float) -> float:
        fixed_points_amount: int = len(fixed_points)
        output: float = 0.0
        for i in range(fixed_points_amount):
            value: float = fixed_values[i]
            for j in range(fixed_points_amount):
                if j == i:
                    continue
                value *= (point - fixed_points[j]) / (fixed_points[i] - fixed_points[j])
            output += value
        return output

    def get_obs(self) -> ndarray[float]:
        return np.array([1.0], dtype=np.float32)
    
    def get_info(self) -> Dict:
        return {}

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        obs = self.get_obs()
        info = self.get_info()
        return obs, info

    def step(self, action: ndarray[float]):
        act: float = action[0]
        mean: float = self.interpolate(self.fixed_points, self.fixed_means, act)
        std: float = self.interpolate(self.fixed_points, self.fixed_stds, act)

        reward: ndarray[float] = norm.rvs(loc=mean, scale=std, size=1)
        obs = self.get_obs()
        info = self.get_info()
        terminated: bool = True
        truncated: bool = False
        return obs, reward.item(), terminated, truncated, info




if __name__ == "__main__":
    bandit = ContinuousBanditEnv()
    vals = []
    for i in range(30):
        _, r, _, _, _ = bandit.step(np.array([0.1], dtype=np.float32))
        vals.append(r)
    vals = np.array(vals)
    print(vals)
    print(vals.mean())
    print(vals.std())