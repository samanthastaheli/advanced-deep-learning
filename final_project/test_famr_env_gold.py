import time
import numpy as np
from gymnasium.utils.env_checker import check_env
from farm_env import FarmEnv, CROPS

env = FarmEnv()
env.reset(seed=0)
env.step(4)  # till
env.step(5)  # plant radish

for _ in range(4):
    env.step(7)  # water
    env.step(9)  # sleep

_, _, _, _, info = env.step(8)  # harvest
print(info["gold"])  # should be 112