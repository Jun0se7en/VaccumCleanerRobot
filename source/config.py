# config_map.py
from __future__ import annotations
import argparse
import random
from dataclasses import dataclass, field, asdict
from typing import Iterable, Optional, Set, Dict, Any, Tuple, List
import json
import os
from .env import Pos

@dataclass
class Config:
    width: int = 5
    height: int = 5
    start: Pos = Pos(0, 0)
    goal: Pos = Pos(4, 4)
    obstacles: List[Pos] = field(default_factory=lambda: [Pos(2,2), Pos(3,3)])
    dust: List[Pos] = field(default_factory=lambda: [Pos(1,1), Pos(2,3), Pos(3,4)])
    step_cost: float = -1.0
    goal_reward: float = 20.0
    max_steps: int = 50
    fps: int = 5
    
    ### Training parameters
    episodes: int = 100000
    gamma: float = 0.8
    epsilon: float = 0.9  # For epsilon-greedy policy
    interval: int = 2000  # For decreasing epsilon
    learning_rate: float = 0.01  # For Algorithm
    

@dataclass
class RewardConfig:
    base_step: float = -0.1         # phạt mỗi bước
    collision: float = -1.0        # đâm tường/obstacle
    approach_dust: float = 1.0      # thưởng khi giảm khoảng cách tới bụi
    avoid_obs: float = 0.8          # thưởng khi tăng khoảng cách tới obstacle
    eat_dust: float = 2.0          # hút được bụi
    goal_shaping: float = 0.2       # shaping rất nhỏ tới goal/start
    explore_bonus: float = 1.0      # bonus khám phá (pseudocount)
    # các hệ số chuẩn hoá cho shaping
    k_dust: float = 1.0             # độ nhạy khi tới gần bụi
    k_obs: float = 1.0              # độ nhạy khi xa obstacle
    k_goal: float = 1.0             # độ nhạy goal shaping
    gamma: float = 1.0              # nếu áp dụng potential-based shaping (tạm để 1.0)