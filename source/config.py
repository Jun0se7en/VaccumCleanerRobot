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
    max_steps: int = 100
    max_obstacles: int = 8
    max_dust: int = 8
    fps: int = 5
    
    ### Training parameters
    episodes: int = 100000
    gamma: float = 0.8
    epsilon: float = 0.9  # For epsilon-greedy policy
    interval: int = 2000  # For decreasing epsilon
    learning_rate: float = 0.01  # For Algorithm
    

@dataclass
class RewardConfig:
    base_step: float = -0.05         # phạt mỗi bước
    collision: float = -1.5        # đâm tường/obstacle
    approach_dust: float = 1.2      # thưởng khi giảm khoảng cách tới bụi
    avoid_obs: float = 0.6          # thưởng khi tăng khoảng cách tới obstacle
    eat_dust: float = 6.0          # hút được bụi
    goal_shaping: float = 0.02       # shaping rất nhỏ tới goal/start
    explore_bonus: float = 0.4      # bonus khám phá (pseudocount)
    # các hệ số chuẩn hoá cho shaping
    k_dust: float = 1.0             # độ nhạy khi tới gần bụi
    k_obs: float = 1.0              # độ nhạy khi xa obstacle
    k_goal: float = 0.5             # độ nhạy goal shaping

@dataclass
class PPOConfig:
    observations: int = 5  # state dimension
    GAE_lambda: float = 0.95
    clip_epsilon: float = 0.2
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    epochs: int = 10
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    
    standardize_advantages: bool = True
    normalize_state: bool = True
    num_iterations: int = 1000
    steps_per_iteration: int = 1000
    
    curriculum: bool = True
    
    save_freq: int = 10  # how often to save model
    
@dataclass
class DQNConfig:
    observations: int = 5  # state dimension
    
    replay_memory_size: int = 10000
    
    lr: float = 5e-4
    batch_size: int = 128
    update_freq: int = 20  # how often to update target network
    
    num_iterations: int = 500
    
    save_freq: int = 100  # how often to save model
    
    curriculum: bool = True
    
    normalize_state: bool = True
    