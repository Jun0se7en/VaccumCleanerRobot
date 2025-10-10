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
    width: int = 10
    height: int = 10
    start: Pos = Pos(0, 0)
    goal: Pos = Pos(9, 9)
    obstacles: List[Pos] = field(default_factory=lambda: [Pos(2,2), Pos(3,3), Pos(4,4)])
    dust: List[Pos] = field(default_factory=lambda: [Pos(1,1), Pos(5,5), Pos(6,6)])
    step_cost: float = -1.0
    goal_reward: float = 20.0
    max_steps: int = 50
    fps: int = 5
    
    ### Training parameters
    episodes: int = 150000
    gamma: float = 0.8
    epsilon: float = 0.9  # For epsilon-greedy policy
    interval: int = 2000  # For decreasing epsilon
    learning_rate: float = 0.01  # For Algorithm