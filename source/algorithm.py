import random
import numpy as np
import time
from tqdm import tqdm
from .utils import *
from .rewards import *

class MonteCarlo:
    def __init__(self, env, episodes=5000, gamma=0.9, epsilon=0.99, lr=0.1, interval=100, Q_table=None):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.episodes = episodes
        self.lr = lr
        self.interval = interval
        
        if Q_table is not None:
            self.Q_table = Q_table
        else:
            self.Q_table = np.zeros((env.WIDTH, env.HEIGHT, len(env.ACTIONS)))
        
        self.reward_ovt = []
        self.reward_arr = []

        self.pbar = tqdm(range(episodes))
        
    
    def min_manhattan(self, p, S):
        if not S:
            return None
        return min(abs(p.x - q.x) + abs(p.y - q.y) for q in S)
    
    def compute_rewards(self, state, action):
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="mahattan")
        distances_dust = [abs(state.x - d.x) + abs(state.y - d.y) for d in sur_dust]
        distances_obs = [abs(state.x - o.x) + abs(state.y - o.y) for o in sur_obs]
        
        action = self.env.ACTIONS[action]
        next_pos = Pos(state.x + action[0], state.y + action[1])
        reward = -0.1
        
        if not self.env.in_bounds(next_pos) or next_pos in self.env.obstacles:
            return reward - 10.0
        
        d_dust_curr = self.min_manhattan(state, sur_dust)
        d_dust_next = self.min_manhattan(next_pos, sur_dust)
        d_obs_curr  = self.min_manhattan(state, sur_obs)
        d_obs_next  = self.min_manhattan(next_pos, sur_obs)

        # 1) Shaping: tới gần bụi (Δd < 0) → thưởng; xa bụi (Δd > 0) → phạt
        if d_dust_curr is not None and d_dust_next is not None:
            delta_dust = d_dust_curr - d_dust_next
            reward += 0.8 * np.exp(-delta_dust)   # hệ số tùy chỉnh

        # 2) Shaping: xa obstacle (Δd > 0) → thưởng; gần obstacle (Δd < 0) → phạt
        if d_obs_curr is not None and d_obs_next is not None:
            delta_obs = d_obs_next - d_obs_curr
            reward += 0.5 * np.exp(delta_obs)    # hệ số nhỏ hơn để không lấn át mục tiêu bụi

        # 3) Ăn bụi: thưởng lớn + gỡ bụi (tránh farm)
        if next_pos in self.env.dust:
            reward += 10.0

        # 4) (Tuỳ chọn) Shaping theo goal — chỉ nên dùng nếu thực sự có mục tiêu goal.
        #    Tránh xung đột với "first_reach về start".
        if self.env.first_reach:
            g_curr = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
            g_next = abs(next_pos.x - self.env.start.x) + abs(next_pos.y - self.env.start.y)
            reward += 0.2 * (g_curr - g_next)  # rất nhỏ, chỉ hướng dẫn
        else:
            g_curr = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
            g_next = abs(next_pos.x - self.env.goal.x) + abs(next_pos.y - self.env.goal.y)
            reward += 0.2 * (g_curr - g_next)  # rất nhỏ, chỉ hướng dẫn
        
        n = self.env.visit_counts[state]
        if n != 0:
            reward += 1 / np.sqrt(n)  # thăm càng nhiều, thưởng càng ít
        
        return reward
        
    def train(self):
        for episode in self.pbar:
            trajectory = []
            done = False
            if episode % self.interval == 0:
                self.epsilon = max(0, self.epsilon - 0.01)
            state = self.env.reset()
            state = self.env.start
            rewards = 0
            while not done:
                action = epsilon_greedy(self.env, self.Q_table, state, self.epsilon)
                reward = self.compute_rewards(state, action)
                next_state, _, done = self.env.step(action)
                trajectory.append((state, action, reward))
                rewards += reward
                state = next_state
            G_t = 0
            for s, a, r in reversed(trajectory):
                G_t = r + self.gamma * G_t
                x, y = s.x, s.y
                self.Q_table[(x, y)][a] = self.Q_table[(x, y)][a] + (G_t - self.Q_table[(x, y)][a]) * self.lr
            self.reward_arr.append(rewards)
            self.reward_ovt.append(np.average(self.reward_arr))

            self.pbar.set_description(f"Episode {episode + 1}/{self.episodes} | Reward: {np.average(self.reward_arr):.2f} | "
                f"Epsilon: {self.epsilon:.3f}")
        
        return self.Q_table, self.reward_arr, self.reward_ovt


class QLearning:
    def __init__(self, env, episodes=5000, gamma=0.9, epsilon=0.99, lr=0.1, interval=100, Q_table=None):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.episodes = episodes
        self.lr = lr
        self.interval = interval
        
        if Q_table is not None:
            self.Q_table = Q_table
        else:
            self.Q_table = np.zeros((env.WIDTH, env.HEIGHT, len(env.ACTIONS)))
        
        self.reward_ovt = []
        self.reward_arr = []

        self.pbar = tqdm(range(episodes))
        
    
    def min_manhattan(self, p, S):
        if not S:
            return None
        return min(abs(p.x - q.x) + abs(p.y - q.y) for q in S)
    
    def compute_rewards(self, state, action):
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="mahattan")
        distances_dust = [abs(state.x - d.x) + abs(state.y - d.y) for d in sur_dust]
        distances_obs = [abs(state.x - o.x) + abs(state.y - o.y) for o in sur_obs]
        
        action = self.env.ACTIONS[action]
        next_pos = Pos(state.x + action[0], state.y + action[1])
        reward = -0.1
        
        if not self.env.in_bounds(next_pos) or next_pos in self.env.obstacles:
            return reward - 10.0
        
        d_dust_curr = self.min_manhattan(state, sur_dust)
        d_dust_next = self.min_manhattan(next_pos, sur_dust)
        d_obs_curr  = self.min_manhattan(state, sur_obs)
        d_obs_next  = self.min_manhattan(next_pos, sur_obs)

        # 1) Shaping: tới gần bụi (Δd < 0) → thưởng; xa bụi (Δd > 0) → phạt
        if d_dust_curr is not None and d_dust_next is not None:
            delta_dust = d_dust_curr - d_dust_next
            reward += 0.8 * np.exp(-delta_dust)   # hệ số tùy chỉnh

        # 2) Shaping: xa obstacle (Δd > 0) → thưởng; gần obstacle (Δd < 0) → phạt
        if d_obs_curr is not None and d_obs_next is not None:
            delta_obs = d_obs_next - d_obs_curr
            reward += 0.5 * np.exp(delta_obs)    # hệ số nhỏ hơn để không lấn át mục tiêu bụi

        # 3) Ăn bụi: thưởng lớn + gỡ bụi (tránh farm)
        if next_pos in self.env.dust:
            reward += 10.0

        # 4) (Tuỳ chọn) Shaping theo goal — chỉ nên dùng nếu thực sự có mục tiêu goal.
        #    Tránh xung đột với "first_reach về start".
        if self.env.first_reach:
            g_curr = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
            g_next = abs(next_pos.x - self.env.start.x) + abs(next_pos.y - self.env.start.y)
            reward += 0.2 * (g_curr - g_next)  # rất nhỏ, chỉ hướng dẫn
        else:
            g_curr = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
            g_next = abs(next_pos.x - self.env.goal.x) + abs(next_pos.y - self.env.goal.y)
            reward += 0.2 * (g_curr - g_next)  # rất nhỏ, chỉ hướng dẫn
        
        n = self.env.visit_counts[state]
        
        if n != 0:
            reward += 1 / np.sqrt(n)  # thăm càng nhiều, thưởng càng ít
        
        return reward
        
    def train(self):
        for episode in self.pbar:
            done = False
            if episode % self.interval == 0:
                self.epsilon = max(0, self.epsilon - 0.01)
            state = self.env.reset()
            state = self.env.start
            rewards = 0
            while not done:
                action = epsilon_greedy(self.env, self.Q_table, state, self.epsilon)
                reward = self.compute_rewards(state, action)
                next_state, _, done = self.env.step(action)
                max_next_q = np.max(self.Q_table[next_state.x, next_state.y])
                self.Q_table[state.x, state.y][action] += self.lr * (reward + self.gamma * max_next_q - self.Q_table[state.x, state.y][action])
                rewards += reward
                state = next_state
            self.reward_arr.append(rewards)
            self.reward_ovt.append(np.average(self.reward_arr))

            self.pbar.set_description(f"Episode {episode + 1}/{self.episodes} | Reward: {np.average(self.reward_arr):.2f} | "
                f"Epsilon: {self.epsilon:.3f}")
        
        return self.Q_table, self.reward_arr, self.reward_ovt