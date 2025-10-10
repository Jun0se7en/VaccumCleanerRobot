import random
import numpy as np
import time
from tqdm import tqdm
from .utils import *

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
                next_state, reward, done = self.env.step(action)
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
                next_state, reward, done = self.env.step(action)
                max_next_q = np.max(self.Q_table[next_state.x, next_state.y])
                self.Q_table[state.x, state.y][action] += self.lr * (reward + self.gamma * max_next_q - self.Q_table[state.x, state.y][action])
                rewards += reward
                state = next_state
            self.reward_arr.append(rewards)
            self.reward_ovt.append(np.average(self.reward_arr))

            self.pbar.set_description(f"Episode {episode + 1}/{self.episodes} | Reward: {np.average(self.reward_arr):.2f} | "
                f"Epsilon: {self.epsilon:.3f}")
        
        return self.Q_table, self.reward_arr, self.reward_ovt