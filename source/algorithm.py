import random
import numpy as np
import time
from tqdm import tqdm
import os
import re
# Import PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

from .utils import *
from .rewards import *
from .config import RewardConfig, PPOConfig
from .architecture import *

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
        
        self.rew_cfg = RewardConfig()
        
    
    def min_manhattan(self, p, S):
        if not S:
            return None
        return min(abs(p.x - q.x) + abs(p.y - q.y) for q in S)
    
    def compute_rewards(self, state, action):
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="manhattan")
        
        action = self.env.ACTIONS[action]
        next_pos = Pos(state.x + action[0], state.y + action[1])
        
        reward = self.rew_cfg.base_step
        
        if (not self.env.in_bounds(next_pos)) or (next_pos in self.env.obstacles):
            return reward + self.rew_cfg.collision
        
        d_dust_curr = self.min_manhattan(state, sur_dust)
        d_dust_next = self.min_manhattan(next_pos, sur_dust)
        d_obs_curr  = self.min_manhattan(state, sur_obs)
        d_obs_next  = self.min_manhattan(next_pos, sur_obs)

        # 1) Shaping: tới gần bụi (Δd > 0) → thưởng; xa bụi (Δd < 0) → phạt
        if d_dust_curr is not None and d_dust_next is not None:
            delta_dust = d_dust_curr - d_dust_next
            reward += self.rew_cfg.approach_dust * np.tanh(self.rew_cfg.k_dust * delta_dust)   # hệ số tùy chỉnh

        # 2) Shaping: xa obstacle (Δd < 0) → thưởng; gần obstacle (Δd > 0) → phạt
        if d_obs_curr is not None and d_obs_next is not None:
            delta_obs = d_obs_next - d_obs_curr
            reward += self.rew_cfg.avoid_obs * -np.tanh(self.rew_cfg.k_obs * delta_obs)    # hệ số nhỏ hơn để không lấn át mục tiêu bụi

        # 3) Ăn bụi: thưởng lớn + gỡ bụi (tránh farm)
        if next_pos in self.env.dust:
            reward += self.rew_cfg.eat_dust

        # 4) (Tuỳ chọn) Shaping theo goal — chỉ nên dùng nếu thực sự có mục tiêu goal.
        #    Tránh xung đột với "first_reach về start".
        if self.env.first_reach:
            g_curr = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
            g_next = abs(next_pos.x - self.env.start.x) + abs(next_pos.y - self.env.start.y)
        else:
            g_curr = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
            g_next = abs(next_pos.x - self.env.goal.x) + abs(next_pos.y - self.env.goal.y)
        
        reward += self.rew_cfg.goal_shaping * np.tanh(self.rew_cfg.k_goal * (g_curr - g_next))
        
        n = self.env.visit_counts[state]
        
        reward += self.rew_cfg.explore_bonus * np.clip(1/np.sqrt(n + 1), 0, 1)
        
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
        
        self.rew_cfg = RewardConfig()
        
    
    def min_manhattan(self, p, S):
        if not S:
            return None
        return min(abs(p.x - q.x) + abs(p.y - q.y) for q in S)
    
    def compute_rewards(self, state, action):
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="manhattan")
        
        action = self.env.ACTIONS[action]
        next_pos = Pos(state.x + action[0], state.y + action[1])
        
        reward = self.rew_cfg.base_step
        
        if (not self.env.in_bounds(next_pos)) or (next_pos in self.env.obstacles):
            return reward + self.rew_cfg.collision
        
        d_dust_curr = self.min_manhattan(state, sur_dust)
        d_dust_next = self.min_manhattan(next_pos, sur_dust)
        d_obs_curr  = self.min_manhattan(state, sur_obs)
        d_obs_next  = self.min_manhattan(next_pos, sur_obs)

        # 1) Shaping: tới gần bụi (Δd > 0) → thưởng; xa bụi (Δd < 0) → phạt
        if d_dust_curr is not None and d_dust_next is not None:
            delta_dust = d_dust_curr - d_dust_next
            reward += self.rew_cfg.approach_dust * np.tanh(self.rew_cfg.k_dust * delta_dust)   # hệ số tùy chỉnh

        # 2) Shaping: xa obstacle (Δd < 0) → thưởng; gần obstacle (Δd > 0) → phạt
        if d_obs_curr is not None and d_obs_next is not None:
            delta_obs = d_obs_next - d_obs_curr
            reward += self.rew_cfg.avoid_obs * -np.tanh(self.rew_cfg.k_obs * delta_obs)    # hệ số nhỏ hơn để không lấn át mục tiêu bụi

        # 3) Ăn bụi: thưởng lớn + gỡ bụi (tránh farm)
        if next_pos in self.env.dust:
            reward += self.rew_cfg.eat_dust

        # 4) (Tuỳ chọn) Shaping theo goal — chỉ nên dùng nếu thực sự có mục tiêu goal.
        #    Tránh xung đột với "first_reach về start".
        if self.env.first_reach:
            g_curr = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
            g_next = abs(next_pos.x - self.env.start.x) + abs(next_pos.y - self.env.start.y)
        else:
            g_curr = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
            g_next = abs(next_pos.x - self.env.goal.x) + abs(next_pos.y - self.env.goal.y)
        
        reward += self.rew_cfg.goal_shaping * np.tanh(self.rew_cfg.k_goal * (g_curr - g_next))
        
        n = self.env.visit_counts[state]
        
        reward += self.rew_cfg.explore_bonus * np.clip(1/np.sqrt(n + 1), 0, 1)
        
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

class PPO:
    def __init__(self, env, episodes=5000, gamma=0.9, epsilon=0.99, lr=0.1, interval=100, save_dir="./models", resume=False, play=False):
        self.save_dir = save_dir
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self.episodes = episodes
        self.lr = lr
        self.interval = interval
        
        self.reward_ovt = []
        self.reward_arr = []
        
        self.rew_cfg = RewardConfig()
        
        self.ppo_cfg = PPOConfig()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.actor = PolicyNetwork(self.ppo_cfg.observations, len(env.ACTIONS)).to(self.device)
        self.critic = CriticNetwork(self.ppo_cfg.observations).to(self.device).to(self.device)
        
        self.env.max_steps = self.ppo_cfg.steps_per_iteration
        
        # Initialize Optimizers
        self.actor_optimizer_ppo: optim.Adam = optim.Adam(self.actor.parameters(), lr=self.ppo_cfg.actor_lr)
        self.critic_optimizer_ppo: optim.Adam = optim.Adam(self.critic.parameters(), lr=self.ppo_cfg.critic_lr)
        
        if play:
            if resume and os.path.exists(os.path.join(save_dir, "checkpoints")):
                ckpt_dir = os.path.join(save_dir, "checkpoints")
                files = [f for f in os.listdir(ckpt_dir) if f.startswith("checkpoint_")]

                if not files:
                    raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")

                def iter_num(name: str) -> int:
                    m = re.search(r'checkpoint_(\d+)', name)
                    return int(m.group(1)) if m else -1

                ckpt_path = max(files, key=iter_num)  # hoặc: sorted(files, key=iter_num)[-1]
                ckpt = torch.load(os.path.join(save_dir, "checkpoints", ckpt_path), map_location=self.device)
                self.actor.load_state_dict(ckpt["actor_state_dict"])
                self.critic.load_state_dict(ckpt["critic_state_dict"])
                print(f"Play from checkpoint: {ckpt_path}")
            else:
                raise ValueError("No checkpoint found for playing.")
        else:
            if resume and os.path.exists(os.path.join(save_dir, "checkpoints")):
                ckpt_dir = os.path.join(save_dir, "checkpoints")
                files = [f for f in os.listdir(ckpt_dir) if f.startswith("checkpoint_")]

                if not files:
                    raise FileNotFoundError(f"No checkpoints in {ckpt_dir}")

                def iter_num(name: str) -> int:
                    m = re.search(r'checkpoint_(\d+)', name)
                    return int(m.group(1)) if m else -1

                ckpt_path = max(files, key=iter_num)  # hoặc: sorted(files, key=iter_num)[-1]
                ckpt = torch.load(os.path.join(save_dir, "checkpoints", ckpt_path), map_location=self.device)
                self.actor.load_state_dict(ckpt["actor_state_dict"])
                self.critic.load_state_dict(ckpt["critic_state_dict"])
                self.actor_optimizer_ppo.load_state_dict(ckpt["actor_optimizer_state_dict"])
                self.critic_optimizer_ppo.load_state_dict(ckpt["critic_optimizer_state_dict"])
                print(f"Resumed from checkpoint: {ckpt_path}")
            else:
                print("Training from scratch.")
        
            self.pbar = tqdm(range(self.ppo_cfg.num_iterations))
    
    # ---------- utils ----------
    @torch.no_grad()
    def state_to_tensor(self, s):
        """s: Pos(x,y) -> tensor(B=1,2). Chuẩn hoá về [0,1] để ổn định."""
        if self.ppo_cfg.normalize_state:
            x = s.x / max(1, (self.env.WIDTH - 1))
            y = s.y / max(1, (self.env.HEIGHT - 1))
        else:
            x, y = float(s.x), float(s.y)
        t = torch.tensor([x, y], dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,2)
        return t
    
    def min_manhattan(self, p, S):
        if not S:
            return None
        return min(abs(p.x - q.x) + abs(p.y - q.y) for q in S)
    
    def compute_rewards(self, state, action):
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="manhattan")
        
        action = self.env.ACTIONS[action]
        next_pos = Pos(state.x + action[0], state.y + action[1])
        
        reward = self.rew_cfg.base_step
        
        if (not self.env.in_bounds(next_pos)) or (next_pos in self.env.obstacles):
            return reward + self.rew_cfg.collision
        
        d_dust_curr = self.min_manhattan(state, sur_dust)
        d_dust_next = self.min_manhattan(next_pos, sur_dust)
        d_obs_curr  = self.min_manhattan(state, sur_obs)
        d_obs_next  = self.min_manhattan(next_pos, sur_obs)

        # 1) Shaping: tới gần bụi (Δd > 0) → thưởng; xa bụi (Δd < 0) → phạt
        if d_dust_curr is not None and d_dust_next is not None:
            delta_dust = d_dust_curr - d_dust_next
            reward += self.rew_cfg.approach_dust * np.tanh(self.rew_cfg.k_dust * delta_dust)   # hệ số tùy chỉnh

        # 2) Shaping: xa obstacle (Δd < 0) → thưởng; gần obstacle (Δd > 0) → phạt
        if d_obs_curr is not None and d_obs_next is not None:
            delta_obs = d_obs_next - d_obs_curr
            reward += self.rew_cfg.avoid_obs * -np.tanh(self.rew_cfg.k_obs * delta_obs)    # hệ số nhỏ hơn để không lấn át mục tiêu bụi

        # 3) Ăn bụi: thưởng lớn + gỡ bụi (tránh farm)
        if next_pos in self.env.dust:
            reward += self.rew_cfg.eat_dust

        # 4) (Tuỳ chọn) Shaping theo goal — chỉ nên dùng nếu thực sự có mục tiêu goal.
        #    Tránh xung đột với "first_reach về start".
        if self.env.first_reach:
            g_curr = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
            g_next = abs(next_pos.x - self.env.start.x) + abs(next_pos.y - self.env.start.y)
        else:
            g_curr = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
            g_next = abs(next_pos.x - self.env.goal.x) + abs(next_pos.y - self.env.goal.y)
        
        reward += self.rew_cfg.goal_shaping * np.tanh(self.rew_cfg.k_goal * (g_curr - g_next))
        
        n = self.env.visit_counts[state]
        
        reward += self.rew_cfg.explore_bonus * np.clip(1/np.sqrt(n + 1), 0, 1)
        
        return reward
    
    # Define the compute_gae function that's currently missing
    def compute_gae(self, rewards: torch.Tensor, 
                values: torch.Tensor, 
                next_values: torch.Tensor, 
                dones: torch.Tensor, 
                gamma: float, 
                lambda_gae: float, 
                standardize: bool = True) -> torch.Tensor:
        """
        Computes Generalized Advantage Estimation (GAE).
        """
        advantages = torch.zeros_like(rewards)
        last_advantage = 0.0

        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_values[t] * mask - values[t]
            advantages[t] = delta + gamma * lambda_gae * last_advantage * mask
            last_advantage = advantages[t]

        if standardize:
            mean_adv = torch.mean(advantages)
            std_adv = torch.std(advantages) + 1e-8
            advantages = (advantages - mean_adv) / std_adv
            
        return advantages
    
    def update_ppo(self, actor: PolicyNetwork,
                critic: CriticNetwork,
                actor_optimizer: optim.Optimizer,
                critic_optimizer: optim.Optimizer,
                states: torch.Tensor,
                actions: torch.Tensor,
                log_probs_old: torch.Tensor,
                advantages: torch.Tensor,
                returns_to_go: torch.Tensor,
                ppo_epochs: int,
                ppo_clip_epsilon: float,
                value_loss_coeff: float,
                entropy_coeff: float) -> Tuple[float, float, float]: # Return avg losses
        """
        Performs the PPO update for multiple epochs over the collected batch.

        Parameters:
        - actor, critic: The networks.
        - actor_optimizer, critic_optimizer: The optimizers.
        - states, actions, log_probs_old, advantages, returns_to_go: Batch data tensors.
        - ppo_epochs (int): Number of optimization epochs.
        - ppo_clip_epsilon (float): Clipping parameter epsilon.
        - value_loss_coeff (float): Coefficient for the value loss.
        - entropy_coeff (float): Coefficient for the entropy bonus.

        Returns:
        - Tuple[float, float, float]: Average policy loss, value loss, and entropy over the epochs.
        """
        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        # Detach advantages and old log probs - they are treated as constants during the update
        advantages = advantages.detach()
        log_probs_old = log_probs_old.detach()
        returns_to_go = returns_to_go.detach()

        for _ in range(ppo_epochs):
            # --- Actor (Policy) Update --- 
            # Evaluate current policy
            policy_dist = actor(states)
            log_probs_new = policy_dist.log_prob(actions)
            entropy = policy_dist.entropy().mean() # Entropy for exploration bonus
            
            # Calculate ratio r_t(theta)
            ratio = torch.exp(log_probs_new - log_probs_old)
            
            # Calculate surrogate objectives
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - ppo_clip_epsilon, 1.0 + ppo_clip_epsilon) * advantages
            
            # PPO Clipped Policy Loss (negative because optimizer minimizes)
            # We add the entropy bonus (maximize entropy -> minimize negative entropy)
            policy_loss = -torch.min(surr1, surr2).mean() - entropy_coeff * entropy
            
            # Optimize the actor
            actor_optimizer.zero_grad()
            policy_loss.backward()
            actor_optimizer.step()
            
            # --- Critic (Value) Update --- 
            # Predict values
            values_pred = critic(states).squeeze()
            
            # Value loss (MSE)
            value_loss = F.mse_loss(values_pred, returns_to_go)
            
            # Optimize the critic
            critic_optimizer.zero_grad()
            # Scale value loss before backward pass
            (value_loss_coeff * value_loss).backward()
            critic_optimizer.step()
            
            # Accumulate losses for logging
            total_policy_loss += policy_loss.item() # Log negative clipped objective + entropy bonus
            total_value_loss += value_loss.item()
            total_entropy += entropy.item()
            
        # Calculate average losses over the epochs
        avg_policy_loss = total_policy_loss / ppo_epochs
        avg_value_loss = total_value_loss / ppo_epochs
        avg_entropy = total_entropy / ppo_epochs
        
        return avg_policy_loss, avg_value_loss, avg_entropy
    
    def compute_observations(self, state):
        
        R = 2
        
        """Trả về tensor (1, state_dim). Chuẩn hoá về [0,1] để ổn định."""
        if self.ppo_cfg.normalize_state:
            x = state.x / max(1, (self.env.WIDTH - 1))
            y = state.y / max(1, (self.env.HEIGHT - 1))
        else:
            x, y = float(state.x), float(state.y)
        
        sur_dust, sur_obs = scan_surroundings(state, 2, self.env.dust, self.env.obstacles, bounds=(self.env.WIDTH, self.env.HEIGHT), metric="manhattan")
        
        d_dust = self.min_manhattan(state, sur_dust)
        d_obs  = self.min_manhattan(state, sur_obs)
        
        if d_dust is None: d_dust = R + 1
        if d_obs  is None: d_obs  = R + 1
        
        # normalized distances (0=đang ở sát, 1=xa nhất/không thấy)
        d_dust_n = min(d_dust, R + 1) / (R + 1)
        d_obs_n  = min(d_obs,  R + 1) / (R + 1)
        
        if self.env.first_reach:
            d_goal = abs(state.x - self.env.start.x) + abs(state.y - self.env.start.y)
        else:
            d_goal = abs(state.x - self.env.goal.x) + abs(state.y - self.env.goal.y)
        
        d_goal_n = d_goal / float(self.env.WIDTH + self.env.HEIGHT)  # [0,1] xấp xỉ
        
        
        t = torch.tensor([x, y, d_dust_n, d_obs_n, d_goal_n], dtype=torch.float32, device=self.device).unsqueeze(0)  # (1,2)
        return t
    
    # ---------- Train (thu thập trajectories) ----------
    def train(self):
        for iteration in self.pbar:
            # --- 1. Collect Trajectories (Rollout Phase) --- 
            # Store data in lists temporarily
            batch_states_list = []
            batch_actions_list = []
            batch_log_probs_old_list = []
            batch_rewards_list = []
            batch_values_list = []
            batch_dones_list = []
            
            episode_rewards_in_iter = []
            episode_lengths_in_iter = []
            steps_collected = 0
            
            while steps_collected < self.ppo_cfg.steps_per_iteration:
                state = self.env.reset()
                state = self.env.start
                
                episode_reward = 0.0
                episode_steps = 0
                done = False
                
                while not done:
                    with torch.no_grad():
                        # state_tensor = self.state_to_tensor(state)  # (1,2)
                        state_tensor = self.compute_observations(state)  # (1, state_dim)
                        policy_dist = self.actor(state_tensor)
                        value = self.critic(state_tensor).squeeze()  # (1,) -> ()
                        
                        action_tensor = policy_dist.sample()  # (1,)
                        action = action_tensor.item()
                        log_prob = policy_dist.log_prob(action_tensor)  # (1,)
                    
                    # Interact with the environment
                    next_state, _, done = self.env.step(action)
                    # Compute reward
                    reward = self.compute_rewards(state, action)
                    
                    # Store data
                    # batch_states_list.append(self.state_to_tensor(state))
                    batch_states_list.append(self.compute_observations(state))  # (state_dim,)
                    batch_actions_list.append(action)
                    batch_log_probs_old_list.append(log_prob)
                    batch_values_list.append(value)
                    batch_rewards_list.append(reward)
                    batch_dones_list.append(float(done))
                    
                    state = next_state
                    episode_reward += reward
                    steps_collected += 1
                    episode_steps += 1
                    
                    if done or steps_collected >= self.ppo_cfg.steps_per_iteration:
                        episode_rewards_in_iter.append(episode_reward)
                        episode_lengths_in_iter.append(episode_steps)
                        break
                    
                    if steps_collected >= self.ppo_cfg.steps_per_iteration:
                        break
            # --- End Rollout --- 
            
            # Calculate next_values for GAE
            # For non-terminal states, next_value is the value of the next state
            # For terminal states, next_value is 0
            next_values = []
            with torch.no_grad():
                for i in range(len(batch_states_list)):
                    if batch_dones_list[i] > 0.5:  # If done
                        next_values.append(torch.tensor(0.0, dtype=torch.float32, device=self.device))
                    elif i == len(batch_states_list) - 1:  # Last state in batch
                        next_state = self.env.step(batch_actions_list[i])[0]  # Get next state
                        # next_state_tensor = self.state_to_tensor(next_state)
                        next_state_tensor = self.compute_observations(next_state)
                        next_values.append(self.critic(next_state_tensor).squeeze())
                    else:  # Not done, use value of next state in batch
                        next_values.append(batch_values_list[i+1])
            
            # Convert lists to tensors
            states_tensor = torch.stack(batch_states_list).to(self.device)
            actions_tensor = torch.tensor(batch_actions_list, dtype=torch.long, device=self.device)
            log_probs_old_tensor = torch.stack(batch_log_probs_old_list).squeeze().to(self.device)
            rewards_tensor = torch.tensor(batch_rewards_list, dtype=torch.float32, device=self.device)
            values_tensor = torch.stack(batch_values_list).to(self.device)
            next_values_tensor = torch.stack(next_values).to(self.device)
            dones_tensor = torch.tensor(batch_dones_list, dtype=torch.float32, device=self.device)

            # --- 2. Estimate Advantages & Returns-to-go --- 
            advantages_tensor = self.compute_gae(
                rewards_tensor, values_tensor, next_values_tensor, dones_tensor, 
                self.gamma, self.ppo_cfg.GAE_lambda, standardize=self.ppo_cfg.standardize_advantages
            )
            returns_to_go_tensor = advantages_tensor + values_tensor

            # --- 3. Perform PPO Update --- 
            avg_policy_loss, avg_value_loss, avg_entropy = self.update_ppo(
                self.actor, self.critic, self.actor_optimizer_ppo, self.critic_optimizer_ppo,
                states_tensor, actions_tensor, log_probs_old_tensor,
                advantages_tensor, returns_to_go_tensor,
                self.ppo_cfg.epochs, self.ppo_cfg.clip_epsilon, self.ppo_cfg.value_loss_coef, self.ppo_cfg.entropy_coef
            )
            
            avg_reward_iter = np.mean(episode_rewards_in_iter) if episode_rewards_in_iter else np.nan
            avg_len_iter = np.mean(episode_lengths_in_iter) if episode_lengths_in_iter else np.nan
            
            self.reward_ovt.append(avg_reward_iter)
            
            self.pbar.set_description(f"Iter {iteration+1}/{self.ppo_cfg.num_iterations} | Avg Reward: {avg_reward_iter:.2f} | Avg Len: {avg_len_iter:.1f} | P_Loss: {avg_policy_loss:.4f} | V_Loss: {avg_value_loss:.4f} | Entropy: {avg_entropy:.4f}")
            
            if iteration % 10 == 0:
                ckpt = {
                    "actor_state_dict": self.actor.state_dict(),
                    "critic_state_dict": self.critic.state_dict(),
                    
                    "actor_optimizer_state_dict": self.actor_optimizer_ppo.state_dict(),
                    "critic_optimizer_state_dict": self.critic_optimizer_ppo.state_dict(),
                    
                }
                
                if not os.path.exists(os.path.join(self.save_dir, "checkpoints")):
                    os.makedirs(os.path.join(self.save_dir, "checkpoints"))
                
                torch.save(ckpt, os.path.join(self.save_dir, "checkpoints", f"checkpoint_{iteration}.pt"))
        
        return self.actor, self.critic, self.reward_ovt
    
    def play(self, state):
        
        self.actor.eval()
        with torch.no_grad():
            # state_tensor = self.state_to_tensor(state)  # (1,2)
            state_tensor = self.compute_observations(state)  # (1, state_dim)
            policy_dist = self.actor(state_tensor)
            action_tensor = policy_dist.sample()  # (1,)
            action = action_tensor.item()
        return action