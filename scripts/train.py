import os
import sys
import argparse

# Lấy thư mục hiện tại của file Python
current_dir = os.path.dirname(os.path.abspath(__file__))

external_path = os.path.join(current_dir, "..")

# Thêm vào sys.path
sys.path.append(external_path)



from source import *
from source import Config

def parse_args():
    parser = argparse.ArgumentParser(description="Train Options")
    parser.add_argument("--algorithm", type=str, required=True, help="Choose algorithm: monte-carlo, qlearning, DQN, ActorCritic, PPO")
    parser.add_argument("--resume", action="store_true", help="Resume Training")
    parser.add_argument("--save_path", type=str, default="./models", help="Path to save models")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    cfg = Config()
    
    if args.algorithm not in ["montecarlo", "qlearning", "DQN", "ActorCritic", "PPO"]:
        raise ValueError("Invalid algorithm. Choose from: montecarlo, qlearning, DQN, ActorCritic, PPO")
    
    env = World(width = cfg.width, height = cfg.height, start = cfg.start, goal = cfg.goal, 
                obstacles = cfg.obstacles, dust = cfg.dust, step_cost = cfg.step_cost, 
                goal_reward = cfg.goal_reward, max_steps = cfg.max_steps, fps = cfg.fps, max_obstacles=cfg.max_obstacles, max_dust=cfg.max_dust)
    
    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)
    
    if args.algorithm == "montecarlo":
        
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        save_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = MonteCarlo(env, episodes=cfg.episodes, gamma=cfg.gamma, epsilon=cfg.epsilon, lr=cfg.learning_rate, interval=cfg.interval)
        if args.resume and os.path.exists(os.path.join(save_dir, "Q_table.npy")):
            agent.Q_table = np.load(os.path.join(save_dir, "Q_table.npy"))
            print("Resumed training from existing Q-table.")
        Q_table, reward_arr, reward_ovt = agent.train()
        np.save(os.path.join(save_dir, "Q_table.npy"), Q_table)
        np.save(os.path.join(save_dir, "reward_arr.npy"), reward_arr)
        np.save(os.path.join(save_dir, "reward_ovt.npy"), reward_ovt)
        
        plt.figure()
        plt.plot(np.arange(1, cfg.episodes + 1), np.array(reward_ovt), linewidth=1.5)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Average reward over episode")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        plt.savefig(os.path.join(save_dir, "reward_ovt.png"))
    
    elif args.algorithm == "qlearning":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        save_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = QLearning(env, episodes=cfg.episodes, gamma=cfg.gamma, epsilon=cfg.epsilon, lr=cfg.learning_rate, interval=cfg.interval)
        if args.resume and os.path.exists(os.path.join(save_dir, "Q_table.npy")):
            agent.Q_table = np.load(os.path.join(save_dir, "Q_table.npy"))
            print("Resumed training from existing Q-table.")
        Q_table, reward_arr, reward_ovt = agent.train()
        np.save(os.path.join(save_dir, "Q_table.npy"), Q_table)
        np.save(os.path.join(save_dir, "reward_arr.npy"), reward_arr)
        np.save(os.path.join(save_dir, "reward_ovt.npy"), reward_ovt)
        
        plt.figure()
        plt.plot(np.arange(1, cfg.episodes + 1), np.array(reward_ovt), linewidth=1.5)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Average reward over episode")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        plt.savefig(os.path.join(save_dir, "reward_ovt.png"))
    
    elif args.algorithm == "PPO":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        save_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = PPO(env, episodes=cfg.episodes, gamma=cfg.gamma, epsilon=cfg.epsilon, lr=cfg.learning_rate, interval=cfg.interval, save_dir=save_dir, resume=args.resume)
        
        actor, critic, reward_ovt = agent.train()
        
        np.save(os.path.join(save_dir, "reward_ovt.npy"), reward_ovt)
        
        plt.figure()
        plt.plot(np.arange(1, len(reward_ovt) + 1), np.array(reward_ovt), linewidth=1.5)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Average reward over episode")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        plt.savefig(os.path.join(save_dir, "reward_ovt.png"))
    
    elif args.algorithm == "DQN":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        save_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = DQN(env, episodes=cfg.episodes, gamma=cfg.gamma, epsilon=cfg.epsilon, lr=cfg.learning_rate, interval=cfg.interval, save_dir=save_dir, resume=args.resume)
        
        q_net, reward_arr, reward_ovt = agent.train()
        
        np.save(os.path.join(save_dir, "reward_arr.npy"), reward_arr)
        np.save(os.path.join(save_dir, "reward_ovt.npy"), reward_ovt)
        
        plt.figure()
        plt.plot(np.arange(1, len(reward_ovt) + 1), np.array(reward_ovt), linewidth=1.5)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title("Average reward over episode")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        plt.savefig(os.path.join(save_dir, "reward_ovt.png"))