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

import pygame

def init_pygame(window_title="GridWorld", bg_color=(240,240,240)):
    pygame.init()
    pygame.display.set_caption(window_title)
    return bg_color

def parse_args():
    parser = argparse.ArgumentParser(description="Train Options")
    parser.add_argument("--algorithm", type=str, required=True, help="Choose algorithm: monte-carlo, qlearning, DQN, ActorCritic, PPO")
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
    
    if args.algorithm == "montecarlo":
        
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        checkpoint_dir = os.path.join(args.save_path, args.algorithm)
        
        if not os.path.exists(os.path.join(checkpoint_dir, "Q_table.npy")):
            raise ValueError("No trained model found. Please train the model first.")
        
        Q_table = np.load(os.path.join(checkpoint_dir, "Q_table.npy"))
        
        cell_size = 32
        
        done = False
        _ = env.reset()
        init_pygame("GridWorld (Pygame)")
        screen = pygame.display.set_mode((env.WIDTH * cell_size, env.HEIGHT * cell_size))
        state = env.start
        i = 0
        actions = []
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_o:        # phím O -> thêm obstacle ngẫu nhiên
                        env.add_random_obstacles(n=1)
                    elif event.key == pygame.K_d:      # phím D -> thêm bụi ngẫu nhiên
                        env.add_random_dust(n=1)
            action = np.argmax(Q_table[state.x, state.y])
            state, reward, done = env.step(action)
            
            # if i % 10 == 0:
            #     env.add_random_obstacles(n=1)
            #     env.add_random_dust(n=1)
            
            env.render_pygame(screen, cell_size=cell_size, draw_grid=True)
            
            actions.append(action)
            
            i += 1
        
        print("List of actions:", actions)
        
        pygame.quit()
    
    elif args.algorithm == "qlearning":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        checkpoint_dir = os.path.join(args.save_path, args.algorithm)
        
        if not os.path.exists(os.path.join(checkpoint_dir, "Q_table.npy")):
            raise ValueError("No trained model found. Please train the model first.")
        
        Q_table = np.load(os.path.join(checkpoint_dir, "Q_table.npy"))
        
        cell_size = 32
        
        done = False
        _ = env.reset()
        init_pygame("GridWorld (Pygame)")
        screen = pygame.display.set_mode((env.WIDTH * cell_size, env.HEIGHT * cell_size))
        state = env.start
        i = 0
        actions = []
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_o:        # phím O -> thêm obstacle ngẫu nhiên
                        env.add_random_obstacles(n=1)
                    elif event.key == pygame.K_d:      # phím D -> thêm bụi ngẫu nhiên
                        env.add_random_dust(n=1)
                        
            action = np.argmax(Q_table[state.x, state.y])
            state, reward, done = env.step(action)
            
            # if i % 10 == 0:
            #     env.add_random_obstacles(n=1)
            #     env.add_random_dust(n=1)
            
            env.render_pygame(screen, cell_size=cell_size, draw_grid=True)
            
            actions.append(action)
            
            i += 1
        
        print("List of actions:", actions)
        
        pygame.quit()
    
    elif args.algorithm == "PPO":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        checkpoint_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = PPO(env, save_dir=checkpoint_dir, resume = True, play=True)
        
        cell_size = 32
        
        done = False
        _ = env.reset()
        init_pygame("GridWorld (Pygame)")
        screen = pygame.display.set_mode((env.WIDTH * cell_size, env.HEIGHT * cell_size))
        state = env.start
        i = 0
        actions = []
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_o:        # phím O -> thêm obstacle ngẫu nhiên
                        env.add_random_obstacles(n=1)
                    elif event.key == pygame.K_d:      # phím D -> thêm bụi ngẫu nhiên
                        env.add_random_dust(n=1)
            action = agent.play(state)
            state, reward, done = env.step(action)
            
            # if i % 10 == 0:
            #     env.add_random_obstacles(n=1)
            #     env.add_random_dust(n=1)
            
            env.render_pygame(screen, cell_size=cell_size, draw_grid=True)
            
            actions.append(action)
            
            i += 1
        
        print("List of actions:", actions)
        
        pygame.quit()
    
    elif args.algorithm == "DQN":
        if not os.path.exists(os.path.join(args.save_path, args.algorithm)):
            os.makedirs(os.path.join(args.save_path, args.algorithm))
        
        checkpoint_dir = os.path.join(args.save_path, args.algorithm)
        
        agent = DQN(env, save_dir=checkpoint_dir, resume = True, play=True)
        
        cell_size = 32
        
        done = False
        _ = env.reset()
        init_pygame("GridWorld (Pygame)")
        screen = pygame.display.set_mode((env.WIDTH * cell_size, env.HEIGHT * cell_size))
        state = env.start
        i = 0
        actions = []
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    done = True
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_o:        # phím O -> thêm obstacle ngẫu nhiên
                        env.add_random_obstacles(n=1)
                    elif event.key == pygame.K_d:      # phím D -> thêm bụi ngẫu nhiên
                        env.add_random_dust(n=1)
            action = agent.play(state)
            state, reward, done = env.step(action)
            
            # if i % 10 == 0:
            #     env.add_random_obstacles(n=1)
            #     env.add_random_dust(n=1)
            
            env.render_pygame(screen, cell_size=cell_size, draw_grid=True)
            
            actions.append(action)
            
            i += 1
        
        print("List of actions:", actions)
        
        pygame.quit()
        
        
