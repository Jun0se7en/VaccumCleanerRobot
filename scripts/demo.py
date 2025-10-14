import sys, os

# Lấy thư mục hiện tại của file Python
current_dir = os.path.dirname(os.path.abspath(__file__))

external_path = os.path.join(current_dir, "..")

# Thêm vào sys.path
sys.path.append(external_path)

from source import *

import pygame

def init_pygame(window_title="GridWorld", bg_color=(240,240,240)):
    pygame.init()
    pygame.display.set_caption(window_title)
    return bg_color

if __name__ == "__main__":
    
    cell_size = 32
    
    env = World(width = 10, height = 10, start = Pos(0, 0), goal = Pos(9, 9), max_steps=10000)
    
    # actions = [7, 7, 5, 5, 6, 6, 4, 4]
    # actions = [3,3,3,3,3,3,3,3,3,1,1,1,1,1,1,1,1,1]

    done = False
    _ = env.reset()
    init_pygame("GridWorld (Pygame)")
    screen = pygame.display.set_mode((env.WIDTH * cell_size, env.HEIGHT * cell_size))
    state = env.start
    i = 0

    while not done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                done = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_o:        # phím O -> thêm obstacle ngẫu nhiên
                    env.add_random_obstacles(n=1)
                elif event.key == pygame.K_p:      # phím D -> thêm bụi ngẫu nhiên
                    env.add_random_dust(n=1)
                elif event.key == pygame.K_r:      # phím R -> reset môi trường
                    state = env.reset()
                    i = 0
                    done = False
                elif event.key == pygame.K_w:
                    action = 1
                    state, reward, done = env.step(action)
                elif event.key == pygame.K_s:
                    action = 0
                    state, reward, done = env.step(action)
                elif event.key == pygame.K_a:
                    action = 2
                    state, reward, done = env.step(action)
                elif event.key == pygame.K_d:
                    action = 3
                    state, reward, done = env.step(action)
        # action = actions[i]
        # print(action)
        # sur_dust, sur_obs = scan_surroundings(state, 2, env.dust, env.obstacles, bounds=(env.WIDTH, env.HEIGHT), metric="chebyshev")
        # print("Surrounding dust:", sur_dust
        #       , " | Surrounding obstacles:", sur_obs)
        
        
        # if i % 2 == 0:
        #     env.add_random_obstacles(n=1)
        #     env.add_random_dust(n=1)
        
        env.render_pygame(screen, cell_size=cell_size, draw_grid=True)
        i += 1
    
    pygame.quit()