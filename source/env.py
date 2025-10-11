import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass
import random
import numpy as np
import time
from tqdm import tqdm
import pygame
from collections import defaultdict

@dataclass(frozen=True)
class Pos:
    x: int
    y: int

class World:
    ACTIONS = {
        0: (0, -1),  # DOWN
        1: (0,  1),  # UP
        2: (-1, 0),  # LEFT
        3: (1,  0),  # RIGHT
        4: (-1, 1), # UP LEFT
        5: (1, 1), # UP RIGHT
        6: (-1, -1), # DOWN LEFT
        7: (1, -1), # DOWN RIGHT
    }

    def __init__(self,
                 start=Pos(0, 2),
                 goal=Pos(4, 2),
                 obstacles=None,
                 dust=None,
                 step_cost=-1.0,
                 goal_reward=20,
                 max_steps=50,
                 max_obstacles=8,
                 max_dust=8,
                 fps=5,
                 width = 5,
                 height = 3):
        if obstacles is None:
            obstacles = [Pos(2,1), Pos(2,2)]
        if dust is None:
            dust = [Pos(3, 2), Pos(4, 0)]
        self.start = start
        self.goal = goal
        self.p_dust = set(dust)
        self.dust = set(dust)
        self.obstacles = set(obstacles)
        self.step_cost = step_cost
        self.goal_reward = goal_reward
        self.max_dust = max_dust
        self.max_obstacles = max_obstacles
        self.max_steps = max_steps
        self.fps = fps
        self.WIDTH = width
        self.HEIGHT = height
        self.first_reach = False
        self.visit_counts = defaultdict(int)
        self.reset()

    def reset(self):
        self.pos = Pos(self.start.x, self.start.y)
        self.dust = self.p_dust.copy()
        self.steps = 0
        self.first_reach = False
        self.out_bound = False
        self.visit_counts = defaultdict(int)
        return self.pos

    def in_bounds(self, p: Pos) -> bool:
        return 0 <= p.x < self.WIDTH and 0 <= p.y < self.HEIGHT

    def is_blocked(self, p: Pos) -> bool:
        return p in self.obstacles

    def is_dust(self, p: Pos) -> bool:
        return p in self.dust
    
    def check_terminated(self, p: Pos) -> bool:
        if self.first_reach and p == self.start:
            return True
        return False
    
    def step(self, action: int):
        self.visit_counts[self.pos] += 1
        cost = self.step_cost
        dx, dy = self.ACTIONS[action]
        candidate = Pos(self.pos.x + dx, self.pos.y + dy)
        # Check if reached obstacle
        if self.in_bounds(candidate) and not self.is_blocked(candidate):
            self.pos = candidate
        # Check if reached dust
        if self.is_dust(self.pos):
            self.dust.discard(self.pos)
            cost += 5
        self.steps += 1
        # Check first reach
        if self.pos == self.goal:
            self.first_reach = True
        # Check terminated
        if self.check_terminated(self.pos):
            return self.pos, self.goal_reward, True
        done = self.steps >= self.max_steps
        return self.pos, cost, done

    def add_random_obstacles(self, n=1):
        
        if len(self.obstacles) < self.max_obstacles:
            all_invalid = {self.start, self.goal, *self.obstacles, *self.dust}
            
            valid_points = [
                Pos(x, y)
                for x in range(self.WIDTH)
                for y in range(self.HEIGHT)
                if Pos(x, y) not in all_invalid
            ]
            
            for i in range(n):
                point = random.choice(valid_points)
                self.obstacles.add(point)
                valid_points.remove(point)
    
    def add_random_dust(self, n=1):
        
        if len(self.dust) < self.max_dust:
            all_invalid = {self.start, self.goal, *self.obstacles, *self.dust}
            
            valid_points = [
                Pos(x, y)
                for x in range(self.WIDTH)
                for y in range(self.HEIGHT)
                if Pos(x, y) not in all_invalid
            ]
            
            for i in range(n):
                point = random.choice(valid_points)
                self.dust.add(point)
                valid_points.remove(point)
    
    def render_pygame(self, surface=None, cell_size=32, draw_grid=True):
        """
        Vẽ thế giới dạng lưới bằng Pygame.
        - Giữ quy ước: tọa độ màn hình y = (HEIGHT - 1 - y_logic) * cell_size 
        - Nếu 'surface' None, hàm sẽ tự tạo cửa sổ
        """
        w_px = self.WIDTH * cell_size
        h_px = self.HEIGHT * cell_size

        # Tạo cửa sổ nếu chưa có
        created_surface = False
        if surface is None:
            surface = pygame.display.set_mode((w_px, h_px))
            created_surface = True

        # Màu sắc (có thể chỉnh theo ý)
        COLOR_BG     = (245, 245, 245)
        COLOR_GRID   = (210, 210, 210)
        COLOR_START  = (255, 165, 0)   # orange
        COLOR_GOAL   = (0, 160, 0)     # green
        COLOR_OBS    = (40, 40, 40)    # black-ish
        COLOR_DUST   = (220, 200, 0)   # yellow-ish
        COLOR_AGENT  = (30, 90, 255)   # blue

        # Clear background
        surface.fill(COLOR_BG)

        # Vẽ grid
        if draw_grid:
            for x in range(self.WIDTH + 1):
                X = x * cell_size
                pygame.draw.line(surface, COLOR_GRID, (X, 0), (X, h_px), 1)
            for y in range(self.HEIGHT + 1):
                Y = y * cell_size
                pygame.draw.line(surface, COLOR_GRID, (0, Y), (w_px, Y), 1)

        # Helper: logic (x,y) -> pixel rect
        def cell_rect(x, y):
            # Lật trục y để (0,0) là góc dưới-trái giống matplotlib của bạn
            screen_y = (self.HEIGHT - 1 - y) * cell_size
            return pygame.Rect(x * cell_size, screen_y, cell_size, cell_size)

        # Start
        sx, sy = self.start.x, self.start.y
        pygame.draw.rect(surface, COLOR_START, cell_rect(sx, sy))

        # Obstacles
        for o in self.obstacles:
            pygame.draw.rect(surface, COLOR_OBS, cell_rect(o.x, o.y))

        # Dust
        for d in self.dust:
            pygame.draw.rect(surface, COLOR_DUST, cell_rect(d.x, d.y))

        # Goal
        gx, gy = self.goal.x, self.goal.y
        pygame.draw.rect(surface, COLOR_GOAL, cell_rect(gx, gy))

        # Agent (vẽ hình tròn ở giữa ô)
        ax = self.pos.x
        ay = self.pos.y
        center_px = (
            ax * cell_size + cell_size // 2,
            (self.HEIGHT - 1 - ay) * cell_size + cell_size // 2
        )
        radius = max(3, cell_size // 3)
        pygame.draw.circle(surface, COLOR_AGENT, center_px, radius)

        # Flip ra màn hình
        pygame.display.flip()

        # Duy trì FPS nếu bạn muốn “điều khiển tốc độ khung hình” ở đây
        if not hasattr(self, "_clock"):
            self._clock = pygame.time.Clock()
        self._clock.tick(self.fps)

        # Trả về surface nếu muốn tái sử dụng
        return surface