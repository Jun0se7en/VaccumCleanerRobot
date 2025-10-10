from typing import Set, Tuple, Optional
from .env import Pos

def neighborhood(pos: Pos,
                 radius: int,
                 bounds: Optional[Tuple[int, int]] = None,
                 metric: str = "chebyshev") -> Set[Pos]:
    """
    Trả về tập các ô trong bán kính 'radius' quanh 'pos'.
    metric: 'chebyshev' (mặc định) hoặc 'manhattan'.
    bounds: (WIDTH, HEIGHT) nếu muốn cắt theo biên bản đồ.
    """
    W = H = None
    if bounds is not None:
        W, H = bounds

    cells: Set[Pos] = set()
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue

            if metric == "manhattan":
                if abs(dx) + abs(dy) > radius:
                    continue
            elif metric == "chebyshev":
                if max(abs(dx), abs(dy)) > radius:
                    continue
            else:
                raise ValueError("Invalid metric. Choose 'chebyshev' or 'manhattan'.")

            x, y = pos.x + dx, pos.y + dy
            if W is not None:
                if not (0 <= x < W and 0 <= y < H):
                    continue

            cells.add(Pos(x, y))

    return cells

def scan_surroundings(current: Pos,
                      radius: int,
                      dust: Set[Pos],
                      obstacles: Set[Pos],
                      bounds: Optional[Tuple[int, int]] = None,
                      metric: str = "chebyshev") -> Tuple[Set[Pos], Set[Pos]]:
    """
    Trả về (nearby_dust, nearby_obstacles) là 2 subset quanh 'current'
    trong bán kính 'radius', cắt theo biên nếu 'bounds' được cung cấp.
    """
    cells = neighborhood(current, radius, bounds=bounds, metric=metric)
    return (cells & dust, cells & obstacles)