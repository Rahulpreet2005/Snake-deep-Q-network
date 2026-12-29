from collections import deque
from typing import Deque, Dict, List, NamedTuple, Optional, Set, Tuple

from snake_game import Action, Direction, SnakeEnv

Point = Tuple[int, int]

_DIR_VECTORS = {
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.UP: (0, -1),
}

_NEIGHBORS = ((1, 0), (-1, 0), (0, 1), (0, -1))

_CANDIDATE_ACTIONS = (Action.STRAIGHT, Action.TURN_RIGHT, Action.TURN_LEFT)

_HISTORY_SIZE = 12


class _MoveEval(NamedTuple):
    action: Action
    order: int
    space: int
    tail_reachable: bool
    tail_dist: int
    food_dist: Optional[int]
    apple_safe: bool
    manhattan: int
    loop_penalty: int


def _turn(direction: Direction, action: Action) -> Direction:
    if action == Action.TURN_RIGHT:
        return Direction((direction + 1) % 4)
    if action == Action.TURN_LEFT:
        return Direction((direction - 1) % 4)
    return direction


def _bfs(
    start: Point, blocked: Set[Point], width: int, height: int
) -> Tuple[Dict[Point, int], Dict[Point, Point]]:
    dist: Dict[Point, int] = {start: 0}
    parent: Dict[Point, Point] = {}
    queue = deque([start])

    while queue:
        x, y = queue.popleft()
        d = dist[(x, y)]
        for dx, dy in _NEIGHBORS:
            nx, ny = x + dx, y + dy
            nxt = (nx, ny)
            if (
                0 <= nx < width
                and 0 <= ny < height
                and nxt not in blocked
                and nxt not in dist
            ):
                dist[nxt] = d + 1
                parent[nxt] = (x, y)
                queue.append(nxt)

    return dist, parent


def _post_eat_safety(
    sim_snake: List[Point],
    food: Point,
    path: List[Point],
    width: int,
    height: int,
) -> bool:
    body: Deque[Point] = deque(sim_snake)
    for pt in path:
        body.appendleft(pt)
        if pt != food:
            body.pop()

    head = body[0]
    tail = body[-1]
    blocked = set(list(body)[1:-1])
    dist, _ = _bfs(head, blocked, width, height)

    tail_reachable = tail in dist
    safety_threshold = len(body)
    return tail_reachable or len(dist) >= safety_threshold


class HeuristicPlayer:
    """Giocatore deterministico: mela sicura con look-ahead, sopravvivenza coda/spazio e anti-loop."""

    def __init__(self) -> None:
        self._history: Deque[Point] = deque(maxlen=_HISTORY_SIZE)
        self._last_steps: Optional[int] = None

    def reset(self) -> None:
        self._history.clear()
        self._last_steps = None

    def _update_history(self, head: Point, steps: Optional[int]) -> None:
        if (
            self._last_steps is not None
            and steps is not None
            and steps <= self._last_steps
        ):
            self._history.clear()
        self._last_steps = steps

        if self._history:
            lx, ly = self._history[-1]
            if abs(head[0] - lx) + abs(head[1] - ly) != 1:
                self._history.clear()
        self._history.append(head)

    def _loop_penalty(self, pos: Point) -> int:
        hist = list(self._history)
        n = len(hist)
        penalty = 0
        for i, p in enumerate(hist):
            if p == pos:
                age = n - 1 - i
                penalty += max(1, 6 - age)
        return penalty

    def choose_action(self, env: SnakeEnv) -> Action:
        snake: List[Point] = list(env.snake)
        hx, hy = snake[0]
        current_dir = env.direction
        food = env.food
        width, height = env.width, env.height

        self._update_history((hx, hy), getattr(env, "steps", None))

        has_food = 0 <= food[0] < width and 0 <= food[1] < height
        candidates: List[_MoveEval] = []

        for order, action in enumerate(_CANDIDATE_ACTIONS):
            new_dir = _turn(current_dir, action)
            dx, dy = _DIR_VECTORS[new_dir]
            next_pos = (nx, ny) = (hx + dx, hy + dy)

            if not (0 <= nx < width and 0 <= ny < height) or next_pos in snake[:-1]:
                continue

            manhattan = abs(nx - food[0]) + abs(ny - food[1]) if has_food else 0
            ate = has_food and next_pos == food
            sim_snake = [next_pos] + (snake if ate else snake[:-1])
            sim_tail = sim_snake[-1]
            blocked = set(sim_snake[1:-1])

            dist, parent = _bfs(next_pos, blocked, width, height)
            space = len(dist)
            tail_dist = dist.get(sim_tail)
            tail_reachable = tail_dist is not None

            food_dist = dist.get(food) if has_food else None
            apple_safe = False
            if food_dist is not None:
                path: List[Point] = []
                cur = food
                while cur != next_pos:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                apple_safe = _post_eat_safety(
                    sim_snake, food, path, width, height
                )

            candidates.append(
                _MoveEval(
                    action=action,
                    order=order,
                    space=space,
                    tail_reachable=tail_reachable,
                    tail_dist=tail_dist if tail_reachable else width * height + 1,
                    food_dist=food_dist,
                    apple_safe=apple_safe,
                    manhattan=manhattan,
                    loop_penalty=self._loop_penalty(next_pos),
                )
            )

        if not candidates:
            return Action.STRAIGHT

        apple_moves = [m for m in candidates if m.apple_safe]
        if apple_moves:
            best = min(
                apple_moves,
                key=lambda m: (m.food_dist, m.loop_penalty, m.manhattan, m.order),
            )
            return best.action

        tail_safe = [m for m in candidates if m.tail_reachable]
        pool = tail_safe if tail_safe else candidates
        best = min(
            pool,
            key=lambda m: (
                -(m.space - 2 * m.loop_penalty),
                m.tail_dist,
                m.order,
            ),
        )
        return best.action

    def select_action(self, env: SnakeEnv) -> Action:
        return self.choose_action(env)
