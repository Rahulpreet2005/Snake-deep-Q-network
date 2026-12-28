from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import random
from typing import Deque, List, Optional, Tuple

Point = Tuple[int, int]


class Action(IntEnum):
    STRAIGHT = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2


class Direction(IntEnum):
    RIGHT = 0
    DOWN = 1
    LEFT = 2
    UP = 3


_DIR_VECTORS = {
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.UP: (0, -1),
}


@dataclass
class StepResult:
    state: List[int]
    reward: float
    done: bool
    score: int


class SnakeEnv:
    def __init__(self, width: int = 20, height: int = 20, seed: Optional[int] = None):
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.snake: Deque[Point] = deque()
        self.direction: Direction = Direction.RIGHT
        self.food: Point = (0, 0)
        self.score: int = 0
        self.steps: int = 0
        self.reset()

    def reset(self) -> List[int]:
        cx, cy = self.width // 2, self.height // 2
        self.snake = deque([(cx, cy), (cx - 1, cy), (cx - 2, cy)])
        self.direction = Direction.RIGHT
        self.score = 0
        self.steps = 0
        self._place_food()
        return self.get_state()

    def _place_food(self) -> None:
        occupied = set(self.snake)
        free = [
            (x, y)
            for x in range(self.width)
            for y in range(self.height)
            if (x, y) not in occupied
        ]
        self.food = self.rng.choice(free) if free else (-1, -1)

    def _turn(self, action: Action) -> Direction:
        if action == Action.TURN_RIGHT:
            return Direction((self.direction + 1) % 4)
        if action == Action.TURN_LEFT:
            return Direction((self.direction - 1) % 4)
        return self.direction

    def set_direction(self, new_dir: Direction) -> None:
        """Per controllo manuale: impedisce l'inversione a 180° sul posto."""
        opposite = Direction((self.direction + 2) % 4)
        if new_dir != opposite:
            self.direction = new_dir

    def is_collision(self, pt: Point) -> bool:
        x, y = pt
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        # Consente di muoversi verso l'ultima coda se non si sta mangiando
        body = list(self.snake)[:-1]
        return pt in body

    def step(self, action: Action) -> StepResult:
        self.steps += 1
        self.direction = self._turn(action)
        dx, dy = _DIR_VECTORS[self.direction]
        hx, hy = self.snake[0]
        new_head = (hx + dx, hy + dy)

        if self.is_collision(new_head):
            return StepResult(self.get_state(), reward=-10.0, done=True, score=self.score)

        self.snake.appendleft(new_head)

        if new_head == self.food:
            self.score += 1
            reward = 10.0
            self._place_food()
        else:
            self.snake.pop()
            reward = -0.01

        # Limite anti-loop infinito utile per l'addestramento AI
        if self.steps > 100 * len(self.snake):
            return StepResult(self.get_state(), reward=-5.0, done=True, score=self.score)

        return StepResult(self.get_state(), reward=reward, done=False, score=self.score)

    def step_direction(self, direction: Direction) -> StepResult:
        """Variante comoda per il gioco manuale con frecce/WASD."""
        self.set_direction(direction)
        self.steps += 1
        dx, dy = _DIR_VECTORS[self.direction]
        hx, hy = self.snake[0]
        new_head = (hx + dx, hy + dy)

        if self.is_collision(new_head):
            return StepResult(self.get_state(), reward=-10.0, done=True, score=self.score)

        self.snake.appendleft(new_head)
        if new_head == self.food:
            self.score += 1
            reward = 10.0
            self._place_food()
        else:
            self.snake.pop()
            reward = 0.0

        return StepResult(self.get_state(), reward=reward, done=False, score=self.score)

    def get_state(self) -> List[int]:
        """Stato compatto (11 feature) pronto per RL/DQN."""
        hx, hy = self.snake[0]
        dir_l = self.direction == Direction.LEFT
        dir_r = self.direction == Direction.RIGHT
        dir_u = self.direction == Direction.UP
        dir_d = self.direction == Direction.DOWN

        def pt_in_dir(d: Direction) -> Point:
            dx, dy = _DIR_VECTORS[d]
            return (hx + dx, hy + dy)

        d_straight = self.direction
        d_left = Direction((self.direction - 1) % 4)
        d_right = Direction((self.direction + 1) % 4)

        danger_straight = int(self.is_collision(pt_in_dir(d_straight)))
        danger_right = int(self.is_collision(pt_in_dir(d_right)))
        danger_left = int(self.is_collision(pt_in_dir(d_left)))

        fx, fy = self.food
        return [
            danger_straight,
            danger_right,
            danger_left,
            int(dir_l),
            int(dir_r),
            int(dir_u),
            int(dir_d),
            int(fx < hx),
            int(fx > hx),
            int(fy < hy),
            int(fy > hy),
        ]
