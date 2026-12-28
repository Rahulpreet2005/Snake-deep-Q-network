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
class RewardConfig:
    game_over: float = -10.0
    step: float = -0.05
    food: float = 10.0


@dataclass
class StepResult:
    state: List[float]
    reward: float
    done: bool
    score: int


class SnakeEnv:
    def __init__(
        self,
        width: int = 20,
        height: int = 20,
        seed: Optional[int] = None,
        rewards: Optional[RewardConfig] = None,
    ):
        self.width = width
        self.height = height
        self.rng = random.Random(seed)
        self.rewards = rewards or RewardConfig()
        self.snake: Deque[Point] = deque()
        self.direction: Direction = Direction.RIGHT
        self.food: Point = (0, 0)
        self.score: int = 0
        self.steps: int = 0
        self.reset()

    def reward_game_over(self) -> float:
        return self.rewards.game_over

    def reward_step(self) -> float:
        return self.rewards.step

    def reward_food(self) -> float:
        return self.rewards.food

    def reset(self) -> List[float]:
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
        opposite = Direction((self.direction + 2) % 4)
        if new_dir != opposite:
            self.direction = new_dir

    def is_collision(self, pt: Point) -> bool:
        x, y = pt
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return True
        body = list(self.snake)[:-1]
        return pt in body

    def step(self, action: Action) -> StepResult:
        self.steps += 1
        self.direction = self._turn(action)
        dx, dy = _DIR_VECTORS[self.direction]
        hx, hy = self.snake[0]
        new_head = (hx + dx, hy + dy)

        if self.is_collision(new_head):
            return StepResult(
                state=self.get_state(),
                reward=self.reward_game_over(),
                done=True,
                score=self.score,
            )

        self.snake.appendleft(new_head)

        if new_head == self.food:
            self.score += 1
            reward = self.reward_food()
            self._place_food()
        else:
            self.snake.pop()
            reward = self.reward_step()

        if self.steps > 100 * len(self.snake):
            return StepResult(
                state=self.get_state(),
                reward=self.reward_game_over(),
                done=True,
                score=self.score,
            )

        return StepResult(
            state=self.get_state(),
            reward=reward,
            done=False,
            score=self.score,
        )

    def step_direction(self, direction: Direction) -> StepResult:
        self.set_direction(direction)
        self.steps += 1
        dx, dy = _DIR_VECTORS[self.direction]
        hx, hy = self.snake[0]
        new_head = (hx + dx, hy + dy)

        if self.is_collision(new_head):
            return StepResult(
                state=self.get_state(),
                reward=self.reward_game_over(),
                done=True,
                score=self.score,
            )

        self.snake.appendleft(new_head)
        if new_head == self.food:
            self.score += 1
            reward = self.reward_food()
            self._place_food()
        else:
            self.snake.pop()
            reward = self.reward_step()

        return StepResult(
            state=self.get_state(),
            reward=reward,
            done=False,
            score=self.score,
        )

    def get_state(self) -> List[float]:
        """
        Stato a 11 valori:
        [0..2]  pericolo davanti, destra, sinistra
        [3..6]  direzione serpente (sinistra, destra, su, giu)
        [7..10] cibo rispetto alla testa (sinistra, destra, su, giu)
        """
        hx, hy = self.snake[0]

        def pt_in_dir(d: Direction) -> Point:
            dx, dy = _DIR_VECTORS[d]
            return (hx + dx, hy + dy)

        d_straight = self.direction
        d_left = Direction((self.direction - 1) % 4)
        d_right = Direction((self.direction + 1) % 4)

        danger_straight = float(self.is_collision(pt_in_dir(d_straight)))
        danger_right = float(self.is_collision(pt_in_dir(d_right)))
        danger_left = float(self.is_collision(pt_in_dir(d_left)))

        dir_l = float(self.direction == Direction.LEFT)
        dir_r = float(self.direction == Direction.RIGHT)
        dir_u = float(self.direction == Direction.UP)
        dir_d = float(self.direction == Direction.DOWN)

        fx, fy = self.food
        food_l = float(fx < hx)
        food_r = float(fx > hx)
        food_u = float(fy < hy)
        food_d = float(fy > hy)

        return [
            danger_straight,
            danger_right,
            danger_left,
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            food_l,
            food_r,
            food_u,
            food_d,
        ]
