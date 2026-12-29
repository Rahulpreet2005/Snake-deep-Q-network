import random
import numpy as np
import torch

FIXED_SEEDS = [42, 101, 202, 303, 404]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def episode_seed(episode: int, seeds: list[int] = FIXED_SEEDS) -> int:
    # Rotazione deterministica: stesso episodio -> stesso seed
    return seeds[episode % len(seeds)]
