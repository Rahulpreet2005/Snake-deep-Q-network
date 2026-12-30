import random
import numpy as np
import torch

FIXED_SEEDS = [42, 101, 202, 303, 404]
MAX_SEEDS = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def episode_seed(episode: int, seeds: list[int] = FIXED_SEEDS) -> int:
    # Rotazione deterministica: stesso episodio -> stesso seed
    return seeds[episode % len(seeds)]


def episode_seed_or_none(episode: int, seeds: list[int]) -> int | None:
    if not seeds:
        return None
    return episode_seed(episode, seeds)


def format_seeds(seeds: list[int]) -> str:
    return ", ".join(str(seed) for seed in seeds) if seeds else "none"


def parse_seeds(text: str) -> tuple[list[int], str | None]:
    raw = text.strip()
    if not raw:
        return [], None
    tokens = [tok for tok in raw.replace(";", ",").replace(" ", ",").split(",") if tok]
    seeds: list[int] = []
    for token in tokens:
        try:
            value = int(token)
        except ValueError:
            return [], f"Seed non valido: '{token}'"
        if value < 0:
            return [], f"Seed negativo non valido: '{token}'"
        if value not in seeds:
            seeds.append(value)
    if len(seeds) > MAX_SEEDS:
        return [], f"Troppi seed (massimo {MAX_SEEDS})"
    return seeds, None
