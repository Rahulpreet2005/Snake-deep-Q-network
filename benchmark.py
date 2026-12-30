from dataclasses import dataclass
from typing import Callable, List, Optional

from heuristic_player import HeuristicPlayer
from reporting import BenchmarkRow, RunMetadata
from seeds import episode_seed_or_none, set_seed
from snake_game import SnakeEnv

MAX_EPISODE_STEPS = 10_000


def _avg(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _fmt(value: Optional[float], decimals: int = 2) -> str:
    return f"{value:.{decimals}f}" if value is not None else "N/D"


def _fmt_int(value: Optional[int]) -> str:
    return str(value) if value is not None else "N/D"


@dataclass
class BenchmarkMetrics:
    games: int
    dqn_avg_score: Optional[float]
    dqn_avg_steps: Optional[float]
    dqn_best_score: Optional[int]
    dqn_best_steps: Optional[int]
    heuristic_avg_score: Optional[float]
    heuristic_avg_steps: Optional[float]
    heuristic_best_score: Optional[int]
    heuristic_best_steps: Optional[int]
    delta_avg_score: Optional[float]
    wins: int
    ties: int
    losses: int

    def display_lines(self) -> List[str]:
        comparison = (
            f"{self.wins} / {self.ties} / {self.losses}" if self.games else "N/D"
        )
        return [
            f"DQN · media punteggio: {_fmt(self.dqn_avg_score)}",
            f"DQN · sopravvivenza media (step): {_fmt(self.dqn_avg_steps, 1)}",
            f"DQN · best punteggio / step: {_fmt_int(self.dqn_best_score)} / {_fmt_int(self.dqn_best_steps)}",
            f"Euristico · media punteggio: {_fmt(self.heuristic_avg_score)}",
            f"Euristico · sopravvivenza media (step): {_fmt(self.heuristic_avg_steps, 1)}",
            f"Euristico · best punteggio / step: {_fmt_int(self.heuristic_best_score)} / {_fmt_int(self.heuristic_best_steps)}",
            f"Delta media punteggio (DQN - Euristico): {_fmt(self.delta_avg_score)}",
            f"Vittorie / Pareggi / Sconfitte: {comparison}",
        ]

    def report_lines(self, meta: RunMetadata) -> List[str]:
        checkpoint_ref = (
            f"{meta.checkpoint} (episodi: "
            f"{meta.checkpoint_episodes if meta.checkpoint_episodes is not None else 'N/D'})"
            if meta.checkpoint
            else "N/D"
        )
        if self.heuristic_avg_score is None:
            comparison = (
                "Confronto euristico: N/D (nessun seed fisso)"
                if not meta.seeds
                else "Confronto euristico: N/D (nessuna partita completata)"
            )
        else:
            comparison = "Confronto euristico: sugli stessi seed"
        return [
            f"Partite completate: {self.games} / {meta.n_games if meta.n_games is not None else 'N/D'}",
            *self.display_lines(),
            f"Riferimento training: {checkpoint_ref}",
            comparison,
        ]


class BenchmarkSession:
    def __init__(
        self,
        meta: RunMetadata,
        env_factory: Callable[[Optional[int]], SnakeEnv],
        action_fn: Callable[[SnakeEnv], int],
        n_games: int,
        seeds: List[int],
    ) -> None:
        self.meta = meta
        self.env_factory = env_factory
        self.action_fn = action_fn
        self.n_games = n_games
        self.seeds = list(seeds)
        self.rows: List[BenchmarkRow] = []
        self._heuristic = HeuristicPlayer()

    @property
    def completed(self) -> int:
        return len(self.rows)

    @property
    def done(self) -> bool:
        return len(self.rows) >= self.n_games

    def _run_dqn(self, seed: Optional[int]) -> tuple[int, int]:
        env = self.env_factory(seed)
        for _ in range(MAX_EPISODE_STEPS):
            action = self.action_fn(env)
            res = env.step(action)
            if res.done:
                break
        return env.score, env.steps

    def _run_heuristic(self, seed: int) -> tuple[int, int]:
        env = self.env_factory(seed)
        self._heuristic.reset()
        for _ in range(MAX_EPISODE_STEPS):
            action = self._heuristic.choose_action(env)
            res = env.step(action)
            if res.done:
                break
        return env.score, env.steps

    def step_episode(self) -> Optional[BenchmarkRow]:
        if self.done:
            return None
        index = len(self.rows)
        seed = episode_seed_or_none(index, self.seeds)
        if seed is not None:
            set_seed(seed)

        dqn_score, dqn_steps = self._run_dqn(seed)
        heur_score: Optional[int] = None
        heur_steps: Optional[int] = None
        if seed is not None:
            heur_score, heur_steps = self._run_heuristic(seed)

        row = BenchmarkRow(
            episode=index + 1,
            seed=seed,
            dqn_score=dqn_score,
            dqn_steps=dqn_steps,
            heuristic_score=heur_score,
            heuristic_steps=heur_steps,
        )
        self.rows.append(row)
        self.meta.completed = len(self.rows)
        return row

    def metrics(self) -> BenchmarkMetrics:
        dqn_scores = [r.dqn_score for r in self.rows]
        dqn_steps = [r.dqn_steps for r in self.rows]
        heur_rows = [r for r in self.rows if r.heuristic_score is not None]
        heur_scores = [r.heuristic_score for r in heur_rows if r.heuristic_score is not None]
        heur_steps = [r.heuristic_steps for r in heur_rows if r.heuristic_steps is not None]

        wins = sum(
            1
            for r in heur_rows
            if r.heuristic_score is not None and r.dqn_score > r.heuristic_score
        )
        losses = sum(
            1
            for r in heur_rows
            if r.heuristic_score is not None and r.dqn_score < r.heuristic_score
        )
        ties = len(heur_rows) - wins - losses
        dqn_avg = _avg([float(v) for v in dqn_scores])
        heur_avg = _avg([float(v) for v in heur_scores])
        delta = (
            dqn_avg - heur_avg
            if dqn_avg is not None and heur_avg is not None
            else None
        )
        return BenchmarkMetrics(
            games=len(self.rows),
            dqn_avg_score=dqn_avg,
            dqn_avg_steps=_avg([float(v) for v in dqn_steps]),
            dqn_best_score=max(dqn_scores) if dqn_scores else None,
            dqn_best_steps=max(dqn_steps) if dqn_steps else None,
            heuristic_avg_score=heur_avg,
            heuristic_avg_steps=_avg([float(v) for v in heur_steps]),
            heuristic_best_score=max(heur_scores) if heur_scores else None,
            heuristic_best_steps=max(heur_steps) if heur_steps else None,
            delta_avg_score=delta,
            wins=wins,
            ties=ties,
            losses=losses,
        )
