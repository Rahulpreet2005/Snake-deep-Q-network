from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import csv
import pygame

from seeds import format_seeds
from snake_game import CHECKPOINT_AI1, CHECKPOINT_AI2, RewardConfig

PRESET_ORIGINAL = "Originale"
PRESET_DISTANZA = "Distanza"
PRESET_SHAPING = "Shaping"
PRESET_NAMES = [PRESET_ORIGINAL, PRESET_DISTANZA, PRESET_SHAPING]

REWARD_PRESETS: Dict[str, RewardConfig] = {
    PRESET_ORIGINAL: RewardConfig(
        game_over=-10.0, step=-0.05, food=10.0, distance_shaping=0.0
    ),
    PRESET_DISTANZA: RewardConfig(
        game_over=-10.0, step=-0.01, food=10.0, distance_shaping=0.05
    ),
    PRESET_SHAPING: RewardConfig(
        game_over=-10.0, step=-0.02, food=15.0, distance_shaping=0.25
    ),
}

DEFAULT_PROFILE = {"ai1": PRESET_ORIGINAL, "ai2": PRESET_SHAPING}
MODEL_LABELS = {"ai1": "AI 1 (11 feature)", "ai2": "AI 2 (CNN 4 canali)"}
CHECKPOINTS = {"ai1": CHECKPOINT_AI1, "ai2": CHECKPOINT_AI2}

TRAINING_DATA_DIR = Path("training_data")

_FONT_PATHS = {
    "regular": "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
    "semibold": "/usr/share/fonts/google-noto/NotoSans-SemiBold.ttf",
    "bold": "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
}

_PNG_BG = (14, 18, 28)
_PNG_PANEL = (22, 27, 40)
_PNG_BORDER = (50, 58, 80)
_PNG_TEXT = (238, 241, 248)
_PNG_MUTED = (148, 158, 180)
_PNG_ACCENT = (96, 162, 250)
_PNG_GREEN = (86, 228, 150)
_PNG_CYAN = (92, 204, 222)
_PNG_AMBER = (250, 204, 21)

TRAINING_COLORS: Dict[str, Tuple[int, int, int]] = {
    "panel": _PNG_PANEL,
    "border": (48, 56, 78),
    "grid": (38, 46, 64),
    "text": _PNG_TEXT,
    "muted": _PNG_MUTED,
    "score": (132, 148, 178),
    "average": _PNG_GREEN,
    "best": _PNG_AMBER,
}


@dataclass
class BenchmarkRow:
    episode: int
    seed: Optional[int]
    dqn_score: int
    dqn_steps: int
    heuristic_score: Optional[int] = None
    heuristic_steps: Optional[int] = None


@dataclass
class TrainingSeries:
    scores: List[Tuple[int, float]] = field(default_factory=list)
    averages: List[Tuple[int, float]] = field(default_factory=list)
    bests: List[Tuple[int, float]] = field(default_factory=list)
    _stride: int = 1
    _seen: int = 0
    max_points: int = 900

    def add_episode(self, episode: int, score: int, best: int) -> None:
        self._seen += 1
        if self._seen % self._stride == 0:
            self.scores.append((episode, float(score)))
            self.bests.append((episode, float(best)))
            if len(self.scores) > self.max_points:
                self.scores = self.scores[::2]
                self.bests = self.bests[::2]
                self._stride *= 2

    def add_average(self, cycle: int, value: float) -> None:
        self.averages.append((cycle, float(value)))
        if len(self.averages) > self.max_points:
            self.averages = self.averages[::2]


@dataclass
class RunMetadata:
    ai: str
    mode: str
    reward_profile: str
    seeds: List[int]
    device: str = "N/D"
    checkpoint: str = ""
    checkpoint_episodes: Optional[int] = None
    n_games: Optional[int] = None
    completed: int = 0
    timestamp: str = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    @property
    def model(self) -> str:
        return "AI1" if self.ai == "ai1" else "AI2"

    @property
    def model_label(self) -> str:
        return MODEL_LABELS.get(self.ai, self.model)

    @property
    def rewards(self) -> RewardConfig:
        return REWARD_PRESETS[self.reward_profile]

    def header_lines(self) -> List[str]:
        lines = [
            f"# Report Snake DQN · {self.timestamp}",
            f"# Model: {self.model} | {self.model_label}",
            f"# Mode: {self.mode}",
            f"# Checkpoint: {self.checkpoint or 'N/D'}",
            f"# Checkpoint episodes: "
            f"{self.checkpoint_episodes if self.checkpoint_episodes is not None else 'N/D'}",
            f"# Seeds: {format_seeds(self.seeds)}",
            f"# Reward profile: {self.reward_profile}",
            f"# Reward config: {format_reward_config(self.rewards)}",
            f"# Device: {self.device or 'N/D'}",
        ]
        if self.mode == "benchmark":
            lines.append(
                f"# N partite: {self.n_games if self.n_games is not None else 'N/D'}"
            )
            lines.append(f"# Partite completate: {self.completed}")
        return lines

    def png_lines(self) -> List[str]:
        episodes = (
            str(self.checkpoint_episodes)
            if self.checkpoint_episodes is not None
            else "N/D"
        )
        lines = [
            f"{self.model} · {self.model_label} · {self.mode}",
            f"Seeds: {format_seeds(self.seeds)}",
            f"Reward: {self.reward_profile} ({format_reward_config(self.rewards)})",
            f"Checkpoint: {self.checkpoint or 'N/D'} · episodi: {episodes}",
            f"Device: {self.device or 'N/D'}",
        ]
        if self.mode == "benchmark":
            lines.append(
                f"N partite: {self.n_games if self.n_games is not None else 'N/D'}"
                f" · completate: {self.completed}"
            )
        return lines


def format_reward_config(cfg: RewardConfig) -> str:
    return (
        f"game_over={cfg.game_over:g}, step={cfg.step:g}, "
        f"food={cfg.food:g}, distance_shaping={cfg.distance_shaping:g}"
    )


def _font(size: int, bold: bool = False) -> pygame.font.Font:
    if not pygame.font.get_init():
        pygame.font.init()
    key = "bold" if bold else "regular"
    path = _FONT_PATHS.get(key)
    if path and Path(path).is_file():
        return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def draw_training_chart(
    target: pygame.Surface,
    rect: pygame.Rect,
    series: TrainingSeries,
    font_tick: pygame.font.Font,
    font_legend: pygame.font.Font,
    colors: Optional[Dict[str, Tuple[int, int, int]]] = None,
) -> None:
    c = dict(TRAINING_COLORS)
    if colors:
        c.update(colors)
    pygame.draw.rect(target, c["panel"], rect, border_radius=12)
    pygame.draw.rect(target, c["border"], rect, width=1, border_radius=12)

    left_m, right_m, top_m, bottom_m = 84, 36, 84, 58
    inner = pygame.Rect(
        rect.x + left_m,
        rect.y + top_m,
        rect.w - left_m - right_m,
        rect.h - top_m - bottom_m,
    )
    if inner.w <= 20 or inner.h <= 20:
        return

    legend_y = rect.y + 20
    legend_items = [
        ("Score episodio", c["score"], 2, True),
        ("Average", c["average"], 3, False),
        ("Best cumulativo", c["best"], 2, False),
    ]
    legend_x = inner.x
    for label, color, width, dotted in legend_items:
        if dotted:
            for seg in range(0, 26, 7):
                pygame.draw.line(target, c["score"], (legend_x + seg, legend_y), (legend_x + min(seg + 4, 26), legend_y), 2)
        else:
            pygame.draw.line(target, color, (legend_x, legend_y), (legend_x + 26, legend_y), width)
        txt = font_legend.render(label, True, c["text"])
        target.blit(txt, (legend_x + 34, legend_y - txt.get_height() // 2))
        legend_x += 34 + txt.get_width() + 34

    axis_y = font_tick.render("Punteggio", True, c["muted"])
    target.blit(axis_y, (rect.x + 14, rect.y + top_m - 24))
    axis_x = font_tick.render("Ciclo", True, c["muted"])
    target.blit(axis_x, (inner.right - axis_x.get_width(), inner.bottom + 28))

    all_pts = list(series.scores) + list(series.averages) + list(series.bests)
    if not all_pts:
        empty = font_legend.render("Nessun dato disponibile (N/D)", True, c["muted"])
        target.blit(empty, empty.get_rect(center=inner.center))
        return

    vals = [v for _, v in all_pts]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-6:
        lo -= 1.0
        hi += 1.0
    else:
        pad = (hi - lo) * 0.14
        lo -= pad
        hi += pad

    all_x = [x for x, _ in all_pts]
    first_x, last_x = float(min(all_x)), float(max(all_x))
    span = max(1.0, last_x - first_x)

    def project(points: Sequence[Tuple[int, float]]) -> List[Tuple[int, int]]:
        return [
            (
                int(inner.x + (x - first_x) / span * inner.w),
                int(inner.bottom - (v - lo) / (hi - lo) * inner.h),
            )
            for x, v in points
        ]

    for i in range(5):
        gy = inner.y + int(inner.h * i / 4)
        pygame.draw.line(target, c["grid"], (inner.x, gy), (inner.right, gy))
        tick = font_tick.render(f"{hi - (hi - lo) * i / 4:.1f}", True, c["muted"])
        target.blit(tick, (inner.x - tick.get_width() - 12, gy - tick.get_height() // 2))

    for i in range(5):
        gx = inner.x + int(inner.w * i / 4)
        pygame.draw.line(target, c["grid"], (gx, inner.y), (gx, inner.bottom))
        tick = font_tick.render(f"{first_x + span * i / 4:.0f}", True, c["muted"])
        target.blit(tick, (gx - tick.get_width() // 2, inner.bottom + 10))
    pygame.draw.rect(target, c["border"], inner, width=1)

    faded = tuple(int(c["score"][k] * 0.45 + c["panel"][k] * 0.55) for k in range(3))
    score_pts = project(series.scores)
    if len(score_pts) >= 2:
        pygame.draw.lines(target, faded, False, score_pts, 1)
    for px, py in score_pts[:: max(1, len(score_pts) // 180)]:
        pygame.draw.circle(target, c["score"], (px, py), 2)

    best_pts = project(series.bests)
    if len(best_pts) >= 2:
        pygame.draw.lines(target, c["best"], False, best_pts, 2)
    if best_pts:
        pygame.draw.circle(target, c["best"], best_pts[-1], 4)

    avg_pts = project(series.averages)
    if len(avg_pts) >= 2:
        pygame.draw.lines(target, c["average"], False, avg_pts, 3)
    if avg_pts:
        pygame.draw.circle(target, c["average"], avg_pts[-1], 4)


def render_report_surface(
    meta: RunMetadata,
    title: str,
    subtitle: str,
    curve: Optional[Sequence[Tuple[int, float]]] = None,
    rows: Optional[Sequence[BenchmarkRow]] = None,
    summary_lines: Optional[Sequence[str]] = None,
    training: Optional[TrainingSeries] = None,
    width: int = 980,
    height: int = 680,
) -> pygame.Surface:
    surf = pygame.Surface((width, height))
    surf.fill(_PNG_BG)
    pygame.draw.rect(surf, _PNG_BORDER, surf.get_rect(), width=1, border_radius=14)

    f_title = _font(28, bold=True)
    f_sub = _font(16)
    f_meta = _font(16)
    f_small = _font(13)
    f_legend = _font(14, bold=True)

    surf.blit(f_title.render(title, True, _PNG_TEXT), (36, 24))
    surf.blit(f_sub.render(subtitle, True, _PNG_MUTED), (36, 66))

    y = 104
    for line in meta.png_lines():
        surf.blit(f_meta.render(line, True, _PNG_ACCENT if line.startswith("Seeds:") else _PNG_TEXT), (36, y))
        y += 26

    plot = pygame.Rect(36, 276, width - 72, 268)
    if training is not None:
        draw_training_chart(surf, plot, training, f_small, f_legend)
        sy = 562
        for line in summary_lines or []:
            surf.blit(f_meta.render(line, True, _PNG_TEXT), (36, sy))
            sy += 24
            if sy > height - 28:
                break
        return surf

    series: List[Tuple[str, List[Tuple[float, float]], Tuple[int, int, int]]] = []
    if rows:
        dqn_pts = [(float(r.episode), float(r.dqn_score)) for r in rows]
        series.append(("DQN", dqn_pts, _PNG_ACCENT))
        heur_pts = [
            (float(r.episode), float(r.heuristic_score))
            for r in rows
            if r.heuristic_score is not None
        ]
        if heur_pts:
            series.append(("Euristico", heur_pts, _PNG_CYAN))
    elif curve:
        series.append(("Media punteggio", [(float(x), float(v)) for x, v in curve], _PNG_GREEN))

    pygame.draw.rect(surf, _PNG_PANEL, plot, border_radius=12)
    pygame.draw.rect(surf, _PNG_BORDER, plot, width=1, border_radius=12)
    inner = pygame.Rect(plot.x + 74, plot.y + 58, plot.w - 102, plot.h - 102)
    legend_x = inner.x
    ly = plot.y + 28

    all_values = [v for _, pts, _ in series for _, v in pts]
    if all_values:
        lo, hi = min(all_values), max(all_values)
        if hi - lo < 1e-6:
            lo -= 1.0
            hi += 1.0
        else:
            pad = (hi - lo) * 0.12
            lo -= pad
            hi += pad
        for i in range(5):
            gy = inner.y + int(inner.h * i / 4)
            pygame.draw.line(surf, TRAINING_COLORS["grid"], (inner.x, gy), (inner.right, gy))
            tick = f_small.render(f"{hi - (hi - lo) * i / 4:.1f}", True, _PNG_MUTED)
            surf.blit(tick, (inner.x - tick.get_width() - 10, gy - tick.get_height() // 2))

        all_x = [x for _, pts, _ in series for x, _ in pts]
        first_x, last_x = float(min(all_x)), float(max(all_x))
        span = max(1.0, last_x - first_x)
        for i in range(5):
            gx = inner.x + int(inner.w * i / 4)
            pygame.draw.line(surf, TRAINING_COLORS["grid"], (gx, inner.y), (gx, inner.bottom))
            tick = f_small.render(f"{first_x + span * i / 4:.0f}", True, _PNG_MUTED)
            surf.blit(tick, (gx - tick.get_width() // 2, inner.bottom + 10))
        pygame.draw.rect(surf, TRAINING_COLORS["border"], inner, width=1)
        for label, pts, color in series:
            pygame.draw.line(surf, color, (legend_x, ly), (legend_x + 22, ly), 3)
            lg = f_legend.render(label, True, _PNG_TEXT)
            surf.blit(lg, (legend_x + 30, ly - lg.get_height() // 2))
            legend_x += 30 + lg.get_width() + 32
            px_pts = [
                (
                    int(inner.x + (x - first_x) / span * inner.w),
                    int(inner.bottom - (v - lo) / (hi - lo) * inner.h),
                )
                for x, v in pts
            ]
            if len(px_pts) >= 2:
                pygame.draw.lines(surf, color, False, px_pts, 3)
            for px, py in px_pts[:: max(1, len(px_pts) // 160)]:
                pygame.draw.circle(surf, color, (px, py), 3)
    else:
        empty = f_sub.render("Nessun dato disponibile (N/D)", True, _PNG_AMBER)
        surf.blit(empty, empty.get_rect(center=plot.center))

    sy = 562
    for line in summary_lines or []:
        surf.blit(f_meta.render(line, True, _PNG_TEXT), (36, sy))
        sy += 24
        if sy > height - 28:
            break
    return surf


def unique_base_path(prefix: str, directory: Path = TRAINING_DATA_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = directory / f"{prefix}_{stamp}"
    suffix = 1
    while base.with_suffix(".txt").exists() or base.with_suffix(".png").exists() or base.with_suffix(".csv").exists():
        base = directory / f"{prefix}_{stamp}_{suffix}"
        suffix += 1
    return base


def save_training_report(
    meta: RunMetadata,
    curve: Sequence[Tuple[int, float]],
    summary_lines: Sequence[str],
    directory: Path = TRAINING_DATA_DIR,
    training: Optional[TrainingSeries] = None,
) -> Tuple[Path, Path]:
    base = unique_base_path(f"{meta.model.upper()}_GRAPH", directory)
    png_path = base.with_suffix(".png")
    txt_path = base.with_suffix(".txt")

    surface = render_report_surface(
        meta,
        title=f"Apprendimento · {meta.model}",
        subtitle="Score di episodio · Average · Best cumulativo",
        curve=curve,
        summary_lines=summary_lines,
        training=training,
    )
    pygame.image.save(surface, str(png_path))

    lines = list(meta.header_lines()) + [""] + list(summary_lines) + [""]
    lines.append("Ciclo;Media punteggio")
    lines.extend(f"{cycle};{value:.2f}" for cycle, value in curve)
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return png_path, txt_path


def save_benchmark_report(
    meta: RunMetadata,
    rows: Sequence[BenchmarkRow],
    summary_lines: Sequence[str],
    directory: Path = TRAINING_DATA_DIR,
) -> Tuple[Path, Path, Path]:
    base = unique_base_path(f"BENCH_{meta.model.upper()}", directory)
    png_path = base.with_suffix(".png")
    txt_path = base.with_suffix(".txt")
    csv_path = base.with_suffix(".csv")

    surface = render_report_surface(
        meta,
        title=f"Benchmark · {meta.model} vs Euristico",
        subtitle="Punteggio per partita sugli stessi seed",
        rows=rows,
        summary_lines=summary_lines,
    )
    pygame.image.save(surface, str(png_path))

    lines = list(meta.header_lines()) + [""] + list(summary_lines) + [""]
    lines.append("Episodio;Seed;Score DQN;Step DQN;Score Euristico;Step Euristico")
    for row in rows:
        lines.append(
            f"{row.episode};{row.seed if row.seed is not None else 'N/D'};"
            f"{row.dqn_score};{row.dqn_steps};"
            f"{row.heuristic_score if row.heuristic_score is not None else 'N/D'};"
            f"{row.heuristic_steps if row.heuristic_steps is not None else 'N/D'}"
        )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        for line in meta.header_lines():
            handle.write(line + "\n")
        writer = csv.writer(handle)
        writer.writerow(
            [
                "model",
                "reward_profile",
                "episode",
                "seed",
                "dqn_score",
                "dqn_steps",
                "heuristic_score",
                "heuristic_steps",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    meta.model,
                    meta.reward_profile,
                    row.episode,
                    row.seed if row.seed is not None else "",
                    row.dqn_score,
                    row.dqn_steps,
                    row.heuristic_score if row.heuristic_score is not None else "",
                    row.heuristic_steps if row.heuristic_steps is not None else "",
                ]
            )
    return png_path, txt_path, csv_path
