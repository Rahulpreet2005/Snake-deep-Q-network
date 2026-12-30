from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import math
import random
import sys
import time
from typing import Dict, List, Optional, TextIO, Tuple
import pygame

from benchmark import BenchmarkSession
from dqn_agent import DQNAgent, GridDQNAgent, get_device
from heuristic_player import HeuristicPlayer
from reporting import (
    DEFAULT_PROFILE,
    PRESET_NAMES,
    REWARD_PRESETS,
    RunMetadata,
    TRAINING_DATA_DIR,
    TrainingSeries,
    draw_training_chart,
    save_benchmark_report,
    save_training_report,
)
from seeds import FIXED_SEEDS, episode_seed, format_seeds, parse_seeds, set_seed
from snake_game import (
    CHECKPOINT_AI1,
    CHECKPOINT_AI2,
    Direction,
    GRID_SIZE,
    SnakeEnv,
)

CELL_SIZE = 40
GRID_W = GRID_SIZE
GRID_H = GRID_SIZE
HUD_H = 52
GRID_PX_W = GRID_W * CELL_SIZE
GRID_PX_H = GRID_H * CELL_SIZE
PAD = 28
BOARD_GAP = 14
PANEL_GAP = 24
SIDE_W = 320
PANEL_EXTRA_H = 156
MENU_EXTRA_H = 40
MIN_WIDTH = 1280
MIN_HEIGHT = 820
WIDTH = max(MIN_WIDTH, PAD * 2 + GRID_PX_W + PANEL_GAP + SIDE_W)
HEIGHT = max(MIN_HEIGHT, PAD * 2 + HUD_H + BOARD_GAP + GRID_PX_H + MENU_EXTRA_H)

HEADER_H = 152
FOOTER_H = 52
CONTENT_GAP = 20
INNER_PAD = 24

WEIGHTS_AI1 = CHECKPOINT_AI1
WEIGHTS_AI2 = CHECKPOINT_AI2
LOG_EVERY_CYCLES = 50
LOG_BUFFER_SIZE = 8192
MAX_GAMES = 10_000


@dataclass
class AppState:
    use_fixed_seeds: bool = True
    seeds_text: str = field(default_factory=lambda: format_seeds(FIXED_SEEDS))
    seeds: List[int] = field(default_factory=lambda: list(FIXED_SEEDS))
    n_games_text: str = "100"
    n_games: int = 100
    preset: str = DEFAULT_PROFILE["ai1"]
    preset_overridden: bool = False
    focus: Optional[str] = None
    error: str = ""
    status: str = ""

    def active_preset(self, ai: str) -> str:
        return self.preset if self.preset_overridden else DEFAULT_PROFILE[ai]

    def validate(self, include_games: bool = True) -> bool:
        seeds, error = parse_seeds(self.seeds_text)
        if error:
            self.error = error
            return False
        self.seeds = seeds
        if include_games:
            try:
                value = int(self.n_games_text.strip())
            except ValueError:
                self.error = "N partite non valido"
                return False
            if not 1 <= value <= MAX_GAMES:
                self.error = f"N partite deve essere tra 1 e {MAX_GAMES}"
                return False
            self.n_games = value
        self.error = ""
        return True

BG_TOP = (12, 15, 24)
BG_BOTTOM = (20, 24, 38)
CARD_BG = (28, 33, 48)
CARD_HOVER = (38, 46, 66)
CARD_BORDER = (50, 58, 80)
BOARD_BG = (16, 20, 30)
GRID_COLOR = (31, 37, 52)
TEXT_COLOR = (238, 241, 248)
TEXT_MUTED = (148, 158, 180)
ACCENT = (96, 162, 250)
ACCENT_SOFT = (86, 228, 150)
AMBER = (250, 204, 21)
SNAKE_HEAD = (86, 228, 138)
SNAKE_BODY = (48, 176, 104)
FOOD_COLOR = (235, 72, 84)

DIR_VECTORS = {
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
    Direction.UP: (0, -1),
}

FONT_FILES = {
    "regular": "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
    "medium": "/usr/share/fonts/google-noto/NotoSans-Medium.ttf",
    "semibold": "/usr/share/fonts/google-noto/NotoSans-SemiBold.ttf",
    "bold": "/usr/share/fonts/google-noto/NotoSans-Bold.ttf",
}

_BACKGROUND: Optional[pygame.Surface] = None
_SHADOW_CACHE: Dict[Tuple[int, int, int], List[Tuple[pygame.Surface, int, int]]] = {}


def make_font(size: int, weight: str = "regular") -> pygame.font.Font:
    path = FONT_FILES.get(weight)
    if path and Path(path).is_file():
        return pygame.font.Font(path, size)
    return pygame.font.SysFont(
        "Noto Sans", size, bold=weight in ("semibold", "bold")
    )


def make_fonts() -> Dict[str, pygame.font.Font]:
    return {
        "title": make_font(44, "bold"),
        "eyebrow": make_font(13, "semibold"),
        "card_title": make_font(22, "semibold"),
        "card_sub": make_font(14, "regular"),
        "hud": make_font(16, "medium"),
        "label": make_font(13, "medium"),
        "value": make_font(24, "semibold"),
        "metric": make_font(20, "semibold"),
        "metric_label": make_font(13, "semibold"),
        "small": make_font(12, "regular"),
    }


def fit_text(font: pygame.font.Font, text: str, max_width: int) -> str:
    if max_width <= 0:
        return ""
    if font.size(text)[0] <= max_width:
        return text
    ellipsis = "…"
    trimmed = text
    while trimmed and font.size(trimmed + ellipsis)[0] > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + ellipsis) if trimmed else ellipsis


def draw_text_clipped(
    screen: pygame.Surface,
    font: pygame.font.Font,
    text: str,
    color: Tuple[int, int, int],
    rect: pygame.Rect,
    align: str = "left",
    valign: str = "middle",
) -> pygame.Rect:
    label = font.render(fit_text(font, text, rect.w), True, color)
    if align == "center":
        x = rect.centerx - label.get_width() // 2
    elif align == "right":
        x = rect.right - label.get_width()
    else:
        x = rect.x
    if valign == "top":
        y = rect.y
    elif valign == "bottom":
        y = rect.bottom - label.get_height()
    else:
        y = rect.centery - label.get_height() // 2
    screen.blit(label, (x, y))
    return label.get_rect(topleft=(x, y))


def lerp_color(a: Tuple[int, int, int], b: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def format_time(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_background() -> pygame.Surface:
    global _BACKGROUND
    if _BACKGROUND is not None:
        return _BACKGROUND
    surf = pygame.Surface((WIDTH, HEIGHT))
    for y in range(HEIGHT):
        t = y / max(1, HEIGHT - 1)
        pygame.draw.line(surf, lerp_color(BG_TOP, BG_BOTTOM, t), (0, y), (WIDTH, y))

    glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for r in range(300, 24, -12):
        alpha = int(14 * (1 - r / 300) ** 2)
        pygame.draw.circle(glow, (92, 148, 250, alpha), (WIDTH // 2, 96), r)
    surf.blit(glow, (0, 0))

    for y in range(18, HEIGHT, 28):
        for x in range(18, WIDTH, 28):
            pygame.draw.circle(surf, (38, 45, 66), (x, y), 1)

    _BACKGROUND = surf
    return surf


def get_shadow_layers(
    w: int, h: int, radius: int
) -> List[Tuple[pygame.Surface, int, int]]:
    key = (w, h, radius)
    if key not in _SHADOW_CACHE:
        layers = []
        for i in (3, 2, 1):
            grow = i * 3
            shade = pygame.Surface(
                (w + grow * 2, h + grow * 2), pygame.SRCALPHA
            )
            pygame.draw.rect(
                shade,
                (0, 0, 0, 7 * i),
                shade.get_rect(),
                border_radius=radius + grow,
            )
            layers.append((shade, -grow + 2, -grow + 6))
        _SHADOW_CACHE[key] = layers
    return _SHADOW_CACHE[key]


def draw_panel(
    screen: pygame.Surface,
    rect: pygame.Rect,
    fill: Tuple[int, int, int] = CARD_BG,
    border: Tuple[int, int, int] = CARD_BORDER,
    radius: int = 16,
    shadow: bool = True,
) -> None:
    if shadow:
        for layer, dx, dy in get_shadow_layers(rect.w, rect.h, radius):
            screen.blit(layer, (rect.x + dx, rect.y + dy))
    pygame.draw.rect(screen, fill, rect, border_radius=radius)
    pygame.draw.rect(screen, border, rect, width=1, border_radius=radius)


def draw_food(screen: pygame.Surface, origin: Tuple[int, int], fx: int, fy: int) -> None:
    cx = origin[0] + fx * CELL_SIZE + CELL_SIZE // 2
    cy = origin[1] + fy * CELL_SIZE + CELL_SIZE // 2
    r = max(5, int(CELL_SIZE * 0.34))

    glow = pygame.Surface((r * 2 + 12, r * 2 + 12), pygame.SRCALPHA)
    pygame.draw.circle(glow, (*FOOD_COLOR, 42), (r + 6, r + 6), r + 5)
    screen.blit(glow, (cx - r - 6, cy - r - 6))

    pygame.draw.circle(screen, (165, 32, 46), (cx, cy), r)
    pygame.draw.circle(screen, FOOD_COLOR, (cx - 1, cy - 1), max(1, r - 3))
    pygame.draw.ellipse(
        screen,
        (255, 168, 168),
        (cx - r // 2, cy - r // 2, max(3, r // 2), max(3, r // 3)),
    )
    pygame.draw.line(
        screen,
        (108, 178, 92),
        (cx + 1, cy - r + 2),
        (cx + 4, cy - r - 3),
        max(1, CELL_SIZE // 20),
    )
    pygame.draw.ellipse(
        screen,
        (98, 202, 112),
        (cx + 3, cy - r - 5, max(5, CELL_SIZE // 5), max(3, CELL_SIZE // 8)),
    )


def draw_snake(screen: pygame.Surface, origin: Tuple[int, int], env: SnakeEnv) -> None:
    snake = list(env.snake)
    count = len(snake)
    centers = [
        (
            int(origin[0] + x * CELL_SIZE + CELL_SIZE // 2),
            int(origin[1] + y * CELL_SIZE + CELL_SIZE // 2),
        )
        for x, y in snake
    ]

    max_w = max(8, int(CELL_SIZE * 0.76))
    min_w = max(6, int(CELL_SIZE * 0.48))
    for i in range(count - 1, 0, -1):
        t = i / max(1, count - 1)
        w = int(max_w - (max_w - min_w) * t)
        color = lerp_color(SNAKE_BODY, (24, 108, 66), t * 0.85)
        pygame.draw.line(screen, color, centers[i], centers[i - 1], w)
        pygame.draw.circle(screen, color, centers[i], w // 2)

    hx, hy = centers[0]
    hr = max_w // 2 + 1
    pygame.draw.circle(screen, (40, 174, 106), (hx, hy), hr + 1)
    pygame.draw.circle(screen, SNAKE_HEAD, (hx, hy), hr - 1)
    pygame.draw.ellipse(
        screen,
        (152, 250, 186),
        (
            int(hx - hr * 0.55),
            int(hy - hr * 0.55),
            max(3, hr // 2),
            max(3, hr // 3),
        ),
    )

    fwd = DIR_VECTORS[env.direction]
    perp = (-fwd[1], fwd[0])
    eye_r = max(2, int(CELL_SIZE * 0.085))
    eye_f = CELL_SIZE * 0.14
    eye_p = CELL_SIZE * 0.19
    for side in (-1, 1):
        ex = hx + fwd[0] * eye_f + perp[0] * eye_p * side
        ey = hy + fwd[1] * eye_f + perp[1] * eye_p * side
        pygame.draw.circle(screen, (246, 250, 255), (int(ex), int(ey)), eye_r)
        pygame.draw.circle(
            screen,
            (20, 28, 38),
            (int(ex + fwd[0] * eye_r * 0.35), int(ey + fwd[1] * eye_r * 0.35)),
            max(1, eye_r // 2),
        )

    if env.food != (-1, -1):
        dist = abs(snake[0][0] - env.food[0]) + abs(snake[0][1] - env.food[1])
        if dist <= 2:
            pulse = 0.5 + 0.5 * math.sin(time.perf_counter() * 14)
            bx = hx + fwd[0] * hr
            by = hy + fwd[1] * hr
            reach = CELL_SIZE * (0.22 + 0.22 * pulse)
            tx = bx + fwd[0] * reach
            ty = by + fwd[1] * reach
            tongue = (242, 84, 100)
            pygame.draw.line(
                screen, tongue, (bx, by), (tx, ty), max(2, CELL_SIZE // 14)
            )
            fork = CELL_SIZE * 0.08
            for side in (-1, 1):
                pygame.draw.line(
                    screen,
                    tongue,
                    (tx, ty),
                    (
                        tx + fwd[0] * fork + perp[0] * fork * side,
                        ty + fwd[1] * fork + perp[1] * fork * side,
                    ),
                    max(1, CELL_SIZE // 18),
                )


def draw_grid(screen: pygame.Surface, rect: pygame.Rect, env: SnakeEnv) -> None:
    pygame.draw.rect(screen, BOARD_BG, rect, border_radius=16)
    for x in range(rect.x + CELL_SIZE, rect.right, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (x, rect.y + 2), (x, rect.bottom - 2))
    for y in range(rect.y + CELL_SIZE, rect.bottom, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (rect.x + 2, y), (rect.right - 2, y))
    pygame.draw.rect(screen, CARD_BORDER, rect, width=1, border_radius=16)

    origin = (rect.x, rect.y)
    if env.food != (-1, -1):
        draw_food(screen, origin, env.food[0], env.food[1])
    draw_snake(screen, origin, env)


def training_board_rect() -> pygame.Rect:
    top = max(PAD, (HEIGHT - GRID_PX_H) // 2)
    return pygame.Rect(PAD, top, GRID_PX_W, GRID_PX_H)


def training_panel_rect() -> pygame.Rect:
    board = training_board_rect()
    panel_h = GRID_PX_H + PANEL_EXTRA_H
    panel_y = max(8, (HEIGHT - panel_h) // 2)
    return pygame.Rect(board.right + PANEL_GAP, panel_y, SIDE_W, panel_h)


def learning_button_rect() -> pygame.Rect:
    panel = training_panel_rect()
    return pygame.Rect(panel.x + 22, panel.bottom - 74, panel.w - 44, 36)


def training_save_button_rect() -> pygame.Rect:
    panel = training_panel_rect()
    return pygame.Rect(panel.x + 22, panel.bottom - 120, panel.w - 44, 34)


def graph_overlay_rect() -> pygame.Rect:
    return pygame.Rect(PAD, 18, WIDTH - 2 * PAD, HEIGHT - 36)


def graph_save_button_rect() -> pygame.Rect:
    overlay = graph_overlay_rect()
    return pygame.Rect(overlay.right - 228, overlay.bottom - 56, 204, 36)


def open_training_log(ai_tag: str, meta: RunMetadata) -> Tuple[Path, TextIO]:
    data_dir = Path(TRAINING_DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = data_dir / f"{ai_tag}_{stamp}.txt"
    suffix = 1
    while path.exists():
        path = data_dir / f"{ai_tag}_{stamp}_{suffix}.txt"
        suffix += 1
    handle = open(path, "w", buffering=LOG_BUFFER_SIZE, encoding="utf-8")
    handle.write("\n".join(meta.header_lines()) + "\n\n")
    return path, handle


def draw_learning_graph(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    rect: pygame.Rect,
    series: TrainingSeries,
    meta: RunMetadata,
) -> None:
    overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    overlay.fill((14, 18, 28, 246))
    screen.blit(overlay, rect)
    pygame.draw.rect(screen, CARD_BORDER, rect, width=1, border_radius=16)

    title = fonts["card_title"].render(
        f"Apprendimento · {meta.model} ({meta.model_label})", True, TEXT_COLOR
    )
    screen.blit(title, (rect.x + 28, rect.y + 20))
    sub = fonts["card_sub"].render(
        "Score episodio · Average · Best cumulativo", True, TEXT_MUTED
    )
    screen.blit(sub, (rect.x + 28, rect.y + 52))

    meta_y = rect.y + 82
    for line in meta.png_lines():
        color = ACCENT if line.startswith("Seeds:") else TEXT_MUTED
        screen.blit(fonts["small"].render(line, True, color), (rect.x + 28, meta_y))
        meta_y += 20

    plot = pygame.Rect(rect.x + 28, rect.y + 196, rect.w - 56, rect.h - 268)
    draw_training_chart(screen, plot, series, fonts["small"], fonts["label"])

    draw_button(screen, fonts, graph_save_button_rect(), "Salva PNG + TXT", ACCENT_SOFT)


def draw_board(
    screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], env: SnakeEnv, mode_label: str
) -> None:
    screen.blit(get_background(), (0, 0))

    board_x = (WIDTH - GRID_PX_W) // 2
    avail_h = HEIGHT - (PAD + HUD_H) - PAD
    board_y = PAD + HUD_H + max(BOARD_GAP, (avail_h - GRID_PX_H) // 2)

    bar = pygame.Rect(board_x, PAD, GRID_PX_W, HUD_H)
    draw_panel(screen, bar, radius=14)
    label = fonts["hud"].render(mode_label, True, TEXT_COLOR)
    screen.blit(label, (bar.x + 16, bar.centery - label.get_height() // 2))

    hint = fonts["small"].render("ESC: Menu", True, TEXT_MUTED)
    screen.blit(hint, (bar.right - 16 - hint.get_width(), bar.centery - hint.get_height() // 2))

    score = fonts["hud"].render(f"Score  {env.score}", True, ACCENT_SOFT)
    screen.blit(
        score,
        (bar.right - 28 - hint.get_width() - score.get_width(), bar.centery - score.get_height() // 2),
    )

    board_rect = pygame.Rect(board_x, board_y, GRID_PX_W, GRID_PX_H)
    draw_panel(screen, board_rect, fill=BOARD_BG, radius=16)
    draw_grid(screen, board_rect, env)
    pygame.display.flip()


def draw_training_view(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    env: SnakeEnv,
    ai_full: str,
    cycles: int,
    best: int,
    average: float,
    score: int,
    elapsed: float,
    turbo: bool,
    device_name: str,
    series: TrainingSeries,
    show_graph: bool,
    meta: RunMetadata,
) -> None:
    screen.blit(get_background(), (0, 0))

    board_rect = training_board_rect()
    draw_panel(screen, board_rect, fill=BOARD_BG, radius=16)
    draw_grid(screen, board_rect, env)

    panel = training_panel_rect()
    draw_panel(screen, panel, radius=18)

    left = panel.x + 22
    eyebrow = fonts["eyebrow"].render("ADDESTRAMENTO", True, ACCENT)
    eyebrow_y = panel.y + 18
    screen.blit(eyebrow, (left, eyebrow_y))

    badge_txt = fonts["small"].render("TURBO" if turbo else "NORM", True, TEXT_MUTED)
    badge = pygame.Rect(
        panel.right - 22 - badge_txt.get_width() - 18,
        panel.y + 14,
        badge_txt.get_width() + 18,
        24,
    )
    pygame.draw.rect(screen, (38, 45, 64), badge, border_radius=12)
    screen.blit(badge_txt, (badge.x + 9, badge.centery - badge_txt.get_height() // 2))

    rows = [
        ("Tipo addestramento", ai_full),
        ("Cycles", f"{cycles:,}"),
        ("Best", str(best)),
        ("Average", f"{average:.1f}"),
        ("Score", str(score)),
        ("Time", format_time(elapsed)),
    ]
    save_btn = training_save_button_rect()
    rendered = []
    for label, value in rows:
        lbl = fonts["label"].render(label.upper(), True, TEXT_MUTED)
        if label == "Average":
            val_color = AMBER
        elif label == "Best":
            val_color = ACCENT_SOFT
        else:
            val_color = TEXT_COLOR
        val = fonts["value"].render(value, True, val_color)
        underline_extra = 8 if label == "Average" else 0
        rendered.append(
            (label, lbl, val, lbl.get_height() + 4 + val.get_height() + underline_extra)
        )

    content_top = eyebrow_y + eyebrow.get_height() + 16
    content_bottom = save_btn.y - 16
    total_h = sum(item[3] for item in rendered)
    gap = max(8.0, (content_bottom - content_top - total_h) / max(1, len(rendered) - 1))
    y = float(content_top)
    for label, lbl, val, pair_h in rendered:
        lbl_y = int(y)
        val_y = lbl_y + lbl.get_height() + 5
        screen.blit(lbl, (left, lbl_y))
        screen.blit(val, (left, val_y))
        if label == "Average":
            pygame.draw.rect(
                screen,
                AMBER,
                (left, val_y + val.get_height() + 6, val.get_width() + 14, 3),
                border_radius=1,
            )
        y += pair_h + gap

    draw_button(screen, fonts, save_btn, "Salva PNG + TXT", ACCENT_SOFT)
    btn = learning_button_rect()
    btn_hover = btn.collidepoint(pygame.mouse.get_pos())
    btn_fill = lerp_color((36, 43, 62), (52, 62, 88), 1.0 if (btn_hover or show_graph) else 0.0)
    btn_border = ACCENT_SOFT if show_graph else lerp_color(CARD_BORDER, ACCENT, 1.0 if btn_hover else 0.0)
    draw_panel(screen, btn, fill=btn_fill, border=btn_border, radius=10, shadow=False)
    btn_txt = fonts["label"].render("Mostra apprendimento", True, TEXT_COLOR)
    screen.blit(btn_txt, btn_txt.get_rect(center=btn.center))

    info = fonts["small"].render(
        f"Seeds: {format_seeds(meta.seeds)} · {meta.reward_profile}", True, TEXT_MUTED
    )
    screen.blit(info, (left, panel.bottom - 44))
    hint = fonts["small"].render(f"{device_name} · T: Turbo · ESC: Menu", True, TEXT_MUTED)
    screen.blit(hint, (left, panel.bottom - 24))

    if show_graph:
        draw_learning_graph(screen, fonts, graph_overlay_rect(), series, meta)
    pygame.display.flip()


def make_card(
    title: str, subtitle: str, accent: Tuple[int, int, int], action: str
) -> Dict:
    return {
        "title": title,
        "subtitle": subtitle,
        "accent": accent,
        "action": action,
        "hover": 0.0,
        "press": 0.0,
        "rect": pygame.Rect(0, 0, 420, 66),
    }


def draw_card_list(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    cards: List[Dict],
    mouse_pos: Tuple[int, int],
    dt: float,
    start_y: int,
    gap: int,
    card_h: int = 72,
    card_w: int = 520,
) -> None:
    for i, card in enumerate(cards):
        base = pygame.Rect((WIDTH - card_w) // 2, start_y + i * gap, card_w, card_h)
        target = 1.0 if base.collidepoint(mouse_pos) else 0.0
        card["hover"] += (target - card["hover"]) * min(1.0, dt * 14)
        card["press"] = max(0.0, card["press"] - dt * 7)

        h = card["hover"]
        p = card["press"]
        lift = -4 * h + 2 * p
        grow = round(3 * h - 2 * p)
        rect = base.inflate(grow * 2, grow * 2).move(0, lift)
        card["rect"] = rect

        fill = lerp_color(CARD_BG, CARD_HOVER, h)
        if p > 0:
            fill = lerp_color(fill, (56, 70, 100), p * 0.7)
        border = lerp_color(CARD_BORDER, card["accent"], min(1.0, h * 0.85 + p * 0.5))
        draw_panel(screen, rect, fill=fill, border=border, radius=16)

        bar = pygame.Rect(rect.x + 16, rect.y + 14, 4, rect.h - 28)
        pygame.draw.rect(screen, card["accent"], bar, border_radius=2)

        title_rect = pygame.Rect(rect.x + 36, rect.y + 12, rect.w - 90, 28)
        sub_rect = pygame.Rect(rect.x + 36, rect.y + 42, rect.w - 90, 22)
        draw_text_clipped(screen, fonts["card_title"], card["title"], TEXT_COLOR, title_rect, valign="middle")
        draw_text_clipped(screen, fonts["card_sub"], card["subtitle"], TEXT_MUTED, sub_rect, valign="middle")

        arrow = fonts["card_title"].render("›", True, lerp_color(TEXT_MUTED, card["accent"], h))
        screen.blit(
            arrow,
            (rect.right - 34 - arrow.get_width() + round(4 * h), rect.centery - arrow.get_height() // 2 - 2),
        )


def screen_zones() -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
    header = pygame.Rect(PAD, PAD, WIDTH - PAD * 2, HEADER_H)
    footer = pygame.Rect(PAD, HEIGHT - PAD - FOOTER_H, WIDTH - PAD * 2, FOOTER_H)
    content = pygame.Rect(
        PAD,
        header.bottom + CONTENT_GAP,
        WIDTH - PAD * 2,
        footer.top - CONTENT_GAP - (header.bottom + CONTENT_GAP),
    )
    return header, content, footer


def draw_menu_shell(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    eyebrow: str,
    title: str,
    status: str,
    subtitle: str = "",
) -> Tuple[pygame.Rect, pygame.Rect, pygame.Rect]:
    screen.blit(get_background(), (0, 0))
    header, content, footer = screen_zones()

    ey = fonts["eyebrow"].render(eyebrow, True, ACCENT)
    screen.blit(ey, ey.get_rect(center=(header.centerx, header.y + 16)))
    ttl = fonts["title"].render(title, True, TEXT_COLOR)
    screen.blit(ttl, ttl.get_rect(center=(header.centerx, header.y + 58)))

    next_y = header.y + 104
    if subtitle:
        sub = fonts["card_sub"].render(fit_text(fonts["card_sub"], subtitle, header.w - 80), True, TEXT_MUTED)
        screen.blit(sub, sub.get_rect(center=(header.centerx, header.y + 100)))
        next_y = header.y + 128

    chip_font = fonts["small"]
    chip_text = fit_text(chip_font, status, header.w - 120)
    chip = chip_font.render(chip_text, True, TEXT_MUTED)
    chip_rect = pygame.Rect(header.centerx - chip.get_width() // 2 - 16, next_y - 13, chip.get_width() + 32, 28)
    chip_rect.clamp_ip(header.inflate(-20, -8))
    pygame.draw.rect(screen, (28, 34, 50), chip_rect, border_radius=13)
    pygame.draw.rect(screen, CARD_BORDER, chip_rect, width=1, border_radius=13)
    screen.blit(chip, chip.get_rect(center=chip_rect.center))
    return header, content, footer


def handle_card_events(
    event: pygame.event.Event,
    cards: List[Dict],
    key_map: Dict[int, str],
) -> Optional[str]:
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        for card in cards:
            if card["rect"].collidepoint(event.pos):
                card["press"] = 1.0
                return card["action"]
    if event.type == pygame.KEYDOWN:
        action = key_map.get(event.key)
        if action is not None:
            for card in cards:
                if card["action"] == action:
                    card["press"] = 1.0
            return action
    return None


def run_choose_ai(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    heading: str,
    has_ai1: bool,
    has_ai2: bool,
) -> Optional[str]:
    cards = [
        make_card("AI 1", f"11 feature · {'checkpoint OK' if has_ai1 else 'nessun checkpoint'}", ACCENT, "ai1"),
        make_card("AI 2", f"Griglia 4 canali · {'checkpoint OK' if has_ai2 else 'nessun checkpoint'}", ACCENT_SOFT, "ai2"),
    ]
    pending: Optional[str] = None
    wait = 0.0

    while True:
        dt = clock.tick(60) / 1000.0
        mouse_pos = pygame.mouse.get_pos()
        header, content, footer = draw_menu_shell(
            screen, fonts, "SCEGLI MODELLO", heading, f"Griglia {GRID_W}x{GRID_H}"
        )
        card_h = 82
        gap = 108
        total_h = card_h * len(cards) + (gap - card_h) * (len(cards) - 1)
        start_y = content.y + max(18, (content.h - total_h) // 2)
        draw_card_list(screen, fonts, cards, mouse_pos, dt, start_y, gap, card_h=card_h, card_w=560)
        hint = fonts["small"].render("ESC: Indietro", True, TEXT_MUTED)
        screen.blit(hint, hint.get_rect(center=footer.center))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return None
            action = handle_card_events(event, cards, {pygame.K_1: "ai1", pygame.K_2: "ai2"})
            if action is not None:
                pending = action
                wait = 0.09

        if pending is not None:
            wait -= dt
            if wait <= 0:
                return pending

def draw_checkbox(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    checked: bool,
) -> None:
    pygame.draw.rect(screen, (60, 68, 82), rect, border_radius=4)
    pygame.draw.rect(screen, (200, 210, 225), rect, width=2, border_radius=4)
    if checked:
        pygame.draw.line(screen, (90, 220, 140), (rect.x + 5, rect.y + 11), (rect.x + 10, rect.y + 17), 3)
        pygame.draw.line(screen, (90, 220, 140), (rect.x + 10, rect.y + 17), (rect.x + 20, rect.y + 5), 3)

    text = font.render(label, True, (235, 240, 248))
    screen.blit(text, (rect.right + 10, rect.y + 2))


def draw_button(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    rect: pygame.Rect,
    label: str,
    accent: Tuple[int, int, int] = ACCENT,
    active: bool = False,
    enabled: bool = True,
) -> None:
    hover = enabled and rect.collidepoint(pygame.mouse.get_pos())
    fill = lerp_color((36, 43, 62), (52, 62, 88), 1.0 if (hover or active) else 0.0)
    border = accent if (active or hover) else CARD_BORDER
    if not enabled:
        fill = (28, 33, 48)
        border = (44, 50, 66)
    draw_panel(screen, rect, fill=fill, border=border, radius=10, shadow=False)
    txt = fonts["label"].render(label, True, TEXT_COLOR if enabled else TEXT_MUTED)
    screen.blit(txt, txt.get_rect(center=rect.center))


def draw_field(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    rect: pygame.Rect,
    label: str,
    value: str,
    focused: bool = False,
    invalid: bool = False,
) -> None:
    lbl = fonts["label"].render(fit_text(fonts["label"], label.upper(), rect.w), True, TEXT_MUTED)
    screen.blit(lbl, (rect.x, rect.y - 18))
    border = (226, 96, 110) if invalid else (ACCENT if focused else CARD_BORDER)
    draw_panel(screen, rect, fill=(22, 27, 40), border=border, radius=8, shadow=False)
    shown = value if value else "none"
    color = TEXT_COLOR if value else TEXT_MUTED
    max_text_w = rect.w - 20
    txt = fonts["hud"].render(fit_text(fonts["hud"], shown, max_text_w), True, color)
    screen.blit(txt, (rect.x + 10, rect.centery - txt.get_height() // 2))
    if focused:
        cursor_x = min(rect.right - 12, rect.x + 10 + txt.get_width() + 2)
        pygame.draw.line(screen, ACCENT, (cursor_x, rect.y + 7), (cursor_x, rect.bottom - 7), 2)


@dataclass
class FormRects:
    games: pygame.Rect
    seeds_check: pygame.Rect
    seeds: pygame.Rect
    presets: Dict[str, pygame.Rect]


def draw_form_controls(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    state: AppState,
    ai: str,
    x: int,
    y: int,
    w: int,
    show_games: bool,
) -> FormRects:
    if show_games:
        games_rect = pygame.Rect(x, y + 20, w, 36)
        draw_field(
            screen,
            fonts,
            games_rect,
            "N partite",
            state.n_games_text,
            state.focus == "games",
            bool(state.error and "partite" in state.error.lower()),
        )
        check_rect = pygame.Rect(x, y + 78, 24, 24)
        draw_checkbox(screen, fonts["small"], check_rect, "Seed fissi (riutilizzabili)", state.use_fixed_seeds)
        seeds_rect = pygame.Rect(x, y + 124, w, 36)
        preset_title_y = y + 182
    else:
        games_rect = pygame.Rect(x, y + 20, w, 36)
        check_rect = pygame.Rect(x, y, 24, 24)
        draw_checkbox(screen, fonts["small"], check_rect, "Seed fissi (riutilizzabili)", state.use_fixed_seeds)
        seeds_rect = pygame.Rect(x, y + 46, w, 36)
        preset_title_y = y + 104

    draw_field(
        screen,
        fonts,
        seeds_rect,
        "Seed",
        state.seeds_text,
        state.focus == "seeds",
        bool(state.error and "seed" in state.error.lower()),
    )
    title = fonts["label"].render("PROFILO RICOMPENSA", True, TEXT_MUTED)
    screen.blit(title, (x, preset_title_y))

    preset_rects: Dict[str, pygame.Rect] = {}
    chip_w = (w - 20) // 3
    chip_y = preset_title_y + 22
    active_preset = state.active_preset(ai)
    for idx, name in enumerate(PRESET_NAMES):
        rect = pygame.Rect(x + idx * (chip_w + 10), chip_y, chip_w, 34)
        preset_rects[name] = rect
        draw_button(screen, fonts, rect, name, ACCENT_SOFT, active=name == active_preset)
    return FormRects(games_rect, check_rect, seeds_rect, preset_rects)


def handle_form_event(
    event: pygame.event.Event,
    state: AppState,
    rects: FormRects,
    show_games: bool,
) -> Optional[str]:
    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        if show_games and rects.games.collidepoint(event.pos):
            state.focus = "games"
            return "field"
        if rects.seeds_check.collidepoint(event.pos):
            state.use_fixed_seeds = not state.use_fixed_seeds
            state.seeds_text = format_seeds(FIXED_SEEDS) if state.use_fixed_seeds else ""
            state.error = ""
            return "field"
        if rects.seeds.collidepoint(event.pos):
            state.focus = "seeds"
            return "field"
        for name, rect in rects.presets.items():
            if rect.collidepoint(event.pos):
                state.preset = name
                state.preset_overridden = True
                return "preset"
    if event.type == pygame.KEYDOWN and state.focus:
        if event.key == pygame.K_ESCAPE or event.key == pygame.K_RETURN:
            state.focus = None
            return "start" if event.key == pygame.K_RETURN else "unfocus"
        if event.key == pygame.K_BACKSPACE:
            if state.focus == "games":
                state.n_games_text = state.n_games_text[:-1]
            else:
                state.seeds_text = state.seeds_text[:-1]
            state.error = ""
            return "field"
        ch = event.unicode
        if state.focus == "games" and ch.isdigit() and len(state.n_games_text) < 5:
            state.n_games_text += ch
            state.error = ""
            return "field"
        if state.focus == "seeds" and ch in "0123456789,; " and len(state.seeds_text) < 120:
            state.seeds_text += ch
            state.error = ""
            return "field"
    return None


def run_setup(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    state: AppState,
    ai: str,
) -> bool:
    panel = pygame.Rect((WIDTH - 720) // 2, 0, 720, 430)
    form_rects = FormRects(
        pygame.Rect(0, 0, 0, 0),
        pygame.Rect(panel.x + 36, 0, 24, 24),
        pygame.Rect(panel.x + 36, 0, 648, 38),
        {},
    )

    while True:
        clock.tick(60)
        _, content, _ = draw_menu_shell(
            screen,
            fonts,
            "CONFIGURAZIONE ADDESTRAMENTO",
            "Addestra un'IA",
            f"{ai.upper()} · {format_seeds(state.seeds)} · {state.active_preset(ai)}",
            "Imposta seed e ricompense prima di avviare la sessione.",
        )
        panel.height = min(430, content.h)
        panel.y = content.y + max(0, (content.h - panel.h) // 2)
        panel.x = content.centerx - panel.w // 2
        draw_panel(screen, panel, radius=18)

        form_rects = draw_form_controls(
            screen, fonts, state, ai, panel.x + 36, panel.y + 40, panel.w - 72, False
        )
        start_btn = pygame.Rect(panel.x + 36, panel.bottom - 96, (panel.w - 96) // 2, 44)
        back_btn = pygame.Rect(start_btn.right + 24, panel.bottom - 96, panel.w - 96 - start_btn.w, 44)
        draw_button(screen, fonts, start_btn, "Avvia addestramento", ACCENT_SOFT)
        draw_button(screen, fonts, back_btn, "Indietro", ACCENT)

        msg_rect = pygame.Rect(panel.x + 36, panel.bottom - 36, panel.w - 72, 20)
        draw_text_clipped(
            screen,
            fonts["small"],
            state.error or state.status or "Seed e profilo valgono per AI 1 e AI 2",
            (226, 96, 110) if state.error else TEXT_MUTED,
            msg_rect,
            valign="middle",
        )

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and not state.focus:
                state.status = ""
                return False
            action = handle_form_event(event, state, form_rects, False)
            if action == "start" and state.validate(include_games=False):
                return True
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if start_btn.collidepoint(event.pos):
                    state.focus = None
                    if state.validate(include_games=False):
                        return True
                elif back_btn.collidepoint(event.pos):
                    state.status = ""
                    return False
        pygame.display.flip()


def benchmark_layout(content: pygame.Rect) -> Tuple[pygame.Rect, pygame.Rect, Dict[str, pygame.Rect]]:
    left = pygame.Rect(content.x, content.y, 430, content.h)
    right = pygame.Rect(left.right + PANEL_GAP, content.y, content.right - (left.right + PANEL_GAP), content.h)
    lx = left.x + INNER_PAD
    lw = left.w - INNER_PAD * 2
    btn_w = (lw - 14) // 2
    action_top = left.y + 318
    buttons = {
        "start": pygame.Rect(lx, action_top, btn_w, 40),
        "stop": pygame.Rect(lx + btn_w + 14, action_top, btn_w, 40),
        "reset": pygame.Rect(lx, action_top + 52, btn_w, 40),
        "save": pygame.Rect(lx + btn_w + 14, action_top + 52, btn_w, 40),
        "play": pygame.Rect(lx, left.bottom - INNER_PAD - 40, lw, 40),
    }
    return left, right, buttons


def run_benchmark(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    state: AppState,
    ai: str,
) -> None:
    weights = WEIGHTS_AI1 if ai == "ai1" else WEIGHTS_AI2
    if ai == "ai1":
        agent = DQNAgent(state_dim=11, action_dim=3, memory_size=1024)
        action_fn = lambda env: agent.select_action(env.get_state(), explore=False)
    else:
        agent = GridDQNAgent(
            in_channels=4, grid_w=GRID_W, grid_h=GRID_H, action_dim=3, memory_size=1024
        )
        action_fn = lambda env: agent.select_action(env.get_grid_state(), explore=False)
    loaded = agent.load(weights)
    profile = state.active_preset(ai)
    meta = RunMetadata(
        ai=ai,
        mode="benchmark",
        reward_profile=profile,
        seeds=list(state.seeds),
        device=agent.device.type.upper(),
        checkpoint=weights,
        checkpoint_episodes=agent.episodes_done if loaded else None,
        n_games=state.n_games,
    )

    def env_factory(seed: Optional[int]) -> SnakeEnv:
        return SnakeEnv(
            width=GRID_W, height=GRID_H, seed=seed, rewards=REWARD_PRESETS[meta.reward_profile]
        )

    session = BenchmarkSession(meta, env_factory, action_fn, state.n_games, state.seeds)
    running = False
    form_rects: FormRects = FormRects(
        pygame.Rect(0, 0, 0, 0),
        pygame.Rect(0, 0, 0, 0),
        pygame.Rect(0, 0, 0, 0),
        {},
    )

    while True:
        clock.tick(60) / 1000.0
        _, content, _ = draw_menu_shell(
            screen,
            fonts,
            "BENCHMARK · DQN vs EURISTICO",
            f"Gioca con {meta.model}",
            f"Checkpoint: {'OK' if loaded else 'assente'} · {meta.device}",
            "Confronto controllato su stessi seed e stessa griglia.",
        )
        left, right, buttons = benchmark_layout(content)
        lx = left.x + INNER_PAD
        lw = left.w - INNER_PAD * 2

        if running:
            budget_end = time.perf_counter() + 0.02
            while session.completed < session.n_games and time.perf_counter() < budget_end:
                session.step_episode()
            if session.done:
                running = False
                state.status = f"Completate {session.completed} partite"

        metrics = session.metrics()
        draw_panel(screen, left, radius=18)
        draw_panel(screen, right, radius=18)

        eyebrow = fonts["eyebrow"].render("CONTROLLI", True, ACCENT)
        screen.blit(eyebrow, (lx, left.y + 20))
        form_rects = draw_form_controls(
            screen, fonts, state, ai, lx, left.y + 54, lw, True
        )
        draw_button(screen, fonts, buttons["start"], "Avvia", ACCENT_SOFT, active=running)
        draw_button(screen, fonts, buttons["stop"], "Stop", AMBER)
        draw_button(screen, fonts, buttons["reset"], "Reset", ACCENT)
        draw_button(screen, fonts, buttons["save"], "Salva PNG+TXT+CSV", ACCENT_SOFT)

        msg_rect = pygame.Rect(lx, buttons["reset"].bottom + 12, lw, 22)
        draw_text_clipped(
            screen,
            fonts["small"],
            state.error or state.status or "Avvia per confrontare DQN ed euristico sugli stessi seed",
            (226, 96, 110) if state.error else TEXT_MUTED,
            msg_rect,
            valign="middle",
        )
        draw_button(screen, fonts, buttons["play"], "Gioca con IA (interattivo)", ACCENT)

        rx = right.x + INNER_PAD
        rw = right.w - INNER_PAD * 2
        res_title = fonts["eyebrow"].render(f"RISULTATI · {meta.model}", True, ACCENT_SOFT)
        screen.blit(res_title, (rx, right.y + 20))
        progress = fonts["label"].render(
            f"Partite: {session.completed} / {session.n_games}", True, TEXT_COLOR
        )
        screen.blit(progress, (rx, right.y + 52))
        bar = pygame.Rect(rx, right.y + 78, rw, 12)
        pygame.draw.rect(screen, (36, 43, 62), bar, border_radius=6)
        if session.n_games:
            fill_w = int(bar.w * min(1.0, session.completed / session.n_games))
            pygame.draw.rect(screen, ACCENT_SOFT, (rx, right.y + 78, fill_w, 12), border_radius=6)

        dqn_avg = metrics.dqn_avg_score or 0.0
        heur_avg = metrics.heuristic_avg_score or 0.0
        delta = metrics.delta_avg_score
        rows = [
            (
                "DQN",
                f"Media {dqn_avg:.2f}",
                f"Best {metrics.dqn_best_score if metrics.dqn_best_score is not None else 'N/D'}",
                f"Sopravv. {metrics.dqn_avg_steps or 0.0:.1f}",
                ACCENT,
            ),
            (
                "Euristico",
                f"Media {heur_avg:.2f}",
                f"Best {metrics.heuristic_best_score if metrics.heuristic_best_score is not None else 'N/D'}",
                f"Sopravv. {metrics.heuristic_avg_steps or 0.0:.1f}",
                (92, 204, 222),
            ),
            (
                "Riepilogo",
                f"Delta {delta:+.2f}" if delta is not None else "Delta N/D",
                f"V / P / S  {metrics.wins} / {metrics.ties} / {metrics.losses}",
                f"Partite {metrics.games}",
                ACCENT_SOFT,
            ),
        ]
        card_y = right.y + 108
        card_h = 92
        for label, a, b, c, color in rows:
            card = pygame.Rect(rx, card_y, rw, card_h)
            draw_panel(screen, card, fill=(24, 30, 44), border=(52, 60, 84), radius=12, shadow=False)
            draw_text_clipped(screen, fonts["metric_label"], label.upper(), color, pygame.Rect(card.x + 14, card.y + 10, card.w - 28, 18), valign="top")
            col_w = (card.w - 28) // 3
            for i, value in enumerate((a, b, c)):
                cell = pygame.Rect(card.x + 14 + i * col_w, card.y + 36, col_w - 8, 40)
                draw_text_clipped(screen, fonts["metric"], value, TEXT_COLOR, cell, valign="middle")
            card_y += card_h + 14

        info_lines = [
            f"Checkpoint: {meta.checkpoint or 'N/D'}",
            f"Episodi training: {meta.checkpoint_episodes if meta.checkpoint_episodes is not None else 'N/D'}",
            f"Seeds: {format_seeds(meta.seeds)} · Profilo: {meta.reward_profile}",
        ]
        info_y = card_y + 6
        for line in info_lines:
            line_rect = pygame.Rect(rx, info_y, rw, 22)
            draw_text_clipped(screen, fonts["small"], line, TEXT_MUTED, line_rect, valign="middle")
            info_y += 24
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE and not state.focus:
                state.status = ""
                return
            form_action = handle_form_event(event, state, form_rects, True)
            if form_action == "back":
                state.status = ""
                return
            if form_action == "preset" or (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1
                and form_rects.seeds_check.collidepoint(event.pos)
            ):
                running = False
                state.status = "Configurazione aggiornata · premi Avvia"
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if buttons["start"].collidepoint(event.pos):
                    state.focus = None
                    if state.validate(include_games=True):
                        profile = state.active_preset(ai)
                        meta = RunMetadata(
                            ai=ai,
                            mode="benchmark",
                            reward_profile=profile,
                            seeds=list(state.seeds),
                            device=agent.device.type.upper(),
                            checkpoint=weights,
                            checkpoint_episodes=agent.episodes_done if loaded else None,
                            n_games=state.n_games,
                        )
                        session = BenchmarkSession(
                            meta, env_factory, action_fn, state.n_games, state.seeds
                        )
                        running = True
                        state.status = ""
                elif buttons["stop"].collidepoint(event.pos):
                    running = False
                    state.status = "Esecuzione fermata"
                elif buttons["reset"].collidepoint(event.pos):
                    running = False
                    meta.completed = 0
                    session = BenchmarkSession(
                        meta, env_factory, action_fn, state.n_games, state.seeds
                    )
                    state.status = "Risultati azzerati"
                elif buttons["save"].collidepoint(event.pos):
                    meta.completed = session.completed
                    png, txt, csv_file = save_benchmark_report(
                        meta, session.rows, metrics.report_lines(meta)
                    )
                    state.status = f"Salvati: {png.name}, {txt.name}, {csv_file.name}"
                elif buttons["play"].collidepoint(event.pos):
                    state.status = ""
                    (run_ai1_play if ai == "ai1" else run_ai2_play)(
                        screen, clock, fonts, state
                    )


def run_menu(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    has_ai1: bool,
    has_ai2: bool,
    device_name: str,
) -> str:
    cards = [
        make_card("Addestramento", "Allena AI 1 oppure AI 2", ACCENT, "train"),
        make_card("Gioca con IA", "Affronta AI 1 oppure AI 2", ACCENT_SOFT, "play"),
        make_card(
            "Giocatore euristico",
            "Regole deterministiche · senza AI",
            (92, 204, 222),
            "heuristic",
        ),
        make_card("Gioca manualmente", "Frecce o WASD", (244, 178, 92), "manual"),
        make_card("Esci", "Chiudi l'applicazione", (226, 96, 110), "exit"),
    ]
    pending: Optional[str] = None
    wait = 0.0
    status = f"Device: {device_name}   ·   AI1: {'OK' if has_ai1 else 'NO'}   ·   AI2: {'OK' if has_ai2 else 'NO'}"

    while True:
        dt = clock.tick(60) / 1000.0
        mouse_pos = pygame.mouse.get_pos()
        _, content, footer = draw_menu_shell(screen, fonts, "DEEP Q-NETWORK", "SNAKE DQN", status)
        card_h = 74
        gap = 88
        total_h = card_h * len(cards) + (gap - card_h) * (len(cards) - 1)
        start_y = content.y + max(8, (content.h - total_h) // 2)
        draw_card_list(screen, fonts, cards, mouse_pos, dt, start_y, gap, card_h=card_h, card_w=560)

        hint = fonts["small"].render("1-5: scorciatoie", True, TEXT_MUTED)
        screen.blit(hint, hint.get_rect(center=footer.center))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            action = handle_card_events(
                event,
                cards,
                {
                    pygame.K_1: "train",
                    pygame.K_2: "play",
                    pygame.K_3: "heuristic",
                    pygame.K_4: "manual",
                    pygame.K_5: "exit",
                },
            )
            if action is not None:
                pending = action
                wait = 0.09

        if pending is not None:
            wait -= dt
            if wait <= 0:
                return pending


def make_env(ai: str, profile: str, seed: Optional[int] = None) -> SnakeEnv:
    return SnakeEnv(
        width=GRID_W,
        height=GRID_H,
        seed=seed,
        rewards=REWARD_PRESETS[profile],
    )


def make_env_ai1() -> SnakeEnv:
    return make_env("ai1", DEFAULT_PROFILE["ai1"])


def make_env_ai2() -> SnakeEnv:
    return make_env("ai2", DEFAULT_PROFILE["ai2"])


def apply_episode_seed(env: SnakeEnv, episode_index: int, seeds: List[int]) -> None:
    if not seeds:
        return
    seed = episode_seed(episode_index, seeds)
    env.rng = random.Random(seed)


def run_manual(
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai1()
    pending_dir = env.direction

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key in (pygame.K_UP, pygame.K_w):
                    pending_dir = Direction.UP
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    pending_dir = Direction.DOWN
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    pending_dir = Direction.LEFT
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    pending_dir = Direction.RIGHT

        res = env.step_direction(pending_dir)
        draw_board(screen, fonts, env, "MANUALE")
        if res.done:
            pygame.time.wait(600)
            env.reset()
            pending_dir = env.direction
        clock.tick(12)


def run_heuristic_play(
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai1()
    player = HeuristicPlayer()
    label = "Giocatore euristico"

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return

        action = player.choose_action(env)
        res = env.step(action)
        draw_board(screen, fonts, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_ai1_play(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    app_state: AppState,
) -> None:
    env = make_env("ai1", app_state.active_preset("ai1"))
    agent = DQNAgent(state_dim=11, action_dim=3)
    loaded = agent.load(WEIGHTS_AI1)
    agent.policy_net.eval()
    label = f"AI 1 ({agent.device.type.upper()})" if loaded else "AI 1 (no weights)"

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return

        features = env.get_state()
        action = agent.select_action(features, explore=False)
        res = env.step(action)
        draw_board(screen, fonts, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_train_ai1(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    app_state: AppState,
) -> None:
    if not run_setup(screen, clock, fonts, app_state, "ai1"):
        return
    profile = app_state.active_preset("ai1")
    env = make_env("ai1", profile)
    agent = DQNAgent(state_dim=11, action_dim=3, batch_size=256)
    loaded = agent.load(WEIGHTS_AI1)

    meta = RunMetadata(
        ai="ai1",
        mode="training",
        reward_profile=profile,
        seeds=list(app_state.seeds),
        device=agent.device.type.upper(),
        checkpoint=WEIGHTS_AI1,
        checkpoint_episodes=agent.episodes_done if loaded else None,
    )
    if meta.seeds:
        set_seed(meta.seeds[0])
    apply_episode_seed(env, agent.episodes_done, meta.seeds)

    best_score = 0
    turbo = True
    step_counter = 0
    recent_scores: List[int] = []
    block_scores: List[int] = []
    curve: List[Tuple[int, float]] = []
    series = TrainingSeries()
    show_graph = False
    start_time = time.perf_counter()
    last_draw = 0.0

    def save_snapshot() -> None:
        average = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
        png, txt = save_training_report(
            meta,
            curve,
            [
                f"Best: {best_score} · Media ultimi 20: {average:.2f}",
                f"Episodi registrati: {len(series.scores)} · Medie: {len(series.averages)}",
            ],
            training=series,
        )
        app_state.status = f"Salvati: {png.name}, {txt.name}"

    _, log_file = open_training_log("AI1", meta)
    with log_file:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    agent.save(WEIGHTS_AI1)
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if graph_save_button_rect().collidepoint(event.pos) and show_graph:
                        save_snapshot()
                    elif training_save_button_rect().collidepoint(event.pos):
                        save_snapshot()
                    elif learning_button_rect().collidepoint(event.pos):
                        show_graph = not show_graph
                    elif show_graph and not graph_overlay_rect().collidepoint(event.pos):
                        show_graph = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if show_graph:
                            show_graph = False
                        else:
                            agent.save(WEIGHTS_AI1)
                            return
                    if event.key == pygame.K_t:
                        turbo = not turbo
                    if event.key == pygame.K_g:
                        show_graph = not show_graph
                    if event.key == pygame.K_s:
                        save_snapshot()

            steps_per_frame = 200 if turbo else 20
            for _ in range(steps_per_frame):
                step_counter += 1
                features = env.get_state()
                action = agent.select_action(features, explore=True)
                res = env.step(action)
                agent.remember(features, action, res.reward, res.state, res.done)

                if step_counter % 4 == 0:
                    agent.train_step()

                if res.done:
                    best_score = max(best_score, res.score)
                    recent_scores.append(res.score)
                    if len(recent_scores) > 20:
                        recent_scores.pop(0)
                    block_scores.append(res.score)
                    agent.end_episode()
                    series.add_episode(agent.episodes_done, res.score, best_score)
                    if agent.episodes_done % 50 == 0:
                        agent.save(WEIGHTS_AI1)
                    if agent.episodes_done % LOG_EVERY_CYCLES == 0 and block_scores:
                        block_avg = sum(block_scores) / len(block_scores)
                        stamp = datetime.now().strftime("%H:%M:%S")
                        log_file.write(
                            f"{stamp} ciclo={agent.episodes_done} avg={block_avg:.2f} "
                            f"best={max(block_scores)} min={min(block_scores)}\n"
                        )
                        curve.append((agent.episodes_done, block_avg))
                        series.add_average(agent.episodes_done, block_avg)
                        block_scores.clear()
                    apply_episode_seed(env, agent.episodes_done, meta.seeds)
                    env.reset()

            now = time.perf_counter()
            if not turbo or (now - last_draw) >= 0.1:
                average = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
                draw_training_view(
                    screen,
                    fonts,
                    env,
                    ai_full="AI 1 (11 feat)",
                    cycles=agent.episodes_done,
                    best=best_score,
                    average=average,
                    score=env.score,
                    elapsed=now - start_time,
                    turbo=turbo,
                    device_name=agent.device.type.upper(),
                    series=series,
                    show_graph=show_graph,
                    meta=meta,
                )
                last_draw = now
            if not turbo:
                clock.tick(30)


def run_ai2_play(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    app_state: AppState,
) -> None:
    env = make_env("ai2", app_state.active_preset("ai2"))
    agent = GridDQNAgent(
        in_channels=4, grid_w=GRID_W, grid_h=GRID_H, action_dim=3, memory_size=1024
    )
    loaded = agent.load(WEIGHTS_AI2)
    agent.policy_net.eval()
    label = f"AI 2 ({agent.device.type.upper()})" if loaded else "AI 2 (no weights)"

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return

        grid = env.get_grid_state()
        action = agent.select_action(grid, explore=False)
        res = env.step_grid(action)
        draw_board(screen, fonts, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_train_ai2(
    screen: pygame.Surface,
    clock: pygame.time.Clock,
    fonts: Dict[str, pygame.font.Font],
    app_state: AppState,
) -> None:
    if not run_setup(screen, clock, fonts, app_state, "ai2"):
        return
    profile = app_state.active_preset("ai2")
    env = make_env("ai2", profile)
    agent = GridDQNAgent(
        in_channels=4,
        grid_w=GRID_W,
        grid_h=GRID_H,
        action_dim=3,
        batch_size=128,
    )
    loaded = agent.load(WEIGHTS_AI2)

    meta = RunMetadata(
        ai="ai2",
        mode="training",
        reward_profile=profile,
        seeds=list(app_state.seeds),
        device=agent.device.type.upper(),
        checkpoint=WEIGHTS_AI2,
        checkpoint_episodes=agent.episodes_done if loaded else None,
    )
    if meta.seeds:
        set_seed(meta.seeds[0])
    apply_episode_seed(env, agent.episodes_done, meta.seeds)
    grid = env.get_grid_state()

    best_score = 0
    turbo = True
    step_counter = 0
    recent_scores: List[int] = []
    block_scores: List[int] = []
    curve: List[Tuple[int, float]] = []
    series = TrainingSeries()
    show_graph = False
    start_time = time.perf_counter()
    last_draw = 0.0

    def save_snapshot() -> None:
        average = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
        png, txt = save_training_report(
            meta,
            curve,
            [
                f"Best: {best_score} · Media ultimi 20: {average:.2f}",
                f"Episodi registrati: {len(series.scores)} · Medie: {len(series.averages)}",
            ],
            training=series,
        )
        app_state.status = f"Salvati: {png.name}, {txt.name}"

    _, log_file = open_training_log("AI2", meta)
    with log_file:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    agent.save(WEIGHTS_AI2)
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if graph_save_button_rect().collidepoint(event.pos) and show_graph:
                        save_snapshot()
                    elif training_save_button_rect().collidepoint(event.pos):
                        save_snapshot()
                    elif learning_button_rect().collidepoint(event.pos):
                        show_graph = not show_graph
                    elif show_graph and not graph_overlay_rect().collidepoint(event.pos):
                        show_graph = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        if show_graph:
                            show_graph = False
                        else:
                            agent.save(WEIGHTS_AI2)
                            return
                    if event.key == pygame.K_t:
                        turbo = not turbo
                    if event.key == pygame.K_g:
                        show_graph = not show_graph
                    if event.key == pygame.K_s:
                        save_snapshot()

            steps_per_frame = 80 if turbo else 8
            for _ in range(steps_per_frame):
                step_counter += 1
                action = agent.select_action(grid, explore=True)
                res = env.step_grid(action)
                agent.remember(grid, action, res.reward, res.grid, res.done)

                if step_counter % 2 == 0:
                    agent.train_step()

                if res.done:
                    best_score = max(best_score, res.score)
                    recent_scores.append(res.score)
                    if len(recent_scores) > 20:
                        recent_scores.pop(0)
                    block_scores.append(res.score)
                    agent.end_episode()
                    series.add_episode(agent.episodes_done, res.score, best_score)
                    if agent.episodes_done % 50 == 0:
                        agent.save(WEIGHTS_AI2)
                    if agent.episodes_done % LOG_EVERY_CYCLES == 0 and block_scores:
                        block_avg = sum(block_scores) / len(block_scores)
                        stamp = datetime.now().strftime("%H:%M:%S")
                        log_file.write(
                            f"{stamp} ciclo={agent.episodes_done} avg={block_avg:.2f} "
                            f"best={max(block_scores)} min={min(block_scores)}\n"
                        )
                        curve.append((agent.episodes_done, block_avg))
                        series.add_average(agent.episodes_done, block_avg)
                        block_scores.clear()
                    apply_episode_seed(env, agent.episodes_done, meta.seeds)
                    env.reset()
                    grid = env.get_grid_state()
                else:
                    grid = res.grid

            now = time.perf_counter()
            if not turbo or (now - last_draw) >= 0.1:
                average = sum(recent_scores) / len(recent_scores) if recent_scores else 0.0
                draw_training_view(
                    screen,
                    fonts,
                    env,
                    ai_full="AI 2 (Griglia)",
                    cycles=agent.episodes_done,
                    best=best_score,
                    average=average,
                    score=env.score,
                    elapsed=now - start_time,
                    turbo=turbo,
                    device_name=agent.device.type.upper(),
                    series=series,
                    show_graph=show_graph,
                    meta=meta,
                )
                last_draw = now
            if not turbo:
                clock.tick(30)


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake DQN")
    clock = pygame.time.Clock()

    device_name = get_device().type.upper()
    fonts = make_fonts()
    app_state = AppState()

    while True:
        has_ai1 = Path(WEIGHTS_AI1).exists()
        has_ai2 = Path(WEIGHTS_AI2).exists()
        choice = run_menu(screen, clock, fonts, has_ai1, has_ai2, device_name)

        if choice == "exit":
            pygame.quit()
            sys.exit()
        if choice == "manual":
            run_manual(screen, clock, fonts)
            continue
        if choice == "heuristic":
            run_heuristic_play(screen, clock, fonts)
            continue

        ai = run_choose_ai(
            screen,
            clock,
            fonts,
            "Addestra un'IA" if choice == "train" else "Gioca con un'IA",
            has_ai1,
            has_ai2,
        )
        if ai is None:
            continue
        if choice == "train":
            (run_train_ai1 if ai == "ai1" else run_train_ai2)(screen, clock, fonts, app_state)
        else:
            run_benchmark(screen, clock, fonts, app_state, ai)


if __name__ == "__main__":
    main()
