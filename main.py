from datetime import datetime
from pathlib import Path
import math
import sys
import time
from typing import Dict, List, Optional, TextIO, Tuple
import pygame

from dqn_agent import DQNAgent, GridDQNAgent, get_device
from heuristic_player import HeuristicPlayer
from snake_game import (
    CHECKPOINT_AI1,
    CHECKPOINT_AI2,
    Direction,
    GRID_SIZE,
    RewardConfig,
    SnakeEnv,
)

CELL_SIZE = 40
GRID_W = GRID_SIZE
GRID_H = GRID_SIZE
HUD_H = 48
GRID_PX_W = GRID_W * CELL_SIZE
GRID_PX_H = GRID_H * CELL_SIZE
PAD = 20
BOARD_GAP = 10
PANEL_GAP = 18
SIDE_W = 264
PANEL_EXTRA_H = 120
MENU_EXTRA_H = 40
WIDTH = PAD * 2 + GRID_PX_W + PANEL_GAP + SIDE_W
HEIGHT = PAD * 2 + HUD_H + BOARD_GAP + GRID_PX_H + MENU_EXTRA_H

WEIGHTS_AI1 = CHECKPOINT_AI1
WEIGHTS_AI2 = CHECKPOINT_AI2
TRAINING_DATA_DIR = "training_data"
LOG_EVERY_CYCLES = 50
LOG_BUFFER_SIZE = 8192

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
        "title": make_font(42, "bold"),
        "eyebrow": make_font(13, "semibold"),
        "card_title": make_font(22, "semibold"),
        "card_sub": make_font(14, "regular"),
        "hud": make_font(16, "medium"),
        "label": make_font(13, "medium"),
        "value": make_font(24, "semibold"),
        "small": make_font(12, "regular"),
    }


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
    panel_y = max(4, (HEIGHT - panel_h) // 2)
    return pygame.Rect(board.right + PANEL_GAP, panel_y, SIDE_W, panel_h)


def learning_button_rect() -> pygame.Rect:
    panel = training_panel_rect()
    return pygame.Rect(panel.x + 18, panel.bottom - 64, panel.w - 36, 34)


def open_training_log(ai_tag: str) -> Tuple[Path, TextIO]:
    data_dir = Path(TRAINING_DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = data_dir / f"{ai_tag}_{stamp}.txt"
    suffix = 1
    while path.exists():
        path = data_dir / f"{ai_tag}_{stamp}_{suffix}.txt"
        suffix += 1
    return path, open(path, "w", buffering=LOG_BUFFER_SIZE, encoding="utf-8")


def draw_learning_graph(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    rect: pygame.Rect,
    curve: List[Tuple[int, float]],
) -> None:
    overlay = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
    overlay.fill((14, 18, 28, 240))
    screen.blit(overlay, rect)
    pygame.draw.rect(screen, CARD_BORDER, rect, width=1, border_radius=16)

    title = fonts["card_title"].render("Apprendimento", True, TEXT_COLOR)
    screen.blit(title, (rect.x + 22, rect.y + 18))
    sub = fonts["card_sub"].render("Media del punteggio per ciclo", True, TEXT_MUTED)
    screen.blit(sub, (rect.x + 22, rect.y + 47))

    plot = pygame.Rect(rect.x + 46, rect.y + 80, rect.w - 68, rect.h - 124)
    pygame.draw.rect(screen, (22, 27, 40), plot, border_radius=10)
    pygame.draw.rect(screen, (42, 49, 68), plot, width=1, border_radius=10)

    if not curve:
        empty = fonts["card_sub"].render(
            f"In attesa dei primi {LOG_EVERY_CYCLES} cicli...", True, TEXT_MUTED
        )
        screen.blit(empty, empty.get_rect(center=plot.center))
        return

    values = [v for _, v in curve]
    lo, hi = min(values), max(values)
    if hi - lo < 1e-6:
        lo -= 1.0
        hi += 1.0
    else:
        pad = (hi - lo) * 0.1
        lo -= pad
        hi += pad

    for i in range(5):
        y = plot.y + int(plot.h * i / 4)
        pygame.draw.line(screen, (36, 43, 60), (plot.x, y), (plot.right, y))
        tick = fonts["small"].render(f"{hi - (hi - lo) * i / 4:.1f}", True, TEXT_MUTED)
        screen.blit(tick, (plot.x - tick.get_width() - 8, y - tick.get_height() // 2))

    first, last = curve[0][0], curve[-1][0]
    span = max(1, last - first)
    points = [
        (
            int(plot.x + (cycle - first) / span * plot.w),
            int(plot.bottom - (val - lo) / (hi - lo) * plot.h),
        )
        for cycle, val in curve
    ]
    if len(points) >= 2:
        pygame.draw.lines(screen, ACCENT_SOFT, False, points, 3)
    for px, py in points:
        pygame.draw.circle(screen, ACCENT_SOFT, (px, py), 3)

    lbl_start = fonts["small"].render(f"Ciclo {first}", True, TEXT_MUTED)
    lbl_end = fonts["small"].render(f"Ciclo {last}", True, TEXT_MUTED)
    screen.blit(lbl_start, (plot.x, plot.bottom + 8))
    screen.blit(lbl_end, (plot.right - lbl_end.get_width(), plot.bottom + 8))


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
    curve: List[Tuple[int, float]],
    show_graph: bool,
) -> None:
    screen.blit(get_background(), (0, 0))

    board_rect = training_board_rect()
    draw_panel(screen, board_rect, fill=BOARD_BG, radius=16)
    draw_grid(screen, board_rect, env)
    if show_graph:
        draw_learning_graph(screen, fonts, board_rect, curve)

    panel = training_panel_rect()
    draw_panel(screen, panel, radius=18)

    left = panel.x + 20
    eyebrow = fonts["eyebrow"].render("ADDESTRAMENTO", True, ACCENT)
    eyebrow_y = panel.y + 18
    screen.blit(eyebrow, (left, eyebrow_y))

    badge_txt = fonts["small"].render("TURBO" if turbo else "NORM", True, TEXT_MUTED)
    badge = pygame.Rect(
        panel.right - 20 - badge_txt.get_width() - 18,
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
    btn = learning_button_rect()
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

    content_top = eyebrow_y + eyebrow.get_height() + 14
    content_bottom = btn.y - 14
    total_h = sum(item[3] for item in rendered)
    gap = max(4.0, (content_bottom - content_top - total_h) / max(1, len(rendered) - 1))
    y = float(content_top)
    for label, lbl, val, pair_h in rendered:
        lbl_y = int(y)
        val_y = lbl_y + lbl.get_height() + 4
        screen.blit(lbl, (left, lbl_y))
        screen.blit(val, (left, val_y))
        if label == "Average":
            pygame.draw.rect(
                screen,
                AMBER,
                (left, val_y + val.get_height() + 5, val.get_width() + 14, 3),
                border_radius=1,
            )
        y += pair_h + gap
    btn_hover = btn.collidepoint(pygame.mouse.get_pos())
    btn_fill = lerp_color((36, 43, 62), (52, 62, 88), 1.0 if (btn_hover or show_graph) else 0.0)
    btn_border = ACCENT_SOFT if show_graph else lerp_color(CARD_BORDER, ACCENT, 1.0 if btn_hover else 0.0)
    draw_panel(screen, btn, fill=btn_fill, border=btn_border, radius=10, shadow=False)
    btn_txt = fonts["label"].render("Mostra apprendimento", True, TEXT_COLOR)
    screen.blit(btn_txt, btn_txt.get_rect(center=btn.center))

    hint = fonts["small"].render(f"{device_name} · T: Turbo · ESC: Menu", True, TEXT_MUTED)
    screen.blit(hint, (left, panel.bottom - 24))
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
    card_h: int = 66,
) -> None:
    card_w = 420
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

        offset_y = (card_h - 66) // 2
        bar = pygame.Rect(rect.x + 14, rect.centery - (rect.h - 28) // 2, 4, rect.h - 28)
        pygame.draw.rect(screen, card["accent"], bar, border_radius=2)

        title = fonts["card_title"].render(card["title"], True, TEXT_COLOR)
        screen.blit(title, (rect.x + 32, rect.y + 11 + offset_y))
        sub = fonts["card_sub"].render(card["subtitle"], True, TEXT_MUTED)
        screen.blit(sub, (rect.x + 32, rect.y + 40 + offset_y))

        arrow = fonts["card_title"].render("›", True, lerp_color(TEXT_MUTED, card["accent"], h))
        screen.blit(
            arrow,
            (rect.right - 32 - arrow.get_width() + round(4 * h), rect.centery - arrow.get_height() // 2 - 2),
        )


def draw_menu_shell(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    eyebrow: str,
    title: str,
    status: str,
) -> None:
    screen.blit(get_background(), (0, 0))
    eb = fonts["eyebrow"].render(eyebrow, True, ACCENT)
    screen.blit(eb, eb.get_rect(center=(WIDTH // 2, 40)))
    ttl = fonts["title"].render(title, True, TEXT_COLOR)
    screen.blit(ttl, ttl.get_rect(center=(WIDTH // 2, 82)))

    chip = fonts["small"].render(status, True, TEXT_MUTED)
    chip_rect = pygame.Rect(WIDTH // 2 - chip.get_width() // 2 - 14, 116, chip.get_width() + 28, 26)
    pygame.draw.rect(screen, (28, 34, 50), chip_rect, border_radius=13)
    pygame.draw.rect(screen, CARD_BORDER, chip_rect, width=1, border_radius=13)
    screen.blit(chip, (chip_rect.x + 14, chip_rect.centery - chip.get_height() // 2))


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
    back_hint = fonts["small"].render("ESC: Indietro", True, TEXT_MUTED)

    while True:
        dt = clock.tick(60) / 1000.0
        mouse_pos = pygame.mouse.get_pos()
        draw_menu_shell(screen, fonts, "SCEGLI MODELLO", heading, f"Griglia {GRID_W}x{GRID_H}")
        draw_card_list(screen, fonts, cards, mouse_pos, dt, 190, 100)
        screen.blit(back_hint, back_hint.get_rect(center=(WIDTH // 2, HEIGHT - 36)))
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
    footer = fonts["small"].render("1-5: scorciatoie", True, TEXT_MUTED)

    use_fixed_seeds = True
    seed_box = pygame.Rect(40, HEIGHT - 62, 24, 24)


    while True:
        dt = clock.tick(60) / 1000.0
        mouse_pos = pygame.mouse.get_pos()
        draw_menu_shell(screen, fonts, "DEEP Q-NETWORK", "SNAKE DQN", status)
        draw_card_list(screen, fonts, cards, mouse_pos, dt, 161, 68, card_h=58)
        draw_checkbox(screen, fonts["small"], seed_box, "Seed fissi (42, 101, ...)", use_fixed_seeds)

        screen.blit(footer, footer.get_rect(center=(WIDTH // 2, HEIGHT - 22)))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if seed_box.collidepoint(event.pos):
                    use_fixed_seeds = not use_fixed_seeds
                    continue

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


def make_env_ai1() -> SnakeEnv:
    """Ricompense originali invariate per AI 1."""
    return SnakeEnv(
        width=GRID_W,
        height=GRID_H,
        rewards=RewardConfig(
            game_over=-10.0,
            step=-0.05,
            food=10.0,
            distance_shaping=0.0,
        ),
    )


def make_env_ai2() -> SnakeEnv:
    """Reward shaping leggero sulla distanza dal cibo per AI 2."""
    return SnakeEnv(
        width=GRID_W,
        height=GRID_H,
        rewards=RewardConfig(
            game_over=-10.0,
            step=-0.02,
            food=15.0,
            distance_shaping=0.25,
        ),
    )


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
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai1()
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

        state = env.get_state()
        action = agent.select_action(state, explore=False)
        res = env.step(action)
        draw_board(screen, fonts, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_train_ai1(
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai1()
    agent = DQNAgent(state_dim=11, action_dim=3, batch_size=256)
    agent.load(WEIGHTS_AI1)

    best_score = 0
    turbo = True
    step_counter = 0
    recent_scores: List[int] = []
    block_scores: List[int] = []
    curve: List[Tuple[int, float]] = []
    show_graph = False
    start_time = time.perf_counter()
    last_draw = 0.0

    _, log_file = open_training_log("AI1")
    with log_file:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    agent.save(WEIGHTS_AI1)
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if learning_button_rect().collidepoint(event.pos):
                        show_graph = not show_graph
                    elif show_graph and training_board_rect().collidepoint(event.pos):
                        show_graph = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        agent.save(WEIGHTS_AI1)
                        return
                    if event.key == pygame.K_t:
                        turbo = not turbo
                    if event.key == pygame.K_g:
                        show_graph = not show_graph

            steps_per_frame = 200 if turbo else 20
            for _ in range(steps_per_frame):
                step_counter += 1
                state = env.get_state()
                action = agent.select_action(state, explore=True)
                res = env.step(action)
                agent.remember(state, action, res.reward, res.state, res.done)

                if step_counter % 4 == 0:
                    agent.train_step()

                if res.done:
                    best_score = max(best_score, res.score)
                    recent_scores.append(res.score)
                    if len(recent_scores) > 20:
                        recent_scores.pop(0)
                    block_scores.append(res.score)
                    agent.end_episode()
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
                        block_scores.clear()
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
                    curve=curve,
                    show_graph=show_graph,
                )
                last_draw = now
            if not turbo:
                clock.tick(30)


def run_ai2_play(
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai2()
    agent = GridDQNAgent(
        in_channels=4, grid_w=GRID_W, grid_h=GRID_H, action_dim=3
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
    screen: pygame.Surface, clock: pygame.time.Clock, fonts: Dict[str, pygame.font.Font]
) -> None:
    env = make_env_ai2()
    agent = GridDQNAgent(
        in_channels=4,
        grid_w=GRID_W,
        grid_h=GRID_H,
        action_dim=3,
        batch_size=128,
    )
    agent.load(WEIGHTS_AI2)

    best_score = 0
    turbo = True
    step_counter = 0
    grid = env.get_grid_state()
    recent_scores: List[int] = []
    block_scores: List[int] = []
    curve: List[Tuple[int, float]] = []
    show_graph = False
    start_time = time.perf_counter()
    last_draw = 0.0

    _, log_file = open_training_log("AI2")
    with log_file:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    agent.save(WEIGHTS_AI2)
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    if learning_button_rect().collidepoint(event.pos):
                        show_graph = not show_graph
                    elif show_graph and training_board_rect().collidepoint(event.pos):
                        show_graph = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        agent.save(WEIGHTS_AI2)
                        return
                    if event.key == pygame.K_t:
                        turbo = not turbo
                    if event.key == pygame.K_g:
                        show_graph = not show_graph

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
                        block_scores.clear()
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
                    curve=curve,
                    show_graph=show_graph,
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
            (run_train_ai1 if ai == "ai1" else run_train_ai2)(screen, clock, fonts)
        else:
            (run_ai1_play if ai == "ai1" else run_ai2_play)(screen, clock, fonts)


if __name__ == "__main__":
    main()
