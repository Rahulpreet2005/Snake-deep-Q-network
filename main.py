from pathlib import Path
import sys
import pygame

from dqn_agent import DQNAgent, GridDQNAgent, get_device
from snake_game import Direction, RewardConfig, SnakeEnv

CELL_SIZE = 24
GRID_W = 20
GRID_H = 20
HUD_H = 48
WIDTH = GRID_W * CELL_SIZE
HEIGHT = GRID_H * CELL_SIZE + HUD_H

WEIGHTS_AI1 = "snake_dqn.pt"
WEIGHTS_AI2 = "snake_dqn_grid.pt"

BG_COLOR = (18, 18, 22)
GRID_COLOR = (30, 30, 36)
SNAKE_HEAD = (70, 220, 120)
SNAKE_BODY = (40, 165, 90)
FOOD_COLOR = (235, 75, 75)
TEXT_COLOR = (240, 240, 245)
BTN_COLOR = (45, 50, 62)
BTN_HOVER = (70, 82, 105)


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


def draw_board(
    screen: pygame.Surface, font: pygame.font.Font, env: SnakeEnv, mode_label: str
) -> None:
    screen.fill(BG_COLOR)
    pygame.draw.rect(screen, (28, 30, 38), (0, 0, WIDTH, HUD_H))

    info = font.render(
        f"{mode_label} | Score: {env.score} | T:Turbo ESC:Menu", True, TEXT_COLOR
    )
    screen.blit(info, (10, 14))

    for x in range(0, WIDTH, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (x, HUD_H), (x, HEIGHT))
    for y in range(HUD_H, HEIGHT, CELL_SIZE):
        pygame.draw.line(screen, GRID_COLOR, (0, y), (WIDTH, y))

    if env.food != (-1, -1):
        fx, fy = env.food
        pygame.draw.rect(
            screen,
            FOOD_COLOR,
            (
                fx * CELL_SIZE + 2,
                fy * CELL_SIZE + HUD_H + 2,
                CELL_SIZE - 4,
                CELL_SIZE - 4,
            ),
            border_radius=4,
        )

    for i, (sx, sy) in enumerate(env.snake):
        color = SNAKE_HEAD if i == 0 else SNAKE_BODY
        pygame.draw.rect(
            screen,
            color,
            (
                sx * CELL_SIZE + 1,
                sy * CELL_SIZE + HUD_H + 1,
                CELL_SIZE - 2,
                CELL_SIZE - 2,
            ),
            border_radius=4,
        )

    pygame.display.flip()


def draw_menu(
    screen: pygame.Surface,
    title_font: pygame.font.Font,
    btn_font: pygame.font.Font,
    small_font: pygame.font.Font,
    mouse_pos,
    has_ai1: bool,
    has_ai2: bool,
    device_name: str,
):
    screen.fill(BG_COLOR)
    title = title_font.render("SNAKE DQN", True, TEXT_COLOR)
    screen.blit(title, title.get_rect(center=(WIDTH // 2, 62)))

    status = (
        f"Device: {device_name} | "
        f"AI1: {'OK' if has_ai1 else 'NO'} | "
        f"AI2: {'OK' if has_ai2 else 'NO'}"
    )
    sub = small_font.render(status, True, (160, 170, 190))
    screen.blit(sub, sub.get_rect(center=(WIDTH // 2, 104)))

    labels = [
        "1. Addestra AI 1 (11 feat)",
        "2. Gioca AI 1 (11 feat)",
        "3. Addestra AI 2 (Griglia)",
        "4. Gioca AI 2 (Griglia)",
        "5. Gioca manualmente",
    ]
    options = []
    start_y = 148
    gap = 64
    for i, label in enumerate(labels):
        rect = pygame.Rect(WIDTH // 2 - 195, start_y + i * gap, 390, 52)
        color = BTN_HOVER if rect.collidepoint(mouse_pos) else BTN_COLOR
        pygame.draw.rect(screen, color, rect, border_radius=8)
        pygame.draw.rect(screen, (110, 120, 140), rect, width=1, border_radius=8)
        txt = btn_font.render(label, True, TEXT_COLOR)
        screen.blit(txt, txt.get_rect(center=rect.center))
        options.append((label, rect))

    pygame.display.flip()
    return options


def run_manual(
    screen: pygame.Surface, clock: pygame.time.Clock, font: pygame.font.Font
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
        draw_board(screen, font, env, "MANUALE")
        if res.done:
            pygame.time.wait(600)
            env.reset()
            pending_dir = env.direction
        clock.tick(12)


def run_ai1_play(
    screen: pygame.Surface, clock: pygame.time.Clock, font: pygame.font.Font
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
        draw_board(screen, font, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_train_ai1(
    screen: pygame.Surface, clock: pygame.time.Clock, font: pygame.font.Font
) -> None:
    env = make_env_ai1()
    agent = DQNAgent(state_dim=11, action_dim=3, batch_size=256)
    agent.load(WEIGHTS_AI1)

    best_score = 0
    turbo = True
    step_counter = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                agent.save(WEIGHTS_AI1)
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    agent.save(WEIGHTS_AI1)
                    return
                if event.key == pygame.K_t:
                    turbo = not turbo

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
                agent.end_episode()
                if agent.episodes_done % 50 == 0:
                    agent.save(WEIGHTS_AI1)
                env.reset()

        mode = "TURBO" if turbo else "NORM"
        label = (
            f"AI1[{agent.device.type.upper()}/{mode}] "
            f"Ep:{agent.episodes_done} Best:{best_score} Eps:{agent.epsilon:.2f}"
        )
        draw_board(screen, font, env, label)
        clock.tick(60 if turbo else 30)


def run_ai2_play(
    screen: pygame.Surface, clock: pygame.time.Clock, font: pygame.font.Font
) -> None:
    env = make_env_ai2()
    agent = GridDQNAgent(in_channels=4, grid_w=GRID_W, grid_h=GRID_H, action_dim=3)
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
        draw_board(screen, font, env, label)
        if res.done:
            pygame.time.wait(300)
            env.reset()
        clock.tick(18)


def run_train_ai2(
    screen: pygame.Surface, clock: pygame.time.Clock, font: pygame.font.Font
) -> None:
    env = make_env_ai2()
    agent = GridDQNAgent(
        in_channels=4, grid_w=GRID_W, grid_h=GRID_H, action_dim=3, batch_size=128
    )
    agent.load(WEIGHTS_AI2)

    best_score = 0
    turbo = True
    step_counter = 0

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                agent.save(WEIGHTS_AI2)
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    agent.save(WEIGHTS_AI2)
                    return
                if event.key == pygame.K_t:
                    turbo = not turbo

        steps_per_frame = 80 if turbo else 8
        for _ in range(steps_per_frame):
            step_counter += 1
            grid = env.get_grid_state()
            action = agent.select_action(grid, explore=True)
            res = env.step_grid(action)
            agent.remember(grid, action, res.reward, res.grid, res.done)

            if step_counter % 2 == 0:
                agent.train_step()

            if res.done:
                best_score = max(best_score, res.score)
                agent.end_episode()
                if agent.episodes_done % 50 == 0:
                    agent.save(WEIGHTS_AI2)
                env.reset()

        mode = "TURBO" if turbo else "NORM"
        label = (
            f"AI2[{agent.device.type.upper()}/{mode}] "
            f"Ep:{agent.episodes_done} Best:{best_score} Eps:{agent.epsilon:.2f}"
        )
        draw_board(screen, font, env, label)
        clock.tick(60 if turbo else 30)


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Snake DQN")
    clock = pygame.time.Clock()

    device_name = get_device().type.upper()

    title_font = pygame.font.SysFont("arial", 40, bold=True)
    btn_font = pygame.font.SysFont("arial", 21)
    small_font = pygame.font.SysFont("arial", 17)
    hud_font = pygame.font.SysFont("arial", 16)

    handlers = [
        run_train_ai1,
        run_ai1_play,
        run_train_ai2,
        run_ai2_play,
        run_manual,
    ]
    keys = [
        pygame.K_1,
        pygame.K_2,
        pygame.K_3,
        pygame.K_4,
        pygame.K_5,
    ]

    while True:
        mouse_pos = pygame.mouse.get_pos()
        has_ai1 = Path(WEIGHTS_AI1).exists()
        has_ai2 = Path(WEIGHTS_AI2).exists()
        options = draw_menu(
            screen,
            title_font,
            btn_font,
            small_font,
            mouse_pos,
            has_ai1,
            has_ai2,
            device_name,
        )

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                for key, fn in zip(keys, handlers):
                    if event.key == key:
                        fn(screen, clock, hud_font)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                for idx, (_, rect) in enumerate(options):
                    if rect.collidepoint(event.pos):
                        handlers[idx](screen, clock, hud_font)

        clock.tick(30)


if __name__ == "__main__":
    main()
