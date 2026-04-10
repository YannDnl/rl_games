import pygame
from tetris.renderer import Renderer
from tetris.constants import WINDOW_WIDTH, WINDOW_HEIGHT, FPS
from agent.env import TetrisEnv


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Tetris")
    clock = pygame.time.Clock()

    env = TetrisEnv()
    game = env.game
    renderer = Renderer(screen)
    cum_reward = 0.0

    running = True
    while running:
        # Capture state before any action this frame
        if not game.game_over:
            prev_piece_id = id(game.current)
            prev_score    = game.score
            prev_level    = game.level

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    env.reset()
                    game = env.game
                    cum_reward = 0.0
                elif not game.game_over:
                    if event.key == pygame.K_LEFT:
                        game.move(-1)
                    elif event.key == pygame.K_RIGHT:
                        game.move(1)
                    elif event.key == pygame.K_UP:
                        game.rotate(1)
                    elif event.key == pygame.K_z:
                        game.rotate(-1)
                    elif event.key == pygame.K_DOWN:
                        game.soft_drop()
                    elif event.key == pygame.K_SPACE:
                        game.hard_drop()

        if not game.game_over:
            game.update()
            piece_placed = (id(game.current) != prev_piece_id) or game.game_over
            if piece_placed:
                cum_reward += env._reward(prev_score, prev_level, game.game_over)

        renderer.draw(game, cum_reward)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
