import argparse
import pygame
from tetris.renderer import Renderer
from agent.agent import Agent
from agent.mind import RandomMind, PPOMind
from agent.env import TetrisEnv
from tetris.constants import WINDOW_WIDTH, WINDOW_HEIGHT, FPS


def build_mind(args):
    if args.checkpoint:
        print(f"Loading PPO checkpoint: {args.checkpoint}")
        return PPOMind(args.checkpoint)
    return RandomMind()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to a checkpoint")
    parser.add_argument("--delay", type=int, default=6,
                        help="Frames to show piece placement before hard-drop")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Tetris — Agent")
    clock = pygame.time.Clock()

    env   = TetrisEnv()
    game  = env.game
    mind  = build_mind(args)
    agent = Agent(game, mind, action_delay=args.delay)
    renderer   = Renderer(screen)
    cum_reward = 0.0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    env.reset()
                    game  = env.game
                    agent = Agent(game, mind, action_delay=agent.action_delay)
                    cum_reward = 0.0

        if not game.game_over:
            prev_piece_id = id(game.current)
            prev_score    = game.score
            prev_level    = game.level

            agent.step()
            game.update()

            # Piece was placed when the piece id changes or game ended
            piece_placed = (id(game.current) != prev_piece_id) or game.game_over
            if piece_placed:
                cum_reward += env._reward(prev_score, prev_level, game.game_over)

        renderer.draw(game, cum_reward)
        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
