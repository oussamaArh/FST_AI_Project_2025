import argparse
from collections import defaultdict
from typing import Dict

from game import Game
from strategy import STRATEGIES
from utils import hypercube, pick_random_start


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate two strategies over multiple games.")
    ap.add_argument("--d", type=int, default=5, help="Dimension of the hypercube graph.")
    ap.add_argument("--games", type=int, default=20, help="Number of games to play.")
    ap.add_argument("--s0", type=str, default="random", help="Strategy name for the first contender.")
    ap.add_argument("--s1", type=str, default="greedy", help="Strategy name for the second contender.")
    ap.add_argument("--seed", type=int, default=None, help="Optional base seed for start selection.")
    ap.add_argument("--verbose", action="store_true", help="Print winner of each game.")
    return ap.parse_args()


def build_strategies(name0: str, name1: str):
    """Instantiate strategies by registry name."""
    return STRATEGIES[name0](), STRATEGIES[name1]()


def main():
    args = parse_args()
    G = hypercube(args.d)
    wins: Dict[str, int] = defaultdict(int)

    for g in range(args.games):
        if g % 2 == 0:
            p0_name, p1_name = args.s0, args.s1
        else:
            p0_name, p1_name = args.s1, args.s0

        game_seed = None if args.seed is None else args.seed + g
        start_a, start_b = pick_random_start(G, seed=game_seed)

        s0, s1 = build_strategies(p0_name, p1_name)
        game = Game(G, start_a, start_b)
        winner = game.play_game(s0, s1, verbose=args.verbose)

        winner_name = p0_name if winner == 0 else p1_name
        wins[winner_name] += 1

        if args.verbose:
            print(f"Game {g + 1}/{args.games}: winner = {winner_name} (player {winner})")

    
    print("Results:")
    print(f"{args.s0}: {wins[args.s0]} wins")
    print(f"{args.s1}: {wins[args.s1]} wins")


if __name__ == "__main__":
    main()
