from typing import List, Optional, Dict, Set
from logic import GameState, Move, get_legal_moves, apply_move
import random
import math

# This file as well as utils.py should be the only ones you have to edit!

LENGTH_W = 2.0
MOBILITY_W = 1.0
ENDPOINT_W = 0.5
NO_MOVE_PENALTY = 1000


def evaluate_position(state: GameState, G: Dict[int, Set[int]], player: int) -> float:
    """
    Shared heuristic: length diff, mobility diff, endpoint freedom, plus big swing if a side is stuck.
    """
    opp = 1 - player
    me_len = len(state.snakes[player])
    opp_len = len(state.snakes[opp])
    me_moves = len(get_legal_moves(state, G, player))
    opp_moves = len(get_legal_moves(state, G, opp))
    me_ep = state.endpoints[player]
    opp_ep = state.endpoints[opp]
    me_free = sum(1 for v in G[me_ep] if v not in state.occupied) if me_ep is not None else 0
    opp_free = sum(1 for v in G[opp_ep] if v not in state.occupied) if opp_ep is not None else 0

    score = (
        LENGTH_W * (me_len - opp_len)
        + MOBILITY_W * (me_moves - opp_moves)
        + ENDPOINT_W * (me_free - opp_free)
    )
    if me_moves == 0:
        score -= NO_MOVE_PENALTY
    if opp_moves == 0:
        score += NO_MOVE_PENALTY
    return score

class Strategy:
    """
    Base strategy class. Students should subclass this and implement select_move,
    as well as any helper methods they need.
    """
    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        """
        Select a move for the given player in the given state.

        :param state: (GameState) The current game state.
        :param G: (Dict[int, Set[int]]) Adjacency dictionary representing the graph.
        :param player: (int) The ID of the current player, 0 or 1.
        :param legal_moves: (List[Move]) A list of legal moves available to the given player.
        :return: (Optional[Move]) The selected move, or None to forfeit.
        """
        raise NotImplementedError

class RandomStrategy(Strategy):
    def __init__(self, seed: int = None):
        self.rnd = random.Random(seed)

    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        return self.rnd.choice(legal_moves)


class GreedyMaxDegreeStrategy(Strategy):
    """
    Pick the move that gives your endpoint the highest number of free neighbors after the move.

    Simple and explainable baseline. This is an example strategy class; you should design your own.
    """
    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        best = None
        best_score = -1
        legal_moves = get_legal_moves(state, G, player)
        for m in legal_moves:
            # simulate
            new_end = m.to_node
            free_neighbors = sum(1 for v in state.G[new_end] if v not in state.occupied)
            if free_neighbors > best_score:
                best_score = free_neighbors
                best = m
        return best


class GreedyHeuristicStrategy(Strategy):
    """
    Look one move ahead and score the resulting position with a simple heuristic.
    """
    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        best = None
        best_score = float("-inf")
        for m in legal_moves:
            nxt = state.copy()
            apply_move(nxt, player, m)
            score = evaluate_position(nxt, G, player)
            if score > best_score:
                best_score = score
                best = m
        return best


class MinimaxStrategy(Strategy):
    """
    Depth-limited minimax using the same heuristic as GreedyHeuristicStrategy.
    """
    def __init__(self, depth: int = 2):
        self.depth = depth

    def evaluate(self, state: GameState, G: Dict[int, Set[int]], player: int) -> float:
        return evaluate_position(state, G, player)

    def minimax(self, state: GameState, G: Dict[int, Set[int]], depth: int, cur_player: int, maximizing_player: int) -> float:
        legal = get_legal_moves(state, G, cur_player)
        if depth == 0:
            return self.evaluate(state, G, maximizing_player)
        if not legal:
            return float("-inf") if cur_player == maximizing_player else float("inf")
        if cur_player == maximizing_player:
            best = float("-inf")
            for m in legal:
                nxt = state.copy()
                apply_move(nxt, cur_player, m)
                val = self.minimax(nxt, G, depth - 1, 1 - cur_player, maximizing_player)
                if val > best:
                    best = val
            return best
        else:
            best = float("inf")
            for m in legal:
                nxt = state.copy()
                apply_move(nxt, cur_player, m)
                val = self.minimax(nxt, G, depth - 1, 1 - cur_player, maximizing_player)
                if val < best:
                    best = val
            return best

    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        best_move = None
        best_val = float("-inf")
        for m in legal_moves:
            nxt = state.copy()
            apply_move(nxt, player, m)
            val = self.minimax(nxt, G, self.depth - 1, 1 - player, player)
            if val > best_val:
                best_val = val
                best_move = m
        return best_move


class AlphaBetaStrategy(Strategy):
    """
    Minimax with alpha-beta pruning and the same heuristic, depth-limited.
    """
    def __init__(self, depth: int = 2):
        self.depth = depth

    def evaluate(self, state: GameState, G: Dict[int, Set[int]], player: int) -> float:
        return evaluate_position(state, G, player)

    def order_moves(self, state: GameState, G: Dict[int, Set[int]], player: int, moves: List[Move]) -> List[Move]:
        scored = []
        for m in moves:
            nxt = state.copy()
            apply_move(nxt, player, m)
            scored.append((self.evaluate(nxt, G, player), m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def alphabeta(self, state: GameState, G: Dict[int, Set[int]], depth: int, cur_player: int, maximizing_player: int, alpha: float, beta: float) -> float:
        legal = get_legal_moves(state, G, cur_player)
        if depth == 0:
            return self.evaluate(state, G, maximizing_player)
        if not legal:
            return float("-inf") if cur_player == maximizing_player else float("inf")
        if cur_player == maximizing_player:
            value = float("-inf")
            for m in self.order_moves(state, G, cur_player, legal):
                nxt = state.copy()
                apply_move(nxt, cur_player, m)
                value = max(value, self.alphabeta(nxt, G, depth - 1, 1 - cur_player, maximizing_player, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value
        else:
            value = float("inf")
            for m in self.order_moves(state, G, cur_player, legal):
                nxt = state.copy()
                apply_move(nxt, cur_player, m)
                value = min(value, self.alphabeta(nxt, G, depth - 1, 1 - cur_player, maximizing_player, alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break
            return value

    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        best_move = None
        best_val = float("-inf")
        for m in self.order_moves(state, G, player, legal_moves):
            nxt = state.copy()
            apply_move(nxt, player, m)
            val = self.alphabeta(nxt, G, self.depth - 1, 1 - player, player, float("-inf"), float("inf"))
            if val > best_val:
                best_val = val
                best_move = m
        return best_move


class MonteCarloStrategy(Strategy):
    """
    Random playouts (Monte Carlo rollouts) to estimate win rate of each legal move.
    """
    def __init__(self, num_simulations: int = 50, max_rollout_steps: int = 2000, seed: int = None):
        self.num_simulations = num_simulations
        self.max_rollout_steps = max_rollout_steps
        self.rnd = random.Random(seed)

    def rollout_winner(self, sim_state: GameState, G: Dict[int, Set[int]], cur: int) -> int:
        """Play random moves until someone is stuck or step limit; return winner id."""
        steps = 0
        while steps < self.max_rollout_steps:
            legal = get_legal_moves(sim_state, G, cur)
            if not legal:
                return 1 - cur
            mv = self.rnd.choice(legal)
            apply_move(sim_state, cur, mv)
            cur = 1 - cur
            steps += 1
        len0 = len(sim_state.snakes[0])
        len1 = len(sim_state.snakes[1])
        if len0 != len1:
            return 0 if len0 > len1 else 1
        return 0

    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        best_move = None
        best_rate = float("-inf")
        for m in legal_moves:
            wins = 0
            for _ in range(self.num_simulations):
                sim_state = state.copy()
                apply_move(sim_state, player, m)
                winner = self.rollout_winner(sim_state, G, 1 - player)
                if winner == player:
                    wins += 1
            rate = wins / self.num_simulations
            if rate > best_rate:
                best_rate = rate
                best_move = m
        return best_move


class MCTSStrategy(Strategy):
    """
    UCT-based Monte Carlo Tree Search with random rollouts.
    """
    class Node:
        def __init__(self, state: GameState, player: int, untried: List[Move], parent=None, move: Move = None):
            self.state = state
            self.player = player
            self.untried_moves = list(untried)
            self.parent = parent
            self.move = move
            self.children: List["MCTSStrategy.Node"] = []
            self.visits = 0
            self.wins = 0.0

    def __init__(self, iterations: int = 500, max_rollout_steps: int = 2000, c: float = math.sqrt(2), seed: int = None):
        self.iterations = iterations
        self.max_rollout_steps = max_rollout_steps
        self.c = c
        self.rnd = random.Random(seed)

    def _uct(self, parent: "MCTSStrategy.Node", child: "MCTSStrategy.Node") -> float:
        if child.visits == 0:
            return float("inf")
        exploit = child.wins / child.visits
        explore = self.c * math.sqrt(math.log(parent.visits) / child.visits)
        return exploit + explore

    def _select(self, node: "MCTSStrategy.Node") -> "MCTSStrategy.Node":
        while not node.untried_moves and node.children:
            node = max(node.children, key=lambda ch: self._uct(node, ch))
        return node

    def _expand(self, node: "MCTSStrategy.Node", G: Dict[int, Set[int]]) -> "MCTSStrategy.Node":
        if not node.untried_moves:
            return node
        move = node.untried_moves.pop()
        sim_state = node.state.copy()
        apply_move(sim_state, node.player, move)
        next_player = 1 - node.player
        child_legal = get_legal_moves(sim_state, G, next_player)
        child = self.Node(sim_state, next_player, child_legal, parent=node, move=move)
        node.children.append(child)
        return child

    def _rollout(self, state: GameState, G: Dict[int, Set[int]], cur: int) -> int:
        steps = 0
        while steps < self.max_rollout_steps:
            legal = get_legal_moves(state, G, cur)
            if not legal:
                return 1 - cur
            mv = self.rnd.choice(legal)
            apply_move(state, cur, mv)
            cur = 1 - cur
            steps += 1
        len0 = len(state.snakes[0])
        len1 = len(state.snakes[1])
        if len0 != len1:
            return 0 if len0 > len1 else 1
        return 0

    def _backprop(self, node: "MCTSStrategy.Node", winner: int, root_player: int):
        while node is not None:
            node.visits += 1
            if winner == root_player:
                node.wins += 1
            node = node.parent

    def select_move(self, state: GameState, G: Dict[int, Set[int]], player: int) -> Optional[Move]:
        legal_moves = get_legal_moves(state, G, player)
        if not legal_moves:
            return None
        root = self.Node(state.copy(), player, legal_moves)

        for _ in range(self.iterations):
            node = self._select(root)
            node = self._expand(node, G)
            winner = self._rollout(node.state.copy(), G, node.player)
            self._backprop(node, winner, root_player=player)

        if not root.children:
            return None
        best_child = max(root.children, key=lambda ch: ch.visits)
        return best_child.move


# Students should add classes here, e.g., MinimaxStrategy, MCTSStrategy

# registry of available strategies
STRATEGIES = {
    "random": RandomStrategy,
    "greedy": GreedyMaxDegreeStrategy,
    "greedy_h": GreedyHeuristicStrategy,
    "minimax": MinimaxStrategy,
    "alphabeta": AlphaBetaStrategy,
    "mcts": MonteCarloStrategy,
    "uct": MCTSStrategy,
}
