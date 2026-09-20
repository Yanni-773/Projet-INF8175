# Authors: Yanni Si-Hocine (2215653) & Rami Medjdoubi (2208273)

from collections import deque
from time import perf_counter
from actions_quoridor import Orientation, Wall, StatelessAction
from board_quoridor import BoardQuoridor
from game_state_quoridor import GameStateQuoridor
from player_quoridor import PlayerQuoridor

class _TimeUp(Exception):
    pass

class _SearchState(GameStateQuoridor):
    def _graph(self):
        if hasattr(self, '_adjacency'):
            return self._adjacency
        n = self.rep.dimension
        blocked = set()
        for w in self.rep.walls:
            if w.orientation == Orientation.HORIZONTAL:
                edges = [((w.row-1, w.col+i), (w.row, w.col+i)) for i in (0, 1)]
            else:
                edges = [((w.row+i, w.col-1), (w.row+i, w.col)) for i in (0, 1)]
            for a, b in edges:
                blocked.add((a, b))
                blocked.add((b, a))
        graph = {}
        for r in range(n):
            for c in range(n):
                a = (r, c)
                graph[a] = tuple((r+dr, c+dc) for dr, dc in self.DIRECTIONS
                                 if 0 <= r+dr < n and 0 <= c+dc < n
                                 and (a, (r+dr, c+dc)) not in blocked)
        self._adjacency = graph
        return graph

    def _shortest_path(self, player):
        if not hasattr(self, '_distances'):
            self._distances = {}
        goal = player.get_goal_row()
        if goal not in self._distances:
            graph = self._graph()
            distances = {(goal, c): 0 for c in range(self.rep.dimension)}
            queue = deque(distances)
            while queue:
                pos = queue.popleft()
                for nxt in graph[pos]:
                    if nxt not in distances:
                        distances[nxt] = distances[pos] + 1
                        queue.append(nxt)
            self._distances[goal] = distances
        return self._distances[goal].get(self.rep.pawn_positions[player.id])

    def apply_action(self, action):
        positions = dict(self.rep.pawn_positions)
        remaining = dict(self.rep.remaining_walls)
        walls = self.rep.walls
        kind, dest = action.data['type'], action.data['destination']
        if kind == 'move':
            positions[self.active_player.id] = dest
        else:
            orientation = Orientation.HORIZONTAL if kind == 'horizontal' else Orientation.VERTICAL
            walls = walls | {Wall(*dest, orientation)}
            remaining[self.active_player.id] -= 1
        board = BoardQuoridor(positions, walls, remaining, dimension=self.rep.dimension)
        scores = {p.id: float(positions[p.id][0] == p.get_goal_row()) for p in self.players}
        child = _SearchState(scores, self.compute_next_player(), self.players, board, self.step+1)
        if kind == 'move':
            child._adjacency = self._graph()
            child._distances = getattr(self, '_distances', {})
        return child

    def _is_wall_legal(self, wall):
        n = self.rep.dimension
        if self.rep.remaining_walls[self.active_player.id] <= 0:
            return False
        r, c, orient = wall.row, wall.col, wall.orientation
        if orient == Orientation.HORIZONTAL:
            if not (1 <= r < n and 0 <= c < n-1):
                return False
            conflicts = (wall, Wall(r, c-1, orient), Wall(r, c+1, orient),
                         Wall(r-1, c+1, Orientation.VERTICAL))
        else:
            if not (0 <= r < n-1 and 1 <= c < n):
                return False
            conflicts = (wall, Wall(r-1, c, orient), Wall(r+1, c, orient),
                         Wall(r+1, c-1, Orientation.HORIZONTAL))
        if any(w in self.rep.walls for w in conflicts):
            return False
        action = StatelessAction({'type': 'horizontal' if orient == Orientation.HORIZONTAL else 'vertical',
                                  'destination': (r, c)})
        child = self.apply_action(action)
        return all(child._shortest_path(p) is not None for p in self.players)


class MyPlayer(PlayerQuoridor):
    """
    Player class for Quoridor game

    Attributes:
        piece_type (str): piece type of the player
    """

    def __init__(self, piece_type, goal_row=0, name='V1', *args, **kwargs):
        """
        Initialize the PlayerQuoridor instance.

        Args:
            piece_type (str): Type of the player's game piece
            goal_row (int): The row the player wants to reach
            name (str, optional): Name of the player (default is "bob")
        """
        super().__init__(piece_type, goal_row, name, *args, **kwargs)
        self._max_seconds = 2.0
        self._max_depth = 3
        self._wall_width = 8

    def _check_time(self):
        if perf_counter() >= self._deadline:
            raise _TimeUp

    def _evaluate(self, state):
        me = next(p for p in state.players if p.id == self._me)
        opponent = next(p for p in state.players if p.id != self._me)
        if state.rep.pawn_positions[me.id][0] == me.get_goal_row():
            return 100000 - state.step
        if state.rep.pawn_positions[opponent.id][0] == opponent.get_goal_row():
            return -100000 + state.step
        mine = state._shortest_path(me)
        theirs = state._shortest_path(opponent)
        return 100 * (theirs - mine) + 8 * (state.rep.remaining_walls[me.id]
                                                       - state.rep.remaining_walls[opponent.id])

    def _children(self, state):
        maximizing = state.active_player.id == self._me
        moves, walls = [], []
        for action in state._legal_moves():
            self._check_time()
            child = state.apply_action(action)
            moves.append((self._evaluate(child), action, child))
        if state.rep.remaining_walls[state.active_player.id] > 0:
            n = state.rep.dimension
            for orient in Orientation:
                rows = range(1, n) if orient == Orientation.HORIZONTAL else range(n-1)
                cols = range(n-1) if orient == Orientation.HORIZONTAL else range(1, n)
                for r in rows:
                    for c in cols:
                        self._check_time()
                        wall = Wall(r, c, orient)
                        if state._is_wall_legal(wall):
                            action = StatelessAction({'type': 'horizontal' if orient == Orientation.HORIZONTAL else 'vertical',
                                                      'destination': (r, c)})
                            child = state.apply_action(action)
                            walls.append((self._evaluate(child), action, child))
        walls.sort(key=lambda x: x[0], reverse=maximizing)
        choices = moves + walls[:self._wall_width]
        choices.sort(key=lambda x: x[0], reverse=maximizing)
        return choices

    def _search(self, state, depth, alpha, beta):
        self._check_time()
        if depth == 0 or state.is_done():
            return self._evaluate(state)
        maximizing = state.active_player.id == self._me
        value = float('-inf') if maximizing else float('inf')
        for _, _, child in self._children(state):
            score = self._search(child, depth-1, alpha, beta)
            if maximizing:
                value = max(value, score)
                alpha = max(alpha, value)
            else:
                value = min(value, score)
                beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def compute_action(self, current_state, remaining_time=15*60, **kwargs):

        """
        Use the minimax algorithm to choose the best action based on the heuristic evaluation of game states.

        Args:
            current_state (GameStateQuoridor): The current game state.

        Returns:
            Action: The best action as determined by minimax.
        """
        start = perf_counter()
        self._me = current_state.active_player.id
        state = _SearchState(current_state.scores, current_state.active_player,
                             current_state.players, current_state.rep, current_state.step)
        moves = state._legal_moves()
        if not moves:
            return next(current_state.generate_possible_stateless_actions())
        best = max(moves, key=lambda a: self._evaluate(state.apply_action(a)))
        if state.apply_action(best).is_done():
            return best
        budget = min(self._max_seconds, max(0.0, float(remaining_time)) / 60)
        self._deadline = start + budget
        self._completed_depth = 0
        try:
            choices = self._children(state)
            best = choices[0][1]
            self._completed_depth = 1
            for depth in range(2, self._max_depth+1):
                iteration_best, iteration_score = best, float('-inf')
                choices.sort(key=lambda x: x[1].data != best.data)
                for _, action, child in choices:
                    score = self._search(child, depth-1, iteration_score, float('inf'))
                    if score > iteration_score:
                        iteration_score, iteration_best = score, action
                best = iteration_best
                self._completed_depth = depth
        except _TimeUp:
            pass
        if best.data['type'] != 'move':
            orient = Orientation.HORIZONTAL if best.data['type'] == 'horizontal' else Orientation.VERTICAL
            if not current_state._is_wall_legal(Wall(*best.data['destination'], orient)):
                return max(moves, key=lambda a: self._evaluate(state.apply_action(a)))
        return best
