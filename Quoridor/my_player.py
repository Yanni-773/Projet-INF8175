# Authors: Yanni Si-Hocine (2215653) & Rami Medjdoubi (2208273)

from collections import deque
from itertools import count
from time import perf_counter
from actions_quoridor import Orientation, Wall, StatelessAction
from board_quoridor import BoardQuoridor
from game_state_quoridor import GameStateQuoridor
from player_quoridor import PlayerQuoridor

class _TimeUp(Exception):
    """Signal interne pour interrompre la recherche à l'expiration du budget temps."""
    pass

class _SearchState(GameStateQuoridor):
    """Wrapper léger de GameStateQuoridor avec mise en cache du graphe et des distances."""

    def _graph(self):
        if hasattr(self, '_adjacency'):
            return self._adjacency
        # Le graphe d'adjacence ne dépend que de la disposition des murs, pas des pions.
        key = (self.rep.dimension, frozenset(self.rep.walls))
        shared = getattr(self, '_shared', None)
        if shared is not None and key in shared['graphs']:
            shared['graph_hits'] += 1
            self._adjacency, self._distances = shared['graphs'][key]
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
        self._distances = {}
        if shared is not None:
            shared['graph_builds'] += 1
            if len(shared['graphs']) >= 512:
                shared['graphs'].pop(next(iter(shared['graphs'])))
            shared['graphs'][key] = (graph, self._distances)
        return graph

    def _destinations(self, player):
        """Retourne les cases accessibles pour player en tenant compte des sauts sur l'adversaire."""
        graph = self._graph()
        start = self.rep.pawn_positions[player.id]
        opponent = next(p for p in self.players if p.id != player.id)
        occupied = self.rep.pawn_positions[opponent.id]
        result = []
        for near in graph[start]:
            if near != occupied:
                result.append(near)
                continue
            dr, dc = near[0]-start[0], near[1]-start[1]
            beyond = (near[0]+dr, near[1]+dc)
            if beyond in graph[near]:
                result.append(beyond)
            else:
                # Saut latéral uniquement si le passage droit derrière l'adversaire est bloqué.
                for dest in graph[near]:
                    if (dest[0]-near[0])*dr + (dest[1]-near[1])*dc == 0:
                        result.append(dest)
        return result

    def _legal_moves(self):
        return [StatelessAction({'type': 'move', 'destination': dest})
                for dest in self._destinations(self.active_player)]

    def _shortest_path(self, player):
        """Calcule la distance BFS vers la rangée cible en ignorant le pion adverse."""
        if not hasattr(self, '_distances'):
            self._distances = {}
        goal = player.get_goal_row()
        if goal not in self._distances:
            graph = self._graph()
            # BFS multi-sources depuis la ligne d'arrivée pour obtenir toutes les distances en une passe.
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
        """Produit un nouvel état enfant sans muter l'état courant."""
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
        child._shared = getattr(self, '_shared', None)
        if kind == 'move':
            child._adjacency = self._graph()
            child._distances = getattr(self, '_distances', {})
        else:
            key = (board.dimension, frozenset(walls))
            shared = child._shared
            cached = shared['graphs'].get(key) if shared is not None else None
            if cached is not None:
                shared['graph_hits'] += 1
                child._adjacency, child._distances = cached
            else:
                # Copie superficielle du graphe : les tuples de voisins sont immuables et partageables.
                graph = self._graph().copy()
                r, c = dest
                edges = ([((r-1,c+i),(r,c+i)) for i in (0,1)] if kind == 'horizontal'
                         else [((r+i,c-1),(r+i,c)) for i in (0,1)])
                for a, b in edges:
                    graph[a] = tuple(v for v in graph[a] if v != b)
                    graph[b] = tuple(v for v in graph[b] if v != a)
                child._adjacency, child._distances = graph, {}
                if shared is not None:
                    shared['graph_builds'] += 1
                    if len(shared['graphs']) >= 512:
                        shared['graphs'].pop(next(iter(shared['graphs'])))
                    shared['graphs'][key] = (graph, child._distances)
        return child

    def _is_wall_legal(self, wall):
        """Vérifie la réserve, la géométrie, l'absence de chevauchement et l'existence d'un chemin."""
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
        # Test de connectivité en dernier car il est plus coûteux que les filtres géométriques.
        action = StatelessAction({'type': 'horizontal' if orient == Orientation.HORIZONTAL else 'vertical',
                                  'destination': (r, c)})
        child = self.apply_action(action)
        return all(child._shortest_path(p) is not None for p in self.players)


class MyPlayer(PlayerQuoridor):
    """Agent Quoridor V5 basé sur une recherche alpha-bêta à approfondissement itératif."""

    def __init__(self, piece_type, goal_row=0, name='V5', *args, **kwargs):
        super().__init__(piece_type, goal_row, name, *args, **kwargs)
        self._max_seconds = 10.0
        self._wall_width = 8
        self._use_tt = True

    def _check_time(self):
        if perf_counter() >= self._deadline:
            raise _TimeUp

    def _moves_for(self, state, player):
        return state._destinations(player)

    def _features(self, state, player):
        """Calcule la meilleure distance avec sauts, le nombre d'options et un gain immédiat."""
        raw_distance = state._shortest_path(player)
        distances = state._distances[player.get_goal_row()]
        moves = self._moves_for(state, player)
        if not moves:
            return raw_distance+2, 0, False
        lengths = [1+distances[dest] for dest in moves]
        best = min(lengths)
        options = sum(length == best for length in lengths)
        immediate_win = any(dest[0] == player.get_goal_row() for dest in moves)
        return best, options, immediate_win

    def _evaluate(self, state):
        """Évalue state du point de vue de self._me (positif = favorable)."""
        self._stats['evaluations'] += 1
        me, opponent = self._players
        for player, sign in ((me, 1), (opponent, -1)):
            if state.rep.pawn_positions[player.id][0] == player.get_goal_row():
                # Pénalise légèrement les fins tardives pour préférer les victoires rapides.
                return sign * (100000-state.step)
        mine = state._shortest_path(me)
        theirs = state._shortest_path(opponent)
        active = state.active_player
        if any(dest[0] == active.get_goal_row() for dest in self._moves_for(state, active)):
            return (1 if active.id == me.id else -1) * (100000-state.step-1)
        reserve = state.rep.remaining_walls[me.id]-state.rep.remaining_walls[opponent.id]
        # Les derniers murs permettent encore de repondre a une menace.
        def stock(w):
            return 150*min(w,1) + 100*min(max(w-1,0),1) + 80*min(max(w-2,0),1) + 20*max(w-3,0)
        value = stock(state.rep.remaining_walls[me.id])-stock(state.rep.remaining_walls[opponent.id])
        return 100*(theirs-mine) + value

    def _position_key(self, state):
        # state.step est inclus car les scores terminaux dépendent de la profondeur/étape atteinte.
        return (state.rep.dimension, state.step, state.active_player.id,
                tuple(state.rep.pawn_positions[p.id] for p in self._players),
                tuple(state.rep.remaining_walls[p.id] for p in self._players),
                frozenset(state.rep.walls))

    def _murs_sur_trajet(self, state):
        """Retourne les murs susceptibles d'intercepter un plus court chemin de l'adversaire."""
        adversaire = state.compute_next_player()
        state._shortest_path(adversaire)
        distance = state._distances[adversaire.get_goal_row()]
        case = state.rep.pawn_positions[adversaire.id]
        murs = set()
        while distance[case] > 0:
            suivante = next(v for v in state._graph()[case] if distance[v] == distance[case] - 1)
            r, c = case
            if r != suivante[0]:  # déplacement vertical : deux murs horizontaux possibles
                ligne = max(r, suivante[0])
                murs.update(Wall(ligne, col, Orientation.HORIZONTAL) for col in (c-1, c))
            else:
                colonne = max(c, suivante[1])
                murs.update(Wall(lig, colonne, Orientation.VERTICAL) for lig in (r-1, r))
            case = suivante
        return murs

    def _children(self, state):
        """Génère, filtre et ordonne les coups candidats (déplacements et murs) pour state."""
        position = self._position_key(state)
        cached = self._successors.get(position)
        if cached is not None:
            self._stats['successor_hits'] += 1
            choices = list(cached)
            previous = self._best_moves.get(position)
            if previous is not None:
                choices.sort(key=lambda item: item[1].data != previous)
            return choices
        maximizing = state.active_player.id == self._me
        moves, walls = [], []
        for action in state._legal_moves():
            self._check_time()
            child = state.apply_action(action)
            score = self._evaluate(child)
            if child.scores[state.active_player.id] == 1:
                return [(score, action, child)]
            moves.append((score, action, child))
        if state.rep.remaining_walls[state.active_player.id] > 0:
            # À la racine on évalue tous les murs légaux ; plus bas on cible l'axe d'avancée adverse.
            cibles = None if state.step == self._root_step else self._murs_sur_trajet(state)
            n = state.rep.dimension
            for orient in Orientation:
                rows = range(1, n) if orient == Orientation.HORIZONTAL else range(n-1)
                cols = range(n-1) if orient == Orientation.HORIZONTAL else range(1, n)
                for r in rows:
                    for c in cols:
                        self._check_time()
                        mur = Wall(r, c, orient)
                        if cibles is not None and mur not in cibles:
                            continue
                        if state._is_wall_legal(mur):
                            kind = 'horizontal' if orient == Orientation.HORIZONTAL else 'vertical'
                            action = StatelessAction({'type': kind, 'destination': (r, c)})
                            child = state.apply_action(action)
                            walls.append((self._evaluate(child), action, child))
        walls.sort(key=lambda item: item[0], reverse=maximizing)
        width = 16 if state.step == self._root_step else self._wall_width
        choices = moves + walls[:width]
        choices.sort(key=lambda item: item[0], reverse=maximizing)
        previous = self._best_moves.get(self._position_key(state))
        if previous is not None:
            choices.sort(key=lambda item: item[1].data != previous)
        if len(self._successors) < 384:
            self._successors[position] = tuple(choices)
        return choices

    def _search(self, state, depth, alpha, beta):
        """Recherche alpha-bêta bornée en profondeur avec table de transposition."""
        self._check_time()
        self._stats['nodes'] += 1
        if depth == 0 or state.is_done():
            return self._evaluate(state)
        position = self._position_key(state)
        key = (position, depth)
        alpha_initial, beta_initial = alpha, beta
        entry = self._table.get(key) if self._use_tt else None
        if entry is not None:
            self._stats['tt_hits'] += 1
            score, flag = entry
            if flag == 'EXACT':
                return score
            if flag == 'LOWER':
                alpha = max(alpha, score)
            else:
                beta = min(beta, score)
            if alpha >= beta:
                self._stats['tt_cutoffs'] += 1
                return score
        maximizing = state.active_player.id == self._me
        value = float('-inf') if maximizing else float('inf')
        best = None
        for _, action, child in self._children(state):
            score = self._search(child, depth-1, alpha, beta)
            if best is None or (score > value if maximizing else score < value):
                value, best = score, action.data
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                self._stats['ab_cutoffs'] += 1
                break
        if best is None:
            return self._evaluate(state)
        if self._use_tt and len(self._table) < 20000:
            flag = 'UPPER' if value <= alpha_initial else 'LOWER' if value >= beta_initial else 'EXACT'
            self._table[key] = (value, flag)
            self._best_moves[position] = best
        return value

    def _prepare(self, current_state, remaining_time):
        """Initialise le budget temps, les caches de recherche et les statistiques du tour."""
        self._started = perf_counter()
        self._deadline = self._started + min(self._max_seconds, max(0.0, float(remaining_time))/40)
        self._me = current_state.active_player.id
        me = next(p for p in current_state.players if p.id == self._me)
        opponent = next(p for p in current_state.players if p.id != self._me)
        self._players = (me, opponent)
        self._table, self._best_moves = {}, {}
        self._successors = {}
        self._root_step = current_state.step
        self._stats = dict(successor_hits=0, nodes=0, evaluations=0, tt_hits=0, tt_cutoffs=0,
                           ab_cutoffs=0, completed_depth=0)
        shared = dict(graphs={}, graph_hits=0, graph_builds=0)
        state = _SearchState(current_state.scores, current_state.active_player,
                             current_state.players, current_state.rep, current_state.step)
        state._shared = shared
        return state

    def compute_action(self, current_state, remaining_time=15*60, **kwargs):
        """Choisit une action sous contrainte de temps via approfondissement itératif."""
        state = self._prepare(current_state, remaining_time)
        moves = state._legal_moves()
        if not moves:
            return next(current_state.generate_possible_stateless_actions())
        # Repli sûr évalué immédiatement en cas d'expiration du temps avant la fin de la profondeur 1.
        fallback = max(moves, key=lambda a: self._evaluate(state.apply_action(a)))
        best = fallback
        if not state.apply_action(best).is_done():
            try:
                choices = self._children(state)
                # Trie d'abord par distance restante pour briser les égalités vers l'avant, et conserve
                # cet ordre fixe lors des itérations suivantes pour éviter des biais d'élagage.
                choices.sort(key=lambda item: item[2]._shortest_path(self._players[0]))
                best = max(choices, key=lambda item: item[0])[1]
                self._stats['completed_depth'] = 1
                for depth in count(2):  # continuer tant que le budget permet un niveau complet
                    iteration_best, iteration_score = best, float('-inf')
                    for _, action, child in choices:
                        score = self._search(child, depth-1, iteration_score, float('inf'))
                        if score > iteration_score:
                            iteration_score, iteration_best = score, action
                    best = iteration_best
                    self._stats['completed_depth'] = depth
                    if abs(iteration_score) > 90000:
                        break
            except _TimeUp:
                pass
        # Garde-fou final contre l'état moteur d'origine avant de poser un mur.
        if best.data['type'] != 'move':
            orient = Orientation.HORIZONTAL if best.data['type'] == 'horizontal' else Orientation.VERTICAL
            if not current_state._is_wall_legal(Wall(*best.data['destination'], orient)):
                best = fallback
        self._stats['graph_hits'] = state._shared['graph_hits']
        self._stats['graph_builds'] = state._shared['graph_builds']
        self._stats['elapsed_seconds'] = perf_counter()-self._started
        self._completed_depth = self._stats['completed_depth']
        self._successors.clear()
        self._table.clear()
        self._best_moves.clear()
        return best
