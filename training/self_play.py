"""Self-play: the network plays itself to generate training data.

Many games at once
------------------
A network call on the GPU costs about the same for 1 position as for 256, so
``SelfPlay`` keeps up to ``concurrent_games`` games in progress, each with its
own search tree. Every round, each game contributes one leaf, and all leaves
go to the network in a single batch.

Games don't wait for each other: a game whose search is done plays its move
and starts the next search straight away, in the same round. Full and fast
searches (below) take different numbers of rounds, and in lockstep the fast
games would sit idle while the full ones finished, shrinking the batches.

The games are split into two groups that take turns: while the GPU works on
one group's batch (``core.inference.submit`` returns without waiting), the
CPU backs up the other group's results and walks its trees to the next
leaves. Neither the CPU nor the GPU sits idle waiting for the other.

The pool never drains: when a game ends, a new one takes its slot at once.
``play(n)`` returns after ``n`` games have finished, and games still in
progress carry over to the next call. The network has usually been trained
in between, so carried-over games start a fresh search tree.

Each move
---------
1. **Forced moves** (one legal move, common with compulsory captures) are
   played straight away. There's nothing to learn from them.
2. **Full or fast search**: with probability ``full_search_prob`` the move
   gets a full search (``sims``, root noise on) and is recorded as a training
   sample. Otherwise a fast search (``fast_sims``, no noise) just picks the
   move. This is KataGo's playout cap randomisation: more games per GPU-hour,
   so more game outcomes to learn values from.
3. **Choosing the move**: for the first ``temperature_plies`` plies the move
   is sampled from the visit counts (for opening variety), afterwards the
   most-visited move is played.
4. The chosen child becomes the new root (tree reuse), and its visits count
   toward the next search's budget.

Starting positions
------------------
If every game starts from the initial position, a strong network keeps
replaying the few openings it likes, and most games drift into the same drawn
endings. With probability ``random_opening_prob`` (off by default) a game
starts with 1 to ``random_opening_plies`` random moves instead. Openings that
lose material are rejected.

When the game ends, every recorded position gets its value target: win, draw
or loss for the side that was to move there.

Solved endgames
---------------
With ``endgame_tables`` on, games use the exact results of all positions with
up to four pieces (``core.tablebase``):

- Searches stop at a position the tables know and use its true result.
- A game that reaches one is settled: the true result is its outcome, so a
  misplayed ending can't give the earlier positions a wrong value target.
- Most settled games stop there. A share (``endgame_play_on``) is played to
  the end, so the network keeps learning endings. Those searches run without
  the tables: if every winning move scored a perfect 1, nothing would tell
  the search which of them makes progress. Each position is still labelled
  with its own true result.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from core.encoding import canonical_actions, features, legal_mask
from core.game import ACTION_SIZE, COLOR_NAMES, Position, Rules
from core.inference import EvalCache, Evaluator, Pending, submit
from core.mcts import Leaf, SearchConfig, SearchTree, Selection
from core.tablebase import Tablebase
from training.arena import random_openings
from training.config import SelfPlayConfig
from training.replay_buffer import DRAW, LOSS, WIN, Samples

OPENING_TRIES = 20  # random openings tried before starting normally


@dataclass
class GameRecord:
    """A finished self-play game: its training samples and a move log."""

    start_fen: str
    # one entry per hop, for replay in the UI; only kept for the few games
    # chosen for saving (``logged``), to spare memory
    moves: list[dict[str, Any]]
    winner: int | None  # BLACK, WHITE, or None for a draw
    plies: int
    samples: Samples
    logged: bool = False
    origin: str = 'initial'  # or 'random': how it started
    solved_at: int | None = None  # ply at which the tables settled it

    def to_json(self) -> dict[str, Any]:
        """The game as JSON for the UI (without the samples)."""
        return {
            'start': self.start_fen,
            'origin': self.origin,
            'winner': None if self.winner is None else COLOR_NAMES[self.winner],
            'plies': self.plies,
            'solved_at': self.solved_at,
            'moves': self.moves,
        }


@dataclass
class SelfPlayStats:
    games: int = 0
    plies: int = 0
    black_wins: int = 0
    white_wins: int = 0
    draws: int = 0
    random_starts: int = 0  # games started from a random opening
    solved: int = 0  # games settled by the endgame tables
    samples: int = 0
    sims: int = 0  # simulations run (visits kept by tree reuse excluded)
    evaluated: int = 0  # positions sent to the network
    batches: int = 0  # network calls
    cache_lookups: int = 0  # positions looked up in the evaluation cache
    cache_hits: int = 0  # ... and found there (no network call needed)
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """The statistics as a plain dict."""
        return asdict(self)


@dataclass
class _Game:
    """A game in progress."""

    tree: SearchTree
    start_fen: str
    origin: str = 'initial'  # or 'random'
    ply: int = 0
    # Set once the endgame tables know the result (see "Solved endgames")
    solved_at: int | None = None  # the ply
    winner: int | None = None  # the true result: a colour, None for a draw
    play_on: bool = False  # keep playing anyway, for endgame samples
    full: bool = False  # whether the current search is a full one
    logged: bool = False  # keep a move log (only for games to be saved)
    target: int = 0  # root visits at which the current search is done
    positions: list[Position] = field(default_factory=list)  # recorded
    targets: list[npt.NDArray[np.float32]] = field(default_factory=list)
    moves: list[dict[str, Any]] = field(default_factory=list)


class SelfPlay:
    """Plays batches of self-play games with one evaluator."""

    def __init__(
        self,
        evaluator: Evaluator,
        config: SelfPlayConfig,
        search: SearchConfig,
        rules: Rules,
        rng: np.random.Generator,
    ) -> None:
        """Games are searched with ``evaluator``; ``rng`` drives all chance."""
        self.evaluator = evaluator
        # Results of recently evaluated positions: hits skip the network
        self.cache = (
            EvalCache(config.eval_cache) if config.eval_cache > 0 else None
        )
        self.config = config
        self.search = search
        self.rules = rules
        self.rng = rng
        self.tables = Tablebase() if config.endgame_tables else None
        self.games: list[_Game] = []  # in progress, kept between calls
        self._to_log = 0  # new games still to be logged in this call

    def play(
        self,
        num_games: int,
        on_game_end: Callable[[GameRecord], None] | None = None,
    ) -> tuple[list[GameRecord], SelfPlayStats]:
        """Play ``num_games`` games; return their records and statistics.

        ``on_game_end`` is called as each game finishes (e.g. for a progress
        bar). A round can finish several games, so slightly more than
        ``num_games`` may be returned.
        """
        stats = SelfPlayStats()
        start_time = time.perf_counter()
        records: list[GameRecord] = []
        self._to_log = self.config.saved_games
        if self.cache is not None:
            self.cache.clear()  # new weights: cached evaluations are stale
        for game in self.games:  # the network changed since their last search
            game.tree = self._new_tree(
                game.tree.root.pos, game.solved_at is None
            )
            self._start_search(game)

        # Two groups take turns, so the GPU evaluates one group's batch
        # while the CPU backs up and selects leaves for the other.
        size = self.config.concurrent_games
        capacity = ((size + 1) // 2, size // 2)
        groups = [self.games[0::2], self.games[1::2]]
        in_flight: list[tuple[Pending, list[Leaf]] | None] = [None, None]
        g = 0
        while len(records) < num_games or any(in_flight):
            batch = in_flight[g]
            if batch is not None:
                self._backup_batch(*batch, stats)
                in_flight[g] = None
            if len(records) < num_games and capacity[g] > 0:
                while len(groups[g]) < capacity[g]:
                    groups[g].append(self._new_game())
                leaves: list[Leaf] = []
                playing: list[_Game] = []
                for game in groups[g]:
                    leaf = self._next_leaf(game, stats)
                    if leaf is None:
                        record = self._finish(game)
                        records.append(record)
                        if on_game_end is not None:
                            on_game_end(record)
                    else:
                        leaves.append(leaf)
                        playing.append(game)
                groups[g] = playing
                if leaves:
                    positions = [leaf.node.pos for leaf in leaves]
                    in_flight[g] = (submit(self.evaluator, positions), leaves)
            g = 1 - g
        self.games = groups[0] + groups[1]

        for record in records:
            stats.games += 1
            stats.plies += record.plies
            stats.samples += len(record.samples)
            stats.random_starts += record.origin == 'random'
            stats.solved += record.solved_at is not None
            if record.winner is None:
                stats.draws += 1
            elif record.winner == 0:
                stats.black_wins += 1
            else:
                stats.white_wins += 1
        if self.cache is not None:
            stats.cache_lookups = self.cache.lookups
            stats.cache_hits = self.cache.hits
        stats.seconds = time.perf_counter() - start_time
        return records, stats

    def _backup_batch(
        self, pending: Pending, leaves: list[Leaf], stats: SelfPlayStats
    ) -> None:
        """Wait for a batch's evaluation and back it up into its trees."""
        priors, values, wdl = pending.result()
        cache = self.cache
        for i, leaf in enumerate(leaves):
            leaf.tree.expand_and_backup(leaf, priors[i], values[i], wdl[i])
            if cache is not None:
                cache.put(leaf.node.pos, priors[i], float(values[i]), wdl[i])
        stats.evaluated += len(leaves)
        stats.batches += 1
        stats.sims += len(leaves)

    # -- one game -------------------------------------------------------------

    def _new_game(self) -> _Game:
        """Start a game and set up its first search."""
        start, origin = self._choose_start()
        game = _Game(
            self._new_tree(start),
            start.to_fen(),
            origin,
            logged=self._to_log > 0,
        )
        self._to_log -= game.logged
        self._start_search(game)
        return game

    def _new_tree(self, pos: Position, use_tables: bool = True) -> SearchTree:
        """A fresh search tree, with the endgame tables if they're on."""
        tables = self.tables if use_tables else None
        return SearchTree(pos, self.search, rng=self.rng, tables=tables)

    def _choose_start(self) -> tuple[Position, str]:
        """A new game's first position, and its origin."""
        prob = self.config.random_opening_prob
        # When off, no random number is drawn: seeded runs are unchanged
        if prob > 0 and self.rng.random() < prob:
            start = self._random_opening()
            if start is not None:
                return start, 'random'
        return Position.initial(self.rules), 'initial'

    def _random_opening(self) -> Position | None:
        """A random opening with level material, or None if unlucky."""
        for _ in range(OPENING_TRIES):
            plies = int(self.rng.integers(self.config.random_opening_plies)) + 1
            for pos in random_openings(1, plies, self.rng, self.rules):
                # a pending capture would make the material count misleading
                level = pos.black.bit_count() == pos.white.bit_count()
                if level and not any(a & 1 for a in pos.legal_actions()):
                    return pos
        return None

    def _over(self, game: _Game) -> bool:
        """Whether ``game`` has ended, is settled or reached ``max_plies``."""
        return (
            (game.solved_at is not None and not game.play_on)
            or game.tree.root.pos.is_terminal
            or game.ply >= self.config.max_plies
        )

    def _settle(self, game: _Game) -> None:
        """Settle ``game`` if the tables know its position's result."""
        if self.tables is None or game.solved_at is not None:
            return
        pos = game.tree.root.pos
        result = self.tables.probe(pos)
        if result is None or pos.is_terminal:
            return
        game.solved_at = game.ply
        game.winner = _winner(pos, result)
        game.play_on = bool(self.rng.random() < self.config.endgame_play_on)
        if game.play_on:
            game.tree = self._new_tree(pos, use_tables=False)

    def _next_leaf(self, game: _Game, stats: SelfPlayStats) -> Leaf | None:
        """Run ``game`` forward until its search needs an evaluation.

        Plays any moves whose search is complete along the way. Returns the
        leaf to evaluate, or None once the game is over.
        """
        while not self._over(game):
            tree = game.tree
            if tree.root.visits >= game.target:
                self._move(game)
                self._start_search(game)
                continue
            selected = tree.select_leaf()
            if isinstance(selected, Leaf):
                cached = (
                    self.cache.get(selected.node.pos) if self.cache else None
                )
                if cached is None:
                    return selected
                # seen before: expand now, no network call, keep searching
                tree.expand_and_backup(selected, *cached)
                stats.sims += 1
                continue
            if selected is Selection.TERMINAL:
                stats.sims += 1
            # (a collision can't happen with one leaf in flight per tree)
        return None

    def _start_search(self, game: _Game) -> None:
        """Play forced moves, then set up a full or fast search."""
        cfg = self.config
        self._settle(game)
        while not self._over(game):
            legal = game.tree.root.pos.legal_actions()
            if len(legal) != 1:
                break
            if game.logged:
                game.moves.append({'action': legal[0], 'kind': 'forced'})
            game.tree.advance(legal[0])
            game.ply += 1
            self._settle(game)
        game.full = bool(self.rng.random() < cfg.full_search_prob)
        game.tree.set_noise(game.full)
        sims = cfg.sims if game.full else cfg.fast_sims
        game.target = sims + 1  # + the root's own evaluation

    def _move(self, game: _Game) -> None:
        """Record the finished search (if full), then pick and play a move."""
        tree, cfg = game.tree, self.config
        root = tree.root
        if game.full:
            target = np.zeros(ACTION_SIZE, np.float32)
            target[canonical_actions(root.pos)] = tree.policy(1.0)
            game.positions.append(root.pos)
            game.targets.append(target)
        if game.ply < cfg.temperature_plies:
            action = tree.sample_action(cfg.temperature)
        else:
            action = tree.best_action()
        if game.logged:
            game.moves.append(self._move_log(game, action))
        tree.advance(action)
        game.ply += 1

    def _move_log(self, game: _Game, action: int) -> dict[str, Any]:
        """Log entry for a searched move, with the root's statistics."""
        root = game.tree.root
        return {
            'action': action,
            'kind': 'full' if game.full else 'fast',
            'value': round(root.q(), 3),
            # [action, visits, prior] for every legal move
            'stats': [
                [a, int(n), round(float(p), 3)]
                for a, n, p in zip(
                    root.actions, root.N, root.P_raw, strict=True
                )
            ],
        }

    def _finish(self, game: _Game) -> GameRecord:
        """Label the recorded positions with the game's outcome."""
        final = game.tree.root.pos
        if game.solved_at is not None:
            winner = game.winner
        else:
            winner = 1 - final.turn if final.result() == -1 else None
        positions = game.positions
        n = len(positions)
        samples = Samples.empty(n)
        if n:
            samples.bits, samples.scalars = features(positions)
            samples.policy = np.stack(game.targets).astype(np.float16)
            samples.legal = np.packbits(legal_mask(positions), axis=1)
            samples.wdl = np.array(
                [
                    DRAW if w is None else WIN if p.turn == w else LOSS
                    for p, w in zip(
                        positions,
                        self._true_winners(positions, winner),
                        strict=True,
                    )
                ],
                np.uint8,
            )
        return GameRecord(
            game.start_fen,
            game.moves,
            winner,
            game.ply,
            samples,
            game.logged,
            game.origin,
            game.solved_at,
        )

    def _true_winners(
        self, positions: list[Position], winner: int | None
    ) -> list[int | None]:
        """Who wins from each recorded position: the game's ``winner``, or
        the exact result once the tables know it.

        A game played on after being settled can change hands by a mistake.
        Positions the tables can't judge (a multi-jump in progress, say)
        take the last known result.
        """
        if self.tables is None:
            return [winner] * len(positions)
        winners: list[int | None] = []
        for pos in positions:
            result = self.tables.probe(pos)
            if result is not None:
                winner = _winner(pos, result)
            winners.append(winner)
        return winners


def _winner(pos: Position, result: int) -> int | None:
    """The winning colour, given the result for the side to move."""
    if result == 0:
        return None
    return pos.turn if result > 0 else 1 - pos.turn
