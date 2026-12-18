"""Exact endgame tables: the packed file, and its use in self-play."""

import numpy as np
import pytest

from core.endgames import DRAW, LOSS, WIN, Solver, classes, position_of
from core.game import Position, Rules
from core.inference import UniformEvaluator
from core.mcts import SearchConfig, SearchTree, run_search, search_wdl
from core.tablebase import Tablebase, build
from training import replay_buffer
from training.config import SelfPlayConfig
from training.self_play import SelfPlay

# a label in the training samples for each result
LABEL = {
    WIN: replay_buffer.WIN,
    DRAW: replay_buffer.DRAW,
    LOSS: replay_buffer.LOSS,
}


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """A small file: every position with up to three pieces."""
    path = tmp_path_factory.mktemp('tables') / 'endgames.bin'
    build(path, max_pieces=3)
    return Tablebase(path)


def test_file_agrees_with_the_solver(tables):
    """Every stored result is the solver's, for all classes."""
    solver = Solver()
    for material in classes(3):
        table = solver.table(material)
        for key in list(table.index)[::11]:
            value, dtw = table.lookup(key)
            pos = position_of(key)
            assert dtw < pos.rules.draw_plies
            assert tables.probe(pos) == value


def test_unknown_positions_give_none(tables):
    """Too many pieces, and wins the draw rule could interrupt."""
    assert tables.probe(Position.initial()) is None
    solver = Solver()
    table = solver.table((0, 2, 0, 1))
    key = next(k for k in table.index if table.lookup(k) == (WIN, 9))
    pos = position_of(key)
    args = (pos.black, pos.white, pos.kings, pos.turn)
    rules = Rules(draw_plies=20)
    in_time = Position(*args, no_progress=10, rules=rules)
    too_late = Position(*args, no_progress=11, rules=rules)
    assert tables.probe(in_time) == WIN
    assert tables.probe(too_late) is None


def test_missing_file_says_how_to_build_it(tmp_path):
    """The error names the command to run."""
    with pytest.raises(FileNotFoundError, match='core.tablebase'):
        Tablebase(tmp_path / 'none.bin')


def test_search_uses_exact_results(tables):
    """The search's value for a solved position's parent is exact, though
    the evaluator knows nothing."""
    table = Solver().table((0, 2, 0, 1))
    keys = [k for k in table.index if table.lookup(k)[0] == WIN][::997]
    for key in keys:
        tree = SearchTree(position_of(key), SearchConfig(), tables=tables)
        run_search([tree], UniformEvaluator(), 64)
        best = tree.root.children[tree.best_index()]
        assert best is not None
        # the best move leaves the opponent lost (or us still jumping)
        assert best.terminal == LOSS or best.pos.jump_sq >= 0
        wdl = search_wdl(tree.root)
        assert wdl is not None and sum(wdl) == pytest.approx(1)
        assert wdl[0] > 0.5


@pytest.mark.parametrize('play_on', [0.0, 1.0])
def test_self_play_settles_solved_games(tables, monkeypatch, play_on):
    """Settled games stop, or play on with exact value labels."""
    monkeypatch.setattr('training.self_play.Tablebase', lambda: tables)
    config = SelfPlayConfig(
        concurrent_games=8,
        sims=8,
        fast_sims=4,
        full_search_prob=1.0,
        saved_games=99,
        endgame_tables=True,
        endgame_play_on=play_on,
    )
    self_play = SelfPlay(
        UniformEvaluator(),
        config,
        SearchConfig(),
        Rules(),
        np.random.default_rng(0),
    )
    records, stats = self_play.play(24)
    solved = [r for r in records if r.solved_at is not None]
    assert 0 < stats.solved == len(solved)
    if play_on:
        assert any(r.plies > (r.solved_at or 0) for r in solved)
    for record in solved:
        pos, labels = Position.from_fen(record.start_fen), []
        for ply, move in enumerate(record.moves):
            known = tables.probe(pos)
            if ply == record.solved_at:
                assert known is not None
                won = None if known == 0 else known > 0
                black = None if won is None else won == (pos.turn == 0)
                expect = None if black is None else 0 if black else 1
                assert record.winner == expect
            if move['kind'] == 'full':
                labels.append(None if known is None else LABEL[known])
            pos = pos.play(move['action'])
        if not play_on:
            assert record.plies == record.solved_at == len(record.moves)
            assert tables.probe(pos) is not None
        assert len(labels) == len(record.samples)
        for label, wdl in zip(labels, record.samples.wdl, strict=True):
            assert label is None or label == wdl
