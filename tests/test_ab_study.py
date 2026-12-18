"""The A/B study's report: match results and their uncertainty."""

from typing import Any

import pytest

from experiments.ab_report import elo, match, verdict


def game(
    start: str, black: str, white: str, winner: str | None
) -> dict[str, Any]:
    """A tournament game record."""
    return {
        'block': 'final',
        'start': start,
        'black': black,
        'white': white,
        'winner': winner,
    }


def test_match_counts_from_one_side():
    """Results are ``a``'s whichever colour it had; others are ignored."""
    games = [
        game('o1', 'a', 'b', 'black'),
        game('o1', 'b', 'a', None),
        game('o2', 'b', 'a', 'white'),
        game('o2', 'a', 'b', 'white'),
        game('o2', 'a', 'c', 'white'),
    ]
    m = match(games, 'a', 'b')
    assert m is not None
    assert (m['wins'], m['draws'], m['losses']) == (2, 1, 1)
    assert m['score'] == pytest.approx(0.625)
    assert m['low'] < 0.625 < m['high']
    other = match(games, 'b', 'a')
    assert other is not None and other['score'] == pytest.approx(0.375)
    assert match(games, 'b', 'c') is None


def test_openings_decided_by_colour_add_no_doubt():
    """If Black wins every game, each pair is an exact 50%."""
    games = []
    for i in range(20):
        games.append(game(f'o{i}', 'a', 'b', 'black'))
        games.append(game(f'o{i}', 'b', 'a', 'black'))
    m = match(games, 'a', 'b')
    assert m is not None
    assert m['score'] == m['low'] == m['high'] == 0.5


def test_verdict_needs_a_clear_interval():
    """A lead counts only once the interval excludes 50%."""
    base = {'wins': 0, 'draws': 0, 'losses': 0}
    unsure = {**base, 'score': 0.53, 'low': 0.49, 'high': 0.57}
    sure = {**base, 'score': 0.56, 'low': 0.52, 'high': 0.6}
    worse = {**base, 'score': 0.44, 'low': 0.4, 'high': 0.48}
    assert 'No clear difference' in verdict(unsure, 'a', 'b')
    assert 'a is stronger' in verdict(sure, 'a', 'b')
    assert 'a is weaker' in verdict(worse, 'a', 'b')
    assert elo(0.5) == 0 and elo(0.64) == pytest.approx(100, abs=1)
