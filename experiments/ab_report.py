"""Report on an A/B study: ``REPORT.md`` plus plots.

Reads what ``experiments.ab_study`` leaves in its directory. Safe to rerun
at any time, including while the study runs::

    python -m experiments.ab_report runs/ab_study

How sure is a match result?
---------------------------
Every opening is played twice, once with each colour. An opening that
favours one side affects both games, so the two aren't independent: the
report treats each *pair* as one result (its average score) and takes the
spread between pairs. The 90% interval is the mean +-1.645 standard errors.
A score ``s`` converts to an Elo difference of ``400 log10(s / (1 - s))``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments import report  # noqa: E402
from experiments.long_run import SKILLS  # noqa: E402
from training import fileio  # noqa: E402


def elo(score: float) -> float:
    """Elo difference for an expected score (kept finite at 0 and 1)."""
    s = min(max(score, 0.001), 0.999)
    return 400 * math.log10(s / (1 - s))


def match(games: list[dict[str, Any]], a: str, b: str) -> dict[str, Any] | None:
    """``a``'s result against ``b``: wins, draws, losses, score and its 90%
    interval (see the module docstring), or None if they haven't met."""
    pairs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for g in games:
        if {g['black'], g['white']} != {a, b}:
            continue
        mine = 'black' if g['black'] == a else 'white'
        score = 0.5 if g['winner'] is None else float(g['winner'] == mine)
        pairs[g['block'], g['start']].append(score)
    if not pairs:
        return None
    scores = [s for pair in pairs.values() for s in pair]
    means = np.array([np.mean(p) for p in pairs.values()])
    score = float(np.mean(scores))
    error = 0.5
    if len(means) > 1:
        error = 1.645 * float(means.std(ddof=1)) / math.sqrt(len(means))
    return {
        'wins': scores.count(1.0),
        'draws': scores.count(0.5),
        'losses': scores.count(0.0),
        'score': score,
        'low': max(0.0, score - error),
        'high': min(1.0, score + error),
    }


def describe(m: dict[str, Any]) -> list[str]:
    """Table cells for a match: W-D-L, score, Elo difference, interval."""
    return [
        f'{m["wins"]}-{m["draws"]}-{m["losses"]}',
        f'{m["score"]:.1%}',
        f'{elo(m["score"]):+.0f}',
        f'{elo(m["low"]):+.0f} to {elo(m["high"]):+.0f}',
    ]


def verdict(m: dict[str, Any], a: str, b: str) -> str:
    """One sentence on who won the match between ``a`` and ``b``."""
    _, score, diff, interval = describe(m)
    if m['low'] > 0.5:
        lead = f'**{a} is stronger than {b}**'
    elif m['high'] < 0.5:
        lead = f'**{a} is weaker than {b}**'
    else:
        lead = f'**No clear difference** between {a} and {b}'
    return f'{lead}: {score}, {diff} Elo (90% interval {interval}).'


# -- sections ------------------------------------------------------------------


def strength_section(
    out: Path, state: dict[str, Any], games: list[dict[str, Any]]
) -> list[str]:
    """Round by round: the arms against each other and the start network."""
    settings, (control, varied) = state['settings'], list(state['arms'])
    lines = ['## Strength, round by round', '']
    rows: list[list[Any]] = []
    curves: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)
    for r in range(1, settings['rounds'] + 1):
        hours = settings['hours'] * r / settings['rounds']
        a, b = f'{varied} {hours:g}h', f'{control} {hours:g}h'
        for x, y, key in (
            (a, b, 'duel'),
            (a, 'start', varied),
            (b, 'start', control),
        ):
            m = match(games, x, y)
            if m is not None:
                rows.append([r, f'{x} vs {y}', *describe(m)])
                curves[key].append((hours, m))
    if not rows:
        return [*lines, 'No matches played yet.', '']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, ax in (('duel', axes[0]), (control, axes[1]), (varied, axes[1])):
        results = [m for _, m in curves[key]]
        ax.errorbar(
            [h for h, _ in curves[key]],
            [elo(m['score']) for m in results],
            yerr=[
                [elo(m['score']) - elo(m['low']) for m in results],
                [elo(m['high']) - elo(m['score']) for m in results],
            ],
            marker='o',
            capsize=3,
            color='black' if key == 'duel' else None,
            label=key,
        )
    axes[0].set_title(f'{varied} against {control}')
    axes[1].set_title('each against the start network')
    axes[1].legend()
    for ax in axes:
        ax.axhline(0, color='grey', lw=0.8, ls='--')
        ax.set_xlabel('hours of training')
        ax.set_ylabel('Elo difference')
    lines += [
        'Above 0 means stronger; bars are 90% intervals. These matches are '
        'short, so treat them as hints: the final match decides.',
        '',
        f'![strength]({report.save(fig, out, "strength")})',
        '',
    ]
    header = ['round', 'match', 'W-D-L', 'score', 'Elo', '90% interval']
    return lines + report.table(header, rows) + ['']


def data_section(runs: list[report.Run]) -> list[str]:
    """What each arm trained on."""
    rows = []
    for run in runs:
        if not run.metrics:
            continue
        sp = [r['self_play'] for r in run.metrics]
        totals = {
            key: sum(s.get(key, 0) for s in sp)
            for key in (
                'games',
                'draws',
                'random_starts',
                'solved',
                'sims',
                'seconds',
            )
        }
        games = totals['games']
        rows.append(
            [
                run.size,
                f'{run.metrics[-1]["elapsed_hours"]:.2f}',
                len(run.metrics),
                f'{games:,}',
                f'{sum(r["new_samples"] for r in run.metrics):,}',
                f'{totals["draws"] / games:.0%}',
                f'{totals["random_starts"] / games:.0%}',
                f'{totals["solved"] / games:.0%}',
                f'{totals["sims"] / totals["seconds"] / 1e3:.0f}k',
            ]
        )
    header = ['arm', 'hours', 'iterations', 'games', 'samples', 'draws']
    header += ['random openings', 'solved', 'sims/s']
    return ['## What they trained on', '', *report.table(header, rows), '']


def skills_section(out: Path) -> list[str]:
    """The skill suites: the start network, and both arms at the end."""
    scored = {r['name']: r for r in fileio.read_jsonl(out / 'suites.jsonl')}
    if not scored:
        return []
    rows = [
        [name]
        + [
            f'{r[key]["net"]["rate"]:.0%} / {r[key]["search"]["rate"]:.0%}'
            if key in r
            else ''
            for key, _, _ in SKILLS
        ]
        for name, r in scored.items()
    ]
    lines = ['## Skills', '', 'Network alone / with search:', '']
    lines += report.table(['player', *(t for _, t, _ in SKILLS)], rows)
    lines.append('')
    lines += [f'- **{title}**: {what}' for _, title, what in SKILLS]
    return [*lines, '']


def write_report(out: Path) -> Path:
    """Build REPORT.md and its figures for the study in ``out``."""
    state = json.loads((out / 'state.json').read_text(encoding='utf-8'))
    settings, arms = state['settings'], state['arms']
    control, varied = arms
    runs = [
        report.Run(arm, out / 'runs' / arm)
        for arm in arms
        if (out / 'runs' / arm / 'config.json').exists()
    ]
    rounds = fileio.read_jsonl(out / 'rounds' / 'games.jsonl')
    final_games = fileio.read_jsonl(out / 'final' / 'games.jsonl')
    end = f'{settings["hours"]:g}h'
    final = match(final_games, f'{varied} {end}', f'{control} {end}')
    lines = [
        '# A/B study: varied self-play',
        '',
        f'Generated {datetime.now():%Y-%m-%d %H:%M}. Where it is now: '
        '[STATUS.md](STATUS.md).',
        '',
        '## Result',
        '',
    ]
    if final is None:
        lines.append(
            f'The final match ({2 * settings["final_openings"]} games) has '
            'not started. Until then the rounds below are only a hint.'
        )
    else:
        if 'final match' not in state['done']:
            lines += [
                f'Final match under way: {len(final_games)} of '
                f'{2 * settings["final_openings"]} games.',
                '',
            ]
        header = ['final match', 'W-D-L', 'score', 'Elo', '90% interval']
        row = [f'{varied} vs {control}', *describe(final)]
        lines += [verdict(final, varied, control), '']
        lines += report.table(header, [row])
    lines += [
        '',
        '## What is compared',
        '',
        f'Two copies of the newest `{Path(state["source"]).name}` network '
        f'(the "start"), each trained for {settings["hours"]:g} h, in '
        'alternating turns, with the same raised and annealed learning '
        f'rate. Matches: {settings["sims"]} simulations per move, random '
        'openings, both colours.',
        '',
        f'- **{control}**: self-play as in the long run.',
        f'- **{varied}**: ' + ', '.join(f'`{s}`' for s in arms[varied]) + '.',
        '',
    ]
    lines += strength_section(out, state, rounds)
    if any(run.metrics for run in runs):
        lines += data_section(runs)
        lines += skills_section(out)
        lines += report.curves_section(out, runs)
        lines += report.probes_section(out, runs)
        health, alarms = report.health_section(out, runs, state)
        lines += health + [f'- **Check:** {a}' for a in alarms]
    path = out / 'REPORT.md'
    fileio.write_text(path, '\n'.join(lines) + '\n')
    return path


def main() -> None:
    """Command line: write the report for a study directory."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('study', type=Path)
    print(write_report(parser.parse_args().study.resolve()))


if __name__ == '__main__':
    main()
