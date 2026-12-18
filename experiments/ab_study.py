"""A/B study: does a change to self-play make a trained network stronger?

Two copies (*arms*) of one trained network, the *start*, train for the same
time. They differ only in the settings under test (``ARMS``):

- ``control``: self-play as in the long run.
- ``varied``: half the games start from random openings, and solved endgames
  are used (``core.tablebase``).

Both restart the training clock with a raised learning rate that anneals to
its minimum over the study: at the long run's final, tiny rate neither arm
could learn much in a few hours. Optimiser and replay buffer are carried over.

Rounds
------
The arms take turns, an hour each, in alternating order, so whatever else
the machine is doing hits both alike. After each round both arms play each
other and the start network. After the last round comes the match that
decides: control against varied from several hundred fresh openings. Then
both are scored on the skill suites (``training.suites``).

Following it
------------
In the study's directory: ``STATUS.md`` (every 5 minutes) says where it is,
``REPORT.md`` (every 30 minutes and after every stage) shows the results so
far, ``study.log`` has everything. Stopping is clean, and starting again
carries on from there::

    python -m experiments.ab_study start      # ~9 h; also resumes
    python -m experiments.ab_study stop
    python -m experiments.ab_study start --dry      # a short rehearsal
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psutil

from experiments.size_study import (
    checkpoints,
    commit_reading,
    gpu_reading,
    keep_awake,
    kill_tree,
    tree_rss_mb,
)
from training import fileio
from training.logs import BlockFormatter, event

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / 'runs' / 'long_10x128'
STATUS_EVERY = 300.0  # seconds between STATUS.md refreshes
REPORT_EVERY = 1800.0  # seconds between REPORT.md refreshes
STALL_LIMIT = 1800.0  # seconds without progress before a restart
ATTEMPTS = 3  # tries per stage before giving up

# The arms, control first, and the settings each changes
ARMS: dict[str, list[str]] = {
    'control': [],
    'varied': [
        'self_play.random_opening_prob=0.5',
        'self_play.endgame_tables=true',
        'self_play.endgame_play_on=0.2',
    ],
}
# Both arms: a fresh learning-rate schedule, and no in-run arena (the
# study's own matches replace it)
COMMON = [
    'train.iterations=1000000',  # the time budget ends the run
    'train.lr=0.001',
    'train.lr_min=0.0001',
    'train.lr_schedule="cosine"',
    'arena.every=0',
]
FULL: dict[str, Any] = {
    'hours': 4.0,  # of training per arm
    'rounds': 4,
    'round_openings': 50,  # per pairing, each with both colours
    'final_openings': 400,
    'sims': 200,  # search per move in matches
    'overrides': [],
}
DRY: dict[str, Any] = {
    'hours': 0.03,
    'rounds': 2,
    'round_openings': 3,
    'final_openings': 6,
    'sims': 16,
    'overrides': [
        'self_play.games_per_iteration=64',
        'self_play.concurrent_games=64',
        'self_play.sims=32',
        'self_play.fast_sims=8',
        'backend="graphs"',
    ],
}


def branch(source: Path, run: Path, overrides: list[str]) -> None:
    """Make ``run`` a copy of ``source``'s newest state with its training
    clock at zero and ``overrides`` applied to its config."""
    import torch

    from training.config import RunConfig, changed_config

    temp = run.with_name(run.name + '.tmp')  # renamed once complete
    if temp.exists():
        shutil.rmtree(temp)
    (temp / 'checkpoints').mkdir(parents=True)
    (temp / 'games').mkdir()
    config, changes = changed_config(
        RunConfig.load(source / 'config.json'), overrides
    )
    config.save(temp / 'config.json')
    shutil.copy2(source / 'probes.json', temp)
    shutil.copy2(source / 'checkpoints' / 'buffer.npz', temp / 'checkpoints')
    ckpt = torch.load(
        source / 'checkpoints' / 'latest.pt',
        map_location='cpu',
        weights_only=False,
    )
    # the next iteration is 0; step 0 brings the learning-rate warmup back
    ckpt.update(iteration=-1, elapsed=0.0, step=0)
    torch.save(ckpt, temp / 'checkpoints' / 'latest.pt')
    fileio.append_jsonl(
        temp / 'config_changes.jsonl',
        {'time': time.time(), 'changes': changes, 'from': str(source)},
    )
    temp.rename(run)


class ABStudy:
    """The study's state, stages and monitoring."""

    def __init__(self, out: Path, dry: bool) -> None:
        """Open the study in ``out``, or start one."""
        self.out = out.resolve()
        (self.out / 'logs').mkdir(parents=True, exist_ok=True)
        self.state_path = self.out / 'state.json'
        state: dict[str, Any] = {
            'started': time.time(),
            'settings': DRY if dry else FULL,
            'arms': ARMS,
            'source': str(SOURCE),
            'segments': {},  # '<arm> <round>' -> iteration reached
            'done': [],  # finished matches and suites
            'restarts': [],
        }
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text('utf-8'))
        self.state = state
        self.settings: dict[str, Any] = state['settings']
        self.log = self._logger()
        self.current: subprocess.Popen[bytes] | None = None
        self.stage = 'starting'
        self._lock = threading.Lock()
        self._over = threading.Event()

    # -- bookkeeping -----------------------------------------------------------

    def _logger(self) -> logging.Logger:
        """Log to ``study.log`` and the console."""
        log = logging.getLogger(f'ab_study:{self.out}')
        if not log.handlers:
            log.setLevel(logging.INFO)
            log.propagate = False
            file = logging.FileHandler(self.out / 'study.log', encoding='utf-8')
            file.setFormatter(BlockFormatter('%Y-%m-%d %H:%M:%S'))
            console = logging.StreamHandler(sys.stdout)
            console.setFormatter(BlockFormatter('%H:%M:%S'))
            log.addHandler(file)
            log.addHandler(console)
        return log

    def _save(self) -> None:
        """Write ``state.json``."""
        fileio.write_text(self.state_path, json.dumps(self.state, indent=2))

    def run_dir(self, arm: str) -> Path:
        """Training run directory of ``arm``."""
        return self.out / 'runs' / arm

    def stopping(self) -> bool:
        """Whether a stop was asked for."""
        return (self.out / 'stop').exists()

    def target(self, round_: int) -> float:
        """Hours of training an arm has after round ``round_`` (from 1)."""
        return self.settings['hours'] * round_ / self.settings['rounds']

    def _finish(self, name: str) -> None:
        """Record a finished match or suite."""
        self.state['done'].append(name)
        self._save()

    # -- running a stage -------------------------------------------------------

    def _run(
        self,
        stage: str,
        args: list[str],
        heartbeat: Path,
        tick: Callable[[], None] | None = None,
    ) -> int:
        """Run ``python args`` to its end and return its exit code.

        It's killed if ``heartbeat`` stops changing, or, unless it's
        training (which stops itself cleanly), when a stop is asked for.
        ``tick`` is called every few seconds.
        """
        name = stage.split()[0]
        event(self.log, 'RUN', f'{stage}: started')
        with (self.out / 'logs' / f'{name}.console.log').open('ab') as sink:
            proc = subprocess.Popen(
                [sys.executable, *args],
                cwd=ROOT,
                stdout=sink,
                stderr=subprocess.STDOUT,
            )
        with self._lock:
            self.current, self.stage = proc, stage
        started = time.time()
        try:
            self.write_status()
            while proc.poll() is None:
                time.sleep(5)
                if tick is not None:
                    tick()
                beat = heartbeat.stat().st_mtime if heartbeat.exists() else 0
                if time.time() - max(beat, started) > STALL_LIMIT:
                    event(self.log, 'WARN', f'{stage}: no progress for 30 min')
                    kill_tree(proc)
                elif tick is None and self.stopping():
                    kill_tree(proc)
        finally:
            if proc.poll() is None:  # the supervisor itself is going down
                kill_tree(proc)
            with self._lock:
                self.current, self.stage = None, 'between stages'
        took = timedelta(seconds=round(time.time() - started))
        event(
            self.log,
            'RUN',
            f'{stage}: ended after {took}, exit code {proc.returncode}',
        )
        return proc.returncode

    def _attempt(self, stage: str, once: Callable[[], bool]) -> bool:
        """Try a stage up to ``ATTEMPTS`` times. False means a stop was
        asked for; a stage that keeps failing ends the study."""
        for _ in range(ATTEMPTS):
            if self.stopping():
                return False
            if once():
                return True
            if self.stopping():
                return False
            note = f'{stage}: failed or stalled'
            event(self.log, 'WARN', note)
            self.state['restarts'].append({'time': time.time(), 'note': note})
            self._save()
        raise RuntimeError(f'{stage} failed {ATTEMPTS} times (see logs/)')

    # -- stages ----------------------------------------------------------------

    def prepare(self, arm: str) -> bool:
        """Branch ``arm`` off the source run (in its own process: torch)."""
        run = self.run_dir(arm)
        if run.exists():
            return True
        args = ['-m', 'experiments.ab_study', 'branch', '--out', str(run)]
        args += ['--source', self.state['source']]
        for item in (
            *COMMON,
            f'train.time_budget_hours={self.settings["hours"]}',
            *self.settings['overrides'],
            *self.state['arms'][arm],
        ):
            args += ['--set', item]

        def once() -> bool:
            """Copy the run."""
            code = self._run(f'branch {arm}', args, self.out / 'none')
            return code == 0 and run.exists()

        return self._attempt(f'branch {arm}', once)

    def _reached(self, arm: str, hours: float) -> int | None:
        """The newest checkpoint's iteration, if trained for ``hours``."""
        points = checkpoints(self.run_dir(arm))
        # the last iteration is logged moments before the budget's end
        if points and points[-1][1] >= hours - 0.002:
            return points[-1][0]
        return None

    def train(self, arm: str, round_: int) -> bool:
        """Train ``arm`` until it has ``round_`` rounds' hours."""
        key = f'{arm} {round_}'
        if key in self.state['segments']:
            return True
        run, hours = self.run_dir(arm), self.target(round_)
        control = run / 'control.json'
        last = round_ == self.settings['rounds']  # the budget ends this one

        def tick() -> None:
            """Ask the trainer to stop once its turn is over."""
            rows = fileio.read_jsonl(run / 'metrics.jsonl')
            trained = rows[-1]['elapsed_hours'] if rows else 0.0
            due = trained >= hours and not last
            if (due or self.stopping()) and not control.exists():
                fileio.write_text(control, json.dumps({'stop': True}))

        def once() -> bool:
            """One trainer process, resuming from the last checkpoint."""
            control.unlink(missing_ok=True)
            if self._reached(arm, hours) is None:
                self._run(
                    f'train {arm}, round {round_}',
                    ['train.py', '--resume', str(run), '--progress', 'off'],
                    run / 'status.json',
                    tick,
                )
            return self._reached(arm, hours) is not None

        if not self._attempt(f'train {key}', once):
            return False
        self.state['segments'][key] = self._reached(arm, hours)
        self._save()
        return True

    def _entrant(self, arm: str, round_: int) -> dict[str, Any]:
        """Tournament entry of ``arm`` after ``round_`` rounds."""
        it = self.state['segments'][f'{arm} {round_}']
        path = self.run_dir(arm) / 'checkpoints' / f'iter_{it:04d}.pt'
        return {
            'name': f'{arm} {self.target(round_):g}h',
            'checkpoint': str(path),
            'sims': self.settings['sims'],
        }

    def _start(self) -> dict[str, Any]:
        """Tournament entry of the network both arms started from."""
        source = Path(self.state['source'])
        it, _ = checkpoints(source)[-1]
        return {
            'name': 'start',
            'checkpoint': str(source / 'checkpoints' / f'iter_{it:04d}.pt'),
            'sims': self.settings['sims'],
        }

    def _play(self, stage: str, folder: str, plan: dict[str, Any]) -> bool:
        """Play a tournament plan in ``folder`` (finished games are kept)."""
        if stage in self.state['done']:
            return True
        out = self.out / folder
        out.mkdir(exist_ok=True)
        plan['config'] = str(self.run_dir('control') / 'config.json')
        fileio.write_text(out / 'plan.json', json.dumps(plan, indent=2))
        args = ['-m', 'training.tournament', str(out / 'plan.json'), str(out)]

        def once() -> bool:
            """One tournament process."""
            return self._run(stage, args, out / 'tournament.log') == 0

        if not self._attempt(stage, once):
            return False
        self._finish(stage)
        return True

    def round_match(self, round_: int) -> bool:
        """Both arms and the start network, all against each other."""
        entrants, blocks = [self._start()], []
        for r in range(1, round_ + 1):  # earlier rounds aren't replayed
            arms = [self._entrant(arm, r) for arm in self.state['arms']]
            entrants += arms
            names = [a['name'] for a in arms]
            pairs = [names, *([n, 'start'] for n in names)]
            blocks.append({'name': f'round {r}', 'pairs': pairs})
        plan = {
            'entrants': entrants,
            'blocks': blocks,
            'openings': self.settings['round_openings'],
            'anchor': 'start',
            'chunk_games': 100,
            'seed': 21,
        }
        return self._play(f'match round {round_}', 'rounds', plan)

    def final_match(self) -> bool:
        """Control against varied, from many new openings."""
        arms = [
            self._entrant(arm, self.settings['rounds'])
            for arm in self.state['arms']
        ]
        names = [a['name'] for a in arms]
        plan = {
            'entrants': arms,
            'blocks': [{'name': 'final', 'pairs': [names]}],
            'openings': self.settings['final_openings'],
            'anchor': names[0],
            'chunk_games': 100,
            'seed': 22,
        }
        return self._play('final match', 'final', plan)

    def skills(self) -> bool:
        """Score the start and both final networks on the skill suites."""
        players = [self._start()] + [
            self._entrant(arm, self.settings['rounds'])
            for arm in self.state['arms']
        ]
        for player in players:
            stage = f'skills {player["name"]}'
            if stage in self.state['done']:
                continue
            args = ['-m', 'training.suites', 'score', player['checkpoint']]
            args += ['--name', player['name']]
            args += ['--out', str(self.out / 'suites.jsonl')]

            def once(stage: str = stage, args: list[str] = args) -> bool:
                """Score one network."""
                return self._run(stage, args, self.out / 'none') == 0

            if not self._attempt(stage, once):
                return False
            self._finish(stage)
        return True

    def stages(self) -> bool:
        """Everything in order, skipping what's done. False if stopped."""
        arms = list(self.state['arms'])
        if not all(self.prepare(arm) for arm in arms):
            return False
        for r in range(1, self.settings['rounds'] + 1):
            for arm in arms if r % 2 else arms[::-1]:
                if not self.train(arm, r):
                    return False
                self.write_report()
            if not self.round_match(r):
                return False
            self.write_report()
        if not self.final_match():
            return False
        self.write_report()
        return self.skills()

    def run(self) -> None:
        """Run the study to its end, or until asked to stop."""
        pid_path = self.out / 'study.pid'
        if pid_path.exists():
            other = int(pid_path.read_text() or 0)
            if other != os.getpid() and psutil.pid_exists(other):
                raise SystemExit(f'already running (pid {other})')
        pid_path.write_text(str(os.getpid()))
        (self.out / 'stop').unlink(missing_ok=True)
        keep_awake()
        self._save()
        event(self.log, 'RUN', f'A/B study in {self.out}')
        threading.Thread(target=self._monitor, daemon=True).start()
        end = 'stopped by an error'
        try:
            end = 'finished' if self.stages() else 'stopped on request'
        except Exception as error:
            event(self.log, 'WARN', f'study failed: {error!r}')
            note = f'study stopped: {error}'
            self.state['restarts'].append({'time': time.time(), 'note': note})
            self._save()
            raise
        finally:
            self._over.set()
            self.stage = end
            self.write_status()
            self.write_report()
            pid_path.unlink(missing_ok=True)
            (self.out / 'stop').unlink(missing_ok=True)
            event(self.log, 'RUN', f'study {end}')

    # -- reporting -------------------------------------------------------------

    def _monitor(self) -> None:
        """Keep STATUS.md and REPORT.md fresh while stages run."""
        last_report = time.monotonic()
        while not self._over.wait(STATUS_EVERY):
            try:
                self.write_status()
                if time.monotonic() - last_report >= REPORT_EVERY:
                    last_report = time.monotonic()
                    self.write_report()
            except Exception as error:  # monitoring must never kill a study
                event(self.log, 'WARN', f'status update failed: {error!r}')

    def write_report(self) -> None:
        """Rewrite REPORT.md in a process of its own (it loads matplotlib
        and torch); a failure is logged, never fatal."""
        args = ['-m', 'experiments.ab_report', str(self.out)]
        with (self.out / 'logs' / 'report.console.log').open('ab') as sink:
            try:
                code = subprocess.call(
                    [sys.executable, *args],
                    cwd=ROOT,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    timeout=600,
                )
            except subprocess.TimeoutExpired:
                code = -1
        if code:
            event(self.log, 'WARN', 'report failed (logs/report.console.log)')

    def _hours_left(self) -> float:
        """Rough hours to the end: training left, plus ~1.5 s a game."""
        left = 0.0
        for arm in self.state['arms']:
            rows = fileio.read_jsonl(self.run_dir(arm) / 'metrics.jsonl')
            trained = rows[-1]['elapsed_hours'] if rows else 0.0
            left += max(0.0, self.settings['hours'] - trained)
        done = self.state['done']
        games = 0
        for r in range(1, self.settings['rounds'] + 1):
            if f'match round {r}' not in done:
                games += 6 * self.settings['round_openings']
        if 'final match' not in done:
            games += 2 * self.settings['final_openings']
        return left + games * 1.5 / 3600

    def write_status(self) -> None:
        """Rewrite STATUS.md and record one resource reading."""
        with self._lock:
            proc, stage = self.current, self.stage
        reading: dict[str, Any] = {
            'time': time.time(),
            'stage': stage,
            'system_used_mb': round(psutil.virtual_memory().used / 2**20),
            'stage_rss_mb': round(tree_rss_mb(proc.pid)) if proc else 0,
            'disk_free_gb': round(shutil.disk_usage(self.out).free / 2**30),
            **commit_reading(),
            **gpu_reading(),
        }
        fileio.append_jsonl(self.out / 'resources.jsonl', reading)
        commit = reading.get('commit_mb', 0) / max(
            reading.get('commit_limit_mb', 1), 1
        )
        rounds, hours = self.settings['rounds'], self.settings['hours']
        lines = [
            '# A/B study: status',
            '',
            f'Updated {datetime.now():%Y-%m-%d %H:%M}. Now: **{stage}**. '
            'Results so far: [REPORT.md](REPORT.md).',
            '',
            '| arm | trained | rounds | iterations | s/iteration | sims/s |',
            '|---|---|---|---|---|---|',
        ]
        for arm in self.state['arms']:
            rows = fileio.read_jsonl(self.run_dir(arm) / 'metrics.jsonl')
            last = rows[-1] if rows else {}
            ended = sum(
                f'{arm} {r}' in self.state['segments']
                for r in range(1, rounds + 1)
            )
            lines.append(
                f'| {arm} | {last.get("elapsed_hours", 0):.2f} of {hours:g} h '
                f'| {ended} of {rounds} | {len(rows)} | '
                f'{last.get("seconds", 0):.0f} | '
                f'{last.get("sims_per_second", 0) / 1e3:.0f}k |'
            )
        done = self.state['done']
        played = sum(d.startswith('match round') for d in done)
        final = 'played' if 'final match' in done else 'not played yet'
        lines += ['', f'- Round matches: {played} of {rounds}; final: {final}']
        if not self._over.is_set():
            left = self._hours_left()
            end = datetime.now() + timedelta(hours=left)
            lines.append(f'- About {left:.1f} h left (~{end:%a %H:%M})')
        lines += [
            f'- Commit charge {commit:.0%}, GPU '
            f'{reading.get("gpu_temp", 0):.0f} C, disk '
            f'{reading["disk_free_gb"]} GB free',
            '- Stop: `python -m experiments.ab_study stop`. Resume: the same '
            'with `start`.',
            '',
            '## Problems',
            '',
        ]
        problems = [
            f'- {datetime.fromtimestamp(r["time"]):%m-%d %H:%M} {r["note"]}'
            for r in self.state['restarts']
        ]
        if commit > 0.9:
            problems.append(f'- commit charge at {commit:.0%}: close programs')
        lines += problems or ['- none']
        fileio.write_text(self.out / 'STATUS.md', '\n'.join(lines) + '\n')


def main() -> None:
    """Command line: start (or resume) or stop the study."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    # 'branch' is for the study itself: it makes one arm
    parser.add_argument('command', choices=['start', 'stop', 'branch'])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--dry', action='store_true', help='a rehearsal')
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    if args.command == 'branch':
        branch(args.source, args.out, args.set)
        return
    name = 'ab_study_dry' if args.dry else 'ab_study'
    out = args.out or ROOT / 'runs' / name
    if args.command == 'stop':
        if not (out / 'study.pid').exists():
            raise SystemExit(f'no study is running in {out}')
        (out / 'stop').write_text('stop')
        print('Stop requested: training finishes its iteration first.')
        return
    ABStudy(out, args.dry).run()


if __name__ == '__main__':
    main()
