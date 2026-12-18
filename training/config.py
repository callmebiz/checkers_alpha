"""Run configuration: one typed dataclass per section, loaded from JSON.

A config file has these sections, each optional (defaults fill in)::

    {
      "rules":     {...},   core.game.Rules          draw rules
      "model":     {...},   core.model.ModelConfig   network size
      "search":    {...},   core.mcts.SearchConfig   PUCT constants, noise
      "self_play": {...},   SelfPlayConfig           games, sims, temperature
      "train":     {...},   TrainConfig              optimiser, buffer, schedule
      "arena":     {...},   ArenaConfig              strength evaluation
      "probes":    {...},   ProbeConfig              probe positions
      "seed": 0,
      "device": "cuda",
      "backend": "auto"
    }

Unknown keys raise an error, so a typo can't silently fall back to a default.
Any value can be overridden from the command line with ``--set
section.key=value`` (the value is parsed as JSON, falling back to a string).
The fully resolved config is saved in each run directory, so a run can always
be reproduced or resumed with exactly the settings it started with.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from core.game import Rules
from core.mcts import SearchConfig
from core.model import ModelConfig


@dataclass
class SelfPlayConfig:
    games_per_iteration: int = 256
    # Worker processes playing games in parallel (training.actors); 0 plays
    # in the trainer's own process. Each worker needs ~0.5 GB of RAM.
    workers: int = 0
    # Pin the inference server and each worker to its own CPU (see
    # training.actors.cpu_plan). Helps most on hybrid CPUs.
    pin_cpus: bool = True
    # Games in progress at once, in total (split evenly between workers).
    # Keep it near games_per_iteration: a much larger pool makes games span
    # several iterations, so their samples come from older networks.
    concurrent_games: int = 256
    sims: int = 200  # simulations for a full search (recorded for training)
    # Playout cap randomisation (KataGo): each move gets a full search with
    # probability full_search_prob, otherwise a fast one. Only full searches
    # become training samples; fast ones just move the game along, so the
    # same compute yields many more games (better value targets).
    fast_sims: int = 50
    full_search_prob: float = 0.25
    temperature_plies: int = 16  # sample moves for this many opening plies
    temperature: float = 1.0  # ... at this temperature; then play the best
    max_plies: int = 400  # adjudicate a draw after this many plies
    # Share of games started from a random opening instead of the initial
    # position (see "Starting positions" in training.self_play)
    random_opening_prob: float = 0.0
    random_opening_plies: int = 8  # a random opening has 1 to this many
    # Use exact endgame results (see "Solved endgames" in
    # training.self_play). Needs the file from ``python -m core.tablebase``.
    endgame_tables: bool = False
    # Share of solved games still played to the end, for endgame samples
    endgame_play_on: float = 0.2
    # Evaluations remembered per worker (core.inference.CachedEvaluator), so
    # repeated positions skip the network; 0 turns the cache off.
    eval_cache: int = 100_000
    saved_games: int = 4  # games per iteration kept for replay in the UI
    # The inference server holds requests until it has ``server_min_batch``
    # positions (or the oldest has waited ``server_max_wait_ms``), so the
    # GPU gets fewer, larger batches: a GPU call has a fixed cost, so a
    # batch of 256 costs far less per position than one of 96. 0: launch
    # whatever has arrived at once.
    server_min_batch: int = 0
    server_max_wait_ms: float = 2.0


@dataclass
class TrainConfig:
    iterations: int = 100
    batch_size: int = 512
    lr: float = 2e-3  # peak learning rate, reached after warmup
    lr_min: float = 1e-4  # end of the cosine decay; floor of the steps
    # 'cosine': decay from lr to lr_min over the run (its iterations or
    # time budget). 'step': open-ended, for runs extended at will: lr,
    # times lr_step_factor after every lr_step_hours of training, never
    # below lr_min (a time budget then only says when to stop).
    lr_schedule: str = 'cosine'
    lr_step_hours: float = 24.0
    lr_step_factor: float = 0.5
    warmup_steps: int = 200
    weight_decay: float = 1e-4
    value_weight: float = 1.0  # value loss weight relative to policy loss
    grad_clip: float = 5.0
    # Training steps per iteration = new samples * sample_reuse / batch_size,
    # so each sample is trained on about sample_reuse times while in buffer.
    sample_reuse: float = 4.0
    buffer_size: int = 300_000
    min_buffer: int = 5_000  # don't train until this many samples exist
    checkpoint_every: int = 5
    # Stop after this many hours of training (0: ``iterations`` decides).
    # With a budget, the learning-rate schedule follows elapsed time, so
    # runs of different speeds anneal over the same hours.
    time_budget_hours: float = 0.0


@dataclass
class ArenaConfig:
    every: int = 5  # iterations between evaluations; 0 turns them off
    # Games per opponent: games / 2 random openings, each played with both
    # colours so an unbalanced opening can't favour either side.
    games: int = 20
    sims: int = 100  # the network's search budget per move
    opponents: list[str] = field(default_factory=lambda: ['ab:2', 'ab:4'])
    vs_previous: bool = True  # also play the last evaluated checkpoint (Elo)
    opening_plies: int = 4  # random plies from the start position
    max_plies: int = 300  # adjudicate a draw after this many plies
    seed: int = 1234  # fixed, so every evaluation uses the same openings


@dataclass
class ProbeConfig:
    every: int = 1  # iterations between probe evaluations; 0 turns them off
    sims: int = 200  # search budget per probe


@dataclass
class RunConfig:
    rules: Rules = field(default_factory=Rules)
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    self_play: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    probes: ProbeConfig = field(default_factory=ProbeConfig)
    seed: int | None = None
    device: str = 'cuda'
    # How the trainer runs the network for self-play, probes and the arena:
    # 'auto' (TensorRT if installed, else CUDA graphs), 'tensorrt',
    # 'graphs' or 'eager'. See core.inference.NetEvaluator.
    backend: str = 'auto'

    def to_dict(self) -> dict[str, Any]:
        """The config as nested plain dicts, ready for JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Build a config from nested dicts, rejecting unknown keys."""
        sections = _section_types()
        kwargs: dict[str, Any] = {}
        for key, value in data.items():
            if key in sections:
                kwargs[key] = _build(sections[key], value, key)
            elif key in ('seed', 'device', 'backend'):
                kwargs[key] = value
            else:
                raise ValueError(f'Unknown config key {key!r}')
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> RunConfig:
        """Read a config from a JSON file."""
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        """Write the config to a JSON file."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + '\n')


def _section_types() -> dict[str, type]:
    """Each config section name and its dataclass."""
    return {
        'rules': Rules,
        'model': ModelConfig,
        'search': SearchConfig,
        'self_play': SelfPlayConfig,
        'train': TrainConfig,
        'arena': ArenaConfig,
        'probes': ProbeConfig,
    }


def _build(cls: type, values: dict[str, Any], section: str) -> Any:
    """Build section ``cls`` from ``values``, rejecting unknown keys."""
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f'Unknown keys in {section!r}: {sorted(unknown)}')
    return cls(**values)


def changed_config(
    config: RunConfig, overrides: list[str]
) -> tuple[RunConfig, list[str]]:
    """``config`` with ``overrides`` applied, for resuming a run, and the
    changes as text (``train.lr: 0.002 -> 0.001``).

    The network's shape can't change mid-run: ``model.*`` overrides raise
    ``ValueError``, as do unknown keys.
    """
    before = config.to_dict()
    data = json.loads(json.dumps(before))  # a deep copy
    apply_overrides(data, overrides)
    new = RunConfig.from_dict(data)  # checks the keys
    after = new.to_dict()
    if after['model'] != before['model']:
        raise ValueError("a run's network shape can't change")
    changes = []
    for section, values in after.items():
        if not isinstance(values, dict):
            if values != before[section]:
                changes.append(f'{section}: {before[section]} -> {values}')
            continue
        for key, value in values.items():
            if value != before[section].get(key):
                old = before[section].get(key)
                changes.append(f'{section}.{key}: {old} -> {value}')
    return new, changes


def apply_overrides(data: dict[str, Any], overrides: list[str]) -> None:
    """Apply ``section.key=value`` strings to a config dict, in place."""
    for item in overrides:
        path, sep, raw = item.partition('=')
        if not sep:
            raise ValueError(f'Override {item!r} is not of the form a.b=c')
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        *parents, leaf = path.strip().split('.')
        node = data
        for key in parents:
            node = node.setdefault(key, {})
        node[leaf] = value
