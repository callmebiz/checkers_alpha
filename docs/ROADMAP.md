# Checkers Alpha: refactor roadmap

Goal: an AlphaZero-style checkers engine that trains fast on one machine
(RTX 3070, 24 threads), and a web UI to play it, watch it, inspect what it
thinks, and follow what it learns while training runs.

Keep the existing shape: `core/` (rules, encoding, model, search), `training/`
(self-play, trainer), `train.py` / `play.py` entry points. Add `server/` and
`ui/` for the web app, and `tests/`.

## Why a rewrite rather than patches

The old code had correctness bugs in the part everything depends on (search),
and its speed problems were structural, not tuning. Each problem and its fix:

- **Selection maximised the child's value**, i.e. picked the opponent's best
  move (`get_ucb`). Now Q is taken from the choosing side's perspective.
- **Terminal leaves backed up a stale network value**. Now the real game
  result is backed up.
- **Unvisited children scored infinity**, so priors were ignored until every
  move had been tried. Now first-play urgency (FPU).
- **Dirichlet noise over all actions**, not just legal ones. Now legal only.
- **One network call per node** (batch size 1). Now leaves are batched across
  many concurrent games.
- **State was a dict of numpy boards**; every move copied the repetition dict
  and scanned all actions. Now an immutable bitboard position.
- **The net couldn't see a multi-jump in progress**, and the board wasn't
  oriented to the mover. Now canonical side-to-move planes plus a jump plane.
- **Trained 20 epochs on only the latest games**. Now a replay buffer with a
  fixed sample-reuse ratio (Phase 3).
- **No measure of strength**. Now an arena vs random, alpha-beta and older
  checkpoints, with Elo (Phase 4).
- **Metrics recovered by parsing log lines**. Now structured `metrics.jsonl`.
- **`play.py` duplicated; `--mcts-searches` ignored**. Now rewritten around a
  `Player` interface.

Old checkpoints were trained against the inverted search with an incompatible
encoding, so they were deleted.

## Conventions

- **80 columns, hard limit, in every code file.** Single quotes, type hints on
  all functions. Enforced with `ruff format`, `ruff check` and `pyright`
  (config in `pyproject.toml`). Run `pyright --pythonpath <env python>` so it
  resolves the conda env's packages.
- Every module opens with a docstring explaining its concepts; every docstring
  starts with a one-line summary. Suggested reading order:
  `core/game.py` -> `core/encoding.py` -> `core/model.py` ->
  `core/inference.py` -> `core/mcts.py` -> `core/players.py` -> `training/`.
- Tests live in `tests/` and run with `pytest` (`-m "not slow"` skips perft
  depth 8).

## Target layout

```
core/
  game.py          bitboard rules: immutable Position, moves, draws, FEN
  encoding.py      Position -> canonical features/planes (GPU expander);
                   board <-> network actions
  model.py         ResNet: per-square policy head + win/draw/loss head
  inference.py     evaluators: network (CUDA graphs or TensorRT),
                   uniform, rollouts; evaluation cache
  mcts.py          PUCT search with batched leaves, FPU, noise, tree reuse
  endgames.py      exact solver for small endgames
  tablebase.py     its results in one memory-mapped file, for self-play
  players.py       random, alpha-beta, raw policy, MCTS; make_player(spec)
training/
  config.py        dataclass configs, JSON files, `--set a.b=c` overrides
  self_play.py     N concurrent games, one GPU batch per search step
  actors.py        CPU worker processes + GPU inference server
                   (self-play and arena games)
  progress.py      console progress bars, memory stats
  fileio.py        atomic, Windows-lock-tolerant file writes
  replay_buffer.py windowed buffer of compact features
  trainer.py       self-play -> train -> probes -> checkpoint -> arena
  arena.py         matches from randomised openings, Elo chain
  probes.py        named positions evaluated during training
  run_store.py     run directory, jsonl writers, checkpoints, resume
server/            FastAPI: analysis, games, runs, probes, live feed
ui/                React + TypeScript frontend (Vite)
tests/             rules (perft), encoding, tactics, training smoke test
train.py  play.py  serve.py
```

## Run directory: the contract between trainer and UI

The trainer only writes files; the UI server only reads them (plus a control
file). Either can restart without the other.

```
runs/<name>/
  config.json            full resolved config
  status.json            heartbeat: phase, progress, ETA
  metrics.jsonl          per iteration: losses, lr, grad norm, entropy,
                         sims/s, outcomes, game length, buffer size, timings
  arena.jsonl            arena results + Elo
  probes.json            probe positions (editable while training)
  probes.jsonl           per iteration: prior, visits, Q, WDL per move
  games/iter_NNNN.jsonl  sampled self-play games with per-move search stats
  checkpoints/           iter_NNNN.pt, latest.pt: model, optimiser, config,
                         RNG state (+ replay buffer on latest)
  control.json           written by the UI: pause / stop / checkpoint now
  train.log              human-readable log
```

## Key design choices

- **Rules**: American checkers / English draughts (compulsory capture, men
  move and capture forward, kings both ways, crowning ends the turn).
  Multi-jumps are hop-by-hop actions, keeping the action space at 256. Draw
  rules are configurable.
- **Canonical view**: the network always sees the board from the side to
  move, rotated 180 degrees for Black (never mirrored: rotation keeps dark
  squares dark).
- **Win/draw/loss value head** instead of a single tanh: draws are common in
  checkers, and the UI can show all three.
- **Search**: forced moves skip search. Temperature 1 for the opening plies,
  then argmax. Tree reuse between moves.
- **Self-play parallelism**: CPU-only worker processes run the searches
  (each with a pool of games and pipelined batches); the trainer process
  holds the only copy of the network on the GPU and serves all workers in
  combined, dynamically sized batches through shared memory. The arena's
  games run on the workers too.
- **Inference**: compact features expanded to planes on the GPU; CUDA
  graphs or TensorRT, chosen per run by trying both (`backend: auto`);
  repeated positions answered from a cache inside the search.
- **Training**: replay window of recent games, training steps set by a
  sample-reuse ratio, loss masked to legal moves, AdamW, bf16 autocast.
- **Evaluation**: alpha-beta is the fixed yardstick; checkpoints also play
  each other from randomised openings for an Elo curve. No gating.
- **Probes**: a probe is a named FEN with an optional note and expected move.
  The trainer re-reads `probes.json` each iteration, so a position added from
  the UI mid-run is picked up. A back-fill action evaluates a new probe
  against every saved checkpoint.

## UI features

- **Play / analyse**: SVG board, click-to-move including multi-jumps,
  legal-move highlights, arrows sized by probability (prior vs search visits),
  WDL eval bar, move table (P, N, Q, WDL), principal variation on hover,
  undo/redo, flip, FEN copy/paste, model and sims per side, live search.
- **Watch**: any player vs any player; speed, pause, step; eval graph.
- **Position editor**: place pieces, set side to move, then analyse, play
  from here, or save as a probe.
- **Training dashboard**: live curves, run comparison, pause/stop.
- **Probe explorer**: checkpoint slider animating the arrows, plus charts of
  each move's probability and the WDL over training.
- **Game browser**: replay sampled self-play games with their search stats.
- **Model compare**: two checkpoints on one position; head-to-head matches.

## Phases

Each phase ends usable and tested.

0. ✅ **Housekeeping**: branch, `environment.yml`, pytest, dead files removed.
1. ✅ **Engine**: bitboard `game.py`, FEN, draw rules. Perft matches the
   published counts to depth 8; ~15x faster than the old engine.
2. ✅ **Search + model**: encoding, model, fixed MCTS, players including
   alpha-beta, tactical tests, `play.py` CLI. ~16-21k sims/s batched on the
   GPU vs ~35-200 before.
3. ✅ **Training**: self-play with a never-draining pool of 256 games (full
   GPU batches), playout cap randomisation, replay buffer, masked loss,
   cosine LR, run directory, Ctrl+C checkpoint and resume. Then tuned:
   self-play in two alternating groups so GPU and CPU work overlap,
   list-based tree statistics, vectorised softmax, CUDA graphs for the
   forward pass. ~35-40k sims/s; a 256-game dev iteration takes ~40 s.
   Progress bars on the console, a detailed `train.log` with memory use,
   crash-safe (atomic, Windows-lock-tolerant) writes.
4. ✅ **Measurement**: arena (batched matches from colour-swapped random
   openings vs alpha-beta and the previous checkpoint, Elo chain), probe
   positions evaluated every iteration (raw prior + search), editable
   mid-run, back-fill over old checkpoints, `python -m training.probes`
   CLI. An evaluation costs ~100 s on the GPU.
5. ✅ **Server + core UI**: FastAPI server (stateless: the UI sends the
   start FEN plus hops, so draw-rule history survives; models from any
   run, LRU-loaded on the GPU; live analysis streamed over a WebSocket at
   ~10k sims/s). React/TypeScript board: click-to-move with multi-jumps,
   person / network / alpha-beta per side, computer-vs-computer with
   pause, prior-or-visits arrows, WDL bar, move table with each move's
   expected line (hover to draw it), undo/redo, record navigation, flip,
   FEN copy/load. Tested with pytest (server) and Vitest (UI logic).
   Then: chess-style playback controls (computer games wait for play,
   forward steps one move), faint square numbers, an evaluation graph
   (stacked win/draw/loss over the game), and game review: the
   strongest checkpoint judges every turn by expected score given away
   (categories and accuracy as in the chess analyzer, plus "forced"; no
   book or brilliant). Calibration on 6 alpha-beta 6 vs 2 games:
   accuracy 95.3 vs 93.4, more errors for the weaker side.
6. **Full UI**: watch, editor, dashboard, probe explorer, game browser,
   compare.
7. ✅ **Performance**, in three rounds. Per 512-game iteration on an
   i9-12900K + RTX 3070: dev (6x64) ~60 s -> ~20 s, full (10x128)
   ~290 s -> ~72 s.
   - *Workers*: a first version gave each worker its own GPU copy; on
     Windows the GPU time-slices between CUDA contexts, so it stopped
     scaling at 2 workers.
   - *Inference server*: CPU-only workers, one GPU process serving them in
     dynamically sized batches (up to two queued on the GPU), data through
     shared memory with a state mailbox (Windows pipes are too slow for the
     hot path), channels-last tensors (+20-45% GPU throughput), CPU pinning
     (server on its own performance core). Dev: ~40k -> ~150k sims/s.
   - *Compact inputs*: 40-byte features instead of 2 KB of planes, expanded
     on the GPU inside the CUDA graph (+~10%).
   - *TensorRT*: one dynamic-batch fp16 engine, refitted after each
     training step (~1 s), run in its CUDA-graph mode (which needed the
     policy readout as a fixed-index gather). 1.6-1.8x for the full
     network, slower for dev (more CPU per call on a CPU-bound server).
     `auto` tries both on real iterations and keeps the faster; timing
     them in isolation picked wrongly both ways.
   - *Evaluation cache* inside the search: a leaf seen before is expanded
     at once, no GPU round trip (15-30% hits).
   - *Arena on the workers*: ~70 s -> ~53 s per evaluation.
   - Soak-tested: memory is flat over long runs once the replay buffer has
     filled (a GPU leak of ~8 MB per CUDA graph capture, from a new stream
     each time, was found this way and fixed).

## Next

0. **Long run** (`experiments/long_run.py`, `train.bat`): the 10x128
   network continued from the size study for days, on and off, with an
   open-ended step learning-rate schedule and gauntlets on a fixed scale,
   plus skill suites (`training/suites.py`: solved endgames, verified
   tactics) scored at every gauntlet.

   Stopped at 99 h (2026-10-09): strength levelled off after ~10 h
   (gauntlet ~650, +-80), while self-play draws rose from 39% to ~70%.
   More hours of the same don't help. Next, in order:
   - ✅ *Random openings* (`self_play.random_opening_prob`). One 512-game
     round with the 99 h network: 44% draws against 65% from the initial
     position. Branching games off earlier middlegames was tried too and
     dropped: 72% draws. Effect on strength not measured yet.
   - ✅ *Exact endgames* (`self_play.endgame_tables`,
     `core/tablebase.py`): results of every position with up to four
     pieces, used by self-play's searches and as game outcomes. Not used
     by the arena, gauntlets or players. With the 99 h network 45% of
     games reach one, but it already finishes them correctly: 2 of 115
     played on ended with the wrong result. So expect a small gain, mostly
     from skipping solved play. Effect on strength not measured yet.
   - *A/B study* of both against an unchanged copy
     (`experiments/ab_study.py`, started 2026-12-18): 4 h of training
     each, then an 800-game match. Results: `runs/ab_study/REPORT.md`.

1. ✅ **Network-size experiment** (`experiments/size_study.py`, results
   below):
   which size gets strongest for the same training time? 10x128, 8x96 and
   6x64 each train 4.25 h with the full config's search (learning rate
   annealed over the hours), evaluated every ~15 min against alpha-beta 4
   and 6. Then a tournament on one Elo scale: final networks, checkpoints
   at 1/4, 1/2, 3/4 of training, raw networks (no search) and alpha-beta
   2-8, 60 games per pairing. Results in `runs/size_study/REPORT.md`.
2. **Phase 6: full UI**: watch, editor, dashboard, probe explorer, game
   browser, compare.

Smaller items noted along the way:
- More arena games per evaluation (`arena.games` 40-60): an evaluation is
  cheap now, and 20 games leave the Elo chain noisy (+-100).
- Endgame practice: some self-play games starting from random endgames;
  the first dev run never learned that two kings beat one.
- If speed matters again: a Cython/numba engine and search (the server's
  Python loop and the workers' tree code are the remaining limits).

## Results so far

- First dev run (60 iterations, 25 min, before the third performance
  round): beat alpha-beta depth 6 22-6-2, lost to depth 8 3-1-6 (10
  games); still improving when it ended. Opening choice converged on
  11-15, the most popular human opening.
- Network-size study (2026-10-01, `runs/size_study/REPORT.md`): 10x128,
  8x96 and 6x64 trained 4.25 h each with the full config. All three end
  level on one Elo scale (779 / 788 / 791 with alpha-beta 4 = 0, 90%
  intervals +-50; ~50% head to head, a third of games drawn), all ~350
  Elo above alpha-beta depth 8. 6x64 leads at 1-3 h (more games: 166k vs
  110k), 10x128 catches up by the end and has the best value head
  (accuracy 0.81 vs 0.79), so it may pull ahead with longer training.
  Search (200 sims) is worth ~+550 Elo; the raw policy alone is about
  alpha-beta depth 6. No restarts; memory flat apart from the known
  TensorRT refit leak (~45 MB/h).
