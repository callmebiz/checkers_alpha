"""Self-play throughput benchmark: simulations per second, end to end.

Runs the real pipeline (worker processes, the inference server, the GPU)
with a trained checkpoint, for several 512-game rounds, and reports the
steady-state rate. The first round is a warm-up (CUDA graphs, TensorRT
engine, workers' first games) and is not counted. Games carry over
between rounds, as in training. Never run it while training is going.

    python -m experiments.bench_selfplay runs/long_10x128 \\
        --set self_play.concurrent_games=1024 --backend tensorrt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from core.inference import NetEvaluator
from core.model import load_model
from training.actors import ActorPool
from training.config import RunConfig, apply_overrides


def main() -> None:
    """Command line: benchmark a run's config and latest network."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n')[0])
    parser.add_argument('run', type=Path)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--games', type=int, default=512)
    parser.add_argument('--backend', default='tensorrt')
    parser.add_argument('--set', action='append', default=[])
    args = parser.parse_args()

    data = json.loads((args.run / 'config.json').read_text())
    apply_overrides(data, args.set)
    config = RunConfig.from_dict(data)
    model, _ = load_model(args.run / 'checkpoints' / 'latest.pt', 'cuda')
    evaluator = NetEvaluator(model, backend=args.backend)
    evaluator.prepare()
    sp = config.self_play
    print(
        f'{args.backend}, {sp.workers} workers, {sp.concurrent_games} '
        f'concurrent games, {sp.sims}/{sp.fast_sims} sims',
        flush=True,
    )
    pool = ActorPool(config, sp.workers)
    rates = []
    try:
        for r in range(args.rounds + 1):
            t = time.perf_counter()
            _, _, stats = pool.play(evaluator, args.games)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t
            rate = stats.sims / dt
            batch = stats.evaluated / max(stats.batches, 1)
            hits = stats.cache_hits / max(stats.cache_lookups, 1)
            label = 'warm-up' if r == 0 else f'round {r}'
            print(
                f'{label}: {dt:.1f} s, {rate / 1e3:.1f}k sims/s, '
                f'batch {batch:.0f}, cache {hits:.0%}',
                flush=True,
            )
            if r:
                rates.append(rate)
    finally:
        pool.close()
    print(
        f'RESULT {statistics.mean(rates) / 1e3:.1f}k sims/s '
        f'(+-{statistics.pstdev(rates) / 1e3:.1f}k)',
        flush=True,
    )


if __name__ == '__main__':
    main()
