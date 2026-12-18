"""Measure SAC throughput on the real shared simulator; no benchmark model is saved."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import platform
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(profile, steps, warmup, envs=1, vec_env='auto'):
    import torch
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor, VecNormalize
    from ppo.train import make_env
    from sac.train import experiment_config, make_model, parse_args

    args = parse_args(['--sac-profile', profile, '--envs', str(envs), '--vec-env', vec_env,
                       '--steps', str(steps + warmup), '--learning-starts', '0', '--buffer-size', '16384'])
    config, _ = experiment_config(args)
    torch.set_num_threads(args.torch_threads)
    factories = [make_env(rank, 0, 'figure8', 'position', 1000., 'shaped', 'v1') for rank in range(envs)]
    workers = DummyVecEnv(factories) if config['vector_environment'] == 'dummy' else SubprocVecEnv(factories)
    env = VecNormalize(VecMonitor(workers),
                       norm_obs=True, norm_reward=True, gamma=.98)
    model = None
    try:
        model = make_model(config, env)
        model.set_logger(configure(None, []))
        env.seed(0)
        model.learn(warmup, log_interval=100000)
        counters = dict(training=0., environment=0.)
        original_train, original_step = model.train, env.step

        def timed_train(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_train(*args, **kwargs)
            finally:
                counters['training'] += time.perf_counter() - start

        def timed_step(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original_step(*args, **kwargs)
            finally:
                counters['environment'] += time.perf_counter() - start

        model.train, env.step = timed_train, timed_step
        previous = model._n_updates
        started = time.perf_counter()
        model.learn(steps, reset_num_timesteps=False, log_interval=100000)
        wall = time.perf_counter() - started
        updates = model._n_updates - previous
        return dict(profile=profile, measured_transitions=steps, warmup_transitions=warmup,
            envs=envs, vector_environment=config['vector_environment'],
            train_freq=config['sac']['train_freq'], gradient_steps=config['sac']['gradient_steps'],
            gradient_updates=updates, updates_per_transition=updates / steps,
            wall_s=wall, transitions_per_s=steps / wall, projected_hours_per_million=wall / steps * 1e6 / 3600,
            training_wall_s=counters['training'], environment_wall_s=counters['environment'],
            other_wall_s=wall - sum(counters.values()),
            source_sha256=config['source_sha256'])
    finally:
        if model is not None:
            model.logger.close()
        env.close()
        del model, env
        gc.collect()


def main():
    from sac.benchmark import now, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=2048)
    parser.add_argument('--warmup', type=int, default=512)
    parser.add_argument('--envs', type=int, default=1)
    parser.add_argument('--vec-env', choices=['auto', 'dummy', 'subproc'], default='auto')
    parser.add_argument('--profiles', nargs='+', choices=['standard', 'batched', 'fast'],
                        default=['standard', 'batched', 'fast'])
    parser.add_argument('--out', type=Path, default=ROOT / 'sac/reports/throughput/benchmark.json')
    args = parser.parse_args()
    if args.envs <= 0 or args.steps < 256 or args.warmup < 256 or any(
            value % (4 * args.envs) for value in [args.steps, args.warmup]):
        parser.error('steps and warmup must be >=256 and divisible by 4 * envs')
    results = []
    for profile in args.profiles:
        result = measure(profile, args.steps, args.warmup, args.envs, args.vec_env)
        results.append(result)
        print(json.dumps({key: value for key, value in result.items() if key != 'source_sha256'}), flush=True)
    baseline = next((r for r in results if r['profile'] == 'standard'), None)
    if baseline:
        for result in results:
            result['speedup_vs_standard'] = result['transitions_per_s'] / baseline['transitions_per_s']
    write_json(args.out, dict(created_at_utc=now(), host=socket.gethostname(), platform=platform.platform(),
        device='cpu', torch_threads=1, task='figure8', cost='position', reward='shaped',
        timing_only=True, benchmark_models_saved=False,
        caveat='Short timing window with other training active; excludes validation/checkpoint I/O and is not an accuracy result',
        results=results))


if __name__ == '__main__':
    main()
