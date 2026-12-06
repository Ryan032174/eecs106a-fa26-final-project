"""Finish the active SAC reward-study run, score it, and start no more training."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sac import reward_experiments as study


def process_args(pid):
    try:
        return [part.decode() for part in (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(b'\0') if part]
    except FileNotFoundError:
        return []


def validate_processes(state, entry, read_args=process_args):
    """Never signal a trainer or a reused/unrelated supervisor PID."""
    supervisor = state['pid']
    trainer = entry['training_pid']
    if supervisor == trainer or supervisor == os.getpid():
        raise RuntimeError('Supervisor and trainer identities are not separate')
    parent_args = read_args(supervisor)
    if parent_args and parent_args[1:4] != ['-B', 'sac/reward_experiments.py', 'run']:
        raise RuntimeError('Recorded supervisor PID belongs to a different process')
    args = read_args(trainer)
    if args and args != entry['command']:
        raise RuntimeError('Recorded training PID belongs to a different process')
    return supervisor, trainer, bool(parent_args), bool(args)


def cancel_pending(state):
    for entry in state['jobs']:
        if entry['status'] == 'queued':
            entry.update(status='cancelled_by_user', cancelled_at_utc=study.now(),
                         reason='User requested stopping after the active run and its evaluation')
    state.update(stop_after_current=True, requested_at_utc=study.now())


def finish():
    import fcntl
    plan = study.read_json(study.QUEUE / 'plan.json')
    state = study.read_json(study.QUEUE / 'status.json')
    study.verify(plan)
    if state.get('status') == 'stopped_after_current':
        print('Active SAC experiment is already complete; no further runs started.', flush=True)
        return
    name = state['current_job']
    job = next(job for job in plan['jobs'] if job['name'] == name)
    entry = next(entry for entry in state['jobs'] if entry['name'] == name)
    previous_pid, trainer, supervisor_alive, trainer_alive = validate_processes(state, entry)
    if not trainer_alive and not study.completed(job, sources=plan['source_sha256']):
        raise RuntimeError('The current trainer has exited without a completed run; no training will be restarted')
    if supervisor_alive:
        # SAC starts its trainer in a separate session. Signal ONLY the old
        # scheduler PID; its active training child continues without interruption.
        os.kill(previous_pid, signal.SIGTERM)
        for _ in range(50):
            if not process_args(previous_pid):
                break
            time.sleep(.1)
        else:
            raise RuntimeError('Old scheduler has not exited; refusing a second scheduler')
    with (study.QUEUE / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cancel_pending(state)
        state.update(pid=os.getpid(), previous_supervisor_pid=previous_pid,
                     controller='sac/finish_current.py')

        def update(status, **values):
            state.update(status=status, updated_at_utc=study.now(), **values)
            study.write_json(study.QUEUE / 'status.json', state)
            study.refresh(plan, state)

        try:
            update('training', current_job=name)
            print(f'Waiting for {name} (PID {trainer}); every other run is cancelled.', flush=True)
            while process_args(trainer) == entry['command']:
                update('training', available_gib=study.available_memory_gib())
                time.sleep(30)
            study.verify(plan)
            if not study.completed(job, sources=plan['source_sha256']):
                raise RuntimeError('Current SAC run exited without completing its exact requested budget')
            entry['status'] = 'evaluating'
            update('evaluating')
            if not (ROOT / job['report_dir'] / 'summary.json').exists():
                study.evaluate(job, update)
            study.verify(plan)
            entry.update(status='complete', finished_at_utc=study.now())
            update('analyzing')
            from sac.analyze_run import analyze
            analyze(job, plan)
            update('stopped_after_current', finished_at_utc=study.now())
            print('SAC run, official evaluation and diagnostic report complete. No more training scheduled.', flush=True)
        except BaseException as error:
            update('needs_attention', error=f'{type(error).__name__}: {error}')
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    finish()


if __name__ == '__main__':
    main()
