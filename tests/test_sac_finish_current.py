"""Protect the running trainer when cancelling only the remaining queue."""
import os

import pytest

from sac.finish_current import cancel_pending, validate_processes


def state_and_commands():
    entry = dict(name='active', status='training', training_pid=12345,
                 command=['python', '-B', 'sac/train.py', '--steps', '1000000'])
    state = dict(pid=12344, current_job='active', jobs=[entry, dict(status='queued'), dict(status='complete')])
    commands = {12344: ['python', '-B', 'sac/reward_experiments.py', 'run'], 12345: entry['command']}
    return state, entry, commands


def test_cancellation_preserves_active_run_and_completed_results():
    state, entry, _ = state_and_commands()
    cancel_pending(state)
    assert entry['status'] == 'training' and entry['training_pid'] == 12345
    assert state['jobs'][1]['status'] == 'cancelled_by_user'
    assert state['jobs'][2]['status'] == 'complete'
    assert state['stop_after_current']


def test_only_original_scheduler_and_exact_training_command_are_accepted():
    state, entry, commands = state_and_commands()
    assert validate_processes(state, entry, commands.get) == (12344, 12345, True, True)
    commands[12344] = entry['command']
    with pytest.raises(RuntimeError, match='different process'):
        validate_processes(state, entry, commands.get)


def test_reused_training_pid_is_rejected():
    state, entry, commands = state_and_commands()
    commands[12345] = ['python', 'unrelated.py']
    with pytest.raises(RuntimeError, match='training PID'):
        validate_processes(state, entry, commands.get)


def test_never_signal_trainer_or_self_as_scheduler():
    state, entry, commands = state_and_commands()
    for pid in (entry['training_pid'], os.getpid()):
        state['pid'] = pid
        with pytest.raises(RuntimeError, match='not separate'):
            validate_processes(state, entry, commands.get)
