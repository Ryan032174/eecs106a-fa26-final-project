"""Real update budgets and benchmark invariants for optional faster SAC settings."""
import pytest

from sac.train import experiment_config, parse_args


@pytest.mark.parametrize('profile,envs,freq,updates,ratio', [
    ('standard', 1, 1, -1, 1.), ('batched', 1, 4, -1, 1.),
    ('fast', 1, 4, 1, .25), ('fast', 4, 4, 4, .25),
])
def test_profiles_have_explicit_update_budgets(profile, envs, freq, updates, ratio):
    args = parse_args(['--sac-profile', profile, '--envs', str(envs)])
    assert (args.train_freq, args.gradient_steps) == (freq, updates)
    actual_ratio = 1. if updates == -1 else updates / (envs * freq)
    assert actual_ratio == ratio
    assert args.steps % (args.envs * args.train_freq) == 0
    assert args.models_dir.name == ('frozen' if profile == 'standard' else profile)
    assert args.logs_dir.name == ('logs' if profile == 'standard' else profile)


@pytest.mark.parametrize('argv', [['--sac-profile', 'fast', '--steps', '33'],
                                 ['--train-freq', '0'], ['--torch-threads', '0'],
                                 ['--envs', '3', '--train-freq', '4', '--steps', '32']])
def test_no_overshoot_or_invalid_execution_settings(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_fast_keeps_shared_objective_reward_and_networks():
    configs = [experiment_config(parse_args(['--sac-profile', profile, '--envs', '1']))[0]
               for profile in ['standard', 'batched', 'fast']]
    baseline = configs[0]
    for config in configs[1:]:
        for key in ['cost_protocol', 'constraint_protocol', 'task', 'cost', 'reward_mode',
                    'training_reward_profile', 'validation_conditions', 'validation_noise_seeds',
                    'selection', 'weights', 'failure_policy', 'policy_interface', 'rate_hz',
                    'action_scale', 'norm_obs', 'norm_reward', 'sensor_noise_std']:
            assert config[key] == baseline[key]
        for key in ['gamma', 'tau', 'batch_size', 'ent_coef', 'target_entropy', 'buffer_size']:
            assert config['sac'][key] == baseline['sac'][key]
        assert config['sac']['policy_kwargs']['net_arch'] == baseline['sac']['policy_kwargs']['net_arch']
        assert config['sac']['policy_kwargs']['activation_fn'] == 'Tanh'
    assert baseline['gradient_updates_per_transition'] == 1.
    assert configs[1]['gradient_updates_per_transition'] == 1.
    assert configs[2]['gradient_updates_per_transition'] == .25
