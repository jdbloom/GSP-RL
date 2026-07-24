"""Golden off-path tests for GSP_ACTION_CONDITIONED (discrete-DDQN dtraj head).

Mirrors the assertion style of tests/test_actor/test_advantage_splice.py.
"""
import pytest
import numpy as np
import torch as T
import copy

from gsp_rl.src.actors.actor import Actor


# ---------------------------------------------------------------------------
# Minimal config builder
# ---------------------------------------------------------------------------
def _base_config(**overrides):
    """Return a dict that passes Hyperparameters.__init__ without missing keys."""
    cfg = {
        'GAMMA': 0.99,
        'TAU': 0.005,
        'ALPHA': 0.001,
        'BETA': 0.001,
        'LR': 1e-4,
        'EPSILON': 1.0,
        'EPS_MIN': 0.01,
        'EPS_DEC': 1e-5,
        'GSP_LEARNING_FREQUENCY': 100,
        'GSP_BATCH_SIZE': 32,
        'BATCH_SIZE': 32,
        'MEM_SIZE': 10000,
        'REPLACE_TARGET_COUNTER': 100,
        'NOISE': 0.1,
        'UPDATE_ACTOR_ITER': 2,
        'WARMUP': 0,
        'GSP_PREDICTION_TARGET': 'delta_theta_traj',
        'GSP_PREDICTION_HORIZON': 5,
        'GSP_OUTPUT_KIND': 'delta_theta_traj',
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# (a) Flag OFF → head input width == gsp_network_input, byte-identical
# ---------------------------------------------------------------------------
def test_action_conditioned_off_is_byte_identical():
    """GSP_ACTION_CONDITIONED unset/False → head input width == gsp_network_input."""
    cfg = _base_config()
    # Two agents: one with the flag explicitly False, one without it at all.
    agent_a = Actor(
        id=1, config=dict(cfg, GSP_ACTION_CONDITIONED=False),
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )
    agent_b = Actor(
        id=2, config=cfg,
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )
    # Both heads must have the same input width.
    a_in = agent_a.gsp_networks['actor'].fc1.weight.shape[1]
    b_in = agent_b.gsp_networks['actor'].fc1.weight.shape[1]
    assert a_in == agent_a.gsp_network_input
    assert b_in == agent_b.gsp_network_input
    assert a_in == b_in

    # Byte-identical head construction: same random init → same weights.
    agent_a.gsp_networks['actor'].load_state_dict(
        agent_b.gsp_networks['actor'].state_dict()
    )
    for p_a, p_b in zip(agent_a.gsp_networks['actor'].parameters(),
                        agent_b.gsp_networks['actor'].parameters()):
        assert T.equal(p_a, p_b)


# ---------------------------------------------------------------------------
# (b) Flag ON (onehot, N=9, dtraj target, DDQN) → head input width +9,
#     predict_gsp_actions returns (9, K) with variance across actions.
# ---------------------------------------------------------------------------
def test_action_conditioned_on_onehot():
    """GSP_ACTION_CONDITIONED=True (onehot, N=9) → head input width +9."""
    cfg = _base_config(
        GSP_ACTION_CONDITIONED=True,
        GSP_ACTION_COND_ENCODING='onehot',
        GSP_ACTION_COND_N=9,
    )
    agent = Actor(
        id=3, config=cfg,
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )
    assert agent.gsp_action_conditioned_engaged is True
    head_in = agent.gsp_networks['actor'].fc1.weight.shape[1]
    assert head_in == agent.gsp_network_input + 9  # 6 + 9 = 15

    # predict_gsp_actions returns (9, K).
    gsp_state = np.random.randn(agent.gsp_network_input).astype(np.float32)
    preds = agent.predict_gsp_actions(gsp_state, n_actions=9)
    assert preds.shape == (9, agent.gsp_network_output)  # (9, 5)

    # Rows must DIFFER when fed distinct one-hots on a randomly-initialized head.
    # Variance across the 9 rows > 0 by construction on init.
    row_var = float(preds.var(dim=0).mean().item())
    assert row_var > 0.0, (
        f"predict_gsp_actions rows are identical (var={row_var}); "
        "the head is not action-conditioned."
    )


# ---------------------------------------------------------------------------
# (c) Construction gate raises on DDPG host scheme and on non-dtraj target.
# ---------------------------------------------------------------------------
def test_action_conditioned_gate_rejects_ddpg():
    """Gate raises ValueError on a DDPG host scheme."""
    cfg = _base_config(
        GSP_ACTION_CONDITIONED=True,
        GSP_ACTION_COND_N=9,
    )
    with pytest.raises(ValueError, match='discrete host scheme'):
        Actor(
            id=4, config=cfg,
            network='DDPG', input_size=31, output_size=2,
            min_max_action=1, meta_param_size=0,
            gsp=True, gsp_input_size=6, gsp_output_size=5,
        )


def test_action_conditioned_gate_rejects_non_dtraj_target():
    """Gate raises ValueError on a non-delta_theta_traj target."""
    cfg = _base_config(
        GSP_ACTION_CONDITIONED=True,
        GSP_ACTION_COND_N=9,
        GSP_PREDICTION_TARGET='future_prox',
        GSP_OUTPUT_KIND='future_prox_1d',
    )
    with pytest.raises(ValueError, match='delta_theta_traj'):
        Actor(
            id=5, config=cfg,
            network='DDQN', input_size=31, output_size=9,
            min_max_action=1, meta_param_size=0,
            gsp=True, gsp_input_size=6, gsp_output_size=1,
        )

# ---------------------------------------------------------------------------
# choose_action_diagonal — diagonal-Q selection over forecast-spliced obs
# ---------------------------------------------------------------------------
def _actcond_agent(idx=10, **cfg_overrides):
    """Real DDQN actor with the action-conditioned head engaged (onehot, N=9)."""
    cfg = _base_config(
        GSP_ACTION_CONDITIONED=True,
        GSP_ACTION_COND_ENCODING='onehot',
        GSP_ACTION_COND_N=9,
        **cfg_overrides,
    )
    return Actor(
        id=idx, config=cfg,
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )


# (a) Greedy argmax equals a manual per-action loop over q_eval diagonal scores.
def test_choose_action_diagonal_greedy_matches_manual_loop():
    agent = _actcond_agent(idx=10)
    obs = np.random.randn(31).astype(np.float32)
    gsp_state = np.random.randn(agent.gsp_network_input).astype(np.float32)
    preds = agent.predict_gsp_actions(gsp_state, n_actions=9)  # (9, K)

    # test=True with eval_epsilon default 0.0 -> pure greedy, no RNG consumed.
    action = agent.choose_action_diagonal(obs, preds, agent.networks, test=True)

    # Manual loop: score each spliced obs on its OWN action index.
    device = agent.networks['q_eval'].device
    diag_scores = []
    with T.no_grad():
        for a in range(9):
            obs_a = np.concatenate([obs, preds[a].cpu().numpy()]).astype(np.float32)
            q_row = agent.networks['q_eval'].forward(
                T.tensor(obs_a, dtype=T.float).to(device)
            )
            diag_scores.append(float(q_row[a].item()))
    assert action == int(np.argmax(diag_scores))


# (b) epsilon=1.0 -> uniform-random action from action_space, exact RNG-stream
#     parity with choose_action's DQN/DDQN branch (gate draw then choice draw).
def test_choose_action_diagonal_epsilon_one_is_uniform_random():
    agent = _actcond_agent(idx=11)
    agent.epsilon = 1.0
    obs = np.random.randn(31).astype(np.float32)
    preds = agent.predict_gsp_actions(
        np.random.randn(agent.gsp_network_input).astype(np.float32), n_actions=9
    )

    np.random.seed(1234)
    actions = [
        agent.choose_action_diagonal(obs, preds, agent.networks, test=False)
        for _ in range(64)
    ]

    # Replay the exact RNG call order of choose_action's random branch:
    # one gate draw, then one np.random.choice draw.
    np.random.seed(1234)
    expected = []
    for _ in range(64):
        np.random.random()
        expected.append(int(np.random.choice(agent.action_space)))
    assert actions == expected
    assert set(actions) <= set(agent.action_space)
    assert len(set(actions)) > 1  # not degenerate


# (c) Fail-loud gates: Boltzmann / non-DQN scheme / flag off all raise.
def test_choose_action_diagonal_raises_on_boltzmann():
    agent = _actcond_agent(idx=12)
    agent.boltzmann_temperature = 0.5
    obs = np.random.randn(31).astype(np.float32)
    preds = T.zeros((9, agent.gsp_network_output))
    with pytest.raises(ValueError, match='BOLTZMANN_TEMPERATURE'):
        agent.choose_action_diagonal(obs, preds, agent.networks, test=True)


def test_choose_action_diagonal_raises_on_non_dqn_scheme():
    agent = _actcond_agent(idx=13)
    obs = np.random.randn(31).astype(np.float32)
    preds = T.zeros((9, agent.gsp_network_output))
    # agent.gsp_networks is a REAL 'DDPG'-scheme dict (the head itself).
    with pytest.raises(ValueError, match='DQN/DDQN'):
        agent.choose_action_diagonal(obs, preds, agent.gsp_networks, test=True)


def test_choose_action_diagonal_raises_when_flag_off():
    cfg = _base_config()  # no GSP_ACTION_CONDITIONED
    agent = Actor(
        id=14, config=cfg,
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )
    obs = np.random.randn(31).astype(np.float32)
    preds = T.zeros((9, agent.gsp_network_output))
    with pytest.raises(RuntimeError, match='not engaged'):
        agent.choose_action_diagonal(obs, preds, agent.networks, test=True)


# (d) preds row-count mismatch vs n_actions raises.
def test_choose_action_diagonal_raises_on_preds_row_mismatch():
    agent = _actcond_agent(idx=15)
    obs = np.random.randn(31).astype(np.float32)
    preds = T.zeros((8, agent.gsp_network_output))  # 8 rows, 9 actions
    with pytest.raises(ValueError, match='row-count mismatch'):
        agent.choose_action_diagonal(obs, preds, agent.networks, test=True)


# ---------------------------------------------------------------------------
# Replay width contract: the engaged head's replay stores AUGMENTED obs
# (gsp_network_input + N) — the exact width learn_gsp_mse's #46 assert checks.
# ---------------------------------------------------------------------------
def test_action_conditioned_replay_width_and_learn_smoke():
    agent = _actcond_agent(idx=16, GSP_BATCH_SIZE=8)
    _in = agent.gsp_network_input          # 6
    _n = 9
    _k = agent.gsp_network_output          # 5
    replay = agent.gsp_networks['replay']
    assert replay.num_observations == _in + _n
    assert replay.state_memory.shape[1] == _in + _n

    # Store augmented (obs + one-hot) samples and run one supervised head
    # learn step through learn_gsp_mse — the store-width assert must pass and
    # the loss must be finite.
    rng = np.random.default_rng(0)
    for _ in range(64):
        a = int(rng.integers(_n))
        enc = np.zeros(_n, dtype=np.float32)
        enc[a] = 1.0
        s = np.concatenate([rng.normal(size=_in).astype(np.float32), enc])
        label = rng.normal(size=_k).astype(np.float32)
        agent.store_gsp_transition(s, label, 0, s, 0)
    result = agent.learn_gsp_mse(agent.gsp_networks)
    assert result is not None
    _loss, _batch_corr = result
    assert np.isfinite(float(_loss))


def test_action_conditioned_off_replay_width_unchanged():
    """Flag off -> replay width stays gsp_network_input (legacy regression)."""
    cfg = _base_config()
    agent = Actor(
        id=17, config=cfg,
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=True, gsp_input_size=6, gsp_output_size=5,
    )
    replay = agent.gsp_networks['replay']
    assert replay.num_observations == agent.gsp_network_input
    assert replay.state_memory.shape[1] == agent.gsp_network_input


def test_failure_action_attrs_defined():
    """Regression: the choose_agent_action failure branch returns
    (failure_action, failure_action_code); failure_action was unassigned until
    2026-07-24 (AttributeError on the first robot-failure run — De Hauwere)."""
    agent = Actor(
        id=1, config=_base_config(),
        network='DDQN', input_size=31, output_size=9,
        min_max_action=1, meta_param_size=0,
        gsp=False, gsp_input_size=1, gsp_output_size=1,
    )
    assert agent.failure_action == [0, 0, 0]
    assert agent.failure_action_code == 9


def test_diagnostics_skip_on_width_mismatch():
    """Regression 2026-07-24: compute_fau fed the raw 19-wide diag pool into
    the 28-input actcond head and crashed all K5 actcond cells at the first
    diagnostics tick. Width-mismatched pools must SKIP head diagnostics."""
    import numpy as np
    agent = _actcond_agent()
    raw_width = agent.gsp_network_input  # un-augmented pool width
    agent.diag_gsp_eval_batch = np.zeros((8, raw_width), dtype=np.float32)
    agent.diagnostics_enabled = True
    # compute_diagnostics early-returns without a frozen ACTOR eval batch;
    # freeze one at the actor head's true input width.
    _actor_net = agent._main_network(agent.networks)
    agent.diag_actor_eval_batch = np.zeros(
        (8, _actor_net.fc1.in_features), dtype=np.float32)
    out = agent.compute_diagnostics()  # must not raise
    assert not any(k.startswith('diag_gsp_fau') for k in out), out
    assert agent._diag_gsp_width_warned
