"""N_STEP returns for the plain Double DQN path."""
import numpy as np
import pytest
import torch as T

from gsp_rl.src.actors.actor import Actor
from gsp_rl.src.buffers.replay import ReplayBuffer

GAMMA = 0.9
OBS = 2


def cfg(**kw):
    c = {
        "GAMMA": GAMMA, "TAU": 0.005, "ALPHA": 0.001, "BETA": 0.002, "LR": 1e-3,
        "EPSILON": 0.0, "EPS_MIN": 0.0, "EPS_DEC": 0.0, "BATCH_SIZE": 4,
        "MEM_SIZE": 64, "REPLACE_TARGET_COUNTER": 100, "NOISE": 0.0,
        "UPDATE_ACTOR_ITER": 2, "WARMUP": 0, "GSP_LEARNING_FREQUENCY": 1,
        "GSP_BATCH_SIZE": 4,
    }
    c.update(kw)
    return c


def make_actor(network="DDQN", **kw):
    return Actor(id=0, config=cfg(**kw), network=network, input_size=OBS,
                 output_size=3, min_max_action=1, meta_param_size=1)


def st(t):
    return np.array([t, 10 * t], dtype=np.float32)


def feed(buf, agent, rewards, dones=None, start=0, a_off=0):
    for k, r in enumerate(rewards):
        t = start + k
        d = bool(dones[k]) if dones is not None else False
        buf.store_transition(st(t), (t + a_off) % 3, r, st(t + 1), d, agent=agent, step=t)


def rows(buf):
    n = buf.mem_ctr
    return (buf.state_memory[:n].copy(), buf.action_memory[:n].copy(),
            buf.reward_memory[:n].copy(), buf.new_state_memory[:n].copy(),
            buf.terminal_memory[:n].copy())


def nbuf(n=3):
    return ReplayBuffer(64, OBS, 1, 'Discrete', nstep=n, gamma=GAMMA)


def test_n1_stores_exactly_old_rows():
    old = ReplayBuffer(64, OBS, 1, 'Discrete')
    new = ReplayBuffer(64, OBS, 1, 'Discrete', nstep=1, gamma=GAMMA)
    rs = [1.0, -2.0, 0.5, 3.0]
    ds = [0, 0, 0, 1]
    for t, (r, d) in enumerate(zip(rs, ds)):
        old.store_transition(st(t), t % 3, r, st(t + 1), bool(d))
        new.store_transition(st(t), t % 3, r, st(t + 1), bool(d), agent=t % 2)
    for a, b in zip(rows(old), rows(new)):
        assert np.array_equal(a, b)
    assert not hasattr(new, 'discount_memory')


def test_n1_actor_same_rng_and_target():
    np.random.seed(0)
    a1 = make_actor()
    a2 = make_actor(N_STEP=1)
    for t in range(10):
        a1.store_agent_transition(st(t), t % 3, float(t), st(t + 1), False)
        a2.store_agent_transition(st(t), t % 3, float(t), st(t + 1), False, agent=t % 4, step=t)
    np.random.seed(5)
    b1 = a1.networks['replay'].sample_buffer(4)
    np.random.seed(5)
    b2 = a2.networks['replay'].sample_buffer(4)
    for x, y in zip(b1, b2):
        assert np.array_equal(x, y)


def test_three_step_return_six_step_episode_with_tail():
    buf = nbuf(3)
    r = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    feed(buf, 0, r)
    assert buf.mem_ctr == 4
    buf.end_episode()
    assert buf.mem_ctr == 6
    g = GAMMA
    expected_R = [
        1 + 2 * g + 3 * g ** 2,
        2 + 3 * g + 4 * g ** 2,
        3 + 4 * g + 5 * g ** 2,
        4 + 5 * g + 6 * g ** 2,
        5 + 6 * g,
        6.0,
    ]
    expected_m = [3, 3, 3, 3, 2, 1]
    np.testing.assert_allclose(buf.reward_memory[:6], expected_R, rtol=1e-6)
    np.testing.assert_allclose(buf.discount_memory[:6], [g ** m for m in expected_m], rtol=1e-6)
    s, a, _, s_, d = rows(buf)
    assert [int(x[0]) for x in s] == [0, 1, 2, 3, 4, 5]
    assert [int(x[0]) for x in s_] == [3, 4, 5, 6, 6, 6]
    assert not d.any()


def test_terminal_inside_window_truncates_and_sets_done():
    buf = nbuf(3)
    feed(buf, 0, [1.0, 2.0, 4.0], dones=[0, 0, 1])
    assert buf.mem_ctr == 3
    g = GAMMA
    np.testing.assert_allclose(
        buf.reward_memory[:3], [1 + 2 * g + 4 * g ** 2, 2 + 4 * g, 4.0], rtol=1e-6)
    np.testing.assert_allclose(buf.discount_memory[:3], [g ** 3, g ** 2, g], rtol=1e-6)
    assert buf.terminal_memory[:3].all()
    assert all(int(x[0]) == 3 for x in buf.new_state_memory[:3])
    buf.end_episode()
    assert buf.mem_ctr == 3


def test_terminal_on_first_step_of_window():
    buf = nbuf(3)
    feed(buf, 0, [1.0, 2.0, 3.0, 4.0], dones=[0, 0, 0, 1])
    g = GAMMA
    assert buf.mem_ctr == 4
    np.testing.assert_allclose(buf.reward_memory[3], 4.0)
    assert buf.terminal_memory[1:4].all()
    assert not buf.terminal_memory[0]
    np.testing.assert_allclose(buf.reward_memory[0], 1 + 2 * g + 3 * g ** 2, rtol=1e-6)


def test_interleaved_agents_never_mix():
    buf = nbuf(2)
    for t in range(4):
        for ag in range(2):
            rew = 100.0 * ag + t
            buf.store_transition(st(t + 1000 * ag), ag, rew, st(t + 1 + 1000 * ag), False, agent=ag, step=t)
    buf.end_episode()
    n = buf.mem_ctr
    assert n == 8
    for i in range(n):
        s0 = buf.state_memory[i][0]
        ag = int(s0 >= 1000)
        t = int(s0 - 1000 * ag)
        base = 100.0 * ag
        last = i >= 6 or None
        nxt = buf.new_state_memory[i][0]
        assert int(nxt >= 1000) == ag
        m = int(round(np.log(buf.discount_memory[i]) / np.log(GAMMA)))
        want = sum(GAMMA ** k * (base + t + k) for k in range(m))
        np.testing.assert_allclose(buf.reward_memory[i], want, rtol=1e-5)
        assert int(nxt - 1000 * ag) == t + m


def test_window_never_crosses_flush():
    buf = nbuf(3)
    feed(buf, 0, [1.0, 1.0], start=0)
    buf.end_episode()
    before = buf.mem_ctr
    assert before == 2
    feed(buf, 0, [10.0, 10.0, 10.0], start=100)
    assert buf.mem_ctr == before + 1
    np.testing.assert_allclose(
        buf.reward_memory[before], 10 * (1 + GAMMA + GAMMA ** 2), rtol=1e-6)
    assert int(buf.state_memory[before][0]) == 100
    buf.end_episode()
    assert buf.mem_ctr == 5
    assert all(int(buf.state_memory[i][0]) >= 100 for i in range(before, 5))


def test_flush_after_done_writes_nothing():
    buf = nbuf(3)
    feed(buf, 0, [1.0, 2.0], dones=[0, 1])
    c = buf.mem_ctr
    buf.end_episode()
    assert buf.mem_ctr == c


def test_learn_uses_gamma_m_and_raw_R_scaled_once():
    a = make_actor(N_STEP=3, REWARD_SCALE=0.5, Q_TARGET_CLIP=1000.0)
    for ep in range(3):
        for t in range(6):
            a.store_agent_transition(st(t), t % 3, float(t + 1), st(t + 1), False, agent=0, step=t)
        a.end_episode()
    seen = {}
    orig = a._q_target

    def spy(rewards, bootstrap, discount=None):
        seen['r'], seen['d'] = rewards.clone(), discount.clone()
        out = orig(rewards, bootstrap, discount)
        seen['out'] = out.clone()
        seen['boot'] = bootstrap.clone()
        return out

    a._q_target = spy
    a.learn()
    buf = a.networks['replay']
    idx = buf.last_indices
    np.testing.assert_allclose(seen['r'].cpu().numpy(), buf.reward_memory[idx], rtol=1e-6)
    np.testing.assert_allclose(seen['d'].cpu().numpy(), buf.discount_memory[idx], rtol=1e-6)
    want = 0.5 * seen['r'] + seen['d'] * seen['boot']
    np.testing.assert_allclose(seen['out'].detach().cpu().numpy(), want.detach().cpu().numpy(), rtol=1e-5)
    allowed = np.array([GAMMA ** m for m in (1, 2, 3)])
    got = seen['d'].cpu().numpy()
    assert all(np.isclose(allowed, x, rtol=1e-5).any() for x in got)


def test_q_target_default_discount_unchanged():
    a = make_actor(REWARD_SCALE=0.5)
    r = T.tensor([1.0, 2.0])
    b = T.tensor([3.0, 4.0])
    assert T.equal(a._q_target(r, b), 0.5 * r + GAMMA * b)
    d = T.tensor([0.5, 0.25])
    assert T.equal(a._q_target(r, b, d), 0.5 * r + d * b)


@pytest.mark.parametrize("bad", [0, -1, 2.0, "3", True])
def test_invalid_n_step_raises(bad):
    with pytest.raises(ValueError):
        make_actor(N_STEP=bad)


@pytest.mark.parametrize("scheme", ["DQN", "DDPG", "TD3"])
def test_n_step_with_other_scheme_raises(scheme):
    with pytest.raises(ValueError):
        make_actor(network=scheme, N_STEP=3)


def test_n_step_with_e2e_or_sf_raises():
    with pytest.raises(ValueError):
        make_actor(N_STEP=3, GSP_SF_ENABLED=True, GSP_SF_PHI_DIM=2)


def test_none_and_one_are_off_and_engaged_attr():
    assert make_actor(N_STEP=None).n_step == 1
    assert make_actor().n_step == 1
    assert make_actor(N_STEP=4).n_step == 4
    assert not hasattr(make_actor(N_STEP=None).networks['replay'], 'discount_memory')


def test_store_without_agent_raises_when_engaged():
    a = make_actor(N_STEP=3)
    with pytest.raises(ValueError):
        a.store_agent_transition(st(0), 0, 1.0, st(1), False)
    with pytest.raises(ValueError):
        a.store_agent_transition(st(0), 0, 1.0, st(1), False, agent=0)


def test_missing_step_or_agent_raises_at_buffer():
    buf = nbuf(3)
    with pytest.raises(ValueError):
        buf.store_transition(st(0), 0, 1.0, st(1), False, agent=0)
    with pytest.raises(ValueError):
        buf.store_transition(st(0), 0, 1.0, st(1), False, step=0)


def test_skipped_store_flushes_window_not_done_and_starts_new():
    buf = nbuf(3)
    g = GAMMA
    for t in (0, 1):
        buf.store_transition(st(t), 0, float(t + 1), st(t + 1), False, agent=0, step=t)
    buf.store_transition(st(5), 0, 10.0, st(6), False, agent=0, step=5)
    assert buf.mem_ctr == 2
    np.testing.assert_allclose(buf.reward_memory[:2], [1 + 2 * g, 2.0], rtol=1e-6)
    np.testing.assert_allclose(buf.discount_memory[:2], [g ** 2, g], rtol=1e-6)
    assert [int(x[0]) for x in buf.new_state_memory[:2]] == [2, 2]
    assert not buf.terminal_memory[:2].any()
    buf.end_episode()
    assert buf.mem_ctr == 3
    np.testing.assert_allclose(buf.reward_memory[2], 10.0)
    assert int(buf.state_memory[2][0]) == 5


def test_gap_in_one_agent_leaves_other_agent_window_intact():
    buf = nbuf(3)
    for t in range(2):
        for ag in range(2):
            buf.store_transition(st(t + 100 * ag), 0, 1.0, st(t + 1 + 100 * ag), False, agent=ag, step=t)
    buf.store_transition(st(2), 0, 1.0, st(3), False, agent=0, step=2)
    buf.store_transition(st(104), 0, 1.0, st(105), False, agent=1, step=4)
    assert buf.mem_ctr == 1 + 2
    assert len(buf._windows[0]) == 2


def test_missed_flush_raises_runtime_error_naming_end_episode():
    buf = nbuf(3)
    feed(buf, 0, [1.0, 1.0])
    with pytest.raises(RuntimeError, match="end_episode"):
        buf.store_transition(st(0), 0, 1.0, st(1), False, agent=0, step=0)
    buf2 = nbuf(3)
    feed(buf2, 0, [1.0, 1.0])
    buf2.end_episode()
    feed(buf2, 0, [1.0, 1.0])


def test_missed_flush_raises_through_actor():
    a = make_actor(N_STEP=3)
    for t in range(2):
        a.store_agent_transition(st(t), 0, 1.0, st(t + 1), False, agent=0, step=t)
    with pytest.raises(RuntimeError, match="end_episode"):
        a.store_agent_transition(st(0), 0, 1.0, st(1), False, agent=0, step=0)


class _StubBuffer:
    def __init__(self):
        self.calls = []

    def store_transition(self, s, a, r, s_, d, gsp_obs=None, gsp_label=None):
        self.calls.append((a, r, d, gsp_obs, gsp_label))


def test_agent_and_step_only_forwarded_to_nstep_buffer():
    a = make_actor(N_STEP=3)
    stub = _StubBuffer()
    a.store_transition(st(0), 1, 2.0, st(1), False, {'replay': stub})
    assert stub.calls == [(1, 2.0, False, None, None)]
    a.store_transition(st(0), 1, 2.0, st(1), False, {'replay': stub}, agent=2, step=7)
    assert len(stub.calls) == 2


def test_q_target_clip_binds_on_nstep_target():
    a = make_actor(N_STEP=3, REWARD_SCALE=1.0, Q_TARGET_CLIP=5.0)
    r = T.tensor([100.0, -100.0, 1.0])
    boot = T.tensor([0.0, 0.0, 1.0])
    d = T.tensor([GAMMA ** 3] * 3)
    out = a._q_target(r, boot, d)
    assert out.tolist() == pytest.approx([5.0, -5.0, 1.0 + GAMMA ** 3])


def test_q_target_clip_in_learn_step():
    a = make_actor(N_STEP=3, REWARD_SCALE=1.0, Q_TARGET_CLIP=5.0)
    for t in range(8):
        a.store_agent_transition(st(t), t % 3, 1000.0, st(t + 1), False, agent=0, step=t)
    a.end_episode()
    seen = {}
    orig = a._q_target

    def spy(r, b, d=None):
        out = orig(r, b, d)
        seen['out'] = out.detach().cpu()
        return out

    a._q_target = spy
    a.learn()
    assert seen['out'].abs().max().item() <= 5.0 + 1e-6
    assert (seen['out'] == 5.0).all()


def test_e2e_blocker_raises():
    with pytest.raises(ValueError, match="GSP_E2E_ENABLED"):
        make_actor(N_STEP=3, GSP_E2E_ENABLED=True)


def test_jepa_couple_blocker_raises():
    with pytest.raises(ValueError, match="GSP_JEPA_COUPLE_VALUE"):
        make_actor(N_STEP=3, GSP_JEPA_COUPLE_VALUE=True)


def test_done_row_masks_bootstrap_in_learn():
    a = make_actor(N_STEP=3)
    for t in range(3):
        a.store_agent_transition(st(t), 0, 1.0, st(t + 1), t == 2, agent=0, step=t)
    for t in range(3):
        a.store_agent_transition(st(t), 0, 1.0, st(t + 1), t == 2, agent=0, step=t)
    seen = {}
    orig = a._q_target

    def spy(r, b, d=None):
        seen['b'] = b.detach().cpu()
        return orig(r, b, d)

    a._q_target = spy
    a.networks['replay'].mem_ctr = 6
    a.batch_size = 6
    a.learn()
    assert (seen['b'] == 0).all()
