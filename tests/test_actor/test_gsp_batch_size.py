import numpy as np
import pytest
import torch

from gsp_rl.src.actors.actor import Actor

GSP_IN = 6
SEQ = 5


def _config(batch, gsp_batch):
    return {
        "GAMMA": 0.99, "TAU": 0.005, "ALPHA": 0.001, "BETA": 0.002, "LR": 0.001,
        "EPSILON": 0.0, "EPS_MIN": 0.0, "EPS_DEC": 0.0,
        "BATCH_SIZE": batch, "MEM_SIZE": 2000, "REPLACE_TARGET_COUNTER": 10,
        "NOISE": 0.0, "UPDATE_ACTOR_ITER": 1, "WARMUP": 0,
        "GSP_LEARNING_FREQUENCY": 1, "GSP_BATCH_SIZE": gsp_batch,
    }


def _actor(batch, gsp_batch, kind):
    return Actor(
        id=1, config=_config(batch, gsp_batch), network="DDPG",
        input_size=8, output_size=4, min_max_action=1, meta_param_size=1,
        gsp=True, recurrent_gsp=(kind == "recurrent"), attention=(kind == "attention"),
        gsp_input_size=GSP_IN, gsp_output_size=1, gsp_sequence_length=SEQ,
    )


def _fill(actor, kind, n=400):
    rng = np.random.default_rng(0)
    for _ in range(n):
        s = rng.uniform(-1, 1, size=GSP_IN).astype(np.float32)
        label = np.float32(rng.uniform(-1, 1))
        actor.store_gsp_transition(s, label, 0.0, s, False)


def _spy(replay):
    sizes = []
    original = replay.sample_buffer

    def wrapped(batch_size, *a, **k):
        sizes.append(batch_size)
        return original(batch_size, *a, **k)

    replay.sample_buffer = wrapped
    return sizes


def _snapshot(actor, kind):
    net = actor.gsp_networks["attention" if kind == "attention" else "actor"]
    return [p.detach().clone() for p in net.parameters()]


def _changed(before, actor, kind):
    net = actor.gsp_networks["attention" if kind == "attention" else "actor"]
    return any(not torch.equal(b, p) for b, p in zip(before, net.parameters()))


@pytest.mark.parametrize("kind", ["ddpg", "recurrent", "attention"])
@pytest.mark.parametrize("batch,gsp_batch", [(64, 32), (64, 128), (64, 64)])
def test_head_step_samples_gsp_batch_size(kind, batch, gsp_batch):
    actor = _actor(batch, gsp_batch, kind)
    _fill(actor, kind)
    sizes = _spy(actor.gsp_networks["replay"])
    before = _snapshot(actor, kind)
    actor.learn_gsp()
    assert sizes == [gsp_batch]
    assert _changed(before, actor, kind)


def test_actor_sampling_still_uses_batch_size():
    actor = _actor(64, 32, "ddpg")
    rng = np.random.default_rng(1)
    for _ in range(200):
        s = rng.random(actor.network_input_size).astype(np.float32)
        a = actor.choose_action(s, actor.networks, test=True)
        actor.store_transition(s, a, 0.0, s, False, actor.networks)
    sizes = _spy(actor.networks["replay"])
    actor.learn()
    assert sizes[0] == 64


def test_gsp_batch_smaller_than_actor_batch_with_minimal_buffer():
    actor = _actor(64, 32, "ddpg")
    _fill(actor, "ddpg", n=32)
    sizes = _spy(actor.gsp_networks["replay"])
    actor.learn_gsp()
    assert sizes == [32]
