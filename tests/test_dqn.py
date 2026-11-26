"""DQN's pieces on fixed weights and data, against the lab's own TypeScript (tests/fixtures/dqn.json).

The fixture: 300 real transitions of the lab's environment under random actions (9 of them falls), an online and a target
network with fixed weights, and for the double and the plain target rule one real replay update of the lab's trainer: the
indices it sampled, the loss and the gradient of the Huber loss over the batch (a sum over the batch in the lab)."""
import numpy as np
import pytest
import torch

from nbcode import fixture, flat_grad, load_flat, load_namespace

NB = "dqn_cartpole.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("dqn.json")


def nets(ns, fx):
    H = ns["Hyper"]
    q, qt = ns["q_network"](H), ns["q_network"](H)
    load_flat(q, fx["qParams"])
    load_flat(qt, fx["qtParams"])
    return q, qt


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def test_the_lab_defaults_are_the_notebooks(ns):
    H = ns["Hyper"]
    assert (H.steps, H.levels, H.hidden, H.layers, H.lr, H.gamma, H.batch, H.warmup) == (30000, 5, 64, 2, 5e-4, 0.99, 64, 1000)
    assert (H.epsStart, H.epsEnd, H.epsDecay, H.targetEvery, H.double, H.huber, H.evalEvery) == (1.0, 0.05, 0.3, 500, True, 1.0, 2500)


def test_the_q_network_has_the_labs_shape(ns, fx):
    q = ns["q_network"](ns["Hyper"])
    assert [m.in_features for m in q if hasattr(m, "in_features")] + [5] == fx["sizes"][:-1] + [5]
    assert sum(p.numel() for p in q.parameters()) == len(fx["qParams"])


@pytest.mark.parametrize("which", [0, 1], ids=["double", "plain"])
def test_td_targets_huber_loss_and_gradient(ns, fx, which, capsys):
    case = fx["cases"][which]
    assert case["double"] == (which == 0)
    q, qt = nets(ns, fx)
    T = fx["transitions"]
    idx = case["idx"]
    obs = torch.as_tensor(np.array([T[i]["obs"] for i in idx]), dtype=torch.float64)
    nxt = torch.as_tensor(np.array([T[i]["next"] for i in idx]), dtype=torch.float64)
    act = torch.as_tensor([T[i]["a"] for i in idx], dtype=torch.int64)
    rew = torch.as_tensor([T[i]["r"] for i in idx], dtype=torch.float64)
    done = torch.as_tensor([T[i]["done"] for i in idx], dtype=torch.float64)
    target = ns["td_targets"](q, qt, rew, nxt, done, case["gamma"], case["double"])
    q_taken = q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
    err = (q_taken - target).detach().abs()
    assert (err > case["huber"]).any() and (err <= case["huber"]).any(), "the batch must use both zones of the Huber loss"
    assert done.sum() >= 1, "the batch must contain a fall"
    loss = ns["huber_loss"](q_taken, target, case["huber"])
    q.zero_grad()
    loss.backward()
    grad = flat_grad(q) * len(idx)
    with capsys.disabled():
        print(f"\n  parity DQN ({'double' if case['double'] else 'plain'}): {int((err > case['huber']).sum())} of {len(idx)} errors in the linear zone, "
              f"|loss| diff {abs(loss.item() - case['loss']):.2e}, gradient diff {rel(grad, case['grad']):.2e}")
    assert loss.item() == pytest.approx(case["loss"], rel=1e-10)
    assert rel(grad, case["grad"]) < 1e-9


def test_double_and_plain_targets_differ_on_this_batch(ns, fx):
    q, qt = nets(ns, fx)
    T = fx["transitions"]
    nxt = torch.as_tensor(np.array([t["next"] for t in T]), dtype=torch.float64)
    rew = torch.as_tensor([t["r"] for t in T], dtype=torch.float64)
    done = torch.as_tensor([t["done"] for t in T], dtype=torch.float64)
    a = ns["td_targets"](q, qt, rew, nxt, done, 0.99, True)
    b = ns["td_targets"](q, qt, rew, nxt, done, 0.99, False)
    assert (a <= b + 1e-12).all() and (a < b - 1e-6).any()      # the double target never exceeds the plain one: the max is not taken over the target's own noise


def test_a_real_end_does_not_bootstrap(ns, fx):
    q, qt = nets(ns, fx)
    nxt = torch.zeros(1, 5, dtype=torch.float64)
    t = ns["td_targets"](q, qt, torch.tensor([-5.0], dtype=torch.float64), nxt, torch.tensor([1.0], dtype=torch.float64), 0.99, True)
    assert t.item() == -5.0


def test_epsilon_schedule(ns, fx):
    H = ns["Hyper"]
    for row in fx["epsilon"]:
        H2 = type("H", (), dict(vars(H)))
        H2.steps = row["steps"]
        assert ns["epsilon"](row["envSteps"], H2) == pytest.approx(row["epsilon"], abs=1e-12)


def test_the_replay_buffer_keeps_what_it_is_given(ns):
    r = ns["Replay"](10, 5)
    for i in range(12):
        r.push(np.full(5, i), i % 5, float(i), np.full(5, i + 1), float(i == 11))
    assert r.size == 10 and r.head == 2            # the oldest two were overwritten
    obs, act, rew, nxt, done = r.sample(64, np.random.default_rng(0))
    assert set(rew.numpy().astype(int)) <= set(range(2, 12))
