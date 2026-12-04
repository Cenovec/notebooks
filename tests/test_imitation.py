"""Behavior cloning's and DAgger's pieces against the lab's own TypeScript (tests/fixtures/imitation.json).

The fixture: the expert's model and gain (the continuous and discretized linearization and the Riccati solution of the lab's
plant, and its labels on 300 fixed states, 188 of them beyond the force limit); three expert episodes of the lab's trainer
with their start states; one minibatch of behavior cloning on fixed network weights (its inputs, labels, outputs, loss and
the gradient handed to Adam, a sum over the batch in the lab); and three DAgger mixture episodes (rounds 1, 2 and 4) of
the lab's trainer on a fixed network: the start state, the uniform draws that decided who acted at each step, the actions
executed, and the observations and labels it added to its data."""
import numpy as np
import pytest
import torch

from nbcode import fixture, flat_grad, load_flat, load_namespace

NB = "imitation_cartpole.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("imitation.json")


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


@pytest.fixture(scope="module")
def env(ns):
    return ns["CartPoleEnv"]()


@pytest.fixture(scope="module")
def expert(ns, env):
    return ns["Expert"](env)


def test_the_lab_defaults_are_the_notebooks(ns, fx):
    for cls, lab in ((ns["Hyper"], fx["bc"]["hyper"]), (ns["DaggerHyper"], fx["dagger"]["hyper"])):
        for key, value in lab.items():
            assert getattr(cls, key) == value, key
    # DAgger's own fields in the lab's defaults are the ones the notebook's second class overrides
    assert (ns["DaggerHyper"].demos, ns["DaggerHyper"].iterations, ns["DaggerHyper"].episodesPerIteration, ns["DaggerHyper"].epochs) == (3, 6, 2, 15)
    assert (ns["Hyper"].iterations, ns["Hyper"].episodesPerIteration, ns["Hyper"].demos, ns["Hyper"].epochs) == (0, 0, 10, 30)


def test_the_network_has_the_labs_shape(ns, fx):
    net = ns["mlp"]([5, 64, 64, 1])
    assert sum(p.numel() for p in net.parameters()) == len(fx["bc"]["netParams"])
    assert [m.in_features for m in net if hasattr(m, "in_features")] + [1] == fx["bc"]["sizes"][:-1] + [1]


def test_the_experts_model_and_gain_are_the_labs(ns, fx, env, capsys):
    E = fx["expert"]
    assert (env.Ts, env.q.tolist(), env.r, env.force_limit) == (E["Ts"], E["q"], E["r"][0], E["uMax"][0])
    Ac, Bc = ns["linearize"](env)
    Ad, Bd = ns["zero_order_hold"](Ac, Bc, env.Ts)
    K = ns["dare_gain"](Ad, Bd, np.diag(env.q), np.array([[env.r]]))
    diffs = dict(Ac=rel(Ac, E["Ac"]), Bc=rel(Bc, E["Bc"]), Ad=rel(Ad, E["A"]), Bd=rel(Bd, E["B"]), K=rel(K, E["K"]))
    with capsys.disabled():
        print("\n  parity expert model: " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()) + f" (K = {np.round(K[0], 3).tolist()})")
    assert diffs["Ac"] < 1e-9 and diffs["Bc"] < 1e-9 and diffs["Ad"] < 1e-12 and diffs["Bd"] < 1e-12 and diffs["K"] < 1e-9


def test_the_riccati_solution_is_a_solution(ns, env):
    # the gain stabilizes the discrete model and the fixed point satisfies the equation (an independent check of the iteration)
    Ac, Bc = ns["linearize"](env)
    A, B = ns["zero_order_hold"](Ac, Bc, env.Ts)
    Q, R = np.diag(env.q), np.array([[env.r]])
    K = ns["dare_gain"](A, B, Q, R)
    assert np.max(np.abs(np.linalg.eigvals(A - B @ K))) < 1
    assert np.max(np.abs(np.linalg.eigvals(A))) > 1                # the open loop is unstable: the pole falls
    P = Q.copy()
    for _ in range(5000):
        P = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    assert np.max(np.abs(K - np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A))) < 1e-8


def test_the_experts_labels_on_fixed_states(fx, expert, capsys):
    x = np.array([row["x"] for row in fx["labels"]])
    lab = np.array([row["a"] for row in fx["labels"]])
    ours = np.array([expert.act(xi)[0] for xi in x])
    saturated = int((np.abs(lab) >= 1).sum())
    with capsys.disabled():
        print(f"\n  parity expert labels: {len(lab)} states, {saturated} at the limit; max |label| diff {np.max(np.abs(ours - lab)):.2e}")
    assert 0 < saturated < len(lab), "the fixture must exercise both the linear law and the limit"
    assert np.max(np.abs(ours - lab)) < 1e-9


def test_the_expert_holds_the_pole_for_the_whole_episode(ns, expert):
    assert ns["evaluate_expert"](expert) == pytest.approx(-0.07, abs=0.005)       # the lab's LQR reference


def split_episodes(ns, expert, starts):
    """The lab's recorded demonstrations replayed: one expert episode from each start."""
    env = ns["CartPoleEnv"]()
    return [ns["record_episode"](env, expert, None, 1.0, 0.0, lambda: 0.0, start=np.array(s)) for s in starts]


def test_demonstrations_replay_the_labs(ns, fx, expert, capsys):
    demos = fx["bc"]["demos"]
    episodes = split_episodes(ns, expert, demos["starts"])
    obs = np.array([o for ep in episodes for o, _ in ep])
    lab = np.array([a for ep in episodes for _, a in ep])
    assert len(obs) == len(demos["obs"]) == len(demos["act"])
    d_obs, d_lab = np.max(np.abs(obs - np.array(demos["obs"]))), np.max(np.abs(lab - np.array(demos["act"])))
    with capsys.disabled():
        print(f"\n  parity demonstrations: {len(episodes)} episodes, {len(obs)} labels; max |observation| diff {d_obs:.2e}, |label| diff {d_lab:.2e}")
    assert d_obs < 1e-9 and d_lab < 1e-9


def test_cloning_loss_and_gradient(ns, fx, capsys):
    net = load_flat(ns["mlp"]([5, 64, 64, 1]), fx["bc"]["netParams"])
    M = fx["bc"]["minibatch"]
    B = len(M["rows"])
    obs = torch.as_tensor(np.array(M["obs"]).reshape(B, 5), dtype=torch.float64)
    target = torch.as_tensor(M["labels"], dtype=torch.float64).reshape(B, 1)
    # the labels the fixture reports for these rows are the recorded demonstrations' labels
    assert np.array(fx["bc"]["demos"]["act"])[M["rows"]].reshape(-1) == pytest.approx(M["labels"], abs=0)
    assert rel(net(obs).detach().numpy().reshape(-1), M["out"]) < 1e-9
    net.zero_grad()
    loss = ns["bc_loss"](net, obs, target)
    loss.backward()
    g = flat_grad(net) * B                   # the lab's gradient is the sum over the batch, torch's the mean
    with capsys.disabled():
        print(f"\n  parity cloning loss (batch {B}): |loss| diff {abs(loss.item() - M['loss']):.2e}, gradient diff {rel(g, M['grad']):.2e}")
    assert M["scale"] == pytest.approx(1 / B)
    assert loss.item() == pytest.approx(M["loss"], rel=1e-10)
    assert rel(g, M["grad"]) < 1e-9


def dagger_net(ns, fx):
    return load_flat(ns["mlp"]([5, 64, 64, 1]), fx["dagger"]["netParams"])


@pytest.mark.parametrize("which", [0, 1, 2], ids=["round 1", "round 2", "round 4"])
def test_dagger_mixture_episodes_replay_the_labs(ns, fx, expert, which, capsys):
    ep = fx["dagger"]["episodes"][which]
    net = dagger_net(ns, fx)
    env = ns["CartPoleEnv"]()
    executed = []
    step = env.step
    env.step = lambda a: (executed.append(np.array(a, dtype=float).reshape(-1)), step(a))[1]
    draws = iter(ep["draws"])
    data = ns["record_episode"](env, expert, ns["clone_policy"](net), ep["beta"], 0.0, lambda: next(draws), start=np.array(ep["start"]))
    with pytest.raises(StopIteration):
        next(draws)                           # the episode used every draw the lab made: one per step
    obs, lab = np.array([o for o, _ in data]), np.array([a for _, a in data])
    d_obs, d_lab, d_act = (np.max(np.abs(obs - np.array(ep["obs"]))), np.max(np.abs(lab - np.array(ep["labels"]))),
                           np.max(np.abs(np.array(executed) - np.array(ep["executed"]))))
    by_expert = np.array(ep["draws"]) < ep["beta"]
    with capsys.disabled():
        print(f"\n  parity DAgger {['round 1', 'round 2', 'round 4'][which]} (beta {ep['beta']}): {len(obs)} steps, the expert acts on {int(by_expert.sum())}; "
              f"max |observation| diff {d_obs:.2e}, |label| diff {d_lab:.2e}, |executed action| diff {d_act:.2e}")
    assert len(obs) == len(ep["obs"]) == len(ep["draws"])
    assert 0 < by_expert.sum() < len(by_expert) or ep["round"] == 4       # round 4: the expert may act on none of a short episode
    assert d_obs < 1e-9 and d_lab < 1e-9 and d_act < 1e-9


def test_the_mixing_schedule(ns, fx):
    H = ns["DaggerHyper"]
    for row in fx["dagger"]["schedule"]:
        assert H.beta ** row["round"] == row["beta"]
    assert len(fx["dagger"]["schedule"]) == H.iterations


def test_the_label_is_the_experts_even_when_the_learner_acts(ns, expert):
    env = ns["CartPoleEnv"]()
    executed = []
    step = env.step
    env.step = lambda a: (executed.append(np.array(a, dtype=float).reshape(-1)), step(a))[1]
    start = np.array([0.1, 0.0, 0.1, 0.0])
    data = ns["record_episode"](env, expert, lambda obs: np.array([0.9]), 0.0, 0.0, lambda: 0.5, start=start)     # beta 0: the learner always acts
    assert np.allclose(np.array(executed), 0.9)
    replay = ns["CartPoleEnv"]()
    replay.reset(start)
    for (o, label), a in zip(data, executed):
        assert label == pytest.approx(expert.act(replay.x), abs=1e-12)           # labelled with the expert's action at the learner's state
        assert not np.allclose(label, a)
        replay.step(a)


def test_demonstration_noise_perturbs_the_action_and_never_the_label(ns, expert):
    start = np.array([0.1, 0.0, 0.1, 0.0])
    env = ns["CartPoleEnv"]()
    executed = []
    step = env.step
    env.step = lambda a: (executed.append(np.array(a, dtype=float).reshape(-1)), step(a))[1]
    data = ns["record_episode"](env, expert, None, 1.0, 0.3, lambda: 0.0, normal=lambda: 1.0, start=start)
    replay = ns["CartPoleEnv"]()
    replay.reset(start)
    for (o, label), a in zip(data, executed):
        assert label == pytest.approx(expert.act(replay.x), abs=1e-12)
        assert a == pytest.approx(label + 0.3, abs=1e-12)
        replay.step(a)


def test_dagger_keeps_every_label_it_has_collected(ns):
    H = ns["DaggerHyper"]
    small = type("H", (H,), dict(demos=1, iterations=2, episodesPerIteration=1, epochs=1))
    net, curve = ns["train_imitation"](small, 3, plot=False)
    rounds = curve["round_of"]
    assert list(np.unique(rounds)) == [0, 1, 2] and np.all(np.diff(rounds) >= 0)
    assert curve["labels"] == len(rounds) == len(curve["obs"])
    # behavior cloning from the same seed records the same demonstrations: DAgger's first rows are exactly those
    clone = type("H", (ns["Hyper"],), dict(demos=1, epochs=1))
    _, c0 = ns["train_imitation"](clone, 3, plot=False)
    n0 = int((rounds == 0).sum())
    assert n0 == len(c0["obs"]) and np.array_equal(curve["obs"][:n0], c0["obs"])


def test_dagger_runs_the_mixing_schedule(ns):
    betas, real = [], ns["record_episode"]
    ns["record_episode"] = lambda env, expert, learner, beta, *a, **k: (betas.append(beta), real(env, expert, learner, beta, *a, **k))[1]
    try:
        small = type("H", (ns["DaggerHyper"],), dict(demos=1, iterations=3, episodesPerIteration=2, epochs=1))
        ns["train_imitation"](small, 5, plot=False)
    finally:
        ns["record_episode"] = real
    assert betas == [1.0, 0.5, 0.5, 0.25, 0.25, 0.125, 0.125]        # the demonstration, then beta^i for the two episodes of round i
