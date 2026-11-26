"""PPO's pieces on fixed weights and data, against the lab's own TypeScript (tests/fixtures/ppo.json, adam.json).

The fixture is a real rollout of the lab's PPO trainer (4 environments, 128 samples each, episodes cut at 18 samples so that
falls and time-outs both occur) with the weights that collected it, what its GAE produced (advantages as the trainer
normalizes them, value targets), and the loss and gradients of one full-batch step of its clipped surrogate and critic."""
import numpy as np
import pytest
import torch

from nbcode import fixture, flat_grad, load_flat, load_namespace

NB = "ppo_cartpole.ipynb"
TOL = 1e-9          # float64 on both sides: agreement to rounding, a few ulp times the sums' lengths


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("ppo.json")


@pytest.fixture(scope="module")
def agent(ns, fx):
    a = ns["ActorCritic"](5, 1, 64, 2, 0.5)
    load_flat(a.actor, fx["actorParams"])
    load_flat(a.critic, fx["criticParams"])
    a.log_std.data = torch.as_tensor(fx["logStd"], dtype=torch.float64)
    return a


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def test_the_lab_defaults_are_the_notebooks(ns, fx):
    H = ns["Hyper"]
    assert (H.gamma, H.lambda_, H.clip, H.normalize, H.entropy) == (
        fx["hyper"]["gamma"], fx["hyper"]["lambda"], fx["hyper"]["clip"], fx["hyper"]["normalize"], fx["hyper"]["entropy"])
    assert (H.envs, H.rollout, H.hidden, H.layers, H.lr, H.epochs, H.minibatch, H.initStd) == (8, 2048, 64, 2, 3e-4, 10, 64, 0.5)


def test_the_networks_have_the_labs_shapes(ns, fx):
    a = ns["ActorCritic"](5, 1, 64, 2, 0.5)
    assert sum(p.numel() for p in a.actor.parameters()) == len(fx["actorParams"])
    assert sum(p.numel() for p in a.critic.parameters()) == len(fx["criticParams"])


def test_the_actor_forward_pass(fx, agent):
    obs = torch.as_tensor(np.array(fx["rollout"]["obs"]).reshape(-1, 5), dtype=torch.float64)
    mu = agent.actor(obs).detach().numpy().reshape(-1)
    assert rel(mu, fx["muBefore"]) < TOL


def test_log_probabilities(ns, fx, agent):
    R = fx["rollout"]
    obs = torch.as_tensor(np.array(R["obs"]).reshape(-1, 5), dtype=torch.float64)
    act = torch.as_tensor(np.array(R["act"]).reshape(-1, 1), dtype=torch.float64)
    logp = ns["gaussian_logp"](act, agent.actor(obs), agent.log_std).detach().numpy()
    # the lab computed log pi from the noise it drew; recomputing it from the action agrees to rounding
    assert rel(logp, R["logpOld"]) < 1e-9


def test_gae_matches_the_labs_advantages_and_value_targets(ns, fx, agent, capsys):
    R = fx["rollout"]
    n, T = R["envs"], R["T"]
    obs = torch.as_tensor(np.array(R["obs"]).reshape(-1, 5), dtype=torch.float64)
    nxt = torch.as_tensor(np.array(R["next"]).reshape(-1, 5), dtype=torch.float64)
    v = agent.value(obs).detach().numpy().reshape(n, T)
    v_next = agent.value(nxt).detach().numpy().reshape(n, T)
    terminal = np.array(R["terminal"]).reshape(n, T)
    timeout = np.array(R["timeout"]).reshape(n, T)
    end = np.maximum(terminal, timeout)
    end[:, -1] = 1                                   # the batch's last sample cuts every trajectory
    assert terminal.sum() >= 1 and timeout.sum() >= 1, "the fixture must contain a fall and a time-out"
    adv, target = ns["gae"](np.array(R["reward"]).reshape(n, T), v, v_next, terminal, end, fx["hyper"]["gamma"], fx["hyper"]["lambda"])
    adv = adv.reshape(-1)
    norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    with capsys.disabled():
        print(f"\n  parity GAE: {n * T} samples, {int(terminal.sum())} falls, {int(timeout.sum())} time-outs; "
              f"max |normalized advantage| diff {np.max(np.abs(norm - np.array(R['adv']))):.2e}, "
              f"|value target| diff {np.max(np.abs(target.reshape(-1) - np.array(R['ret']))):.2e}")
    assert rel(norm, R["adv"]) < TOL
    assert rel(target.reshape(-1), R["ret"]) < TOL


def test_gae_by_hand_on_a_tiny_case(ns):
    # one environment, three samples, no end but the batch's: A_2 = d_2, A_1 = d_1 + g l d_2, A_0 = d_0 + g l d_1 + (g l)^2 d_2
    r = np.array([[1.0, 2.0, 3.0]]); v = np.array([[0.5, 0.25, 0.125]]); vn = np.array([[0.25, 0.125, 0.0625]])
    g, lam = 0.9, 0.8
    d = r + g * vn - v
    adv, tgt = ns["gae"](r, v, vn, np.zeros((1, 3)), np.array([[0, 0, 1]]), g, lam)
    expected = [d[0, 0] + g * lam * d[0, 1] + (g * lam) ** 2 * d[0, 2], d[0, 1] + g * lam * d[0, 2], d[0, 2]]
    assert adv[0] == pytest.approx(expected, abs=1e-14)
    assert tgt[0] == pytest.approx(np.array(expected) + v[0], abs=1e-14)
    # a real end at sample 1 stops the bootstrap and the sum
    adv, _ = ns["gae"](r, v, vn, np.array([[0, 1, 0]]), np.array([[0, 1, 1]]), g, lam)
    assert adv[0, 1] == pytest.approx(r[0, 1] - v[0, 1], abs=1e-14)
    assert adv[0, 0] == pytest.approx(d[0, 0] + g * lam * adv[0, 1], abs=1e-14)
    assert adv[0, 2] == pytest.approx(d[0, 2], abs=1e-14)


def test_clipped_loss_value_and_gradient(ns, fx, agent, capsys):
    R, L = fx["rollout"], fx["learn"]
    N = L["N"]
    obs = torch.as_tensor(np.array(R["obs"]).reshape(-1, 5), dtype=torch.float64)
    act = torch.as_tensor(np.array(R["act"]).reshape(-1, 1), dtype=torch.float64)
    adv = torch.as_tensor(R["adv"], dtype=torch.float64)
    ret = torch.as_tensor(R["ret"], dtype=torch.float64)
    logp_old = torch.as_tensor(L["logpOld"], dtype=torch.float64)
    agent.zero_grad()
    logp = ns["gaussian_logp"](act, agent.actor(obs), agent.log_std)
    loss_pi, clipped = ns["ppo_loss"](logp, logp_old, adv, L["clip"])
    loss_pi.backward()
    loss_v = ((agent.value(obs) - ret) ** 2).mean()
    loss_v.backward()
    labs = L["losses"]
    # the lab's gradient is the sum over the batch; torch's is the mean
    g_actor, g_critic = flat_grad(agent.actor) * N, flat_grad(agent.critic) * N
    with capsys.disabled():
        print(f"\n  parity clipped loss (N={N}, {labs['clipped']:.1%} of ratios clipped): |actor loss| diff {abs(loss_pi.item() - labs['actor']):.2e}, "
              f"|critic loss| diff {abs(loss_v.item() - labs['critic']):.2e}, gradient diffs {rel(g_actor, L['actorGrad']):.2e} (actor) {rel(g_critic, L['criticGrad']):.2e} (critic)")
    assert 0.05 < labs["clipped"] < 0.95, "the fixture must exercise the clip"
    assert loss_pi.item() == pytest.approx(labs["actor"], rel=1e-9, abs=1e-12)
    assert clipped.item() == pytest.approx(labs["clipped"], abs=1e-12)
    assert loss_v.item() == pytest.approx(labs["critic"], rel=1e-9)
    assert rel(g_actor, L["actorGrad"]) < 1e-8
    assert rel(g_critic, L["criticGrad"]) < 1e-8


def test_clipped_samples_have_no_gradient(ns):
    logp_old = torch.zeros(4, dtype=torch.float64)
    # ratios 1.5, 0.5, 1.5, 0.5 with advantages +, +, -, -: a positive advantage clips above 1+eps, a negative one below 1-eps
    logp = torch.log(torch.tensor([1.5, 0.5, 1.5, 0.5], dtype=torch.float64)).requires_grad_(True)
    adv = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    loss, clipped = ns["ppo_loss"](logp, logp_old, adv, 0.2)
    loss.backward()
    assert clipped.item() == 0.5
    assert logp.grad.numpy() == pytest.approx([0.0, -0.5 / 4, 1.5 / 4, 0.0], abs=1e-14)


def test_adam_with_gradient_clipping_follows_the_labs_optimizer(fx):
    a = fixture("adam.json")
    p = torch.nn.Parameter(torch.tensor(a["start"], dtype=torch.float64))
    opt = torch.optim.Adam([p], lr=a["lr"])
    worst = 0.0
    for g, after in zip(a["grads"], a["after"]):
        p.grad = torch.tensor(g, dtype=torch.float64) * a["scale"]
        torch.nn.utils.clip_grad_norm_([p], a["maxNorm"])       # the notebooks' clipping (torch divides by norm + 1e-6, the lab by the norm)
        opt.step()
        worst = max(worst, float(np.max(np.abs(p.detach().numpy() - np.array(after)))))
    assert worst < 1e-8, worst
