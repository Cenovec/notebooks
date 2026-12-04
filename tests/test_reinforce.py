"""REINFORCE's pieces on fixed weights and data, against the lab's own TypeScript (tests/fixtures/reinforce.json).

The fixture is a real batch of the lab's REINFORCE trainer (4 environments, 128 samples each, episodes cut at 18 samples so
that falls and time-outs both occur) with the weights that collected it: the returns and the normalized advantages the
trainer computed from it, the gradient handed to each of its three optimizers (the actor, log sigma and the baseline's five
passes; sums over the batch in the lab, means in the notebook), its losses, and the networks after the update."""
import numpy as np
import pytest
import torch

from nbcode import fixture, flat_grad, load_flat, load_namespace

NB = "reinforce_cartpole.ipynb"
TOL = 1e-9          # float64 on both sides: agreement to rounding, a few ulp times the sums' lengths


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("reinforce.json")


def make_agent(ns, fx):
    a = ns["ActorCritic"](5, 1, 64, 2, 0.5)
    load_flat(a.actor, fx["actorParams"])
    load_flat(a.critic, fx["criticParams"])
    a.log_std.data = torch.as_tensor(fx["logStd"], dtype=torch.float64)
    return a


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def batch(fx):
    """The fixture's rollout laid out as the notebook's `collect` returns it: (environment, time)."""
    R = fx["rollout"]
    n, T = R["envs"], R["T"]
    terminal = np.array(R["terminal"]).reshape(n, T)
    end = np.maximum(terminal, np.array(R["timeout"]).reshape(n, T))
    end[:, -1] = 1                                   # the batch's last sample cuts every trajectory
    return dict(obs=np.array(R["obs"]).reshape(n, T, 5), act=np.array(R["act"]).reshape(n, T, 1), logp=np.array(R["logp"]).reshape(n, T),
                reward=np.array(R["reward"]).reshape(n, T), terminal=terminal, end=end, next_obs=np.array(R["next"]).reshape(n, T, 5))


def values(agent, B):
    n, T = B["reward"].shape
    v = agent.value(torch.as_tensor(B["obs"].reshape(n * T, 5))).detach().numpy().reshape(n, T)
    v_next = agent.value(torch.as_tensor(B["next_obs"].reshape(n * T, 5))).detach().numpy().reshape(n, T)
    return v, v_next


def test_the_lab_defaults_are_the_notebooks(ns, fx):
    H, L = ns["Hyper"], fx["hyper"]
    assert (H.gamma, H.normalize, H.entropy, H.lr, H.initStd) == (L["gamma"], L["normalize"], L["entropy"], L["lr"], L["initStd"])
    assert (H.steps, H.envs, H.rollout, H.hidden, H.layers, H.evalEvery) == (L["steps"], L["envs"], L["rollout"], L["hidden"], L["layers"], L["evalEvery"])
    assert L["lambda"] == 1                          # REINFORCE is the lab's on-policy trainer with lambda = 1: the plain return
    assert ns["BASELINE_EXTRA_PASSES"] + 1 == len(fx["learn"]["grads"]["critic"])      # the baseline's passes in the lab


def test_the_networks_have_the_labs_shapes(ns, fx):
    a = ns["ActorCritic"](5, 1, 64, 2, 0.5)
    assert sum(p.numel() for p in a.actor.parameters()) == len(fx["actorParams"])
    assert sum(p.numel() for p in a.critic.parameters()) == len(fx["criticParams"])


def test_returns_and_normalized_advantages_match_the_lab(ns, fx, capsys):
    agent = make_agent(ns, fx)
    B = batch(fx)
    R = fx["rollout"]
    assert B["terminal"].sum() >= 1 and np.array(R["timeout"]).sum() >= 1, "the fixture must contain a fall and a time-out"
    v, v_next = values(agent, B)
    G = ns["returns_to_go"](B["reward"], v_next, B["terminal"], B["end"], fx["hyper"]["gamma"])
    adv = (G - v).reshape(-1)
    norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    with capsys.disabled():
        print(f"\n  parity returns: {B['reward'].size} samples, {int(B['terminal'].sum())} falls, {int(np.array(R['timeout']).sum())} time-outs; "
              f"max |return| diff {np.max(np.abs(G.reshape(-1) - np.array(R['ret']))):.2e}, |normalized advantage| diff {np.max(np.abs(norm - np.array(R['adv']))):.2e}")
    assert rel(G.reshape(-1), R["ret"]) < TOL
    assert rel(norm, R["adv"]) < TOL


def test_returns_by_hand_on_a_tiny_case(ns):
    r = np.array([[1.0, 2.0, 3.0]]); vn = np.array([[0.25, 0.125, 0.5]])
    g = 0.9
    # cut only at the batch's end (not a real end): G_2 = r_2 + g V(s'), G_1 = r_1 + g G_2, G_0 = r_0 + g G_1
    G = ns["returns_to_go"](r, vn, np.zeros((1, 3)), np.array([[0, 0, 1]]), g)
    G2 = 3 + g * 0.5; G1 = 2 + g * G2; G0 = 1 + g * G1
    assert G[0] == pytest.approx([G0, G1, G2], abs=1e-14)
    # a real end at sample 1: nothing follows it, and nothing before it sees past it
    G = ns["returns_to_go"](r, vn, np.array([[0, 1, 0]]), np.array([[0, 1, 1]]), g)
    assert G[0] == pytest.approx([1 + g * 2, 2, 3 + g * 0.5], abs=1e-14)
    # a time-out at sample 1: the critic's value of the next state stands in for the future
    G = ns["returns_to_go"](r, vn, np.zeros((1, 3)), np.array([[0, 1, 1]]), g)
    assert G[0] == pytest.approx([1 + g * (2 + g * 0.125), 2 + g * 0.125, 3 + g * 0.5], abs=1e-14)


def test_policy_loss_and_gradients(ns, fx, capsys):
    agent = make_agent(ns, fx)
    R, L = fx["rollout"], fx["learn"]
    N = R["N"]
    obs = torch.as_tensor(np.array(R["obs"]).reshape(-1, 5), dtype=torch.float64)
    act = torch.as_tensor(np.array(R["act"]).reshape(-1, 1), dtype=torch.float64)
    adv = torch.as_tensor(R["adv"], dtype=torch.float64)
    ret = torch.as_tensor(R["ret"], dtype=torch.float64)
    agent.zero_grad()
    logp = ns["gaussian_logp"](act, agent.actor(obs), agent.log_std)
    loss_pi = ns["reinforce_loss"](logp, adv)
    loss_pi.backward()
    loss_v = ((agent.value(obs) - ret) ** 2).mean()
    loss_v.backward()
    g = L["grads"]
    # the lab's gradients are sums over the batch; torch's are means
    d_actor = rel(flat_grad(agent.actor) * N, g["actor"][0]["grad"])
    d_std = rel(agent.log_std.grad.numpy() * N, g["std"][0]["grad"])
    d_critic = rel(flat_grad(agent.critic) * N, g["critic"][0]["grad"])
    with capsys.disabled():
        print(f"\n  parity policy-gradient loss (N={N}): |actor loss| diff {abs(loss_pi.item() - L['losses']['actor']):.2e}, "
              f"|critic loss| diff {abs(loss_v.item() - L['losses']['critic']):.2e}, gradient diffs {d_actor:.2e} (actor) {d_std:.2e} (log sigma) {d_critic:.2e} (critic)")
    assert g["actor"][0]["scale"] == pytest.approx(1 / N)
    assert loss_pi.item() == pytest.approx(L["losses"]["actor"], rel=1e-9, abs=1e-12)
    assert loss_v.item() == pytest.approx(L["losses"]["critic"], rel=1e-9)
    assert d_actor < 1e-8 and d_std < 1e-8 and d_critic < 1e-8


def test_the_entropy_bonus_acts_on_log_sigma_only(ns, fx):
    # the bonus c * sum(log sigma) lowers the loss as sigma grows: d loss / d log sigma = -c, and nothing reaches the mean
    agent = make_agent(ns, fx)
    agent.zero_grad()
    (-0.01 * agent.log_std.sum()).backward()
    assert agent.log_std.grad.item() == pytest.approx(-0.01, abs=1e-15)
    assert all(p.grad is None for p in agent.actor.parameters())


def test_one_whole_update_leaves_the_lab_networks(ns, fx, capsys):
    """The actor's and log sigma's step on the whole batch and the baseline's five passes, from the batch to the networks."""
    agent = make_agent(ns, fx)
    H = ns["Hyper"]
    opts = dict(actor=torch.optim.Adam(agent.actor.parameters(), lr=H.lr),
                critic=torch.optim.Adam(agent.critic.parameters(), lr=H.lr),
                std=torch.optim.Adam([agent.log_std], lr=H.lr))
    stats = ns["reinforce_update"](agent, opts, batch(fx), H)
    L = fx["learn"]
    flat = lambda m: torch.cat([p.reshape(-1) for p in m.parameters()]).detach().numpy()
    diffs = dict(actor=rel(flat(agent.actor), L["actorAfter"]), critic=rel(flat(agent.critic), L["criticAfter"]),
                 log_std=rel(agent.log_std.detach().numpy(), L["logStdAfter"]))
    with capsys.disabled():
        print("\n  parity one whole update (networks after the step): " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()))
    assert stats["actor"] == pytest.approx(L["losses"]["actor"], rel=1e-9, abs=1e-12)
    assert stats["critic"] == pytest.approx(L["losses"]["critic"], rel=1e-9)
    assert stats["std"] == pytest.approx(L["losses"]["std"], rel=1e-9)
    # Adam's first steps are about lr times the gradient's sign: parameters whose gradient is near zero are the sensitive ones
    assert max(diffs.values()) < 1e-8


def test_the_baseline_does_not_change_the_expected_gradient_but_changes_its_spread(ns):
    # a one-state bandit: reward 1 + noise for a ~ N(0.2, 1), the policy mean mu; the exact gradient d/dmu E[r] is 0 here
    # (the reward does not depend on the action), so any nonzero estimate is noise: a baseline must shrink it, never bias it
    g = torch.Generator().manual_seed(0)
    mu = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    log_std = torch.zeros(1, dtype=torch.float64)
    n = 20000
    a = mu + torch.randn(n, 1, generator=g, dtype=torch.float64) * log_std.exp()
    logp = ns["gaussian_logp"](a.detach(), mu.expand(n, 1), log_std)
    r = 5.0 + 0.5 * torch.randn(n, dtype=torch.float64, generator=g)
    est = lambda w: torch.autograd.grad(ns["reinforce_loss"](logp, w), mu, retain_graph=True)[0].item()
    plain, based = est(r), est(r - r.mean())
    assert abs(based) < abs(plain) / 5


class StubEnv:
    """An environment whose first episode falls at its `fall_at`-th step or is cut by a time-out at its `cut_at`-th; later
    episodes run on."""
    def __init__(self, fall_at, cut_at):
        self.fall_at, self.cut_at, self.t, self.episode = fall_at, cut_at, 0, -1

    def reset(self):
        self.t, self.episode = 0, self.episode + 1
        return np.zeros(5), {}

    def step(self, action):
        self.t += 1
        terminated = self.episode == 0 and self.t == self.fall_at
        truncated = self.episode == 0 and (not terminated) and self.t == self.cut_at
        return np.full(5, self.t, dtype=float), -1.0, terminated, truncated, {}


def test_collect_marks_real_ends_time_outs_and_the_end_of_the_batch(ns, fx):
    agent = make_agent(ns, fx).float()
    envs = [StubEnv(fall_at=3, cut_at=99), StubEnv(fall_at=99, cut_at=4)]
    obs = [e.reset()[0] for e in envs]
    finished = []
    B, _ = ns["collect"](envs, obs, agent, 6, [0.0, 0.0], finished)
    assert B["terminal"][0].tolist() == [0, 0, 1, 0, 0, 0]          # the fall: a real end, nothing to bootstrap from
    assert B["end"][0].tolist() == [0, 0, 1, 0, 0, 1]                # ... and the batch's last sample is a cut too
    assert B["terminal"][1].tolist() == [0, 0, 0, 0, 0, 0]          # the time-out is not a fall
    assert B["end"][1].tolist() == [0, 0, 0, 1, 0, 1]
    assert finished == [-3.0, -4.0]                                  # finished episodes' returns; the batch's cut finishes none


def fresh_update(ns, fx, H, B, log_std=None):
    agent = make_agent(ns, fx)
    if log_std is not None:
        agent.log_std.data.fill_(log_std)
    opts = dict(actor=torch.optim.Adam(agent.actor.parameters(), lr=H.lr),
                critic=torch.optim.Adam(agent.critic.parameters(), lr=H.lr),
                std=torch.optim.Adam([agent.log_std], lr=H.lr))
    ns["reinforce_update"](agent, opts, B, H)
    return agent


def test_log_sigma_stays_within_its_bounds(ns, fx):
    H = ns["Hyper"]
    assert fresh_update(ns, fx, H, batch(fx), log_std=3.0).log_std.item() == 1.0           # at most 1: a standard deviation of e
    assert fresh_update(ns, fx, H, batch(fx), log_std=-9.0).log_std.item() == -5.0         # at least -5


def test_the_gradients_are_clipped_to_norm_half(ns, fx):
    # unnormalized advantages and rewards a thousand times larger: the raw gradients are huge, so the clip must act
    H = type("H", (ns["Hyper"],), dict(normalize=False))
    B = batch(fx)
    B["reward"] = B["reward"] * 1000
    agent = fresh_update(ns, fx, H, B)
    norm = lambda m: float(torch.sqrt(sum((p.grad ** 2).sum() for p in m.parameters())))
    assert norm(agent.actor) == pytest.approx(0.5, rel=1e-4)
    assert norm(agent.critic) == pytest.approx(0.5, rel=1e-4)
