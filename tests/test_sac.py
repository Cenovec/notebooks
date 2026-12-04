"""SAC's pieces on fixed weights and data, against the lab's own TypeScript (tests/fixtures/sac.json).

The fixture: 300 real transitions of the lab's environment under random actions (episodes of 40 samples, so that falls and
time-outs both occur; rewards already multiplied by the reward scale), an actor, two critics and two target networks with
fixed weights (the actor's last layer enlarged so that its squashed actions reach the saturated range), and one real update
of the lab's SacTrainer on them: the minibatch indices it sampled, the two noise draws it made (for the target's next action
and for the actor's action), the policy samples it took, the critics' targets, the losses, the gradient handed to each
optimizer (a sum over the batch in the lab; the notebook's losses are means), the networks after the update and the
temperature's gradient, with the temperature after five more updates."""
import numpy as np
import pytest
import torch

from nbcode import fixture, flat_grad, load_flat, load_namespace

NB = "sac_cartpole.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("sac.json")


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def t64(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def make_agent(ns, fx, post_critic_step=False):
    """The notebook's agent in float64 with the fixture's weights (before the update, or the critics as they stand after
    their step, which is what the actor's step sees)."""
    H = ns["Hyper"]
    agent = ns["SacAgent"](5, 1, H.hidden, H.layers, H.alpha).double()
    agent.log_alpha.data = torch.tensor(np.log(H.alpha), dtype=torch.float64)       # the notebook makes it in float32
    first = fx["first"]
    load_flat(agent.actor, fx["actorParams"])
    load_flat(agent.q1, first["q1After"] if post_critic_step else fx["q1Params"])
    load_flat(agent.q2, first["q2After"] if post_critic_step else fx["q2Params"])
    load_flat(agent.q1_target, fx["q1tParams"])
    load_flat(agent.q2_target, fx["q2tParams"])
    return agent


def minibatch(fx):
    T, idx = fx["transitions"], fx["first"]["idx"]
    obs = t64([T[i]["obs"] for i in idx])
    act = t64([T[i]["a"] for i in idx])
    reward = t64([T[i]["r"] for i in idx])
    nxt = t64([T[i]["next"] for i in idx])
    done = t64([T[i]["done"] for i in idx])
    return obs, act, reward, nxt, done


def noise(fx):
    z = np.array(fx["first"]["normals"])
    B = fx["hyper"]["batch"]
    assert len(z) == 2 * B, "the update draws one noise value per sample for the target and one for the actor"
    return t64(z[:B]).reshape(B, 1), t64(z[B:]).reshape(B, 1)


def test_the_lab_defaults_are_the_notebooks(ns, fx):
    H, L = ns["Hyper"], fx["hyper"]
    assert (H.hidden, H.layers, H.lr, H.gamma, H.tau, H.batch, H.warmup, H.utd, H.rewardScale, H.alpha, H.autoAlpha, H.evalEvery) == (
        L["hidden"], L["layers"], L["lr"], L["gamma"], L["tau"], L["batch"], L["warmup"], L["utd"], L["rewardScale"], L["alpha"], L["autoAlpha"], L["evalEvery"])
    assert H.steps == 12_000 and L["steps"] == 15_000        # the page's preset for this body, stated in the notebook
    assert ns["TARGET_ENTROPY"] == fx["targetEntropy"]


def test_the_networks_have_the_labs_shapes(ns, fx):
    agent = ns["SacAgent"](5, 1, 64, 2, 0.2)
    assert sum(p.numel() for p in agent.actor.parameters()) == len(fx["actorParams"])
    assert sum(p.numel() for p in agent.q1.parameters()) == len(fx["q1Params"])
    assert [m.in_features for m in agent.actor if hasattr(m, "in_features")] + [2] == fx["actorSizes"][:-1] + [2]
    assert [m.in_features for m in agent.q1 if hasattr(m, "in_features")] + [1] == fx["criticSizes"][:-1] + [1]
    assert all(m.out_features in (64, 2) for m in agent.actor if hasattr(m, "out_features"))      # mean and log std heads


def test_squashed_gaussian_actions_and_log_probabilities(ns, fx, capsys):
    agent = make_agent(ns, fx)
    calls = fx["first"]["policyCalls"]
    worst_a = worst_logp = worst_corr = 0.0
    for call in calls:
        out = agent.actor(t64(call["obs"]).reshape(-1, 5))
        assert rel(out.detach().numpy().reshape(-1), call["out"]) < 1e-9
        eps = t64(call["eps"]).reshape(-1, 1)
        a, logp = ns["squashed_gaussian"](out, eps)
        worst_a = max(worst_a, rel(a.detach().numpy().reshape(-1), call["a"]))
        worst_logp = max(worst_logp, rel(logp.detach().numpy(), call["logp"]))
        # what the tanh correction contributes: it must be visible in this fixture, or the test could not see it missing
        corr = -torch.log(1 - a**2 + 1e-6).sum(-1).detach().numpy()
        worst_corr = max(worst_corr, float(np.max(np.abs(corr))))
        assert np.max(np.abs(corr)) > 1.0
    with capsys.disabled():
        print(f"\n  parity squashed Gaussian: |action| diff {worst_a:.2e}, |log-probability| diff {worst_logp:.2e} "
              f"(tanh correction up to {worst_corr:.1f})")
    assert worst_a < 1e-9 and worst_logp < 1e-9


def test_the_tanh_correction_is_the_change_of_variables(ns):
    # a Gaussian pushed through tanh: the density of a at a = tanh(u) is N(u) / (1 - a^2); check against a numeric derivative
    u = torch.tensor([[0.3], [-1.2], [2.0]], dtype=torch.float64)
    mu, log_std = torch.tensor([[0.1]], dtype=torch.float64), torch.tensor([[-0.4]], dtype=torch.float64)
    eps = (u - mu) / log_std.exp()
    a, logp = ns["squashed_gaussian"](torch.cat([mu.expand(3, 1), log_std.expand(3, 1)], dim=-1), eps)
    gauss = -0.5 * eps**2 - log_std - 0.5 * np.log(2 * np.pi)
    dadu = (torch.tanh(u + 1e-6) - torch.tanh(u - 1e-6)) / 2e-6
    # (the notebook's delta = 1e-6 inside the logarithm shows as up to delta / (1 - a^2) here: well below 1e-4)
    assert logp.numpy() == pytest.approx((gauss - torch.log(dadu)).squeeze(-1).numpy(), abs=1e-4)


def test_log_std_is_clamped_and_gets_no_gradient_outside(ns):
    out = torch.tensor([[0.0, -9.0], [0.0, 5.0], [0.0, 0.5]], dtype=torch.float64, requires_grad=True)
    eps = torch.ones(3, 1, dtype=torch.float64)
    a, logp = ns["squashed_gaussian"](out, eps)
    logp.sum().backward()
    assert out.grad[0, 1] == 0 and out.grad[1, 1] == 0 and out.grad[2, 1] != 0
    assert a[0].item() == pytest.approx(np.tanh(np.exp(-5.0)), abs=1e-14) and a[1].item() == pytest.approx(np.tanh(np.exp(2.0)), abs=1e-14)


def test_critic_targets(ns, fx, capsys):
    agent = make_agent(ns, fx)
    obs, act, reward, nxt, done = minibatch(fx)
    H, first = ns["Hyper"], fx["first"]
    assert done.sum() >= 1, "the batch must contain a fall"
    y = ns["critic_target"](agent, reward, nxt, done, first["alpha"], H.gamma, noise(fx)[0]).numpy()
    with capsys.disabled():
        print(f"\n  parity critic targets: {len(y)} samples, {int(done.sum())} falls; |target| diff {np.max(np.abs(y - np.array(first['target']))):.2e}")
    assert rel(y, first["target"]) < 1e-9


def test_a_real_end_does_not_bootstrap_and_a_time_out_does(ns, fx):
    agent = make_agent(ns, fx)
    eps = t64([[0.3]])
    obs = t64([[0.1, 0.2, 0.3, 0.4, 0.5]])
    r = t64([-5.0])
    ended = ns["critic_target"](agent, r, obs, t64([1.0]), 0.2, 0.99, eps)
    cut = ns["critic_target"](agent, r, obs, t64([0.0]), 0.2, 0.99, eps)
    assert ended.item() == -5.0
    assert abs(cut.item() - (-5.0)) > 1e-3


def test_the_target_is_soft_and_takes_the_smaller_critic(ns, fx):
    agent = make_agent(ns, fx)
    obs, act, reward, nxt, done = minibatch(fx)
    eps = noise(fx)[0]
    base = ns["critic_target"](agent, reward, nxt, done, 0.2, 0.99, eps)
    no_entropy = ns["critic_target"](agent, reward, nxt, done, 0.0, 0.99, eps)
    assert not torch.allclose(base, no_entropy)                       # the entropy term changes the target
    with torch.no_grad():
        a2, _ = ns["squashed_gaussian"](agent.actor(nxt), eps)
        sa = torch.cat([nxt, a2], dim=-1)
        q1, q2 = agent.q1_target(sa).squeeze(-1), agent.q2_target(sa).squeeze(-1)
    assert (q1 < q2).any() and (q2 < q1).any(), "the fixture's two target critics must disagree both ways"
    assert not torch.allclose(no_entropy, reward + 0.99 * (1 - done) * q1)


def test_critic_losses_and_gradients(ns, fx, capsys):
    agent = make_agent(ns, fx)
    obs, act, reward, nxt, done = minibatch(fx)
    B, first = len(obs), fx["first"]
    y = ns["critic_target"](agent, reward, nxt, done, first["alpha"], ns["Hyper"].gamma, noise(fx)[0])
    losses, diffs = [], []
    for name, q in (("q1", agent.q1), ("q2", agent.q2)):
        q.zero_grad()
        loss = ns["critic_loss"](q, obs, act, y)
        loss.backward()
        losses.append(loss.item())
        g = flat_grad(q) * B                  # the lab's gradient is the sum over the batch, torch's the mean
        assert first["grads"][name]["scale"] == pytest.approx(1 / B)
        diffs.append(rel(g, first["grads"][name]["grad"]))
    loss_q = sum(losses) / 2                  # the lab reports the mean of the two critics' losses
    with capsys.disabled():
        print(f"\n  parity critic loss: |loss| diff {abs(loss_q - first['lossQ']):.2e}, gradient diffs {diffs[0]:.2e} (Q1) {diffs[1]:.2e} (Q2)")
    assert loss_q == pytest.approx(first["lossQ"], rel=1e-10)
    assert max(diffs) < 1e-9


def test_actor_loss_and_gradient(ns, fx, capsys):
    agent = make_agent(ns, fx, post_critic_step=True)            # the actor's step sees the critics after their own step
    obs = minibatch(fx)[0]
    B, first = len(obs), fx["first"]
    agent.actor.zero_grad()
    loss, logp = ns["actor_loss"](agent, obs, first["alpha"], noise(fx)[1])
    loss.backward()
    g = flat_grad(agent.actor) * B
    with capsys.disabled():
        print(f"\n  parity actor: |loss| diff {abs(loss.item() - first['lossPi']):.2e}, gradient diff {rel(g, first['grads']['actor']['grad']):.2e}, "
              f"|log-probability| diff {rel(logp.numpy(), first['policyCalls'][1]['logp']):.2e}")
    assert loss.item() == pytest.approx(first["lossPi"], rel=1e-9)
    assert rel(g, first["grads"]["actor"]["grad"]) < 1e-8
    assert rel(logp.numpy(), first["policyCalls"][1]["logp"]) < 1e-9


def test_temperature_gradient_and_adam_sequence(ns, fx, capsys):
    agent = make_agent(ns, fx, post_critic_step=True)
    first = fx["first"]
    _, logp = ns["actor_loss"](agent, minibatch(fx)[0], first["alpha"], noise(fx)[1])
    loss = ns["temperature_loss"](agent.log_alpha, logp, ns["TARGET_ENTROPY"])
    agent.log_alpha.grad = None
    loss.backward()
    g = agent.log_alpha.grad.item()
    # the same sequence of gradients through Adam on the scalar log alpha (the lab does Adam by hand on it)
    log_alpha = torch.nn.Parameter(torch.tensor(np.log(fx["hyper"]["alpha"]), dtype=torch.float64))
    opt = torch.optim.Adam([log_alpha], lr=fx["hyper"]["lr"])
    worst = 0.0
    for row in fx["alphaSeq"]:
        log_alpha.grad = torch.tensor(row["grad"], dtype=torch.float64)
        opt.step()
        worst = max(worst, abs(log_alpha.item() - row["logAlpha"]))
    with capsys.disabled():
        print(f"\n  parity temperature: |gradient| diff {abs(g - first['alphaGrad']):.2e} ({g:.3f}), log alpha after 6 Adam steps diff {worst:.2e}")
    assert g == pytest.approx(first["alphaGrad"], rel=1e-9)
    assert worst < 1e-12
    assert g < 0 and first["alphaGrad"] < 0         # this batch's policy is less random than the target: alpha rises


def test_temperature_moves_the_right_way(ns):
    log_alpha = torch.nn.Parameter(torch.tensor(-1.0, dtype=torch.float64))
    for logp_mean, direction in ((+3.0, -1), (-3.0, +1)):      # a sure policy (high log pi): alpha rises; a random one: it falls
        log_alpha.grad = None
        ns["temperature_loss"](log_alpha, torch.full((8,), logp_mean, dtype=torch.float64), -1.0).backward()
        assert np.sign(log_alpha.grad.item()) == direction


def test_soft_update(ns, fx, capsys):
    agent = make_agent(ns, fx, post_critic_step=True)
    first = fx["first"]
    ns["soft_update"](agent.q1_target, agent.q1, fx["hyper"]["tau"])
    ns["soft_update"](agent.q2_target, agent.q2, fx["hyper"]["tau"])
    d1 = rel(torch.cat([p.reshape(-1) for p in agent.q1_target.parameters()]).detach().numpy(), first["q1tAfter"])
    d2 = rel(torch.cat([p.reshape(-1) for p in agent.q2_target.parameters()]).detach().numpy(), first["q2tAfter"])
    with capsys.disabled():
        print(f"\n  parity soft target update (tau {fx['hyper']['tau']}): diffs {d1:.2e}, {d2:.2e}")
    assert d1 < 1e-12 and d2 < 1e-12


def test_one_whole_update_leaves_the_lab_networks(ns, fx, capsys):
    """Order and bookkeeping together: critics, then actor on the updated critics, then temperature, then targets."""
    agent = make_agent(ns, fx)
    H = ns["Hyper"]
    opts = ns["make_optimizers"](agent, H.lr)
    stats = ns["sac_update"](agent, opts, minibatch(fx), H, eps=noise(fx))
    first = fx["first"]
    flat = lambda m: torch.cat([p.reshape(-1) for p in m.parameters()]).detach().numpy()
    diffs = dict(
        actor=rel(flat(agent.actor), first["actorAfter"]), q1=rel(flat(agent.q1), first["q1After"]), q2=rel(flat(agent.q2), first["q2After"]),
        q1_target=rel(flat(agent.q1_target), first["q1tAfter"]), q2_target=rel(flat(agent.q2_target), first["q2tAfter"]),
        log_alpha=abs(agent.log_alpha.item() - first["logAlphaAfter"]))
    with capsys.disabled():
        print("\n  parity one whole update (networks after the step): " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()))
    assert stats["critic"] == pytest.approx(first["lossQ"], rel=1e-10) and stats["actor"] == pytest.approx(first["lossPi"], rel=1e-9)
    # Adam's first step is about lr times the gradient's sign: parameters whose gradient is near zero are the sensitive ones
    assert max(diffs.values()) < 2e-8


def test_a_critic_step_does_not_leave_gradients_on_the_critics_after_the_actor_step(ns, fx):
    agent = make_agent(ns, fx)
    H = ns["Hyper"]
    ns["sac_update"](agent, ns["make_optimizers"](agent, H.lr), minibatch(fx), H, eps=noise(fx))
    assert all(p.requires_grad for p in agent.q1.parameters()) and all(p.requires_grad for p in agent.q2.parameters())
    assert not any(p.requires_grad for p in agent.q1_target.parameters())      # the targets are only ever moved by soft_update


def test_the_replay_buffer_keeps_what_it_is_given(ns):
    r = ns["Replay"](10, 5, 1)
    for i in range(12):
        r.push(np.full(5, i), np.array([i / 10]), float(i), np.full(5, i + 1), float(i == 11))
    assert r.size == 10 and r.head == 2            # the oldest two were overwritten
    obs, act, rew, nxt, done = r.sample(64, np.random.default_rng(0))
    assert set(rew.numpy().astype(int)) <= set(range(2, 12)) and act.shape == (64, 1)


def test_a_time_out_is_stored_as_not_done_and_rewards_are_scaled(ns):
    r = ns["Replay"](10, 5, 1)
    obs, nxt = np.zeros(5), np.ones(5)
    ns["store_step"](r, obs, np.array([0.3]), -0.5, nxt, False, 10)        # an ordinary step, or a time-out: the pole did not fall
    ns["store_step"](r, obs, np.array([0.3]), -5.5, nxt, True, 10)         # the pole fell
    assert r.done[:2].tolist() == [0.0, 1.0]
    assert r.reward[:2] == pytest.approx([-5.0, -55.0])
