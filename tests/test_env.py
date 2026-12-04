"""The environment: the notebooks' cart-pole against what the lab's own TypeScript computes (tests/fixtures/env.json)."""
import numpy as np
import mujoco
import pytest

from nbcode import code_of, fixture, load_namespace

NOTEBOOKS = ["ppo_cartpole.ipynb", "dqn_cartpole.ipynb", "sac_cartpole.ipynb", "reinforce_cartpole.ipynb", "imitation_cartpole.ipynb"]

# Tolerances (see the README's parity statement): the lab runs MuJoCo 3.14.0 as WebAssembly, these tests MuJoCo 3.14.0
# natively; the same arithmetic up to the compiler's rounding, amplified by the unstable pole over a few hundred samples.
STATE_TOL = 1e-9
REWARD_TOL = 1e-9


@pytest.fixture(scope="module", params=NOTEBOOKS)
def ns(request):
    return load_namespace(request.param)


@pytest.fixture(scope="module")
def fx():
    return fixture("env.json")


def test_every_notebook_carries_the_same_environment():
    assert all(code_of(nb, "env") == code_of(NOTEBOOKS[0], "env") for nb in NOTEBOOKS[1:])


def test_mulberry32_matches_the_labs_generator(ns, fx):
    g = ns["Mulberry32"](fx["evalSeed"])
    ours = [g.next() for _ in fx["rngValues"]]
    assert ours == pytest.approx(fx["rngValues"], abs=1e-15)


def test_the_model_is_the_labs(ns, fx):
    theirs = mujoco.MjModel.from_xml_string(fx["mjcf"])
    ours = mujoco.MjModel.from_xml_string(ns["cartpole_mjcf"]())
    for field in ["body_mass", "body_inertia", "body_ipos", "dof_damping", "jnt_axis", "actuator_gear"]:
        a, b = np.asarray(getattr(ours, field)), np.asarray(getattr(theirs, field))
        assert np.allclose(a, b, rtol=1e-12, atol=1e-15), field
    assert ours.opt.timestep == theirs.opt.timestep == 0.005
    assert np.allclose(ours.opt.gravity, theirs.opt.gravity) and ours.opt.integrator == theirs.opt.integrator
    assert ns["PARAMS"] == fx["params"]


def test_evaluation_starts_are_the_labs(ns, fx):
    starts = ns["fixed_starts"](fx["evalSeed"], 5)
    for ours, theirs in zip(starts, fx["evalStarts"]):
        assert ours == pytest.approx(theirs["state"], abs=1e-12)
    env = ns["CartPoleEnv"]()
    for start, theirs in zip(starts, fx["evalStarts"]):
        obs, _ = env.reset(start)
        assert obs == pytest.approx(theirs["obs"], abs=1e-12)


def test_constants(ns, fx):
    env = ns["CartPoleEnv"]()
    assert env.episode_steps == fx["episodeSteps"]
    assert list(env.start_range) == fx["startRange"]


@pytest.mark.parametrize("name", ["lqr", "wave", "fallsFree", "pushRight", "levels", "timeout"])
def test_trajectories_match_the_labs(ns, fx, name, capsys):
    tr = fx["traces"][name]
    env = ns["CartPoleEnv"](levels=tr["levels"], steps=tr["steps"])
    env.reset(tr["start"])
    worst = dict(state=0.0, obs=0.0, reward=0.0)
    for k, (a, row) in enumerate(zip(tr["actions"], tr["rows"])):
        obs, reward, terminated, truncated, info = env.step(a)
        worst["state"] = max(worst["state"], float(np.max(np.abs(env.x - np.array(row["state"])))))
        worst["obs"] = max(worst["obs"], float(np.max(np.abs(obs - np.array(row["obs"])))))
        worst["reward"] = max(worst["reward"], abs(reward - row["reward"]))
        assert terminated == row["terminal"], (name, k)
        assert truncated == row["timeout"], (name, k)
        assert info["cost"] == pytest.approx(row["cost"], abs=REWARD_TOL)
    with capsys.disabled():
        print(f"\n  parity {name}: {len(tr['rows'])} steps, max |state| {worst['state']:.2e}, |obs| {worst['obs']:.2e}, |reward| {worst['reward']:.2e}")
    assert worst["state"] < STATE_TOL and worst["obs"] < STATE_TOL and worst["reward"] < REWARD_TOL


def test_a_time_out_is_not_a_terminal(ns):
    env = ns["CartPoleEnv"](steps=5)
    env.reset([0, 0, 0, 0])
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step([0.0])
    assert truncated and not terminated


def test_the_pole_falls_without_control_and_the_fall_costs_five(ns):
    env = ns["CartPoleEnv"]()
    env.reset([0, 0, 0.2, 0])
    for _ in range(100):
        _, reward, terminated, _, _ = env.step([0.0])
        if terminated:
            break
    assert terminated and reward < -5.0
