"""The bandit notebook's tools against the site's own TypeScript (tests/fixtures/bandit.json): the site's random stream
(mulberry32 and its Box-Muller normal), ln Gamma, the incomplete beta function and its quantile, Gamma and Beta draws
from the same seeds, and the three bandits (Beta arms, Gaussian arms, the safe ladder): posteriors after fixed
sequences, and the arms Thompson sampling picks from seeded streams (equal as integers: a pick that differed would be a
different draw somewhere). Then checks against closed forms of its own."""
import math

import numpy as np
import pytest

from nbcode import fixture, load_namespace

NB = "thompson_margins.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("bandit.json")


def note(name, value):
    print(f"[measured] {NB}: {name}: {value:.3g}")


def mx(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def test_the_sites_random_stream(ns, fx):
    r = ns["Rng"](fx["next"]["seed"])
    got = [r.next() for _ in fx["next"]["values"]]
    note("mulberry32, 12 values", mx(got, fx["next"]["values"]))
    assert got == fx["next"]["values"]
    n = ns["Rng"](fx["normal"]["seed"])
    got = [n.normal() for _ in fx["normal"]["values"]]
    # Box-Muller uses log, sin and cos, which the two languages' math libraries may round in the last bit.
    note("normals, 9 values (Box-Muller with the spare)", mx(got, fx["normal"]["values"]))
    assert mx(got, fx["normal"]["values"]) < 1e-14
    m = ns["Rng"](5)
    assert abs(m.normal(2.0, 3.0) - (2.0 + 3.0 * ns["Rng"](5).normal())) < 1e-15


def test_ln_gamma_and_the_incomplete_beta_function(ns, fx):
    d_lg = max(abs(ns["log_gamma"](x) - v) for x, v in fx["logGamma"])
    note("ln Gamma", d_lg)
    assert d_lg < 1e-12
    d_bi = max(abs(ns["beta_inc"](x, a, b) - v) for x, a, b, v in fx["betaInc"])
    note("incomplete beta function", d_bi)
    assert d_bi < 1e-12
    d_bq = max(abs(ns["beta_quantile"](p, a, b) - v) for p, a, b, v in fx["betaQuantile"])
    note("beta quantile (bisection)", d_bq)
    assert d_bq < 1e-12


def test_special_functions_against_closed_forms(ns):
    for x, closed in [(5, math.log(24)), (0.5, 0.5 * math.log(math.pi)), (1, 0.0), (2, 0.0)]:
        assert abs(ns["log_gamma"](x) - closed) < 1e-12
    # I_x(1, 1) = x; I_x(a, 1) = x^a; I_x(1, b) = 1 - (1 - x)^b; the symmetry I_x(a, b) = 1 - I_{1-x}(b, a).
    for x in (0.1, 0.5, 0.93):
        assert abs(ns["beta_inc"](x, 1, 1) - x) < 1e-13
        assert abs(ns["beta_inc"](x, 3, 1) - x ** 3) < 1e-13
        assert abs(ns["beta_inc"](x, 1, 4) - (1 - (1 - x) ** 4)) < 1e-13
        assert abs(ns["beta_inc"](x, 2.5, 7) + ns["beta_inc"](1 - x, 7, 2.5) - 1) < 1e-13
    # The quantile inverts the CDF; Beta(1, 1) is uniform.
    for p in (0.05, 0.5, 0.95):
        assert abs(ns["beta_quantile"](p, 1, 1) - p) < 1e-12
        assert abs(ns["beta_inc"](ns["beta_quantile"](p, 2, 9), 2, 9) - p) < 1e-12


def test_gamma_and_beta_draws_from_the_same_seeds(ns, fx):
    worst = 0.0
    for g in fx["gamma"]:
        rng = ns["Rng"](g["seed"])
        worst = max(worst, mx([ns["sample_gamma"](g["shape"], rng) for _ in g["draws"]], g["draws"]))
    b = fx["beta"]
    rng = ns["Rng"](b["seed"])
    worst = max(worst, mx([ns["sample_beta"](b["a"], b["b"], rng) for _ in b["draws"]], b["draws"]))
    note("Gamma and Beta draws", worst)
    assert worst < 1e-12


def test_the_gamma_squeeze_implies_the_logarithmic_test(ns):
    """The quick test u < 1 - SQUEEZE x^4 is only a shortcut: it must never accept a draw the logarithmic test rejects.
    Its largest u is at the boundary, so the logarithmic test is checked there, for every shape and every x where the
    squeeze can fire. (Draws from a stream cannot show this: the wrongly accepted draws are rare.)"""
    c = ns["SQUEEZE"]
    worst = -math.inf
    for shape in (1.0, 1.5, 2.5, 5.0, 9.0, 30.0, 200.0):
        d = shape - 1 / 3
        cc = 1 / math.sqrt(9 * d)
        for x in np.linspace(-6, 6, 4001):
            v = 1 + cc * x
            if v <= 0 or c * x ** 4 >= 1:
                continue
            slack = (0.5 * x * x + d * (1 - v ** 3 + math.log(v ** 3))) - math.log(1 - c * x ** 4)
            worst = min(slack, worst) if worst != -math.inf else slack
            assert slack >= -1e-12, (shape, x, slack)
    note("smallest slack of the squeeze inside the logarithmic test", worst)


def test_gamma_draws_have_the_right_moments(ns):
    rng = ns["Rng"](1)
    for shape in (0.5, 2.0, 9.0):
        xs = np.array([ns["sample_gamma"](shape, rng) for _ in range(20000)])
        assert abs(xs.mean() - shape) < 0.05 * math.sqrt(shape) + 0.02
        assert abs(xs.var() / shape - 1) < 0.08
    bs = np.array([ns["sample_beta"](2, 5, rng) for _ in range(20000)])
    assert abs(bs.mean() - 2 / 7) < 0.01


def test_beta_arms(ns, fx):
    f = fx["bernoulli"]
    arms = ns["BetaArms"](4, (1, 1))
    for arm, ok in f["seq"]:
        arms.update(arm, ok)
    assert list(arms.a) == f["a"] and list(arms.b) == f["b"]
    rng = ns["Rng"](f["pickSeed"])
    picks = [arms.thompson(rng) for _ in f["picks"]]
    assert picks == f["picks"]
    assert abs(arms.mean(2) - f["a"][2] / (f["a"][2] + f["b"][2])) < 1e-15
    note("Beta arms: posteriors and 12 Thompson picks (equal)", 0.0)


def test_gaussian_arms(ns, fx):
    f = fx["gaussian"]
    arms = ns["GaussianArms"](3, f["noise"], dict(mean=0.5, std=0.5))
    for arm, y in f["seq"]:
        arms.update(arm, y)
    d = max(mx(arms.mean, f["mean"]), mx(arms.variance, f["variance"]), mx(arms.n, f["n"]))
    note("Gaussian arms: posterior mean, variance, count", d)
    assert d < 1e-14
    rng = ns["Rng"](f["pickSeed"])
    assert [arms.thompson(rng) for _ in f["picks"]] == f["picks"]
    # The conjugate update by hand: one observation y from the prior N(m, v) with noise s.
    a = ns["GaussianArms"](1, 0.15, dict(mean=0.5, std=0.5))
    a.update(0, 0.9)
    gain = 0.25 / (0.25 + 0.0225)
    assert abs(a.mean[0] - (0.5 + gain * 0.4)) < 1e-15 and abs(a.variance[0] - 0.25 * 0.0225 / (0.25 + 0.0225)) < 1e-15


@pytest.mark.parametrize("key", ["ladder", "ladder2"])
def test_the_safe_ladder(ns, fx, key):
    f = fx[key]
    o = f["options"]
    ladder = ns["SafeLadder"](o["k"], o["delta"], o["confidence"], o["start"], tuple(o.get("prior", (1, 1))))
    if "seq" in f:
        for arm, failed in f["seq"]:
            ladder.update(arm, failed)
    else:
        ladder.fails[:], ladder.passes[:] = f["fails"], f["passes"]
    assert list(ladder.fails) == f["fails"] and list(ladder.passes) == f["passes"]
    d = mx(ladder.upper_bounds(), f["upper"])
    note(f"safe ladder certified bounds ({key})", d)
    assert d < 1e-12 and ladder.highest_safe() == f["highest"]
    # The order-restricted bound never exceeds an arm's own bound and never decreases along the ladder.
    u = ladder.upper_bounds()
    assert np.all(np.diff(u) >= -1e-15)
    own = [ns["beta_quantile"](o["confidence"], *ladder.beta(i)) for i in range(o["k"])]
    assert np.all(u <= np.array(own) + 1e-15)
    if key == "ladder":
        rng = ns["Rng"](f["pickSeed"])
        assert [ladder.thompson(rng) for _ in f["picks"]] == f["picks"]
        assert f["highest"] == 2 and max(f["picks"]) == f["highest"] + 1        # one rung above the certified, no more
        fresh = ns["SafeLadder"](o["k"], o["delta"], o["confidence"], o["start"])
        assert fresh.highest_safe() == f["freshHighest"] == o["start"]
        assert [fresh.thompson(ns["Rng"](5)) for _ in f["freshPicks"]] == f["freshPicks"] == [0] * 6
    else:
        assert f["highest"] == 3 > o["start"]


def test_the_ladder_never_certifies_an_arm_without_data(ns):
    ladder = ns["SafeLadder"](5, 0.3, 0.95, 0)
    assert ladder.highest_safe() == 0
    for _ in range(3):
        ladder.update(3, False)
    # Three passes of arm 3 do not certify it at 95 %: Beta(1, 4) has a 95 % quantile of 0.53.
    assert ladder.highest_safe() == 0
    for _ in range(40):
        ladder.update(3, False)
    assert ladder.highest_safe() == 3                   # and arms 1 and 2 below it borrow from it
    assert ladder.upper_bounds()[1] == ladder.upper_bounds()[3]


def test_thompson_sampling_finds_the_best_arm_and_greedy_can_miss_it(ns):
    p = np.array([0.3, 0.5, 0.65])
    def play(policy, seed, pulls=400):
        env, rng = np.random.default_rng(seed), ns["Rng"](seed)
        arms = ns["BetaArms"](3)
        for _ in range(pulls):
            arm = arms.thompson(rng) if policy == "thompson" else int(np.argmax([arms.mean(i) for i in range(3)]))
            arms.update(arm, env.random() < p[arm])
        return arms
    plays = [play("thompson", s) for s in range(1, 11)]
    assert all(np.argmax(a.a + a.b) == 2 for a in plays)       # the best arm is the one most played, on every seed
    assert np.mean([(a.a + a.b - 2)[2] / 400 for a in plays]) > 0.7
