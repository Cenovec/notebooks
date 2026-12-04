"""The SafeOpt notebook's tools against the site's own TypeScript (tests/fixtures/safeopt.json): the grid, the ARD
Gaussian process (posterior mean and variance, covariance, a hypothetical observation), and three SafeOpt runs on the
warehouse's grid and kernels, replayed observation by observation: after each, the confidence intervals, the safe set,
the best candidate, the maximizers, the expanders and the next candidate to evaluate must equal the site's. Then
checks against facts of its own (the textbook GP, a hypothetical update equal to a refit, safety on a known function)."""
import math

import numpy as np
import pytest

from nbcode import fixture, load_namespace

NB = "safeopt_tuning.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("safeopt.json")


def note(name, value):
    print(f"[measured] {NB}: {name}: {value:.3g}")


def mx(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def test_the_grid_is_the_warehouses(ns, fx):
    assert [list(c) for c in ns["CANDIDATES"]] == fx["candidates"]
    assert len(fx["candidates"]) == 63 and fx["candidates"][0] == [0.8, 0.6] and fx["candidates"][-1] == [1.6, 1.2]
    assert ns["CANDIDATES"][ns["candidate_near"](ns["DEFAULT_PAIR"])] == [1.0, 0.8]       # the data sheet's pair is on the grid
    assert ns["OBJECTIVE_KERNEL"] == fx["kernels"]["objective"] and ns["CONSTRAINT_KERNEL"] == fx["kernels"]["constraint"]
    assert ns["grid"]([0, 0], [1, 2], [2, 3]) == [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]      # first input slowest


def make_gp(ns, fx):
    gp = ns["Gp"](**ns["OBJECTIVE_KERNEL"])
    for o in fx["gp"]["obs"]:
        gp.add(fx["candidates"][o["index"]], o["y"])
    return gp


def test_the_ard_posterior_and_its_covariances(ns, fx):
    gp = make_gp(ns, fx)
    mean, var, v = gp.posterior_at(fx["candidates"])
    d_mean, d_var = mx(mean, fx["gp"]["mean"]), mx(var, fx["gp"]["variance"])
    note("ARD posterior mean (63 candidates, 6 observations)", d_mean)
    note("ARD posterior variance", d_var)
    assert d_mean < 1e-10 and d_var < 1e-10
    worst = 0.0
    for i, j, c in fx["gp"]["covariance"]:
        worst = max(worst, abs(ns["posterior_covariance"](gp, fx["candidates"], v, i, j) - c))
    note("posterior covariances", worst)
    assert worst < 1e-10
    for p in fx["gp"]["predict"]:
        m, s = gp.predict(fx["candidates"][p["index"]])
        assert abs(m - p["mean"]) < 1e-10 and abs(s - p["std"]) < 1e-10


def test_a_hypothetical_observation_in_closed_form(ns, fx):
    gp = make_gp(ns, fx)
    cands = fx["candidates"]
    mean, var, v = gp.posterior_at(cands)
    worst = 0.0
    for h in fx["gp"]["hypothetical"]:
        m, s2 = ns["hypothetical"](gp, cands, mean, var, v, h["i"], h["y"])
        worst = max(worst, abs(m[h["j"]] - h["mean"]), abs(s2[h["j"]] - h["variance"]))
    note("hypothetical observation (mean and variance at a candidate)", worst)
    assert worst < 1e-10
    # What it is: the posterior after adding that observation, with no refit. A refit gives the same numbers.
    i, y = fx["gp"]["hypothetical"][1]["i"], fx["gp"]["hypothetical"][1]["y"]
    m, s2 = ns["hypothetical"](gp, cands, mean, var, v, i, y)
    gp.add(cands[i], y)
    mean2, var2, _ = gp.posterior_at(cands)
    note("hypothetical update against refitting the GP", max(mx(m, mean2), mx(s2, var2)))
    assert mx(m, mean2) < 1e-9 and mx(s2, var2) < 1e-9


def test_the_gp_against_the_textbook_formula_and_a_prior(ns):
    gp = ns["Gp"](sf=2.0, ell=[0.3, 0.8], noise=0.2, mean=1.5)
    assert gp.posterior_at([[0.1, 0.2]])[0][0] == 1.5 and gp.posterior_at([[0.1, 0.2]])[1][0] == 4.0      # the prior without data
    X = np.array([[0.0, 0.0], [0.5, 0.2], [1.0, 1.0]])
    y = np.array([1.0, 2.0, 0.5])
    for x, t in zip(X, y):
        gp.add(x, t)
    xs = np.array([[0.2, 0.1], [0.7, 0.5]])
    k = lambda A, B: 4.0 * np.exp(-0.5 * (((A[:, None, :] - B[None, :, :]) / np.array([0.3, 0.8])) ** 2).sum(axis=2))
    K = k(X, X) + 0.04 * np.eye(3)
    Ks = k(X, xs)
    mean_ref = 1.5 + Ks.T @ np.linalg.solve(K, y - 1.5)
    var_ref = 4.0 - np.sum(Ks * np.linalg.solve(K, Ks), axis=0)
    mean, var, _ = gp.posterior_at(xs)
    assert mx(mean, mean_ref) < 1e-12 and mx(var, var_ref) < 1e-12


def replay(ns, fx, run):
    cands = fx["candidates"]
    opt = ns["SafeOpt"](cands, ns["OBJECTIVE_KERNEL"], [(ns["CONSTRAINT_KERNEL"], 0.0)], [run["seed"]], run["beta"])
    index = run["seed"]
    worst, ties = 0.0, []
    for step in run["steps"]:
        assert index == step["evaluated"]
        opt.observe(index, step["f"], [step["g"]])
        assert [int(s) for s in opt.safe] == step["safe"]
        assert opt.best() == step["best"]
        assert opt.maximizers() == step["maximizers"]
        assert opt.expanders() == step["expanders"]
        index = step["next"]                            # the replay follows the site's choice, so a tie cannot make the runs diverge
        mine = opt.next()
        if mine != index:
            # An exact tie in the widths of two candidates, broken one way in the site's language and the other here
            # by the last bit of a subtraction. Both are then in the pool with widths equal to rounding.
            pool = set(opt.maximizers()) | set(opt.expanders())
            width = lambda j: max((opt.hi[k, j] - opt.lo[k, j]) / s for k, s in enumerate([4.0, 1.0]))
            assert mine in pool and index in pool and abs(width(mine) - width(index)) < 1e-12, (mine, index)
            ties.append((mine, index))
        for key, k, arr in (("loF", 0, opt.lo), ("hiF", 0, opt.hi), ("loG", 1, opt.lo), ("hiG", 1, opt.hi)):
            worst = max(worst, mx(arr[k], step[key]))
    return worst, ties


@pytest.mark.parametrize("n", [0, 1, 2], ids=["from the data sheet's pair", "from a cautious pair", "from the best safe pair, beta 2"])
def test_safeopt_step_by_step(ns, fx, n):
    run = fx["runs"][n]
    worst, ties = replay(ns, fx, run)
    note(f"SafeOpt run {n}: intervals over {len(run['steps'])} steps (sets, best, maximizers, expanders equal)", worst)
    note(f"SafeOpt run {n}: steps where the next candidate is a last-bit tie broken the other way", len(ties))
    assert worst < 1e-8 and len(ties) <= 1
    sizes = [sum(s["safe"]) for s in run["steps"]]
    assert sizes == sorted(sizes)                       # the safe set only grows
    if n == 1:
        assert sizes[-1] > sizes[0] and any(s["expanders"] for s in run["steps"])     # this run expands: the test is not vacuous
        assert any(s["next"] != s["evaluated"] for s in run["steps"])
    if n == 0:
        assert any(len(s["expanders"]) > 0 for s in run["steps"]) and sizes[-1] > 1


def test_the_intervals_only_tighten_and_the_seed_is_always_safe(ns, fx):
    run = fx["runs"][1]
    cands = fx["candidates"]
    opt = ns["SafeOpt"](cands, ns["OBJECTIVE_KERNEL"], [(ns["CONSTRAINT_KERNEL"], 0.0)], [run["seed"]], run["beta"])
    prev_lo, prev_hi = None, None
    for step in run["steps"]:
        opt.observe(step["evaluated"], step["f"], [step["g"]])
        if prev_lo is not None:
            assert np.all(opt.lo >= prev_lo - 1e-12) and np.all(opt.hi <= prev_hi + 1e-12)
        prev_lo, prev_hi = opt.lo.copy(), opt.hi.copy()
        assert opt.safe[run["seed"]]


def test_on_a_known_function_it_stays_safe_and_improves(ns):
    """A smooth objective and constraint that the kernels fit (no cliff): no unsafe trial, and the recommendation beats the seed."""
    cands = ns["grid"]([0.0], [1.0], [21])
    f = lambda x: -4.0 * (x[0] - 0.7) ** 2                   # best at 0.7, which is not safe
    g = lambda x: 1.0 - 6.0 * (x[0] - 0.2) ** 2              # safe for x in [-0.21, 0.61]
    kernel = dict(sf=1.0, ell=[0.25], noise=0.05, mean=0.0)
    opt = ns["SafeOpt"](cands, kernel, [(dict(sf=1.0, ell=[0.25], noise=0.05, mean=0.0), 0.0)], [4], 2.5)    # seed at x = 0.2
    index, unsafe = 4, 0
    for _ in range(30):
        x = cands[index]
        unsafe += g(x) < 0
        opt.observe(index, f(x), [g(x)])
        index = opt.next()
    assert unsafe == 0
    rec = opt.best()
    assert g(cands[rec]) >= 0 and f(cands[rec]) > f(cands[4]) + 0.5 and cands[rec][0] > 0.45
    assert all(g(cands[j]) >= 0 for j in range(len(cands)) if opt.safe[j])
