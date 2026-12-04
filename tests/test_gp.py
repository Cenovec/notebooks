"""The friction notebook's binned Gaussian process against the site's own TypeScript (tests/fixtures/gp.json): the
friction law, the bins (counts, means, inputs, pooled variance), and the posterior mean and standard deviation on the
published grid, with bins of one, two and many samples, with a minimum count, with another length scale, from a few
samples and from none. Then checks against closed forms of its own."""
import math

import numpy as np
import pytest

from nbcode import fixture, load_namespace

NB = "gp_friction.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("gp.json")


def note(name, value):
    print(f"[measured] {NB}: {name}: {value:.3g}")


def fit(ns, fx):
    gp = ns["BinnedGp1d"](fx["lo"], fx["hi"], fx["bins"])
    for s in fx["samples"]:
        gp.add(s["x"], s["y"])
    return gp


GRID_KEYS = ("x0", "dx", "count")


def grid_of(fx):
    return tuple(fx["grid"][k] for k in GRID_KEYS)


def test_the_friction_law_is_the_sites(ns, fx):
    worst = 0.0
    for v, full, smooth, no_coulomb in fx["law"]:
        got = (ns["rail_friction"](0.8, 0.5, v), ns["rail_friction"](0.8, 0.5, v, 0.05), ns["rail_friction"](0.0, 0.5, v))
        worst = max(worst, abs(got[0] - full), abs(got[1] - smooth), abs(got[2] - no_coulomb))
    note("friction law", worst)
    assert worst < 1e-15
    assert ns["rail_friction"](0.8, 0.5, 0.0) == 0.0                       # no force at rest in the smoothed law
    assert ns["rail_friction"](0.8, 0.5, 1.0) == pytest.approx(0.8, abs=1e-9)    # Coulomb beyond the Stribeck speed


def test_bins_counts_means_and_the_refused_samples(ns, fx):
    gp = fit(ns, fx)
    assert ns["BinnedGp1d"](fx["lo"], fx["hi"], fx["bins"]).add(1.3, 0) is False
    for x, b in fx["binOf"]:
        assert gp.bin_of(x) == b, x
    assert [gp.add(1.3, 0), gp.add(-1.3, 0), gp.add(0, float("nan")), gp.add(fx["hi"], 0)] == fx["refused"]
    d_n = np.max(np.abs(gp.n - np.array(fx["counts"])))
    d_mean = np.max(np.abs(gp.mean - np.array(fx["mean"])))
    d_x = np.max(np.abs(gp.x_mean - np.array(fx["xMean"])))
    note("counts", d_n)
    note("bin means", d_mean)
    note("bins' mean inputs", d_x)
    assert d_n == 0 and d_mean < 1e-12 and d_x < 1e-14
    assert (gp.n == 1).sum() >= 10 and (gp.n >= 15).sum() >= 3          # the fixture has bins of one sample and of many
    p_floor, p_big = gp.pooled_variance(0.05), gp.pooled_variance(0.5)
    note("pooled variance", max(abs(p_floor - fx["pooled"][0]), abs(p_big - fx["pooled"][1])))
    assert abs(p_floor - fx["pooled"][0]) < 1e-12 and abs(p_big - fx["pooled"][1]) < 1e-12 and p_big == 0.25


@pytest.mark.parametrize("key,sf,ell,min_count", [("curve", 1.5, 0.04, 1), ("curve3", 1.5, 0.04, 3), ("wide", 1.5, 0.15, 1)])
def test_posterior_on_the_published_grid(ns, fx, key, sf, ell, min_count):
    gp = fit(ns, fx)
    mu, sd = gp.posterior(sf, ell, grid_of(fx), 0.05, min_count)
    ref = fx[key]
    d_mu, d_sd = np.max(np.abs(mu - np.array(ref["mean"]))), np.max(np.abs(sd - np.array(ref["std"])))
    note(f"posterior mean ({key})", d_mu)
    note(f"posterior std ({key})", d_sd)
    # A Cholesky solve of a kernel matrix of about a hundred bins (a length scale of 4 cm/s against bins 2 cm/s wide):
    # ill-conditioned, so the tolerance sits well above the differences measured (about 1e-13).
    assert d_mu < 1e-9 and d_sd < 1e-9


def test_the_minimum_count_changes_the_curve_where_the_data_are_thin(ns, fx):
    gp = fit(ns, fx)
    a, _ = gp.posterior(1.5, 0.04, grid_of(fx), 0.05, 1)
    b, sd3 = gp.posterior(1.5, 0.04, grid_of(fx), 0.05, 3)
    thin = np.flatnonzero((gp.n > 0) & (gp.n < 3))
    assert len(thin) >= 5
    assert np.max(np.abs(a - b)) > 0.05                                    # the two curves differ somewhere


def test_a_handful_of_samples_and_none(ns, fx):
    few = ns["BinnedGp1d"](fx["lo"], fx["hi"], fx["bins"])
    for x, y in fx["few"]["samples"]:
        few.add(x, y)
    mu, sd = few.posterior(1.5, 0.04, grid_of(fx), 0.05)
    note("posterior from six samples", max(np.max(np.abs(mu - np.array(fx["few"]["mean"]))), np.max(np.abs(sd - np.array(fx["few"]["std"])))))
    assert np.max(np.abs(mu - np.array(fx["few"]["mean"]))) < 1e-9 and np.max(np.abs(sd - np.array(fx["few"]["std"]))) < 1e-9
    assert abs(few.pooled_variance(0.05) - fx["few"]["pooled"]) < 1e-12
    mu0, sd0 = ns["BinnedGp1d"](fx["lo"], fx["hi"], fx["bins"]).posterior(1.5, 0.04, grid_of(fx), 0.05)
    assert mu0[0] == fx["empty"]["mean"] == 0 and sd0[0] == fx["empty"]["std"] == 1.5      # the prior where it knows nothing
    assert np.all(mu0 == 0) and np.all(sd0 == 1.5)


def test_curve_at_interpolates_and_clamps_like_the_site(ns, fx):
    gp = fit(ns, fx)
    mu, sd = gp.posterior(1.5, 0.04, grid_of(fx), 0.05)
    worst = 0.0
    for x, m, s in fx["curveAt"]:
        worst = max(worst, abs(ns["curve_at"](grid_of(fx), mu, x) - m), abs(ns["curve_at"](grid_of(fx), sd, x) - s))
    note("curve_at", worst)
    assert worst < 1e-9


def test_one_sample_per_bin_is_the_plain_gp_with_the_noise_floor(ns):
    """Closed form of the textbook GP (no binning): with one sample per bin the binned GP is the plain GP with noise
    variance = the floor squared (the pooled variance of bins without two samples)."""
    gp = ns["BinnedGp1d"](-1, 1, 40)
    xs = np.array([-0.81, -0.42, -0.13, 0.07, 0.33, 0.66])
    ys = np.sin(3 * xs)
    for x, y in zip(xs, ys):
        gp.add(x, y)
    grid = (-1.0, 0.05, 41)
    mu, sd = gp.posterior(1.2, 0.15, grid, 0.1)
    g = -1.0 + 0.05 * np.arange(41)
    k = lambda a, b: 1.2 ** 2 * np.exp(-0.5 * ((a[:, None] - b[None, :]) / 0.15) ** 2)
    K = k(xs, xs) + 0.1 ** 2 * np.eye(len(xs))
    Ks = k(xs, g)
    mean_ref = Ks.T @ np.linalg.solve(K, ys)
    var_ref = 1.2 ** 2 - np.sum(Ks * np.linalg.solve(K, Ks), axis=0)
    note("one sample per bin against the textbook GP", max(np.max(np.abs(mu - mean_ref)), np.max(np.abs(sd - np.sqrt(var_ref)))))
    assert np.max(np.abs(mu - mean_ref)) < 1e-9 and np.max(np.abs(sd - np.sqrt(var_ref))) < 1e-9


def test_n_equal_samples_say_as_much_as_one_with_noise_over_root_n(ns):
    gp = ns["BinnedGp1d"](-1, 1, 40)
    xs = np.array([-0.5, 0.01, 0.52])
    for _ in range(4):
        for x in xs:
            gp.add(x, x * x)                       # zero within-bin spread: the pooled variance is the floor squared
    mu, sd = gp.posterior(1.2, 0.15, (-1.0, 0.05, 41), 0.2)
    g = -1.0 + 0.05 * np.arange(41)
    k = lambda a, b: 1.2 ** 2 * np.exp(-0.5 * ((a[:, None] - b[None, :]) / 0.15) ** 2)
    K = k(xs, xs) + (0.2 / 2) ** 2 * np.eye(3)     # noise 0.2 / sqrt(4)
    Ks = k(xs, g)
    assert np.max(np.abs(mu - Ks.T @ np.linalg.solve(K, xs ** 2))) < 1e-9
    assert np.max(np.abs(sd ** 2 - (1.2 ** 2 - np.sum(Ks * np.linalg.solve(K, Ks), axis=0)))) < 1e-9


def test_the_cart_recovers_the_curve_and_the_feed_forward_helps(ns):
    gp = ns["BinnedGp1d"](-ns["V_MAX"], ns["V_MAX"], ns["BINS"])
    ns["run_drive"](ns["speed_schedule"](1, 40), seed=11, learner=gp)
    mu, sd = gp.posterior(ns["KERNEL_SF"], ns["KERNEL_ELL"], ns["GRID"], ns["NOISE_FLOOR"])
    xs = ns["GRID"][0] + ns["GRID"][1] * np.arange(ns["GRID"][2])
    truth = -ns["rail_friction"](0.8, 0.5, xs)
    bulk = (np.abs(xs) > 0.05) & (np.abs(xs) <= 0.9)
    assert np.sqrt(np.mean((mu[bulk] - truth[bulk]) ** 2)) < 0.06
    ff = lambda v: ns["curve_at"](ns["GRID"], mu, v)
    targets = ns["smooth_profile"](21, 20)
    err = lambda feedforward: np.sqrt(np.mean((ns["run_drive"](targets, 121, feedforward=feedforward)[0] - targets) ** 2))
    assert err(ff) < 0.9 * err(None)
