"""The ILC notebook's tools against the site's own TypeScript (tests/fixtures/ilc.json): the lifted plant, the zero-phase
low-pass, P-type updates with a lead, a filter and a limit, the norm-optimal learning matrix and its update, the
spectral norm and the contraction. Then checks against facts of its own: the lifted matrix is the plant's response, the
error of a P-type loop without a filter follows (I - P L), the norm-optimal law lowers the error every trial."""
import math

import numpy as np
import pytest

from nbcode import fixture, load_namespace

NB = "ilc_steering.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("ilc.json")


def note(name, value):
    print(f"[measured] {NB}: {name}: {value:.3g}")


def mx(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def test_the_lifted_plant(ns, fx):
    P = ns["lifted_matrix"](np.array(fx["h"]), fx["n"])
    note("lifted matrix", mx(P.reshape(-1), fx["P"]))
    assert mx(P.reshape(-1), fx["P"]) == 0
    assert np.all(np.triu(P, 1) == 0) and np.all(np.diag(P) == 0)          # lower triangular; relative degree 1
    assert P[15, 0] == 0                                                   # past the 12 given parameters: zero
    # It is the response: the lifted matrix times a unit input at bin 2 is the Markov parameters shifted by 2.
    e2 = np.zeros(fx["n"]); e2[2] = 1
    np.testing.assert_array_equal((P @ e2)[2:14], fx["h"])


def test_the_zero_phase_low_pass(ns, fx):
    lp = fx["lowPass"]
    y, y0 = ns["zero_phase_low_pass"](lp["x"], lp["a"]), ns["zero_phase_low_pass"](lp["x"], 0)
    note("zero-phase filter", max(mx(y, lp["y"]), mx(y0, lp["y0"])))
    assert mx(y, lp["y"]) < 1e-14 and mx(y0, lp["y0"]) == 0 and mx(y0, lp["x"]) == 0     # a = 0 is no filter
    # Unit DC gain: a constant stays. Zero phase: the response to an impulse far from the ends is symmetric about it
    # (the two passes start from their first samples, so the ends are not exactly symmetric; here they hold 1e-6).
    np.testing.assert_allclose(ns["zero_phase_low_pass"](np.full(9, 3.0), 0.7), 3.0, rtol=1e-14)
    impulse = np.zeros(41)
    impulse[20] = 1.0
    f = ns["zero_phase_low_pass"](impulse, 0.5)
    np.testing.assert_allclose(f, f[::-1], atol=1e-5)
    assert np.argmax(f) == 20 and abs(f.sum() - 1.0) < 1e-5
    assert ns["zero_phase_low_pass"]([], 0.4).shape == (0,)


def run_updates(ilc, errors):
    return [ilc.update(e).copy() for e in errors]


@pytest.mark.parametrize("key", ["ptype", "nolead"])
def test_p_type_updates_with_lead_filter_and_limit(ns, fx, key):
    ref = fx[key]
    ilc = ns["Ilc"](fx["n"], gain=ref["gain"], lead=ref["lead"], q=ref.get("q", 0.0), limit=ref["limit"])
    us = run_updates(ilc, fx["errs"])
    worst = max(mx(u, r) for u, r in zip(us, ref["u"]))
    note(f"P-type update ({key}), three trials", worst)
    assert worst < 1e-14
    assert np.max(np.abs(us[-1])) <= ref["limit"] + 1e-15 and ilc.trials == 3
    if key == "nolead":
        assert np.max(np.abs(us[-1])) == ref["limit"]          # the limit is reached and clips


def test_a_p_type_update_by_hand(ns):
    ilc = ns["Ilc"](5, gain=2.0, lead=2)
    u = ilc.update([1, 2, 3, 4, 5.0])
    np.testing.assert_array_equal(u, [6, 8, 10, 0, 0])          # gain * e(k + 2); the last two have nothing 2 ahead
    with pytest.raises(ValueError):
        ilc.update([1, 2])


def test_the_norm_optimal_matrix_and_its_update(ns, fx):
    nn = fx["nn"]
    P = ns["lifted_matrix"](np.array(fx["h"]), nn)
    L, L2 = ns["norm_optimal_gain"](P, 1.0, 0.05), ns["norm_optimal_gain"](P, 1.0, 1.0)
    note("norm-optimal learning matrix", max(mx(L.reshape(-1), fx["Lopt"]), mx(L2.reshape(-1), fx["Lopt2"])))
    assert mx(L.reshape(-1), fx["Lopt"]) < 1e-12 and mx(L2.reshape(-1), fx["Lopt2"]) < 1e-12
    ilc = ns["Ilc"](nn, learning=L, q=fx["norm"]["filter"])
    us = run_updates(ilc, [e[:nn] for e in fx["errs"]])
    worst = max(mx(u, r) for u, r in zip(us, fx["norm"]["u"]))
    note("norm-optimal update, three trials", worst)
    assert worst < 1e-12
    with pytest.raises(ValueError):
        ns["Ilc"](nn, learning=L).update(np.zeros(nn + 1))


def test_the_spectral_norm_and_the_contraction(ns, fx):
    sp = fx["spectral"]
    M = np.array(sp["M"]).reshape(sp["n"], sp["n"])
    sigma = ns["spectral_norm"](M)
    note("spectral norm (power iteration, 200 steps)", abs(sigma - sp["sigma"]))
    assert abs(sigma - sp["sigma"]) < 1e-12
    # The power iteration is close to the exact singular value, not equal: the tolerance is its own accuracy.
    assert abs(sigma - np.linalg.norm(M, 2)) < 1e-3 * np.linalg.norm(M, 2)
    n, nn, c = fx["n"], fx["nn"], fx["contraction"]
    P, Pn = ns["lifted_matrix"](np.array(fx["h"]), n), ns["lifted_matrix"](np.array(fx["h"]), nn)
    got = {
        "pType1": ns["contraction"](ns["p_type_matrix"](n, c["gain"], 1), P, from_=1),
        "pType0": ns["contraction"](ns["p_type_matrix"](n, c["gain"], 0), P, from_=0),
        "normOptimal": ns["contraction"](ns["norm_optimal_gain"](Pn, 1.0, 0.05), Pn),
        "normOptimal2": ns["contraction"](ns["norm_optimal_gain"](Pn, 1.0, 1.0), Pn),
    }
    worst = max(abs(got[k] - c[k]) for k in got)
    note("contraction norms", worst)
    assert worst < 1e-12
    assert got["pType1"] < 1 < got["pType0"]          # a lead of one is contracting on this plant, no lead is not


def test_p_type_matrix_is_the_update_law_as_a_matrix(ns, fx):
    t = fx["pTypeMatrix"]
    L = ns["p_type_matrix"](t["n"], t["gain"], t["lead"])
    assert mx(L.reshape(-1), t["L"]) == 0
    e = np.arange(1.0, 7.0)
    ilc = ns["Ilc"](6, gain=t["gain"], lead=t["lead"])
    np.testing.assert_allclose(ilc.update(e), L @ e, rtol=1e-15)


def test_without_a_filter_the_error_follows_I_minus_P_L(ns, fx):
    """The lifted theory on the model itself: y = P (u + d), e = -y, u <- u + L e; the error obeys e' = (I - P L) e."""
    n = fx["n"]
    P = ns["lifted_matrix"](np.array(fx["h"]), n)
    L = ns["p_type_matrix"](n, 0.5, 1)
    rng = np.random.default_rng(0)
    d = rng.standard_normal(n) * 0.1
    ilc = ns["Ilc"](n, gain=0.5, lead=1)
    e = -(P @ (ilc.u + d))
    for _ in range(4):
        e_next_theory = (np.eye(n) - P @ L) @ e
        ilc.update(e)
        e = -(P @ (ilc.u + d))
        # The last bin has no sample one ahead: L's last row is zero in the matrix and the update leaves that bin alone, as here.
        assert mx(e, e_next_theory) < 1e-12


def test_norm_optimal_lowers_the_error_every_trial_on_the_model(ns, fx):
    n = fx["nn"]
    P = ns["lifted_matrix"](np.array(fx["h"]), n)
    L = ns["norm_optimal_gain"](P, 1.0, 0.05)
    d = np.sin(np.arange(n) / 2.0) * 0.1
    ilc = ns["Ilc"](n, learning=L)
    norms = []
    for _ in range(8):
        e = -(P @ (ilc.u + d))
        norms.append(np.linalg.norm(e))
        ilc.update(e)
    assert all(b <= a + 1e-12 for a, b in zip(norms, norms[1:]))
    assert norms[-1] < 0.5 * norms[0]


def test_the_notebooks_laps_learn_the_unmodelled_steering(ns):
    ns["ROAD"]  # built by the road cell
    P_nom = ns["lifted_matrix"](ns["bin_mean_markov"](ns["V_NOM"], ns["N"]), ns["N"])
    assert np.all(np.diag(P_nom) > 0)                               # the bin mean answers inside the bin
    assert abs(ns["bin_mean_markov"](ns["V_NOM"], ns["N"]).sum() - (ns["V_NOM"] + 1) / ns["STIFFNESS"]) < 1e-9   # static gain 1/k_e
    rng = np.random.default_rng(1)
    base = ns["drive_lap"](np.zeros(ns["N"]), rng, noise=0.0, ice=False)[1]
    ilc = ns["Ilc"](ns["N"], gain=0.6 / (ns["V_NOM"] + 1) * ns["STIFFNESS"], lead=2, q=0.2, limit=math.radians(3))
    for _ in range(8):
        measured, true = ns["drive_lap"](ilc.u, rng, noise=0.0, ice=False)
        ilc.update(-measured)
    assert np.sqrt(np.mean(true ** 2)) < 0.4 * np.sqrt(np.mean(base ** 2))
