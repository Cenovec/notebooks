"""The Q-learning notebook's pieces against the site's own TypeScript (tests/fixtures/lstdq.json), written by
tests/learning/notebookFixtures.test.ts of the site: the cart-pole's linearization and LQR, the quadratic features and the
policy's feature map, LSTD-Q's sums and solution (the direct estimator and the gain-independent sums), the greedy gain
and the decrease test on a passing and a refusing case, and on a Q-function learned from 33,000 real transitions of the
rig. Then checks the notebook's code against facts of its own (the Lyapunov decrease identity, the Lyapunov cost)."""
import math

import numpy as np
import pytest

from nbcode import fixture, load_namespace

NB = "lstdq_lqr.ipynb"


@pytest.fixture(scope="module")
def ns():
    return load_namespace(NB)


@pytest.fixture(scope="module")
def fx():
    return fixture("lstdq.json")


def rel(a, b):
    """Largest difference relative to the larger of 1 and the largest entry of the reference."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


def inf_if_none(x):
    return math.inf if x is None else x


def note(name, value):
    print(f"[measured] {NB}: {name}: {value:.3g}")


def test_the_cart_pole_model_and_its_lqr_are_the_sites(ns, fx):
    A, B = ns["linearize"]()
    Ad, Bd = ns["discretize"](A, B, ns["Ts"])
    _, K = ns["dare"](Ad, Bd, ns["Q_COST"], ns["R_COST"])
    dA, dB, dAd, dBd, dK = rel(A, fx["A"]), rel(B, fx["B"]), rel(Ad, fx["Ad"]), rel(Bd, fx["Bd"]), rel(K[0], fx["K0"])
    note("linearization A, B", max(dA, dB))
    note("discretization Ad, Bd", max(dAd, dBd))
    note("LQR gain", dK)
    assert dA < 1e-7 and dB < 1e-7          # central differences with h = 1e-6: rounding of order eps / h
    assert dAd < 1e-9 and dBd < 1e-9
    assert dK < 1e-8
    np.testing.assert_allclose(ns["K_SHEET"], fx["K0"], rtol=1e-8)


def test_features_and_the_policys_feature_map(ns, fx):
    f = fx["features"]
    assert ns["feature_count"](5) == f["count"] == 16
    phi = ns["quad_features"](f["w"])
    note("quadratic features", rel(phi, f["phi"]))
    assert rel(phi, f["phi"]) < 1e-15
    np.testing.assert_allclose(ns["quad_features_batch"](np.array([f["w"]]))[0], phi, rtol=0, atol=0)
    m = fx["policyFeatureMap"]
    T = ns["policy_feature_map"](np.array(m["K"]), 4)
    note("policy feature map T_K", rel(T.reshape(-1), m["T"]))
    assert T.shape == (m["rows"], m["cols"])
    assert rel(T.reshape(-1), m["T"]) < 1e-15
    # What T_K is for: phi([z; -K z]) = T_K psi(z).
    z = np.array([0.3, -0.2, 0.1, 0.5])
    w = np.concatenate([z, [-np.array(m["K"]) @ z]])
    np.testing.assert_allclose(T @ ns["quad_features"](z), ns["quad_features"](w), rtol=1e-12)


def stats_from(ns, fx, forgetting=1.0, batch=False):
    s = ns["LstdQStats"](4, 1, 1.0, forgetting)
    T = fx["transitions"]
    if batch:
        s.add_batch([t["w"] for t in T], [t["cost"] for t in T], [t["zNext"] for t in T])
    else:
        for t in T:
            s.add(t["w"], t["cost"], t["zNext"])
    return s


@pytest.mark.parametrize("batch", [False, True], ids=["one by one", "in a batch"])
def test_the_sums_and_the_least_squares_solution(ns, fx, batch):
    s = stats_from(ns, fx, batch=batch)
    ref = fx["stats"]
    d1, d2, db = rel(s.S1.reshape(-1), ref["S1"]), rel(s.S2.reshape(-1), ref["S2"]), rel(s.b, ref["b"])
    note(f"sums S1, S2, b ({'batch' if batch else 'one by one'}, 3000 samples)", max(d1, d2, db))
    # Sums of 3000 products of up to ~1e1: a few units in the last place of the largest entry.
    assert max(d1, d2, db) < 1e-12 and s.weight == ref["weight"] == 3000
    H, c = s.solve_for(np.array(fx["K0"]))
    ref = fx["solveFor"]
    dH, dc = rel(H, ref["H"]), abs(c - ref["c"])
    note("H of the data sheet gain", dH)
    note("average cost of the data sheet gain", dc)
    assert dH < 1e-8 and dc < 1e-9


def test_forgetting_weighs_old_samples_down_the_same_way(ns, fx):
    ref = fx["forgetting"]
    for batch in (False, True):
        s = stats_from(ns, fx, forgetting=ref["value"], batch=batch)
        d = max(rel(s.S1.reshape(-1), ref["S1"]), rel(s.b, ref["b"]), abs(s.weight - ref["weight"]))
        note(f"sums with forgetting ({'batch' if batch else 'one by one'})", d)
        # One by one, the same multiplications in the same order; in a batch the weights are powers (lam ** k), which
        # round differently over 3000 steps.
        assert d < (1e-10 if batch else 1e-12)
    H, c = s.solve_for(np.array(fx["K0"]))
    note("H with forgetting", rel(H, ref["H"]))
    assert rel(H, ref["H"]) < 1e-8 and abs(c - ref["c"]) < 1e-9


def test_the_direct_estimator_agrees_with_the_sums_and_with_the_site(ns, fx):
    T = fx["transitions"]
    W, C, ZN = np.array([t["w"] for t in T]), np.array([t["cost"] for t in T]), np.array([t["zNext"] for t in T])
    K0 = np.array(fx["K0"])
    H, c = ns["lstdq_direct"](W, C, ZN, K0, 1.0)
    d_site = rel(H, fx["direct"]["H"])
    Hs, cs = stats_from(ns, fx).solve_for(K0)
    d_own = rel(H, Hs)
    note("direct estimator against the site's LstdQ", d_site)
    note("direct estimator against the gain-independent sums", d_own)
    assert d_site < 1e-8 and abs(c - fx["direct"]["c"]) < 1e-9
    assert d_own < 1e-8 and abs(c - cs) < 1e-9


def step_toward(ns, H, K0, trust=0.15):
    greedy = ns["improve"](H, 4)[0]
    share = min(1.0, trust * np.linalg.norm(K0) / np.linalg.norm(greedy - K0))
    return greedy, share, K0 + share * (greedy - K0)


def test_greedy_gain_step_and_the_decrease_test_on_the_short_batch(ns, fx):
    K0 = np.array(fx["K0"])
    H, _ = stats_from(ns, fx).solve_for(K0)
    greedy, share, Kstep = step_toward(ns, H, K0)
    ref = fx["solveFor"]
    note("greedy gain from 3000 samples", rel(greedy, ref["greedy"]))
    assert rel(greedy, ref["greedy"]) < 1e-7 and abs(share - ref["share"]) < 1e-9 and rel(Kstep, ref["Kstep"]) < 1e-7
    # With 30 s of data P_K is not positive definite: the ratio is infinite and the test refuses, as the site's does.
    rho = ns["decrease_ratio"](H, ns["G_COST"], 1.0, K0, Kstep)
    assert inf_if_none(ref["rhoStep"]) == math.inf and rho == math.inf
    assert not rho < fx["threshold"]


def test_the_decrease_test_on_a_q_function_learned_from_33000_transitions(ns, fx):
    L = fx["long"]
    K0 = np.array(fx["K0"])
    s = ns["LstdQStats"](4, 1, 1.0)
    s.S1, s.S2, s.b, s.weight = np.array(L["S1"]).reshape(s.p, s.p), np.array(L["S2"]).reshape(s.p, s.q), np.array(L["b"]), L["weight"]
    H, c = s.solve_for(K0)
    greedy, share, Kstep = step_toward(ns, H, K0)
    rho_step = ns["decrease_ratio"](H, ns["G_COST"], 1.0, K0, Kstep)
    rho_full = ns["decrease_ratio"](H, ns["G_COST"], 1.0, K0, greedy)
    note("H (33000 samples)", rel(H, L["H"]))
    note("greedy gain (33000 samples)", rel(greedy, L["greedy"]))
    note("decrease ratio of the 15 % step", abs(rho_step - L["rhoStep"]))
    note("decrease ratio of the full greedy step", abs(rho_full - L["rhoFull"]))
    # A learned H is ill-conditioned (features that differ by orders of magnitude): the tolerance is looser than for the sums.
    assert rel(H, L["H"]) < 1e-6 and rel(greedy, L["greedy"]) < 1e-6 and abs(share - L["share"]) < 1e-8
    assert abs(rho_step - L["rhoStep"]) < 1e-8 and abs(rho_full - L["rhoFull"]) < 1e-8
    assert rho_step < fx["threshold"]                 # this learned Q-function passes the test: the step is taken
    assert not rho_full >= 1.0 or rho_full < 1.0 + 1e-6


def test_verdicts_on_exact_q_functions_at_three_discounts_and_on_a_bad_step(ns, fx):
    Ad, Bd = np.array(fx["Ad"]), np.array(fx["Bd"])
    Btrue = 0.5 * Bd
    Q, R, G, K0 = np.array(fx["Q"]), np.array(fx["R"]), ns["G_COST"], np.array(fx["K0"])
    worst = 0.0
    for v in fx["verdicts"]:
        H = ns["model_q"](Ad, Btrue, Q, R, K0, v["gamma"])
        _, _, Kn = step_toward(ns, H, K0)
        rho = ns["decrease_ratio"](H, G, v["gamma"], K0, Kn)
        worst = max(worst, abs(rho - v["rho"]), rel(Kn, v["Knew"]))
        # Only the undiscounted test passes: with a discount below 1 a slow mode can grow while the cost falls.
        assert (rho < fx["threshold"]) == (v["gamma"] == 1), (v["gamma"], rho)
    note("decrease ratio and step on exact Q-functions", worst)
    assert worst < 1e-8
    H = ns["model_q"](Ad, Btrue, Q, R, K0, 1.0)
    greedy = ns["improve"](H, 4)[0]
    Kbad = K0 - 0.5 * (greedy - K0)                    # a gain moved against the greedy direction
    rho = ns["decrease_ratio"](H, G, 1.0, K0, Kbad)
    note("decrease ratio of a bad step", abs(rho - fx["bad"]["rho"]))
    assert abs(rho - fx["bad"]["rho"]) < 1e-8 and rel(Kbad, fx["bad"]["Knew"]) < 1e-8
    assert rho > 1.0 and not rho < fx["threshold"]    # the test refuses it


def test_the_best_gain_for_the_rig_is_the_sites(ns, fx):
    Ad, Bd = np.array(fx["Ad"]), np.array(fx["Bd"])
    P, K = ns["dare"](Ad, 0.5 * Bd, ns["Q_COST"], ns["R_COST"])
    note("LQR gain of the rig", rel(K[0], fx["optimum"]["K"]))
    assert rel(K[0], fx["optimum"]["K"]) < 1e-8 and rel(P, fx["optimum"]["P"]) < 1e-8
    np.testing.assert_allclose(ns["K_BEST"], fx["optimum"]["K"], rtol=1e-8)


def test_the_decrease_identity_holds_on_the_known_plant(ns, fx):
    """With the exact H of a gain on a noise-free plant, V_K(z+) = z' N z for the plant under ANY gain K' (the Bellman
    equation at gamma = 1), so the worst growth of V_K in one step is exactly the decrease ratio. This checks the
    notebook's N and rho without the site's code."""
    Ad, Bd = np.array(fx["Ad"]), 0.5 * np.array(fx["Bd"])
    K, Q, R, G = np.array(fx["K0"]), np.array(fx["Q"]), np.array(fx["R"]), ns["G_COST"]
    H = ns["model_q"](Ad, Bd, Q, R, K, 1.0)
    P = ns["value_matrix"](H, K)
    Knew = K + 0.3 * (ns["improve"](H, 4)[0] - K)
    rho = ns["decrease_ratio"](H, G, 1.0, K, Knew)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(2000):
        z = rng.standard_normal(4) * np.array([0.1, 0.5, 0.05, 0.5])
        zn = (Ad - Bd @ Knew[None, :]) @ z
        ratio = (zn @ P @ zn) / (z @ P @ z)
        worst = max(worst, ratio)
        assert ratio <= rho + 1e-9
    # And the largest ratio is attained: the top generalized eigenvector of (N, P).
    Acl = Ad - Bd @ Knew[None, :]
    top = np.max(np.linalg.eigvals(np.linalg.solve(P, Acl.T @ P @ Acl)).real)
    note("decrease ratio against the generalized eigenvalue of the closed loop", abs(rho - top))
    assert abs(rho - top) < 1e-9 and worst <= rho


def test_the_average_cost_solves_its_lyapunov_equation(ns):
    K = ns["K_SHEET"]
    Acl = ns["Ad"] - ns["Bd_true"] @ K[None, :]
    Qc = ns["Q_COST"] + ns["R_COST"][0, 0] * np.outer(K, K)
    P = np.zeros((4, 4))
    for _ in range(40000):                                          # P = Acl' P Acl + Qc by iteration
        P = Acl.T @ P @ Acl + Qc
    W = np.diag(ns["PUSH"] ** 2)
    expected = float(np.trace(P @ W))
    note("average cost against the iterated Lyapunov equation", abs(ns["average_cost"](K) - expected))
    assert abs(ns["average_cost"](K) - expected) < 1e-9
    assert ns["average_cost"](np.zeros(4)) == math.inf              # the open loop is unstable


def test_the_learner_lowers_the_cost_of_the_gain_on_the_rig(ns):
    learner = ns["QLearner"](ns["K_SHEET"])
    costs = ns["train"](learner, 10, 30.0, seed=1)
    assert costs[-1] < 0.9 * costs[0]
    assert costs[-1] >= ns["average_cost"](ns["K_BEST"]) - 1e-12      # nothing beats the oracle
    assert learner.accepted > 0
    # The test refuses a discounted learner almost completely.
    refused = ns["QLearner"](ns["K_SHEET"], gamma=0.99)
    ns["train"](refused, 6, 30.0, seed=1)
    assert refused.accepted == 0 and refused.rejected > 0
