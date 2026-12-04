// Parity tests: the C++ iLQR against the site's TypeScript (tests/fixtures/ilqr.json, written by the site's
// tests/cpp/fixtures.test.ts). Each check says what is compared, and its tolerance comes from the largest difference
// measured (README, "Parity with the site"); the program prints the largest difference seen per check when it ends.
#include "ilqr.hpp"

#include "fixtures.hpp"

#include <gtest/gtest.h>

using namespace cenovec::ilqr;
using namespace cenovec::test;

namespace {

// Tolerances. The dynamics are the same operations in the same order, differing only in the last bit of sin and cos
// (glibc against V8). The Jacobians divide a difference of two nearby steps by 2e-6, which multiplies that last bit by
// about 1e6, so they are looser. The backward pass and the solve inherit the Jacobians' error.
constexpr double kDynamicsTol = 1e-12;
constexpr double kJacobianTol = 1e-8;
constexpr double kCostTol = 1e-12;
constexpr double kLqrTol = 1e-10;
constexpr double kGainTol = 1e-6;     // relative to max(1, |value|)
constexpr double kSolveCostTol = 1e-8;   // relative to max(1, |value|); measured 3.9e-10
constexpr double kSolveForceTol = 1e-5;  // forces: the Jacobians' 1e-9 reaches them through the feedback; measured 6.5e-7 (fast-spin)
constexpr double kSolveTrajTol = 1e-6;   // measured 1.3e-8

State to_state(const Json& j) {
  const std::vector<double> v = numbers(j);
  return State(v[0], v[1], v[2], v[3]);
}

std::vector<State> to_states(const Json& j) {
  std::vector<State> out;
  for (const Json& row : j) out.push_back(to_state(row));
  return out;
}

std::vector<double> state_values(const State& s) { return {s(0), s(1), s(2), s(3)}; }

const Json& fixture() {
  static const Json j = load_fixture("ilqr.json");
  return j;
}

CartPoleParams params_of(const Json& j) {
  return {j.at("cartMass").get<double>(), j.at("poleMass").get<double>(), j.at("halfLength").get<double>(),
          j.at("gravity").get<double>()};
}

std::vector<BoundedConstraint> constraints_of(const Json& j) {
  std::vector<BoundedConstraint> out;
  for (const Json& c : j) {
    BoundedConstraint b;
    b.variable = c.at("variable").get<std::string>() == "state" ? BoundedConstraint::Variable::State
                                                                : BoundedConstraint::Variable::Input;
    b.dims = c.at("dims").get<std::vector<int>>();
    b.lower = numbers(c.at("lower"));
    b.upper = numbers(c.at("upper"));
    out.push_back(b);
  }
  return out;
}

// The options of a fixture case, over the base options the generator uses (horizon 20, 15 Hz, Q = diag(5, .1, 5, .1)).
IlqrOptions options_of(const Json& overrides) {
  IlqrOptions o;
  o.horizon = 20;
  o.dt = 1.0 / 15.0;
  o.q = State(5.0, 0.1, 5.0, 0.1);
  o.r = 0.1;
  o.params = params_of(fixture().at("params"));
  o.constraints = default_constraints();
  if (overrides.contains("r")) o.r = overrides.at("r").get<double>();
  if (overrides.contains("maxIterations")) o.max_iterations = overrides.at("maxIterations").get<int>();
  if (overrides.contains("tol")) o.tolerance = overrides.at("tol").get<double>();
  if (overrides.contains("penalty")) o.penalty = overrides.at("penalty").get<double>();
  if (overrides.contains("margin")) o.margin = overrides.at("margin").get<double>();
  if (overrides.contains("constraints")) o.constraints = constraints_of(overrides.at("constraints"));
  if (overrides.contains("guessK") && !overrides.at("guessK").is_null()) {
    const std::vector<double> k = numbers(overrides.at("guessK"));
    o.guess = [k](const State& x, const State& ref) {
      double u = 0.0;
      for (int i = 0; i < 4; ++i) u -= k[static_cast<std::size_t>(i)] * (x(i) - ref(i));
      return u;
    };
  }
  return o;
}

std::vector<State> expanded_refs(const Json& refs, int horizon) {
  std::vector<State> r = to_states(refs);
  std::vector<State> out;
  for (int k = 0; k <= horizon; ++k) out.push_back(r[std::min(static_cast<std::size_t>(k), r.size() - 1)]);
  return out;
}

}  // namespace

TEST(IlqrDynamics, AccelerationsRodBoxAndTap) {
  const CartPoleParams p = params_of(fixture().at("params"));
  for (const Json& row : fixture().at("dynamics")) {
    const State x = to_state(row.at("x"));
    const double u = row.at("u").get<double>();
    const auto rod = accelerations(x, u, p, Inertia::Rod);
    const auto box = accelerations(x, u, p, Inertia::Box);
    const auto tap = accelerations(x, u, p, Inertia::Rod, Tap{0.4, -0.2});
    expect_vector_near("accelerations, rod", {rod[0], rod[1]}, numbers(row.at("accel_rod")), kDynamicsTol);
    expect_vector_near("accelerations, box", {box[0], box[1]}, numbers(row.at("accel_box")), kDynamicsTol);
    expect_vector_near("accelerations, with a tap", {tap[0], tap[1]}, numbers(row.at("accel_tap")), kDynamicsTol);
  }
}

TEST(IlqrDynamics, Rk4StepAndPlantStep) {
  const CartPoleParams p = params_of(fixture().at("params"));
  const double dt = fixture().at("dt").get<double>();
  for (const Json& row : fixture().at("dynamics")) {
    const State x = to_state(row.at("x"));
    const double u = row.at("u").get<double>();
    expect_vector_near("RK4 step (rod)", state_values(step_rk4(x, u, p, dt, Inertia::Rod)), numbers(row.at("rk4_rod")),
                       kDynamicsTol);
    expect_vector_near("plant step (box, semi-implicit Euler)", state_values(step_physics(x, u, p, dt, Inertia::Box)),
                       numbers(row.at("physics_box")), kDynamicsTol);
    expect_vector_near("plant step (rod, with a tap)", state_values(step_physics(x, u, p, dt, Inertia::Rod, Tap{0.4, -0.2})),
                       numbers(row.at("physics_rod_tap")), kDynamicsTol);
  }
}

TEST(IlqrDynamics, JacobiansByCentralDifferences) {
  IlqrOptions o = options_of(Json::object());
  o.horizon = 1;  // linearize() works along a trajectory of `horizon` steps; one is a single point
  const Ilqr planner(o);
  for (const Json& row : fixture().at("dynamics")) {
    const Linearization lin = planner.linearize({to_state(row.at("x"))}, {row.at("u").get<double>()});
    const Json& a = row.at("A");
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j) {
        expect_near("Jacobian A", lin.a[0](i, j), number(a[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]), kJacobianTol);
      }
    }
    expect_vector_near("Jacobian B", state_values(lin.b[0]), numbers(row.at("B")), kJacobianTol);
  }
}

TEST(IlqrCost, StageTerminalAndStatePenalty) {
  const Json& cost = fixture().at("cost");
  IlqrOptions o = options_of(cost.at("options"));
  const Ilqr planner(o);
  for (const Json& row : cost.at("rows")) {
    const State x = to_state(row.at("x"));
    const State ref = to_state(row.at("ref"));
    const double u = row.at("u").get<double>();
    expect_near("stage cost", planner.stage_cost(x, u, ref), number(row.at("stage")), kCostTol, true);
    expect_near("terminal cost", planner.terminal_cost(x, ref), number(row.at("terminal")), kCostTol, true);
    const Penalty p = planner.penalty(x);
    expect_near("penalty value", p.value, number(row.at("penalty").at("c")), kCostTol, true);
    expect_vector_near("penalty gradient", state_values(p.gradient), numbers(row.at("penalty").at("g")), kCostTol);
    expect_vector_near("penalty curvature", state_values(p.curvature), numbers(row.at("penalty").at("h")), kCostTol);
  }
}

TEST(IlqrLqr, LinearizationDiscretizationAndGain) {
  const CartPoleParams p = params_of(fixture().at("params"));
  const Json& lqr = fixture().at("lqr");
  const LinearModel c = linearization(p);
  const LinearModel d = discretize_euler(c, fixture().at("dt").get<double>());
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      const auto ii = static_cast<std::size_t>(i);
      const auto jj = static_cast<std::size_t>(j);
      expect_near("continuous A", c.a(i, j), number(lqr.at("A")[ii][jj]), kDynamicsTol);
      expect_near("Euler Ad", d.a(i, j), number(lqr.at("Ad")[ii][jj]), kDynamicsTol);
    }
    expect_near("continuous B", c.b(i), number(lqr.at("B")[static_cast<std::size_t>(i)][0]), kDynamicsTol);
    expect_near("Euler Bd", d.b(i), number(lqr.at("Bd")[static_cast<std::size_t>(i)][0]), kDynamicsTol);
  }
  for (const Json& g : lqr.at("gains")) {
    const std::vector<double> q = numbers(g.at("q"));
    const Feedback k = lqr_gain(p, g.at("dt").get<double>(), State(q[0], q[1], q[2], q[3]), g.at("r").get<double>());
    expect_vector_near("LQR gain (Riccati iteration against the site's solver)", {k(0), k(1), k(2), k(3)},
                       numbers(g.at("K")), kLqrTol, true);
  }
}

TEST(IlqrConstraints, DefaultsAreTheBenchmarks) {
  const auto c = default_constraints();
  ASSERT_EQ(c.size(), 2U);
  EXPECT_EQ(c[0].lower[0], -10.0);
  EXPECT_EQ(c[0].upper[0], 10.0);
  // The state bounds are float32 numbers, as upstream stores them: 4.8 is not exactly 4.8 as a double.
  EXPECT_EQ(c[1].upper[0], static_cast<double>(4.8F));
  EXPECT_NE(c[1].upper[0], 4.8);
  EXPECT_EQ(c[1].lower[2], -static_cast<double>(static_cast<float>(3.14159265358979323846)));
}

// One backward pass at every recorded iteration of every case: the same trajectory in, the same gains out.
TEST(IlqrBackwardPass, GainsAndPredictedDecreaseAtEveryIteration) {
  int passes = 0;
  int retries = 0;
  for (const Json& c : fixture().at("cases")) {
    const Json& options = c.at("options");
    for (const Json& run : c.at("runs")) {
      const IlqrOptions o = options_of(options);
      const std::vector<State> refs = expanded_refs(run.at("refs"), o.horizon);
      for (const Json& event : run.at("events")) {
        if (event.at("stage").get<std::string>() != "backward") continue;
        Ilqr planner(o);
        planner.set_regularization(event.at("mu").get<double>());
        const std::vector<State> xs = to_states(event.at("xs"));
        const std::vector<double> u = numbers(event.at("u"));
        const Linearization lin = planner.linearize(xs, u);
        const BackwardPass pass = planner.backward_pass(xs, u, refs, lin);
        const bool failed = event.at("fail").get<bool>();
        EXPECT_EQ(pass.ok, !failed) << c.at("name") << ": whether the pass succeeded";
        ++passes;
        if (failed) {
          ++retries;
          continue;  // the TypeScript's partial arrays from a failed pass are not meaningful
        }
        expect_vector_near("backward pass: feedforward k", pass.k, numbers(event.at("kff")), kGainTol, true);
        for (std::size_t k = 0; k < pass.gain.size(); ++k) {
          const Feedback& g = pass.gain[k];
          expect_vector_near("backward pass: feedback K", {g(0), g(1), g(2), g(3)}, numbers(event.at("Kfb")[k]), kGainTol,
                             true);
        }
        expect_near("backward pass: predicted decrease dV1", pass.dv1, number(event.at("dV")[0]), kGainTol, true);
        expect_near("backward pass: predicted decrease dV2", pass.dv2, number(event.at("dV")[1]), kGainTol, true);
        if (event.contains("A") && !event.at("A").is_null()) {
          // At iteration 0 the fixture also holds the Jacobians the pass was built on.
          for (std::size_t k = 0; k < lin.a.size(); ++k) {
            for (int i = 0; i < 4; ++i) {
              for (int j = 0; j < 4; ++j) {
                expect_near("Jacobian A along the first trajectory", lin.a[k](i, j),
                            number(event.at("A")[k][static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]), kJacobianTol);
              }
            }
            expect_vector_near("Jacobian B along the first trajectory", state_values(lin.b[k]), numbers(event.at("B")[k]),
                               kJacobianTol);
          }
        }
      }
    }
  }
  EXPECT_GT(passes, 50) << "the fixture should hold many backward passes";
  EXPECT_GT(retries, 2) << "the fixture should include failed passes (the regularization retry)";
}

// Guards the fixture itself: the line search backs off in some case, and stalls in another, so the tests of the whole
// solve below exercise those branches.
TEST(IlqrFixtures, CoverTheLineSearchBranches) {
  int halved = 0;
  int stalled = 0;
  for (const Json& c : fixture().at("cases")) {
    for (const Json& run : c.at("runs")) {
      for (const Json& event : run.at("events")) {
        const std::string stage = event.at("stage").get<std::string>();
        if (stage == "accept" && event.at("alpha").get<double>() < 1.0) ++halved;
        if (stage == "stalled") ++stalled;
      }
    }
  }
  EXPECT_GE(halved, 1);
  EXPECT_GE(stalled, 1);
}

// Whole solves from fixed starts, a receding horizon in one case (the warm start and mu carry over between solves).
TEST(IlqrSolve, IterationsCostAndTrajectory) {
  for (const Json& c : fixture().at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    const IlqrOptions o = options_of(c.at("options"));
    Ilqr planner(o);
    int run_index = 0;
    for (const Json& run : c.at("runs")) {
      // The regularization carried in from the earlier solves is the one the TypeScript's first backward pass used.
      for (const Json& event : run.at("events")) {
        if (event.at("stage").get<std::string>() != "backward") continue;
        expect_near("regularization mu entering a solve", planner.regularization(), event.at("mu").get<double>(), 1e-18);
        break;
      }
      const Solution got = planner.solve(to_state(run.at("x0")), to_states(run.at("refs")));
      const Json& want = run.at("solution");
      const std::string tag = name + " #" + std::to_string(run_index++);
      EXPECT_EQ(got.iterations, want.at("iterations").get<int>()) << tag << ": iterations";
      EXPECT_EQ(got.status == Solution::Status::Converged, want.at("status").get<std::string>() == "converged")
          << tag << ": status";
      expect_near("solve cost: " + name, got.cost, number(want.at("cost")), kSolveCostTol, true);
      expect_vector_near("solve forces: " + name, got.u, numbers(want.at("u")), kSolveForceTol, true);
      ASSERT_EQ(got.x.size(), want.at("x").size()) << tag;
      for (std::size_t k = 0; k < got.x.size(); ++k) {
        expect_vector_near("solve trajectory: " + name, state_values(got.x[k]), numbers(want.at("x")[k]), kSolveTrajTol, true);
      }
    }
  }
}

// Properties that hold without the fixture: the solver lowers the cost, and holds the force limit.
TEST(IlqrSolve, LowersTheCostOfTheZeroPlanAndHoldsTheForceLimit) {
  IlqrOptions o = options_of(Json::object());
  o.max_iterations = 20;
  Ilqr planner(o);
  IlqrOptions none = o;
  none.max_iterations = 0;
  const State x0(-2.0, 0.0, 0.2, 0.0);
  const std::vector<State> refs{State(2.0, 0.0, 0.0, 0.0)};
  const Solution zero_plan = Ilqr(none).solve(x0, refs);
  const Solution plan = planner.solve(x0, refs);
  EXPECT_LT(plan.cost, zero_plan.cost);
  for (const double u : plan.u) {
    EXPECT_LE(std::abs(u), 10.0 + 1e-12);
  }
}

TEST(IlqrSolve, RejectsAHorizonOfZero) {
  IlqrOptions o = options_of(Json::object());
  o.horizon = 0;
  EXPECT_THROW(Ilqr{o}, std::invalid_argument);
}
