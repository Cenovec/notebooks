// iLQR for the constrained cart-pole, in a receding horizon.
//
// This is a port, line for line in its logic, of the site's TypeScript (src/tasks/constrained-cartpole/ilqr.ts and
// model.ts). Read docs/ilqr.md first: it walks through every function below and says why it is written the way it is.
//
// The problem: choose forces u_0 ... u_{T-1} that minimise
//     sum_k 0.5 (x_k - r_k)' Q (x_k - r_k) + 0.5 R u_k^2  +  the same state cost at k = T,
// for x_{k+1} = f(x_k, u_k) (one RK4 step of the cart-pole), with |u| <= force limit. iLQR improves a guess of the force
// sequence by repeating two passes:
//   backward pass: linearise f and quadratise the cost along the current trajectory, and solve the resulting LQR
//                  problem backwards in time, which gives a feedforward k_t and a feedback K_t for every step;
//   forward pass:  roll the real nonlinear model out with u_t = ubar_t + alpha k_t + K_t (x_t - xbar_t), halving alpha
//                  until the cost falls (a backtracking line search).
//
// References: Li and Todorov, "Iterative linear quadratic regulator design for nonlinear biological movement systems",
// ICINCO 2004; Tassa, Erez and Todorov, "Synthesis and stabilization of complex behaviors through online trajectory
// optimization", IROS 2012 (the regularised backward pass, the line search); Tassa, Mansard and Todorov,
// "Control-limited differential dynamic programming", ICRA 2014 (the force bound).
#pragma once

#include <Eigen/Dense>

#include <array>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace cenovec::ilqr {

// (x, xdot, theta, thetadot): cart position, cart speed, pole angle (zero upright, positive towards +x), angular speed.
inline constexpr int kStates = 4;
using State = Eigen::Matrix<double, kStates, 1>;
using StateMatrix = Eigen::Matrix<double, kStates, kStates>;
using Feedback = Eigen::Matrix<double, 1, kStates>;  // one force, so a gain is a row

// ---------------------------------------------------------------------------------------------------------------------
// The cart-pole (safe-control-gym's, task 140 on the site)

struct CartPoleParams {
  double cart_mass = 1.0;
  double pole_mass = 0.1;
  double half_length = 0.5;  // pivot to the pole's centre, m (the pole is 1 m long)
  double gravity = 9.8;
};

// The pole's inertia about its centre is a slender rod's in the controllers' model and the URDF box's in the plant that
// the benchmark simulates; the two differ by 0.25 %. iLQR plans on the rod ("prior") model.
enum class Inertia { Box, Rod };

// A tap on the pole's centre (the benchmark's "dynamics" disturbance), N in x and z. Zero in the controllers' model.
struct Tap {
  double fx = 0.0;
  double fz = 0.0;
};

double pole_inertia(const CartPoleParams& p, Inertia model);

// (xdd, thdd) at state s under cart force F: Lagrange's equations, a 2 x 2 mass matrix inverted by Cramer's rule.
std::array<double, 2> accelerations(const State& s, double force, const CartPoleParams& p, Inertia inertia,
                                    Tap tap = {});

// One classical RK4 step of length dt. This is the step the iLQR plans with (Inertia::Rod).
State step_rk4(const State& s, double force, const CartPoleParams& p, double dt, Inertia inertia = Inertia::Rod);

// One step of the benchmark's plant: semi-implicit Euler (velocities first, then positions with the new velocities).
State step_physics(const State& s, double force, const CartPoleParams& p, double dt, Inertia inertia = Inertia::Box,
                   Tap tap = {});

// The continuous linearisation about the upright (A, B) of the rod model, and its Euler discretisation.
struct LinearModel {
  StateMatrix a = StateMatrix::Zero();
  State b = State::Zero();
};
LinearModel linearization(const CartPoleParams& p);
LinearModel discretize_euler(const LinearModel& continuous, double dt);

// The discrete LQR gain (u = -K (x - xref)) for the Euler-discretised linearisation: the benchmark's LQR. The iLQR
// uses it only to roll out a first guess of the forces. Solved by iterating the Riccati recursion to a fixed point.
Feedback lqr_gain(const CartPoleParams& p, double dt, const State& q_diag, double r);

// ---------------------------------------------------------------------------------------------------------------------
// Constraints

// One bounded constraint lb <= v <= ub, as the benchmark states it. A state constraint names the state indices it bounds.
struct BoundedConstraint {
  enum class Variable { State, Input };
  Variable variable = Variable::Input;
  std::vector<int> dims;
  std::vector<double> lower;
  std::vector<double> upper;
};

// The benchmark's defaults: the force at +-force_limit and the state at the observation space's bounds (stored as float32,
// as upstream stores them).
std::vector<BoundedConstraint> default_constraints(double force_limit = 10.0);

// ---------------------------------------------------------------------------------------------------------------------
// The solver

struct IlqrOptions {
  int horizon = 20;
  double dt = 1.0 / 15.0;
  State q = State::Ones();  // diagonal of Q
  double r = 0.1;
  CartPoleParams params;  // the prior (design) parameters
  std::vector<BoundedConstraint> constraints;
  // The weight on the squared amount a state is past its limit. 0 leaves the state limits out of the cost.
  double penalty = 0.0;
  // Plan this far inside the limits, as a share of each: the penalty starts there.
  double margin = 0.0;
  int max_iterations = 15;
  // A controller whose rollout gives the first plan (zero force is a poor start when the force saturates).
  std::function<double(const State& x, const State& ref)> guess;
  // Stop when the cost falls by less than this share.
  double tolerance = 1e-6;
};

struct Solution {
  enum class Status { Converged, MaxIterations };
  std::vector<double> u;  // T forces
  std::vector<State> x;   // T + 1 states of the planned trajectory
  double cost = 0.0;
  int iterations = 0;
  Status status = Status::MaxIterations;
};

// The state-limit penalty at one state: its value, gradient and Gauss-Newton curvature (diagonal).
struct Penalty {
  double value = 0.0;
  State gradient = State::Zero();
  State curvature = State::Zero();
};

// A_t = df/dx and B_t = df/du along a trajectory, by central differences of the RK4 step.
struct Linearization {
  std::vector<StateMatrix> a;
  std::vector<State> b;
};

// What one backward pass returns: the gains of every step and the predicted change in cost.
struct BackwardPass {
  bool ok = false;  // false if some Quu was not positive (the regularisation is too small)
  std::vector<double> k;       // feedforward, one per step
  std::vector<Feedback> gain;  // feedback, one row per step
  double dv1 = 0.0;            // predicted change in cost: alpha * dv1 + alpha^2 * dv2
  double dv2 = 0.0;
};

class Ilqr {
 public:
  explicit Ilqr(IlqrOptions options);

  // Forget the warm start and the regularisation (a new problem).
  void reset();

  // Plan from x0 against the references r_0 ... r_T (the last one repeats if fewer are given).
  Solution solve(const State& x0, const std::vector<State>& refs);

  // The pieces, public so the tests and a reader can call them one at a time.
  State step(const State& x, double u) const;
  Penalty penalty(const State& x) const;
  double stage_cost(const State& x, double u, const State& ref) const;
  double terminal_cost(const State& x, const State& ref) const;
  Linearization linearize(const std::vector<State>& xs, const std::vector<double>& u) const;
  // One backward pass with the current regularisation mu. refs holds T + 1 references.
  BackwardPass backward_pass(const std::vector<State>& xs, const std::vector<double>& u,
                             const std::vector<State>& refs, const Linearization& lin) const;
  // The regularisation mu on Quu, which solve() raises and lowers as it learns how far to trust the linear model. It
  // persists from one solve to the next. The setter exists so a test can run one backward pass at a recorded mu.
  double regularization() const { return mu_; }
  void set_regularization(double mu) { mu_ = mu; }

 private:
  struct Limit {
    double lo;
    double hi;
  };

  double clip(double u) const;
  // The cost of a trajectory (stage costs, then the terminal cost).
  double total_cost(const std::vector<State>& xs, const std::vector<double>& u, const std::vector<State>& refs) const;
  // The forward pass with its line search. Returns true and replaces xs, u and cost if some alpha lowers the cost.
  bool forward_pass(const State& x0, const BackwardPass& pass, const std::vector<State>& refs, std::vector<State>& xs,
                    std::vector<double>& u, double& cost) const;

  IlqrOptions options_;
  int horizon_;
  double u_min_ = -std::numeric_limits<double>::infinity();
  double u_max_ = std::numeric_limits<double>::infinity();
  std::optional<std::array<std::optional<Limit>, kStates>> limits_;
  std::optional<std::vector<double>> warm_;
  double mu_ = 1e-4;
};

}  // namespace cenovec::ilqr
