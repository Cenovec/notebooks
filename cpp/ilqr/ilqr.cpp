#include "ilqr.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cenovec::ilqr {

namespace {

constexpr double kPi = 3.14159265358979323846;

// The diagonal matrix with d on its diagonal (Q is diagonal, and so is the penalty's curvature).
StateMatrix diagonal(const State& d) { return d.asDiagonal(); }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The cart-pole

double pole_inertia(const CartPoleParams& p, Inertia model) {
  constexpr double kBoxWidth = 0.05;  // the URDF pole is a 0.05 m x 0.05 m box, 2 l long
  const double length = 2.0 * p.half_length;
  return model == Inertia::Box ? (p.pole_mass * (kBoxWidth * kBoxWidth + length * length)) / 12.0
                               : (p.pole_mass * length * length) / 12.0;
}

std::array<double, 2> accelerations(const State& s, double force, const CartPoleParams& p, Inertia inertia, Tap tap) {
  const double th = s(2);
  const double thd = s(3);
  const double m = p.pole_mass;
  const double total_mass = p.cart_mass + m;
  const double ml = m * p.half_length;
  // Inertia about the pivot, by the parallel-axis theorem.
  const double j = pole_inertia(p, inertia) + m * p.half_length * p.half_length;
  const double c = std::cos(th);
  const double sn = std::sin(th);
  // M(q) [xdd, thdd]' = b, with M = [[total_mass, ml c], [ml c, j]].
  const double b1 = force + ml * thd * thd * sn + tap.fx;
  const double b2 = m * p.gravity * p.half_length * sn + tap.fx * p.half_length * c - tap.fz * p.half_length * sn;
  const double a12 = ml * c;
  const double det = total_mass * j - a12 * a12;
  return {(j * b1 - a12 * b2) / det, (total_mass * b2 - a12 * b1) / det};
}

State step_rk4(const State& s, double force, const CartPoleParams& p, double dt, Inertia inertia) {
  // The state's derivative: (xdot, xdd, thetadot, thdd).
  const auto f = [&](const State& z) {
    const auto acc = accelerations(z, force, p, inertia);
    return State(z(1), acc[0], z(3), acc[1]);
  };
  const State k1 = f(s);
  const State k2 = f(State(s + (dt / 2.0) * k1));
  const State k3 = f(State(s + (dt / 2.0) * k2));
  const State k4 = f(State(s + dt * k3));
  return s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

State step_physics(const State& s, double force, const CartPoleParams& p, double dt, Inertia inertia, Tap tap) {
  const auto acc = accelerations(s, force, p, inertia, tap);
  const double xd = s(1) + dt * acc[0];
  const double thd = s(3) + dt * acc[1];
  return State(s(0) + dt * xd, xd, s(2) + dt * thd, thd);
}

LinearModel linearization(const CartPoleParams& p) {
  const double m = p.pole_mass;
  const double total_mass = p.cart_mass + m;
  const double ml = m * p.half_length;
  const double j = pole_inertia(p, Inertia::Rod) + m * p.half_length * p.half_length;
  const double det = total_mass * j - ml * ml;
  const double k = m * p.gravity * p.half_length;
  LinearModel model;
  model.a(0, 1) = 1.0;
  model.a(2, 3) = 1.0;
  model.a(1, 2) = (-ml * k) / det;
  model.a(3, 2) = (total_mass * k) / det;
  model.b(1) = j / det;
  model.b(3) = -ml / det;
  return model;
}

LinearModel discretize_euler(const LinearModel& continuous, double dt) {
  LinearModel d;
  d.a = StateMatrix::Identity() + continuous.a * dt;
  d.b = continuous.b * dt;
  return d;
}

Feedback lqr_gain(const CartPoleParams& p, double dt, const State& q_diag, double r) {
  const LinearModel d = discretize_euler(linearization(p), dt);
  const StateMatrix q = diagonal(q_diag);
  // Value iteration on the Riccati recursion P <- Q + A'PA - A'PB (R + B'PB)^-1 B'PA until it stops moving. It
  // converges for a stabilisable pair, at the rate of the slowest closed-loop pole, which here is the cart's.
  StateMatrix pm = q;
  Feedback gain = Feedback::Zero();
  for (int iteration = 0; iteration < 200000; ++iteration) {
    const double s = r + d.b.dot(pm * d.b);
    gain = (d.b.transpose() * pm * d.a) / s;
    const StateMatrix next = q + d.a.transpose() * pm * d.a - (d.a.transpose() * pm * d.b) * gain;
    const double change = (next - pm).cwiseAbs().maxCoeff();
    pm = next;
    if (change <= 1e-14 * std::max(1.0, pm.cwiseAbs().maxCoeff())) break;
  }
  return gain;
}

std::vector<BoundedConstraint> default_constraints(double force_limit) {
  // The observation space's bounds: 4.8 m, 20 m/s, 180 degrees, 20 rad/s, held as float32 by upstream.
  const double bounds[kStates] = {2.4 * 2.0, 20.0, ((90.0 * kPi) / 180.0) * 2.0, 20.0};
  BoundedConstraint input{BoundedConstraint::Variable::Input, {0}, {-force_limit}, {force_limit}};
  BoundedConstraint state{BoundedConstraint::Variable::State, {0, 1, 2, 3}, {}, {}};
  for (const double b : bounds) {
    const double as_float = static_cast<double>(static_cast<float>(b));
    state.lower.push_back(-as_float);
    state.upper.push_back(as_float);
  }
  return {input, state};
}

// ---------------------------------------------------------------------------------------------------------------------
// The solver

Ilqr::Ilqr(IlqrOptions options) : options_(std::move(options)), horizon_(options_.horizon) {
  if (horizon_ < 1) throw std::invalid_argument("the horizon must be at least one step");
  std::array<std::optional<Limit>, kStates> limits;
  bool any_limit = false;
  for (const BoundedConstraint& c : options_.constraints) {
    if (c.variable == BoundedConstraint::Variable::Input) {
      u_min_ = c.lower[0];
      u_max_ = c.upper[0];
    } else {
      for (std::size_t i = 0; i < c.dims.size(); ++i) {
        const double lo = c.lower[i];
        const double hi = c.upper[i];
        // A bound of 1e3 or more stands for "no bound" (the benchmark's way of leaving a state free).
        if (std::abs(lo) < 1e3 || std::abs(hi) < 1e3) {
          limits[static_cast<std::size_t>(c.dims[i])] = Limit{lo, hi};
          any_limit = true;
        }
      }
    }
  }
  if (options_.penalty > 0.0 && any_limit) limits_ = limits;
}

void Ilqr::reset() {
  warm_.reset();
  mu_ = 1e-4;
}

double Ilqr::clip(double u) const { return std::min(u_max_, std::max(u_min_, u)); }

State Ilqr::step(const State& x, double u) const {
  return step_rk4(x, u, options_.params, options_.dt, Inertia::Rod);
}

Penalty Ilqr::penalty(const State& x) const {
  Penalty out;
  if (!limits_) return out;
  const double w = options_.penalty;
  const double margin = options_.margin;
  for (int i = 0; i < kStates; ++i) {
    const auto& limit = (*limits_)[static_cast<std::size_t>(i)];
    if (!limit) continue;
    // Plan inside the limit by the margin; the penalty is the squared distance past that line.
    const double hi = limit->hi * (1.0 - margin);
    const double lo = limit->lo * (1.0 - margin);
    const double v = x(i) > hi ? x(i) - hi : (x(i) < lo ? x(i) - lo : 0.0);
    if (v != 0.0) {
      out.value += w * v * v;
      out.gradient(i) = 2.0 * w * v;
      out.curvature(i) = 2.0 * w;  // Gauss-Newton: the second derivative of w v^2, no cross terms
    }
  }
  return out;
}

double Ilqr::stage_cost(const State& x, double u, const State& ref) const {
  double c = 0.0;
  for (int i = 0; i < kStates; ++i) {
    const double d = x(i) - ref(i);
    c += 0.5 * options_.q(i) * (d * d);
  }
  return c + 0.5 * options_.r * u * u + penalty(x).value;
}

double Ilqr::terminal_cost(const State& x, const State& ref) const {
  double c = 0.0;
  for (int i = 0; i < kStates; ++i) {
    const double d = x(i) - ref(i);
    c += 0.5 * options_.q(i) * (d * d);
  }
  return c + penalty(x).value;
}

double Ilqr::total_cost(const std::vector<State>& xs, const std::vector<double>& u,
                        const std::vector<State>& refs) const {
  double cost = 0.0;
  for (int k = 0; k < horizon_; ++k) {
    const auto i = static_cast<std::size_t>(k);
    cost += stage_cost(xs[i], u[i], refs[i]);
  }
  return cost + terminal_cost(xs[static_cast<std::size_t>(horizon_)], refs[static_cast<std::size_t>(horizon_)]);
}

Linearization Ilqr::linearize(const std::vector<State>& xs, const std::vector<double>& u) const {
  // Central differences of the RK4 step, with a step of 1e-6. Exact derivatives of the step would be cleaner, and this
  // is what the TypeScript does, so this is what is ported (docs/ilqr.md says what it costs in accuracy).
  constexpr double eps = 1e-6;
  Linearization lin;
  lin.a.reserve(static_cast<std::size_t>(horizon_));
  lin.b.reserve(static_cast<std::size_t>(horizon_));
  for (int k = 0; k < horizon_; ++k) {
    const auto i = static_cast<std::size_t>(k);
    StateMatrix a;
    for (int j = 0; j < kStates; ++j) {
      State plus = xs[i];
      State minus = xs[i];
      plus(j) += eps;
      minus(j) -= eps;
      a.col(j) = (step(plus, u[i]) - step(minus, u[i])) / (2.0 * eps);
    }
    lin.a.push_back(a);
    lin.b.push_back((step(xs[i], u[i] + eps) - step(xs[i], u[i] - eps)) / (2.0 * eps));
  }
  return lin;
}

BackwardPass Ilqr::backward_pass(const std::vector<State>& xs, const std::vector<double>& u,
                                 const std::vector<State>& refs, const Linearization& lin) const {
  const auto t_end = static_cast<std::size_t>(horizon_);
  BackwardPass out;
  out.k.assign(t_end, 0.0);
  out.gain.assign(t_end, Feedback::Zero());

  // The value function at the end of the horizon is the terminal cost: V_x = Q (x_T - r_T) + penalty gradient, V_xx = Q + penalty curvature.
  const Penalty terminal_penalty = penalty(xs[t_end]);
  State vx = options_.q.cwiseProduct(xs[t_end] - refs[t_end]) + terminal_penalty.gradient;
  StateMatrix vxx = diagonal(options_.q + terminal_penalty.curvature);

  for (int k = horizon_ - 1; k >= 0; --k) {
    const auto i = static_cast<std::size_t>(k);
    const Penalty p = penalty(xs[i]);
    const StateMatrix& a = lin.a[i];
    const State& b = lin.b[i];

    // The stage cost's gradient.
    const State lx = options_.q.cwiseProduct(xs[i] - refs[i]) + p.gradient;
    const double lu = options_.r * u[i];

    // The Q-function's expansion: Q_x = l_x + A' V_x, Q_u = l_u + B' V_x, and the curvatures with V_xx. Quu carries the
    // regularisation mu, which keeps it positive and shortens the step when the model is not to be trusted.
    const State qx = lx + a.transpose() * vx;
    const double qu = lu + b.dot(vx);
    const StateMatrix vxx_a = vxx * a;
    const State vxx_b = vxx * b;
    const StateMatrix qxx = diagonal(options_.q + p.curvature) + a.transpose() * vxx_a;
    const Feedback qux = b.transpose() * vxx_a;
    const double quu = options_.r + b.dot(vxx_b) + mu_;
    if (!(quu > 0.0)) return out;  // ok stays false

    double kk = -qu / quu;
    Feedback gain = -qux / quu;
    // The force bound: a step that runs into it is held there and carries no feedback (Tassa, Mansard, Todorov 2014,
    // in its simplest form: the clamped step is feedforward only).
    const double unclipped = u[i] + kk;
    if (unclipped > u_max_ || unclipped < u_min_) {
      kk = clip(unclipped) - u[i];
      gain.setZero();
    }
    out.k[i] = kk;
    out.gain[i] = gain;

    // Back up the value function through the chosen policy.
    vx = qx + gain.transpose() * quu * kk + gain.transpose() * qu + qux.transpose() * kk;
    vxx = qxx + gain.transpose() * quu * gain + gain.transpose() * qux + qux.transpose() * gain;
    // The recursion keeps V_xx symmetric on paper; rounding does not, so average it.
    for (int r = 0; r < kStates; ++r) {
      for (int c = r + 1; c < kStates; ++c) {
        const double mean = 0.5 * (vxx(r, c) + vxx(c, r));
        vxx(r, c) = mean;
        vxx(c, r) = mean;
      }
    }
    out.dv1 += kk * qu;
    out.dv2 += 0.5 * kk * quu * kk;
  }
  out.ok = true;
  return out;
}

bool Ilqr::forward_pass(const State& x0, const BackwardPass& pass, const std::vector<State>& refs,
                        std::vector<State>& xs, std::vector<double>& u, double& cost) const {
  const auto t_end = static_cast<std::size_t>(horizon_);
  // Backtracking line search: alpha = 1, 1/2, 1/4, ... while it is above 1e-4.
  for (double alpha = 1.0; alpha > 1e-4; alpha /= 2.0) {
    std::vector<State> new_xs{x0};
    std::vector<double> new_u;
    new_xs.reserve(t_end + 1);
    new_u.reserve(t_end);
    for (std::size_t k = 0; k < t_end; ++k) {
      // The new control: the old one, a share alpha of the feedforward, and feedback on the deviation from the old
      // trajectory. The force is clipped to its limit, so the trajectory stays one the actuator can follow.
      const State deviation = new_xs[k] - xs[k];
      const double raw = u[k] + alpha * pass.k[k] + pass.gain[k].dot(deviation);
      const double uk = clip(raw);
      new_u.push_back(uk);
      new_xs.push_back(step(new_xs[k], uk));
    }
    const double new_cost = total_cost(new_xs, new_u, refs);
    // What the quadratic model promised for this alpha (a negative number: the cost should fall).
    const double expected = alpha * pass.dv1 + alpha * alpha * pass.dv2;
    // Accept a decrease at least a tenth of the promised one (any decrease when it promises none).
    if (std::isfinite(new_cost) && new_cost < cost && (expected > -1e-12 || (cost - new_cost) / -expected > 1e-1)) {
      u = std::move(new_u);
      xs = std::move(new_xs);
      cost = new_cost;
      return true;
    }
  }
  return false;
}

Solution Ilqr::solve(const State& x0, const std::vector<State>& refs) {
  if (refs.empty()) throw std::invalid_argument("at least one reference state is needed");
  const auto t_end = static_cast<std::size_t>(horizon_);
  // The references r_0 ... r_T; the last one repeats if fewer are given.
  std::vector<State> r;
  r.reserve(t_end + 1);
  for (std::size_t k = 0; k <= t_end; ++k) r.push_back(refs[std::min(k, refs.size() - 1)]);

  // The first plan: the warm start (the last plan shifted by one step), else a guess controller's rollout, else zero.
  std::vector<double> u;
  if (warm_) {
    u = *warm_;
  } else if (options_.guess) {
    State z = x0;
    for (std::size_t k = 0; k < t_end; ++k) {
      const double uk = clip(options_.guess(z, r[k]));
      u.push_back(uk);
      z = step(z, uk);
    }
  } else {
    u.assign(t_end, 0.0);
  }

  std::vector<State> xs{x0};
  xs.reserve(t_end + 1);
  for (std::size_t k = 0; k < t_end; ++k) xs.push_back(step(xs[k], u[k]));
  double cost = total_cost(xs, u, r);

  Solution::Status status = Solution::Status::MaxIterations;
  int iterations = 0;
  for (int it = 0; it < options_.max_iterations; ++it) {
    iterations = it + 1;
    const Linearization lin = linearize(xs, u);

    // The backward pass. If some Quu is not positive, raise mu tenfold and try again, up to twelve times.
    BackwardPass pass;
    for (int tries = 0; tries < 12 && !pass.ok; ++tries) {
      pass = backward_pass(xs, u, r, lin);
      if (!pass.ok) mu_ = std::max(mu_ * 10.0, 1e-4);
    }
    if (!pass.ok) break;

    const double before = cost;
    if (!forward_pass(x0, pass, r, xs, u, cost)) {
      // No step lowers the cost: we are at a (local) optimum as far as this model can tell. Trust the model less next time.
      mu_ = std::min(1e6, mu_ * 10.0);
      status = Solution::Status::Converged;
      break;
    }
    // A step was accepted: trust the model a little more.
    mu_ = std::max(1e-6, mu_ / 5.0);
    const double relative_decrease = (before - cost) / std::max(1e-12, std::abs(before));
    if (relative_decrease < options_.tolerance) {
      status = Solution::Status::Converged;
      break;
    }
  }

  // Warm start for the next call: this plan shifted one step, its last force repeated.
  std::vector<double> next(u.begin() + 1, u.end());
  next.push_back(u.back());
  warm_ = std::move(next);

  return Solution{std::move(u), std::move(xs), cost, iterations, status};
}

}  // namespace cenovec::ilqr
