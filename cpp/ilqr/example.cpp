// Receding-horizon iLQR on the cart-pole: the cart starts 0.6 m from where it should be with the pole leaning, and the
// controller replans from the measured state at every step (15 Hz), as the site's task does. The plant is the benchmark's
// (the pole's inertia is a box's), the controller's model is the slender-rod prior, so the plan is never quite right and
// the replanning is what keeps it on course.
//
//   ./ilqr_example
#include "ilqr.hpp"

#include <chrono>
#include <cstdio>

using namespace cenovec::ilqr;

int main() {
  const CartPoleParams params;
  const double dt = 1.0 / 15.0;
  const State q(5.0, 0.1, 5.0, 0.1);

  // The first plan starts from this LQR's rollout (the site does the same).
  const Feedback k = lqr_gain(params, dt, State::Ones(), 0.1);

  IlqrOptions options;
  options.horizon = 20;
  options.dt = dt;
  options.q = q;
  options.r = 0.1;
  options.params = params;
  options.constraints = default_constraints();
  options.guess = [&](const State& x, const State& ref) { return -k.dot(x - ref); };
  Ilqr planner(options);

  const State goal(1.0, 0.0, 0.0, 0.0);
  State x(0.4, 0.0, 0.1, 0.0);

  std::printf("%5s %8s %8s %8s %8s %8s %6s %10s\n", "step", "x", "xdot", "theta", "thdot", "force", "iters",
              "solve (us)");
  double total_us = 0.0;
  const int steps = 60;
  for (int step = 0; step < steps; ++step) {
    const auto t0 = std::chrono::steady_clock::now();
    const Solution plan = planner.solve(x, {goal});
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    total_us += us;
    const double force = plan.u[0];
    if (step % 6 == 0) {
      std::printf("%5d %8.4f %8.4f %8.4f %8.4f %8.3f %6d %10.0f\n", step, x(0), x(1), x(2), x(3), force,
                  plan.iterations, us);
    }
    x = step_rk4(x, force, params, dt, Inertia::Box);  // the plant, not the model
  }
  std::printf("final state: x = %.4f m (goal %.1f), theta = %.4f rad\n", x(0), goal(0), x(2));
  std::printf("mean solve time: %.0f us over %d steps (a 15 Hz controller has 66667 us)\n", total_us / steps, steps);
  return 0;
}
