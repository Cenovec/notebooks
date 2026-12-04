# iLQR, function by function

This is a walkthrough of `ilqr/ilqr.hpp` and `ilqr/ilqr.cpp`. It explains what each function is for and why it is written the way it is. It assumes you know what a state space model and a quadratic cost are, and nothing more. The code is a port of the site's TypeScript (`src/tasks/constrained-cartpole/ilqr.ts` and `model.ts`); where the C++ does something only because the TypeScript does it, this document says so.

## The problem

A cart on a rail carries a pole that can fall over. The state is `x = (position, speed, angle, angular speed)`, the control is one force on the cart, `u`. We want the cart at a reference position with the pole upright, without using more force than the motor has (10 N), and we want to *plan*: choose the forces for the next `T = 20` steps (a third of a second each, so about 1.3 s) that minimise

```
J = sum_{k=0}^{T-1} [ 1/2 (x_k - r_k)' Q (x_k - r_k) + 1/2 R u_k^2 ]  +  1/2 (x_T - r_T)' Q (x_T - r_T)
```

where each `x_{k+1} = f(x_k, u_k)` is the cart-pole's own equations, stepped forward. `Q` is diagonal (how much each state error costs), `R` is how much force costs, `r_k` is the reference at step `k`.

If `f` were linear this would be LQR, solved exactly by one backward sweep of a Riccati recursion. It is not linear (the pole's angle appears inside sines and cosines), so iLQR does the next best thing: pretend it is linear *around the current guess*, solve that, move to the answer, and repeat. It is Newton's method for the plan, with the second derivatives of the dynamics left out (that is what the "i" for "iterative" and the lack of a "D" for "differential" in DDP mean).

The word "receding horizon" in the header means this plan is made again at every control step from the newly measured state, and only the first force is applied. The site does that; `example.cpp` does it too.

## The cart-pole (`accelerations`, `step_rk4`, `step_physics`, `pole_inertia`)

`accelerations` returns the cart's and the pole's accelerations at a state under a force. Lagrange's equations for this system are `M(theta) [xdd, thdd]' = b`, with a 2 x 2 mass matrix `M = [[M+m, m l cos(theta)], [m l cos(theta), J]]`. The function builds `M` and `b` and solves the 2 x 2 system by Cramer's rule (the determinant formula), which is shorter than calling a linear solver and gives exactly the same arithmetic as the TypeScript. `l` is the pole's *half* length (the distance from the pivot to its centre), and `J` is the pole's inertia about the pivot, `I + m l^2` (the parallel-axis theorem).

`pole_inertia` is where two models differ. The controllers (and this iLQR) take the pole as a slender rod, `I = m (2l)^2 / 12`. The benchmark's simulated pole is a 5 cm square box, whose inertia is 0.25 % larger. `Inertia::Rod` is what the planner believes, `Inertia::Box` is what the plant does. The example uses one for planning and the other for the "real" cart, so the plan is a little wrong all the time, which is what a real controller faces.

`step_rk4` advances the state by `dt` with the classical fourth-order Runge-Kutta method. Why RK4 and not Euler? The planner's step has to be accurate at 15 Hz, a step length at which an Euler step of an unstable pole drifts visibly. The cost of RK4 is four evaluations of `accelerations` per step, and the planner takes thousands of steps per solve, which is why the example prints its time.

`step_physics` is the *plant's* step, semi-implicit Euler: update velocities from accelerations first, then positions from the new velocities. It is what PyBullet does inside the benchmark. The planner never uses it; it is here because the site's tests compare the two models, and so a reader can see the difference in integrators.

## Linearisation and LQR (`linearization`, `discretize_euler`, `lqr_gain`)

`linearization` writes the equations of motion near the upright (`x = 0`, `u = 0`) as `xdot = A x + B u`. The numbers have closed forms (the pole is unstable: `A(3,2) > 0`). `discretize_euler` turns that into `x+ = (I + A dt) x + (B dt) u`.

`lqr_gain` is the benchmark's LQR controller, the gain `K` with `u = -K (x - x_ref)` that minimises an infinite-horizon cost for that linear model. It finds `K` by *value iteration*: start with `P = Q`, apply the Riccati update until `P` stops changing. This converges for a stabilisable system, and it is slow only when a closed-loop pole is close to the unit circle, which here is the cart's position. The site solves the same equation with a different algorithm (`dare`), and the two agree to 6e-13 in the tests. The iLQR uses this gain for one thing only: to roll out a first guess of the forces so the solver does not start from zero force, which is a bad start when the motor saturates (the backward pass would then see no gradient to follow).

## Constraints (`BoundedConstraint`, `default_constraints`)

A `BoundedConstraint` is a lower and upper bound on the input or on some states. The benchmark's defaults are the force at +-10 N and the state at the observation space's bounds. Upstream stores those bounds as 32-bit floats, so `4.8` is really `4.80000019...`; `default_constraints` reproduces that rounding, and a test pins it.

The iLQR treats the two kinds differently. The **force bound** is respected exactly, by clipping (see `backward_pass` and `forward_pass`). A **state bound** is *not* a constraint at all inside iLQR: it becomes a quadratic penalty on the amount a state is past its limit (the `penalty` function below). That is a soft constraint: priced, not enforced. A bound of 1000 or more in the benchmark's format means "no bound" and is skipped (the constructor's `if`).

## The class `Ilqr`

### Constructor and `reset`

The constructor reads the options once: it finds the force limits and the state limits (and keeps the state limits only if `penalty > 0`), and it refuses a horizon below one step. The solver has two pieces of memory between calls to `solve`, both reset by `reset()`:

- `warm_`, the last plan shifted one step (its first force was already applied, so the plan for the next step starts at its second force, and its last force is repeated at the end). A receding-horizon controller changes its mind a little at a time, so last step's plan is an excellent first guess, and iLQR often needs one or two iterations instead of ten.
- `mu_`, the regularisation (next section). It persists because how much to trust the linear model is a property of the problem, which does not change much from one step to the next.

### `step`, `stage_cost`, `terminal_cost`, `penalty`

`step` is `step_rk4` with the planner's parameters, `dt` and the rod inertia. `stage_cost` is `1/2 (x - r)' Q (x - r) + 1/2 R u^2` plus the penalty; `terminal_cost` is the same without the force term, at the end of the horizon.

`penalty(x)` implements the soft state limit. For each limited state it takes the amount `v` by which the state is past `limit * (1 - margin)` (the margin plans a little inside the limit: 0.1 means 10 % inside), and charges `w v^2`. It returns the value, the gradient (`2 w v`) and the curvature (`2 w`) — only the diagonal, because each state's penalty depends on that state alone. The curvature is the "Gauss-Newton" part: the true second derivative of `w v^2` is `2 w` where the penalty is active and 0 elsewhere, which is what the function returns, and it is always a positive number, so the penalty never makes the problem harder to solve.

### `linearize`

For every step `k` of the current trajectory this builds `A_k = df/dx` and `B_k = df/du`, the matrices that say how a small change in the state or the force changes the next state. It does it by *central differences* of `step`: nudge one input by +1e-6, then by -1e-6, divide the difference of the results by 2e-6. This is the simplest correct thing, and it is what the TypeScript does, but it deserves a remark. The nudge of 1e-6 balances two errors: a larger nudge has more truncation error, a smaller one amplifies rounding error (a rounding error of 1e-16 in `step` becomes 1e-10 in the Jacobian). This is why the Jacobians in the tests agree to 1e-9 and not to 1e-15, and why `kJacobianTol` is looser than the dynamics' tolerance. Analytic Jacobians would be exact and cheaper, but they would be a different algorithm from the one this port is held to.

### `backward_pass` (the heart)

Given the current trajectory `(x_k, u_k)` and its linearisation, this computes, for every step from the last to the first, a **feedforward** `k_t` (a change to make in the force) and a **feedback** gain `K_t` (how to correct the force for a deviation from the trajectory). Think of it as LQR run backwards in time on the *deviations* from the current guess.

It keeps the value function's gradient `V_x` and curvature `V_xx` at the next step (at the end of the horizon, that is the terminal cost's). At step `t`:

1. `Q_x = l_x + A' V_x` and `Q_u = l_u + B' V_x`: the gradient of "cost now plus cost to go" with respect to the state and to the force. `l_x` and `l_u` are the stage cost's gradients.
2. `Q_xx`, `Q_ux`, `Q_uu`: the curvatures, `Q_uu = R + B' V_xx B + mu`.
3. The minimising correction of the force is `k = -Q_u / Q_uu` and `K = -Q_ux / Q_uu`.
4. Push `V_x` and `V_xx` back through that policy to get the previous step's.

**Regularisation (`mu`).** `mu` is added to `Q_uu`. It does two jobs. It keeps `Q_uu` positive (if it were zero or negative, "minimising" would divide by it and step the wrong way). And it makes the step shorter: a larger `mu` shrinks `k` and `K` towards zero, so the new plan stays closer to the old one, where the linear model is trustworthy. This is Levenberg-Marquardt for trajectories (Tassa et al., 2012). `backward_pass` itself does *one* attempt with the current `mu_`; if some `Q_uu` is not positive it returns `ok = false`, and `solve` raises `mu` tenfold and tries again.

**The force bound.** If the new force `u_t + k` would be past the limit, the step is held at the limit (`k` is shortened to land exactly on it) and its feedback `K` is set to zero. The reason is physical: a force that is pinned at its limit cannot react to a deviation, so feedback on that step would predict a correction the motor cannot deliver. This is the simplest case of Tassa, Mansard and Todorov (2014).

**Symmetrising `V_xx`.** In exact arithmetic the update keeps `V_xx` symmetric. In floating point it drifts by 1e-16 per step, and the drift grows; averaging with the transpose each step costs nothing and stops it. (No test can tell: the effect of leaving it out is far below the tolerances, which is stated in the README.)

**What it returns.** Besides `k` and `K` for every step, `dv1` and `dv2`: the sums of `k Q_u` and `1/2 k Q_uu k`. For a step of size `alpha` the linear-quadratic model predicts the cost will change by `alpha dv1 + alpha^2 dv2`. The forward pass compares that prediction with what happens.

### `forward_pass` (the line search)

The backward pass assumed the dynamics are linear, and they are not, so its plan has to be checked on the real model. The forward pass rolls the nonlinear model out from `x0` with the new controls

```
u_t(new) = clip( u_t + alpha k_t + K_t (x_t(new) - x_t(old)) )
```

starting with `alpha = 1` (the full step). The feedback term uses the *new* trajectory's deviation from the old one, so errors do not accumulate. If the real cost has not fallen enough, `alpha` is halved and the rollout repeated, down to `alpha = 1e-4`. "Enough" is that the real decrease is at least a tenth of the predicted one (`alpha dv1 + alpha^2 dv2`), or any decrease at all when the model predicts none. This is a backtracking line search with the Armijo-style test from Tassa et al. (2012). Returning `false` means no `alpha` helped: the model, as linearised, has nothing more to offer.

### `solve`

This is the loop that ties the pieces together. In order:

1. **References.** The solver accepts one reference or a whole sequence; the last repeats if fewer than `T + 1` are given.
2. **First plan.** The warm start if there is one; otherwise the `guess` controller's rollout (clipped to the force limit); otherwise zero force. Then it rolls the model out to get the trajectory and its cost.
3. **Up to `max_iterations` times:** linearise; run the backward pass, raising `mu` and retrying (up to 12 times) if it fails; run the forward pass.
   - If the forward pass finds no improvement, `mu` is raised (trust the model less for next time), the status is "converged", and the loop stops. There is nothing more to gain as the model sees it.
   - Otherwise the step is taken, `mu` is divided by five (trust the model more), and if the relative decrease in cost is under `tolerance` the status is "converged" and the loop stops.
4. **Warm start for next time.** The plan shifted one step.

"Converged" means "the cost stopped falling", which is not a proof of optimality, and it is how the site's iLQR defines it. If the backward pass cannot be made to succeed in twelve tries the loop breaks with status "max iterations".

## What the tests hold it to

`ilqr/tests/ilqr_test.cpp` compares the following with what the TypeScript computes (the README has the measured differences): the accelerations, an RK4 step and a plant step at fixed states; the Jacobians; the cost and its penalty; the LQR gain; **every backward pass** the TypeScript made in 18 solves, 81 passes of which 6 failed and were retried (the feedforward, the feedback, the predicted decrease and whether the pass succeeded, at the regularisation it used); and whole solves (iterations, status, final cost, forces and trajectory), including a receding horizon where the warm start and `mu` carry over between solves, a case where the line search backs off, a case where it finds nothing, and a case where the regularisation retry runs.
