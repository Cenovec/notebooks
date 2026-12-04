# Cenovec notebooks

Jupyter notebooks that teach the methods of [Cenovec](https://cenovec.com)'s courses with Python code you can read and run on Google Colab. Each notebook is a lesson (the problem, the method's idea and equations, the code in small cells with comments that say why, training with a live plot, evaluation, and a list of things to try). Nothing runs on our servers: you open a notebook in Colab, or run it on your own machine.

Two groups so far. Five notebooks on the cart-pole, the environment of the Deep RL lab on cenovec.com: the pilot's two (PPO and DQN) and three more (SAC, REINFORCE, and imitation learning with behavior cloning and DAgger). And five notebooks for the unit "Learning on the robot itself" of the Robot learning course, one per lesson, in NumPy alone.

The folder [`cpp/`](cpp/) holds the start of a C++ track: iLQR on the constrained cart-pole and Hybrid A* for the warehouse robot, in C++20 with Eigen, CMake and GoogleTest, held to the site's TypeScript on fixed inputs, with a walkthrough of each ([`cpp/README.md`](cpp/README.md)).

| Notebook | Method | Open |
| --- | --- | --- |
| `ppo_cartpole.ipynb` | Proximal policy optimization (PPO) with generalized advantage estimation | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/ppo_cartpole.ipynb) |
| `dqn_cartpole.ipynb` | Deep Q-network (DQN), double DQN, replay, target network | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/dqn_cartpole.ipynb) |
| `sac_cartpole.ipynb` | Soft actor-critic (SAC): squashed Gaussian policy, twin critics, entropy-regularized targets, learned temperature | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/sac_cartpole.ipynb) |
| `reinforce_cartpole.ipynb` | REINFORCE: return from each step on, a learned baseline, one step per batch | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/reinforce_cartpole.ipynb) |
| `imitation_cartpole.ipynb` | Behavior cloning and DAgger, from the lab's LQR expert (computed from the MuJoCo model) | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/imitation_cartpole.ipynb) |
| `lstdq_lqr.ipynb` | Q-learning of a linear feedback gain: LSTD-Q, policy iteration, a Lyapunov decrease test | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/lstdq_lqr.ipynb) |
| `gp_friction.ipynb` | A Gaussian process over binned data, heteroscedastic by count, learning a rail's friction curve for feed-forward | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/gp_friction.ipynb) |
| `ilc_steering.ipynb` | Iterative learning control: P-type with a lead, a zero-phase filter, norm-optimal, the lifted plant and the contraction | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/ilc_steering.ipynb) |
| `thompson_margins.ipynb` | Thompson sampling with Beta and Gaussian arms, the Gamma and incomplete-beta machinery, a safe ladder | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/thompson_margins.ipynb) |
| `safeopt_tuning.ipynb` | Exact GP regression (ARD kernel) and SafeOpt with a constraint GP: safe set, maximizers, expanders | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/safeopt_tuning.ipynb) |

## The environments

**The cart-pole notebooks (PPO, DQN, SAC, REINFORCE and imitation)** use the lab's own cart-pole, `mj-cart-pole`: the same MuJoCo model (a slide joint, a hinge, a force motor; the MJCF is written out in the notebook), the same 20 ms sample integrated by the lab's RK4 over four 5 ms substeps on MuJoCo's forward dynamics, the same observation, reward, termination and limits, the same random starting states, wrapped as a small Gymnasium-style class (`reset()`, `step()` returning `(obs, reward, terminated, truncated, info)`). It needs `mujoco==3.14.0`, the version the lab runs in the browser.

The hyperparameters are the lab's defaults under the lab's names (the knobs on the lab's page), so the same values can be set in both places. Two changes, both the lab's own settings for this body: PPO's step budget is 40,000 samples (150,000 is its default elsewhere) and SAC's is 12,000 (15,000 elsewhere). REINFORCE and the imitation methods run on the lab's defaults. The lab's page offers REINFORCE only on the double integrator, a simpler task; the notebook runs it on the cart-pole anyway, and at the lab's settings it does not learn to balance the pole there (see the results below). The imitation notebook adds one variant of its own, a small network (one hidden layer of 8 units), to make the clone's mistakes visible; it is labelled as not the lab's.

The imitation notebook also builds the lab's expert, the LQR of the plant's own cost, from the MuJoCo model: it linearizes the dynamics by finite differences, discretizes with a zero-order hold and solves the discrete Riccati equation by iteration (no new dependency: NumPy only).

**The five "Learning on the robot itself" notebooks** each run on a small environment built for the lesson, **not on the site's task**. Each notebook says so in its first cells, and takes from the site only what a small model can use, naming the file:

| Notebook | The environment | What it takes from the site | What it leaves out of the site's task |
| --- | --- | --- | --- |
| `lstdq_lqr.ipynb` | The cart-pole's linearization at the upright at 100 Hz, a motor delivering half its data-sheet force, a random push on the speeds | Masses, half length and friction (`CART_POLE`, `src/tasks/cartpole/model.ts`); the balance cost, the probe, the 15 % trust region, the decrease margin and the memory (`src/tasks/cartpole/modules/qLearning.ts`) | The pole that can fall, the 10 ms motor lag, the estimator, the safety filter, the supervisor and the 3 s trial of a new gain |
| `gp_friction.ipynb` | A 1.2 kg point mass on a rail under a PI speed loop, tracking random speeds, the speed measured to 1.5 mm/s | The friction law and its constants (`railFriction`, `GAP_FULL`, `src/tasks/cartpole/gap.ts`); the kernel, bins, noise floor and clipping (`src/tasks/cartpole/modules/frictionGp.ts`) | The pole, the balance controller, the motor lag, back-EMF, the dead zone, the estimator |
| `ilc_steering.ipynb` | A linear lateral model in arc length (offset and heading) on a 300 m loop of six curves, an understeer of 0.012 rad per m/s² the tracker does not know, a fresh disturbance each lap | The 5 m bins, the P-type gain, lead, filter pole and the 3 degree limit, Stanley's stiffness 1.2 (`pro/tasks/winter-driving/modules/lapIlc.ts`) | Tires and friction limits, ice, traffic, the real road, the lap-to-lap backoff safeguard |
| `thompson_margins.ipynb` | A parking attempt as a small stochastic model: the plan fits with a probability that depends on the slot and the margins, a follower error of 5 cm, a curb brush, a time | The ten margin arms, the four slot bands, the reward, the Gaussian arms' noise and prior (`pro/tasks/parking/modules/planMargins.ts`) | The planners, the follower, the ultrasonic sensors, the real slots; the outcomes are invented |
| `safeopt_tuning.ipynb` | Two formulas for an order's time and near-misses as functions of speed limit and stop radius, with noise | The 9 by 7 grid, the data sheet's pair, both kernels, beta 2.5, the allowance of one near-miss (`src/tasks/warehouse/modules/safeSpeed.ts`) | The robot, the people, the orders; the outcomes are shaped like the warehouse's but invented |

The numbers these notebooks produce are therefore not the site's numbers; the lessons on cenovec.com report those. Each notebook links its lesson (for example `https://cenovec.com/#course/robot-learning/learn-q-balance`).

## Run it

**On Colab.** Open a notebook with the link above and choose Runtime, Run all. The default CPU runtime is enough; the first cell installs MuJoCo. Not tested on Colab itself (see "What is and is not tested").

**Locally** (Python 3.12):

```
python -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter lab            # or: python -m ipykernel install --user --name python3
```

Run time on CPU, measured on a desktop machine with two PyTorch threads (an estimate for Colab's free CPU is about three times that: not measured there): PPO about 15 to 30 s, DQN about 25 to 45 s, SAC about 25 to 45 s, REINFORCE about 20 to 35 s, imitation (cloning, DAgger and the drift checks) about 20 to 30 s, for a full run. The five NumPy notebooks, a full run each with papermill, kernel start included: `lstdq_lqr` 10 s (the 300,000-sample check is most of it), `gp_friction` 7 s, `ilc_steering` 4 s, `thompson_margins` 19 s, `safeopt_tuning` 4 s. They install nothing: NumPy and Matplotlib come with Colab's runtime.

A short run for checking that a notebook executes, as CI does: set `SMOKE = True` in the parameters cell, or run

```
python -m papermill ppo_cartpole.ipynb out/ppo.ipynb -p SMOKE True
```

## Tests and CI

`bash scripts/ci.sh` runs what CI runs (`.github/workflows/notebooks.yml`): the parity tests (`pytest tests`), then each notebook executed end to end with papermill in smoke mode. The tests execute the notebooks' own definition cells (cells tagged `defs`), so what is tested is the code a reader runs, not a copy of it. The C++ has its own workflow (`.github/workflows/cpp.yml`), described in [`cpp/README.md`](cpp/README.md).

## Parity with the site

**The cart-pole notebooks (PPO, DQN, SAC, REINFORCE and imitation)** are reference implementations in PyTorch and NumPy. They are **not bit-identical** to the lab's TypeScript, and a training run is not meant to reproduce a run on the site: the random streams differ (the lab's mulberry32 and its own initializer against NumPy's and PyTorch's), the networks here are float32 and the lab's float64, and a training run amplifies any such difference (two runs that differ in one last bit end in different places). What is held to the lab, with the lab's own TypeScript computing the reference values (`tests/fixtures/*.json`, written by an opt-in test of the site's code, `tests/labs/deepRl/notebookFixtures.test.ts`), is every piece that is deterministic given its inputs:

| What | Compared on | Largest difference measured | Tolerance in the test |
| --- | --- | --- | --- |
| The model (MJCF) | masses, inertias, damping, axes, time step, gravity, integrator | 0 (identical compiled model) | 1e-12 relative |
| The lab's random generator (mulberry32) | 12 values of seed 12345 | 0 | 1e-15 |
| The five evaluation starts | states and observations | 0 | 1e-12 |
| The environment: state, observation, reward, cost, end flags | six trajectories of 12 to 300 samples: the LQR holding the pole for a full episode, a force beyond the limit, a free fall, a cart pushed off the track, five discrete levels, a time-out | 4.4e-16 in state; 8.7e-19 in reward; flags equal | 1e-9 |
| PPO: actor forward pass, log-probabilities | 512 samples of a real rollout, the lab's weights | at rounding | 1e-9 |
| PPO: GAE advantages and value targets (with a fall, time-outs and trajectory cuts) | the same rollout, as the lab's trainer computed them | 1.8e-15 | 1e-9 |
| PPO: clipped surrogate loss, critic loss, share clipped, both gradients | one full-batch step on the lab's weights, 23 % of the ratios clipped | 8e-16 (gradients), 1e-17 (loss) | 1e-8 on gradients, 1e-9 on losses |
| DQN: TD targets (double and plain), Huber loss, gradient of the Q-network | one real replay minibatch of 64 each, with errors in both zones of the loss | 4.4e-16 (loss), 3.7e-16 (gradient); 43 and 44 of the 64 errors in the linear zone | 1e-10 on the loss, 1e-9 on the gradient |
| DQN: ε schedule | six step counts | 0 | 1e-12 |
| Adam with gradient clipping | five steps on fixed gradients, one of them clipped | 1.0e-10 (the second step is clipped, norm 2.4 against 0.5) | 1e-8 |
| SAC: squashed Gaussian, actions and log-probabilities with the tanh correction | the two policy samples (next states, current states) of one real update, 64 states each, on the lab's weights and noise, actions up to the saturated range (the correction is as large as 13.8) | 6.0e-15 (action), 3.1e-14 (log-probability) | 1e-9 |
| SAC: critic targets (twin target critics, entropy term, done mask) | one real replay minibatch of 64: 2 falls, 2 time-outs | 1.0e-13 | 1e-9 |
| SAC: critic losses and gradients | the same minibatch | 1.1e-13 (loss), 1.8e-16 (gradients) | 1e-10, 1e-9 |
| SAC: actor loss, gradient and log-probabilities | the critics as they stand after their step | 0 (loss), 1.8e-11 (gradient), 5.9e-16 (log-probability) | 1e-9, 1e-8, 1e-9 |
| SAC: temperature gradient, and Adam on log alpha | the gradient (−1.97) and six successive updates | 4.4e-16 (gradient), 0 (log alpha) | 1e-9, 1e-12 |
| SAC: soft target update | tau = 0.005 | 0 | 1e-12 |
| SAC: one whole update | all five networks and log alpha after one update | 1.1e-14 (actor), 8.2e-17 (critics), 0 (targets, log alpha) | 2e-8 |
| REINFORCE: returns, baseline and normalized advantages (with a fall, time-outs and cuts) | 512 samples of a real batch (4 environments, 128 each): 1 fall, 27 time-outs | 4.4e-15 (return), 3.6e-15 (advantage) | 1e-9 |
| REINFORCE: loss and the three gradients (actor, log sigma, baseline) | the same batch, on the lab's weights | 4.2e-17 (loss), 8.9e-16 (critic loss); 2.6e-15, 8.6e-16, 1.1e-15 (gradients) | 1e-9; 1e-8 |
| REINFORCE: one whole update (the actor and log sigma step, the baseline's five passes) | the networks after the update | 1.3e-16 (actor), 7.9e-10 (critic), 0 (log sigma) | 1e-8 |
| Imitation: the expert's model and gain | linearization, zero-order hold, Riccati solution | 0 (continuous model), 2.2e-16 (discrete A), 3.5e-18 (discrete B), 8.3e-13 (gain, relative) | 1e-9, 1e-12, 1e-9 |
| Imitation: the expert's labels | 300 fixed states, 188 beyond the force limit | 2.7e-12 | 1e-9 |
| Imitation: recorded demonstrations | 3 expert episodes from the lab's start states, 900 labels | 1.2e-12 (observation), 8.9e-13 (label) | 1e-9 |
| Imitation: cloning loss and gradient | one minibatch of 64 on fixed weights | 5.6e-17 (loss), 6.2e-16 (gradient) | 1e-10, 1e-9 |
| Imitation: DAgger mixture episodes | rounds 1, 2 and 4 replayed from the draws the lab's trainer made (44, 34, 35 steps; the expert acts on 17, 7, 1 of them) | 6.3e-12 (observation), 2.0e-12 (label), 2.0e-12 (executed action) | 1e-9 |

The tests also fail on the usual implementation errors (checked by hand while writing them): treating a time-out as a fall in GAE moves the value targets by 0.14, letting the running sum cross trajectory cuts by 2.1, ignoring the fall by 0.07, a different number of integration substeps by 10 in state. For the new notebooks, by hand, each test failed on the error it is there to catch (largest effect on the compared quantity in brackets): SAC's target without the done mask (28), with a doubled entropy term (3.2) or with one critic instead of the smaller of two (38); the log-probability without the tanh correction (13.8) and the actor's gradient with it missing (150 % off); the actor's entropy term halved (39 % off in the gradient); the temperature's sign, the target entropy's sign, the soft update inverted, `log sigma` not clamped, a time-out stored as a real end, the reward stored unscaled. REINFORCE's returns with a time-out treated as a fall (0.28), a fall that bootstraps (0.056), a running sum that crosses trajectory cuts (5.5), no discount, a missing baseline or normalization, the loss's sign, three baseline passes instead of five, `collect` marking a time-out terminal, no clipping of either gradient, `log sigma` unclamped. Imitation: Euler instead of the zero-order hold (3 % off in the gain), a Riccati iteration stopped at 50 steps (13 %), a missing force limit or saturation in the expert (labels off by 0.93, 3.9), a changed sign or weight, the label replaced by the executed action, a reversed mixture, noise added to the label, a loss summed instead of averaged, DAgger dropping older data, the wrong decay of the expert's share. Four of these errors passed the first version of the tests, because the fixtures never exercise them: REINFORCE's clamp of `log sigma` and its gradient clipping, noise added to a recorded label, and the exponent of DAgger's schedule. Separate tests now set up each case.

### The robot learning notebooks

The five NumPy notebooks are held to the site's shared learning tools (`src/learning/qLqr.ts`, `gpBins.ts`, `ilc.ts`, `bandit.ts`, `bayesOpt.ts`), with the site's own TypeScript computing the reference values on fixed inputs (`tests/fixtures/{lstdq,gp,ilc,bandit,safeopt}.json`, written by the opt-in test `tests/learning/notebookFixtures.test.ts` of the site: `NOTEBOOK_FIXTURES=<this repository>/tests/fixtures npx vitest run tests/learning/notebookFixtures.test.ts`). Every deterministic piece is compared; a training or a lesson run is not meant to reproduce a run on the site, since the environments here are different ones. Random draws are compared only where the notebook reproduces the site's stream exactly: the generator is mulberry32 (`src/core/rng.ts`) with its Box-Muller normal, ported into the bandit notebook, so Gamma and Beta draws and Thompson picks equal the site's. The other notebooks use NumPy's generator for their environments and are not compared on draws.

The differences below are the largest measured on this machine (Linux x86-64, Node 22, Python 3.12.3, NumPy 2.5.5), relative to the larger of 1 and the largest entry of the reference unless said. They are small because the two languages' math libraries agree to the last bit on these inputs here; another machine may differ in last bits, so each tolerance is set several orders above what was measured.

| Notebook | What | Compared on | Largest difference measured | Tolerance in the test |
| --- | --- | --- | --- | --- |
| `lstdq_lqr` | Linearization, discretization, LQR gain of the cart-pole | A, B by central differences; Ad, Bd at 100 Hz; the gain K and the gain of the half-motor rig | 0; 2.6e-23; 1.5e-15 and 7.7e-16 | 1e-7; 1e-9; 1e-8 |
| | Quadratic features and the policy's feature map T_K | one w of 5 numbers; K of the data sheet | 0 | 1e-15 |
| | LSTD-Q's gain-independent sums S1, S2, b | 3,000 real transitions of the rig, one by one and in a batch | 0 and 2.5e-15 | 1e-12 |
| | H and the average cost of the data sheet gain | the same sums | 2.5e-14 (loop), 1.2e-13 (batch); 4.8e-15 and 1.8e-13 | 1e-8; 1e-9 |
| | The same with forgetting (memory 600 s at 100 Hz) | sums, then H | 0 (loop), 4.1e-12 (batch, powers of the forgetting factor round differently); H 2.8e-12 | 1e-12 (loop), 1e-10 (batch); 1e-8 |
| | The direct estimator (the policy's own next action) | against the site's `LstdQ` and against the sums | 3.1e-14 and 4.1e-13 | 1e-8 |
| | Greedy gain, trust-region step, decrease test on the short batch | 3,000 transitions: H is not positive definite, the ratio is infinite, the test refuses | 5.7e-14; verdict equal | 1e-7 |
| | The same on a Q-function learned from 33,000 transitions | S1, S2, b of the site; H, greedy gain, the 15 % step, ratios of the step and of the full greedy step (the test passes) | 8.8e-14, 6.5e-14, 1.0e-15, 8.9e-16 | 1e-6, 1e-6, 1e-8 |
| | The decrease test on exact Q-functions at three discounts, and on a bad step | `model_q` at discount 0.9, 0.99 and 1, and a gain moved against the greedy direction | 2e-15 and 8.9e-16; verdicts equal (only discount 1 passes; the bad step is refused) | 1e-8 |
| `gp_friction` | The friction law | 11 speeds, three smoothings and a no-Coulomb case | 1.1e-16 | 1e-15 |
| | Bins: counts, means, mean inputs, pooled variance, refused samples | 500 samples of the rail, 18 bins with one sample, 4 samples out of range or non-finite | 0, 0, 0, 6.9e-18; refusals equal | 0, 1e-12, 1e-14, 1e-12 |
| | Posterior mean and standard deviation on the published grid (241 points) | length scale 0.04 and 0.15, minimum count 1 and 3 | 1.1e-13 and 2.9e-14 (default); 6.6e-14 and 3.3e-14 (minimum count 3); 2.9e-13 and 6.9e-14 (length scale 0.15) | 1e-9 |
| | Few samples, no samples, `curve_at` | six samples; none (the prior, 0 and 1.5); ten points inside and outside the grid | 2.4e-15; equal; 4.9e-14 | 1e-9 |
| `ilc_steering` | The lifted plant | 12 Markov parameters, 20 bins | 0 (equal) | exact |
| | The zero-phase low-pass | 20 samples at pole 0.4 and 0 | 0 | 1e-14 |
| | P-type updates with a lead, a filter and a limit | three trials, with and without the limit reached | 0 | 1e-14 |
| | The norm-optimal matrix and its updates | 12 bins at r = 0.05 and r = 1; three trials with a filter | 6.7e-16; 8.9e-16 | 1e-12 |
| | The spectral norm and the contraction | an 8 by 8 matrix; P-type lead 0 and 1, norm-optimal at two weights | 0 and 0 | 1e-12 |
| `thompson_margins` | The site's random stream | 12 values of mulberry32 (seed 12345), 9 normals (seed 777) | 0; 2.2e-16 | exact; 1e-14 |
| | ln Gamma, the incomplete beta function, its quantile | 6, 10 and 25 fixed inputs, including both tails and the symmetry branch | 0; 0; 4.4e-16 | 1e-12 |
| | Gamma (four shapes, one below 1) and Beta draws | six draws each from fixed seeds | 1.4e-17 | 1e-12 |
| | Beta arms, Gaussian arms | posteriors after 60 and 50 fixed observations; 12 Thompson picks each from seeded streams | counts equal; 0 (mean, variance); picks equal | exact; 1e-14 |
| | The safe ladder | counts from 150 fixed observations: upper bounds, highest certified rung (2), 12 Thompson picks (up to rung 3), a fresh ladder (all picks the start), a second ladder with a prior (rung 3) | 0; all equal | 1e-12 |
| `safeopt_tuning` | The grid; the ARD posterior | 63 candidates; mean and variance after 6 observations, covariances, predictions | equal; 1.4e-14, 3.6e-15; 1.8e-15 | 1e-10 |
| | A hypothetical observation | the closed-form posterior at every candidate, and against refitting the GP | 1.4e-14 and 1.4e-14 | 1e-10 and 1e-9 |
| | SafeOpt, step by step | three runs of 30, 24 and 12 observations on the warehouse's grid and kernels: after each, the safe set, the best candidate, the maximizers and the expanders must be equal, the next candidate equal, the intervals close | 1.7e-13, 1.1e-13, 8.5e-14 on the intervals; every set equal; the next candidate equal except one step | 1e-8 on the intervals |

One step of one SafeOpt run differs: two candidates' widths are equal in exact arithmetic, and the last bit of a subtraction breaks the tie one way in TypeScript and the other way in Python. The test allows a tie of that kind (both candidates in the pool with widths equal to 1e-12, at most one such step) and follows the site's choice afterwards, so the runs cannot diverge. The notebook's own runs, being in Python alone, are not affected.

Beyond the site's numbers, the tests check each notebook against facts of its own: the decrease identity of the Lyapunov test on a known plant (V of the next state equals z'Nz, and the largest ratio equals the generalized eigenvalue of the closed loop: 9.3e-14); the average cost against an iterated Lyapunov equation (1e-15); the binned GP against the textbook GP with a noise per point (2e-15); the lifted plant as the response to a unit input; the error of a P-type loop without a filter following (I - PL); the norm-optimal law lowering the error every trial; the incomplete beta function against its closed forms; the Gamma squeeze implying the logarithmic test for every shape; the hypothetical update against a refit; SafeOpt on a known function staying safe.

**The errors the tests catch.** Each was put into the notebook's code by hand, the notebook's tests run, and the code restored. All 50 were caught, by the tests named in brackets (a short name; some are caught by several).

- `lstdq_lqr` (10): the constant's column discounted (sums, direct estimator, forgetting); the policy's action sign +K z (features, sums); off-diagonal entries of H not halved (sums, H); the decrease test with H instead of H - G (the 33,000-transition case, exact Q-functions, the identity); without the 1/gamma (exact Q-functions); a greedy gain without the H_uu inverse (every greedy-gain test); forgetting weights reversed in a batch (forgetting); the direct estimator using the next action taken, not the policy's own (direct against site); P_K taken as a block of H, not [I; -K]'H[I; -K] (3 tests); the average cost with the push's standard deviation, not its variance (the Lyapunov test).
- `gp_friction` (9): bin noise sigma^2 instead of sigma^2/n (6 tests); the bin centre instead of the mean input (8); the pooled variance with n instead of n - 1 (6); Welford's update with d*d (6); minimum count off by one (6); the Stribeck term without the square (law); the prior variance sf instead of sf^2 (7); the kernel without the 1/2 (7); `curve_at` not clamped (curve_at).
- `ilc_steering` (9): the filter's forward pass only (filter, updates, norm-optimal); P-type looking behind (6); norm-optimal with the input weight dropped; the contraction with LP instead of PL; the limit applied before the filter; the lifted matrix shifted by one (4); the lifted matrix wrapping past the parameters (2); the power iteration returning the norm of z, not its square root; the P-type matrix with the lead on the wrong side (3).
- `thompson_margins` (11): the Gamma squeeze constant 0.01 for 0.0331 (the squeeze property; draws from a stream do not show it, the wrongly accepted draws are rare); the shape below 1 without U^(1/shape) (draws); the incomplete beta's symmetry with a and b not swapped (5); the quantile bisection cut to 12 steps (4); the ladder's bound not made monotone (3); the ladder's posterior with passes and failures swapped (3); the Gaussian gain v/s2 for v/(v+s2); the normal without its spare (5); the Beta update swapped (2); the ladder exploring two rungs above the certified one; the mulberry32 shift (5).
- `safeopt_tuning` (11): the kernel with |d| for d^2 (7); one length scale for both inputs (6); the intervals overwritten and not intersected (4); the expanders using the constraint's lower bound (3); the hypothetical variance minus c, not c^2 (4); the maximizers by the lower bound (1); the safe set by the upper bound (4); the widths not scaled by the signal spread (1); the posterior mean without the prior mean (7); the constraint's confidence factor 1 for 2.5 (4); the best candidate by the mean and not the lower bound (2).

The one case a first version missed was instructive: the Gamma squeeze made *stricter* (0.331 for 0.0331) cannot be caught, because it is a shortcut that implies the logarithmic test and a stricter shortcut only runs slower; the draws are identical. The test is about the other direction, a squeeze too permissive.

## Results against the lab's acceptance numbers

Same plant, same settings, same evaluation (five fixed starts, deterministic policy, the mean return; "held" is the share of 20 fresh starts, the lab's seeds 1001-1020, on which the episode lasts to its end: the pole stays up and the cart stays on the track). The lab's reference, an LQR, scores −0.070. The first two notebooks' rows are from the pilot; the rest are the same measurement for the new notebooks (ten training seeds each, the lab's three where it has them).

Per training seed, final evaluation return / share of the 20 fresh starts held:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, 40,960 samples, this repository | −0.101 / 100% | −0.074 / 100% | −0.116 / 100% | −0.075 / 100% | −0.086 / 100% | −0.074 / 100% | −0.080 / 100% | −0.073 / 100% | −0.073 / 100% | −0.081 / 100% |
| PPO, the lab (TypeScript) | −0.083 / 100 % | −0.095 / 100 % | −0.094 / 100 % | | | | | | | |
| DQN, 30,000 samples, 5 levels, this repository | −1.995 / 100% | −2.901 / 100% | −7.118 / 0% | −2.284 / 100% | −1.684 / 95% | −2.229 / 100% | −3.392 / 95% | −6.955 / 0% | −6.278 / 0% | −4.783 / 50% |
| DQN, the lab (TypeScript) | −1.569 / 100 % | −5.466 / 0 % | −2.555 / 100 % | | | | | | | |
| SAC, 12,000 samples, this repository | −0.095 / 85% | −0.077 / 95% | −0.143 / 95% | −0.371 / 85% | −5.427 / 5% | −0.140 / 95% | −0.135 / 85% | −0.142 / 90% | −0.084 / 95% | −0.177 / 100% |
| SAC, the lab (TypeScript) | −0.242 / 95 % | −0.105 / 95 % | −0.113 / 100 % | | | | | | | |
| REINFORCE, 151,552 samples, this repository | −5.253 / 0% | −5.190 / 0% | −5.212 / 5% | −5.174 / 0% | −5.238 / 0% | −4.358 / 5% | −5.328 / 0% | −5.207 / 0% | −5.415 / 0% | −5.302 / 0% |
| Behavior cloning, 10 episodes (3,000 labels), this repository | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.071 / 100% | −0.072 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% |
| DAgger, 3 episodes and 6 rounds (about 4,500 labels), this repository | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.071 / 100% | −0.070 / 100% | −0.070 / 100% |
| Behavior cloning, small network (8 units), this repository | −4.223 / 10% | −1.319 / 70% | −4.246 / 50% | −0.112 / 85% | −5.222 / 0% | −0.085 / 100% | −5.457 / 0% | −5.235 / 35% | −3.298 / 60% | −5.197 / 5% |
| DAgger, small network (8 units), this repository | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.071 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.070 / 100% | −0.071 / 100% | −0.070 / 100% |


**PPO.** The notebook's PPO ends at a median of −0.077 over ten seeds (range −0.116 to −0.073), holding the pole on every fresh start in all ten runs; the lab's three seeds end at −0.083 to −0.095. The distributions overlap; the lab's three are inside the notebook's range. The notebook's median is a little better than the lab's three numbers, and its worst seeds (−0.101, −0.116) a little worse; with three lab seeds that is not a difference we can resolve. Wall time: the lab 22 s per run in Node, the notebook about 15 to 30 s here.

**DQN.** The notebook's DQN ends at a median of −3.147 over ten seeds (range −7.118 to −1.684), holds the pole on at least 95 % of the fresh starts in 6 runs and on fewer than half in 3. The lab's three seeds: two hold, one does not (−5.466, 0 %). So the lab's finding reproduces: DQN on this plant is far from the LQR, and less reliable than PPO (about one run in three does not learn within 30,000 samples, in the lab and here). The notebook's best runs (−1.68, −1.99) are close to the lab's best (−1.57); individual seeds are not comparable. Wall time: the lab about 70 s per run in Node, the notebook about 25 to 45 s here.

Why the runs differ: other random streams, float32 against float64, and PyTorch's operation order, over 40,000 or 30,000 sequential updates (see the parity section).

**SAC.** The notebook's SAC ends at a median of −0.141 over ten seeds (range −5.427 to −0.077); nine of the ten runs hold the pole on at least 85 % of the fresh starts, and one (seed 5) did not learn within 12,000 samples. The lab's three seeds end at −0.242, −0.105 and −0.113 and hold 95 %, 95 % and 100 %; they lie inside the notebook's range, and with three lab seeds that is all we can say. SAC is less reliable at this budget than PPO at its own: one run in ten did not learn here, and several of the knob changes the notebook tries lose a seed. Wall time: the lab about 78 s per run in Node, the notebook about 25 to 45 s here.

**REINFORCE.** At the lab's settings (151,552 samples, 37 updates) it does not learn the cart-pole: median −5.225 over ten seeds (range −5.415 to −4.358), the pole held on at most 5 % of the fresh starts in every run. The lab does not offer REINFORCE on this plant (only on the double integrator), so there is no lab number to compare with; the notebook says so, and shows that the same code learns with batches of 512 (−0.097, −0.099, −0.109 on seeds 1 to 3, in PPO's range) or with 600,000 samples (−0.113, −0.178, −0.213). Wall time: about 25 to 35 s here.

**Behavior cloning and DAgger.** On the lab's settings both copy the expert exactly: the evaluation return is −0.070 to −0.072 on all ten seeds for both, and the pole is held on every fresh start in every run. The lab's own acceptance numbers for imitation are on the pendulum's swing-up and the double cart-pole, not on this plant, so the reference here is the expert's own −0.070. To make the clone's mistakes visible the notebook also trains a small network (one hidden layer of 8 units; not the lab's setting): behavior cloning then ends at a median of −4.234 (range −5.457 to −0.085) and holds every fresh start in one run of ten, and DAgger ends at −0.070 in all ten runs. That comparison is confounded, and the notebook says so: the same small network cloned for 150 epochs, or from 15 expert episodes, or with noise in the demonstrations, also holds the pole (three seeds each). Wall time: about 20 to 30 s for the whole notebook.

## What is and is not tested

- Tested here: everything in the parity tables; all ten notebooks executed end to end in smoke mode (locally with papermill, Python 3.12.3, PyTorch 2.15.0 CPU, NumPy 2.5.5, Matplotlib 3.11.2, MuJoCo 3.14.0); the five cart-pole notebooks trained in full on this machine, ten training seeds each (the three newest about 27, 22 and 21 s a run for SAC, REINFORCE and imitation), with the what-to-try tables at three training seeds per row; the five NumPy notebooks executed in full, and the numbers quoted in their text and tables taken from those runs (their seeds are fixed, so a run here gives the same numbers).
- Not tested: Colab itself (no Colab session was available), so the Colab runtime's Python and library versions, and its run time, are assumptions: the default CPU runtime, with PyTorch, NumPy and Matplotlib preinstalled. The first cell of the cart-pole notebooks pins MuJoCo only; the five NumPy notebooks pin nothing.
- Not tested in the robot learning notebooks: that their environments say anything about the site's tasks (they are models built for the lessons), and the parity of any random draw other than the bandit notebook's, whose stream is the site's. The parity tests share `tests/nbcode.py`, which imports PyTorch, so running them needs the full `requirements.txt`; the notebooks themselves need NumPy and Matplotlib only.
- The GitHub Actions workflow runs `scripts/ci.sh`, which also passes locally.

## References

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016, arXiv:1506.02438.
- V. Mnih et al. *Human-level control through deep reinforcement learning.* Nature 518, 529-533, 2015. doi:10.1038/nature14236.
- H. van Hasselt, A. Guez, D. Silver. *Deep Reinforcement Learning with Double Q-Learning.* AAAI 2016. doi:10.1609/aaai.v30i1.10295.
- F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev. *Time Limits in Reinforcement Learning.* ICML 2018, PMLR 80:4042-4051.
- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- T. Haarnoja, A. Zhou, P. Abbeel, S. Levine. *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML 2018, PMLR 80:1861-1870 (arXiv:1801.01290); and T. Haarnoja et al. *Soft Actor-Critic Algorithms and Applications.* arXiv:1812.05905, 2018 (the learned temperature).
- S. Fujimoto, H. van Hoof, D. Meger. *Addressing Function Approximation Error in Actor-Critic Methods.* ICML 2018, PMLR 80:1587-1596 (twin critics).
- D. P. Kingma, M. Welling. *Auto-Encoding Variational Bayes.* ICLR 2014 (the reparameterization trick).
- R. J. Williams. *Simple statistical gradient-following algorithms for connectionist reinforcement learning.* Machine Learning 8, 229-256, 1992 (REINFORCE).
- R. S. Sutton, D. McAllester, S. Singh, Y. Mansour. *Policy Gradient Methods for Reinforcement Learning with Function Approximation.* NeurIPS 1999.
- S. Ross, J. A. Bagnell. *Efficient Reductions for Imitation Learning.* AISTATS 2010, PMLR 9:661-668.
- S. Ross, G. J. Gordon, J. A. Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning.* AISTATS 2011, PMLR 15:627-635 (DAgger).
- M. Laskey, J. Lee, R. Fox, A. Dragan, K. Goldberg. *DART: Noise Injection for Robust Imitation Learning.* CoRL 2017, PMLR 78:143-156.
- A. G. Barto, R. S. Sutton, C. W. Anderson. *Neuronlike adaptive elements that can solve difficult learning control problems.* IEEE Trans. Systems, Man, and Cybernetics SMC-13(5), 834-846, 1983 (the cart-pole).

The five robot learning notebooks list their own references: Bradtke, Ydstie and Barto (1994), Bradtke and Barto (1996), Lagoudakis and Parr (2003) and Hewer (1971) for LSTD-Q and policy iteration; Rasmussen and Williams (2006) and Welford (1962) for the GPs; Bristow, Tharayil and Alleyne (2006) and Amann, Owens and Rogers (1996) for ILC; Thompson (1933), Russo et al. (2018) and Marsaglia and Tsang (2000) for the bandits; Sui et al. (2015) and Berkenkamp, Krause and Schoellig (2023) for SafeOpt.

The code is written from the equations; no course's homework code was used.

## License

Apache License 2.0 (`LICENSE`), copyright Cenovec. MuJoCo is also Apache-2.0. The C++'s third-party components are listed in [`cpp/THIRD_PARTY_NOTICES.md`](cpp/THIRD_PARTY_NOTICES.md).
