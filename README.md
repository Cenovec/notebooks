# Cenovec notebooks

Jupyter notebooks that teach the methods of [Cenovec](https://cenovec.com)'s courses with Python code you can read and run on Google Colab. Each notebook is a lesson (the problem, the method's idea and equations, the code in small cells with comments that say why, training with a live plot, evaluation, and a list of things to try). Nothing runs on our servers: you open a notebook in Colab, or run it on your own machine.

Five notebooks on the cart-pole, the environment of the Deep RL lab on cenovec.com: the pilot's two (PPO and DQN) and three more (SAC, REINFORCE, and imitation learning with behavior cloning and DAgger).

| Notebook | Method | Open |
| --- | --- | --- |
| `ppo_cartpole.ipynb` | Proximal policy optimization (PPO) with generalized advantage estimation | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/ppo_cartpole.ipynb) |
| `dqn_cartpole.ipynb` | Deep Q-network (DQN), double DQN, replay, target network | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/dqn_cartpole.ipynb) |
| `sac_cartpole.ipynb` | Soft actor-critic (SAC): squashed Gaussian policy, twin critics, entropy-regularized targets, learned temperature | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/sac_cartpole.ipynb) |
| `reinforce_cartpole.ipynb` | REINFORCE: return from each step on, a learned baseline, one step per batch | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/reinforce_cartpole.ipynb) |
| `imitation_cartpole.ipynb` | Behavior cloning and DAgger, from the lab's LQR expert (computed from the MuJoCo model) | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/imitation_cartpole.ipynb) |

## The environment

The notebooks use the lab's own cart-pole, `mj-cart-pole`: the same MuJoCo model (a slide joint, a hinge, a force motor; the MJCF is written out in the notebook), the same 20 ms sample integrated by the lab's RK4 over four 5 ms substeps on MuJoCo's forward dynamics, the same observation, reward, termination and limits, the same random starting states, wrapped as a small Gymnasium-style class (`reset()`, `step()` returning `(obs, reward, terminated, truncated, info)`). It needs `mujoco==3.14.0`, the version the lab runs in the browser.

The hyperparameters are the lab's defaults under the lab's names (the knobs on the lab's page), so the same values can be set in both places. Two changes, both the lab's own settings for this body: PPO's step budget is 40,000 samples (150,000 is its default elsewhere) and SAC's is 12,000 (15,000 elsewhere). REINFORCE and the imitation methods run on the lab's defaults. The lab's page offers REINFORCE only on the double integrator, a simpler task; the notebook runs it on the cart-pole anyway, and at the lab's settings it does not learn to balance the pole there (see the results below). The imitation notebook adds one variant of its own, a small network (one hidden layer of 8 units), to make the clone's mistakes visible; it is labelled as not the lab's.

The imitation notebook also builds the lab's expert, the LQR of the plant's own cost, from the MuJoCo model: it linearizes the dynamics by finite differences, discretizes with a zero-order hold and solves the discrete Riccati equation by iteration (no new dependency: NumPy only).

## Run it

**On Colab.** Open a notebook with the link above and choose Runtime, Run all. The default CPU runtime is enough; the first cell installs MuJoCo. Not tested on Colab itself (see "What is and is not tested").

**Locally** (Python 3.12):

```
python -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter lab            # or: python -m ipykernel install --user --name python3
```

Run time on CPU, measured on a desktop machine with two PyTorch threads (an estimate for Colab's free CPU is about three times that: not measured there): PPO about 15 to 30 s, DQN about 25 to 45 s, SAC about 25 to 45 s, REINFORCE about 20 to 35 s, imitation (cloning, DAgger and the drift checks) about 20 to 30 s, for a full run.

A short run for checking that a notebook executes, as CI does: set `SMOKE = True` in the parameters cell, or run

```
python -m papermill ppo_cartpole.ipynb out/ppo.ipynb -p SMOKE True
```

## Tests and CI

`bash scripts/ci.sh` runs what CI runs (`.github/workflows/notebooks.yml`): the parity tests (`pytest tests`), then each notebook executed end to end with papermill in smoke mode. The tests execute the notebooks' own definition cells (cells tagged `defs`), so what is tested is the code a reader runs, not a copy of it.

## Parity with the site

The notebooks are reference implementations in PyTorch and NumPy. They are **not bit-identical** to the lab's TypeScript, and a training run is not meant to reproduce a run on the site: the random streams differ (the lab's mulberry32 and its own initializer against NumPy's and PyTorch's), the networks here are float32 and the lab's float64, and a training run amplifies any such difference (two runs that differ in one last bit end in different places). What is held to the lab, with the lab's own TypeScript computing the reference values (`tests/fixtures/*.json`, written by an opt-in test of the site's code, `tests/labs/deepRl/notebookFixtures.test.ts`), is every piece that is deterministic given its inputs:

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

- Tested here: everything in the parity table; all five notebooks executed end to end in smoke mode (locally with papermill, Python 3.12.3, PyTorch 2.15.0 CPU, NumPy 2.5.5, Matplotlib 3.11.2, MuJoCo 3.14.0) and, for the three newest, in full (about 27, 22 and 21 s for SAC, REINFORCE and imitation); full trainings on this machine, ten training seeds each. The what-to-try tables are three training seeds per row.
- Not tested: Colab itself (no Colab session was available), so the Colab runtime's Python and library versions, and its run time, are assumptions: the default CPU runtime, with PyTorch, NumPy and Matplotlib preinstalled. The first cell pins MuJoCo only.
- The GitHub Actions workflow has not run yet (the repository has not been pushed); `scripts/ci.sh`, which it calls, passes locally.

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

The code is written from the equations; no course's homework code was used.

## License

Apache License 2.0 (`LICENSE`), copyright Cenovec. MuJoCo is also Apache-2.0.
