# Cenovec notebooks

Jupyter notebooks that teach the methods of [Cenovec](https://cenovec.com)'s courses with Python code you can read and run on Google Colab. Each notebook is a lesson (the problem, the method's idea and equations, the code in small cells with comments that say why, training with a live plot, evaluation, and a list of things to try). Nothing runs on our servers: you open a notebook in Colab, or run it on your own machine.

This is the pilot: two notebooks on the cart-pole, the environment of the Deep RL lab on cenovec.com.

| Notebook | Method | Open |
| --- | --- | --- |
| `ppo_cartpole.ipynb` | Proximal policy optimization (PPO) with generalized advantage estimation | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/ppo_cartpole.ipynb) |
| `dqn_cartpole.ipynb` | Deep Q-network (DQN), double DQN, replay, target network | [Open in Colab](https://colab.research.google.com/github/cenovec/notebooks/blob/main/dqn_cartpole.ipynb) |

## The environment

The notebooks use the lab's own cart-pole, `mj-cart-pole`: the same MuJoCo model (a slide joint, a hinge, a force motor; the MJCF is written out in the notebook), the same 20 ms sample integrated by the lab's RK4 over four 5 ms substeps on MuJoCo's forward dynamics, the same observation, reward, termination and limits, the same random starting states, wrapped as a small Gymnasium-style class (`reset()`, `step()` returning `(obs, reward, terminated, truncated, info)`). It needs `mujoco==3.14.0`, the version the lab runs in the browser.

The hyperparameters are the lab's defaults under the lab's names (the knobs on the lab's page), so the same values can be set in both places. The one change is PPO's step budget: 40,000 samples, the lab's setting for this body (150,000 is its default elsewhere).

## Run it

**On Colab.** Open a notebook with the link above and choose Runtime, Run all. The default CPU runtime is enough; the first cell installs MuJoCo. Not tested on Colab itself (see "What is and is not tested").

**Locally** (Python 3.12):

```
python -m venv .venv && . .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter lab            # or: python -m ipykernel install --user --name python3
```

Run time on CPU, measured on a desktop machine with two PyTorch threads (an estimate for Colab's free CPU is about three times that: not measured there): PPO about 15 to 30 s, DQN about 25 to 45 s, for a full run.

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

The tests also fail on the usual implementation errors (checked by hand while writing them): treating a time-out as a fall in GAE moves the value targets by 0.14, letting the running sum cross trajectory cuts by 2.1, ignoring the fall by 0.07, a different number of integration substeps by 10 in state.

## Results against the lab's acceptance numbers

Same plant, same settings, same evaluation (five fixed starts, deterministic policy, the mean return; "held" is the share of 20 fresh starts, the lab's seeds 1001-1020, on which the pole stays up for the whole episode). The lab's reference, an LQR, scores −0.070.

Per training seed, final evaluation return / share of the 20 fresh starts held:

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PPO, 40,960 samples, this repository | −0.101 / 100% | −0.074 / 100% | −0.116 / 100% | −0.075 / 100% | −0.086 / 100% | −0.074 / 100% | −0.080 / 100% | −0.073 / 100% | −0.073 / 100% | −0.081 / 100% |
| PPO, the lab (TypeScript) | −0.083 / 100 % | −0.095 / 100 % | −0.094 / 100 % | | | | | | | |
| DQN, 30,000 samples, 5 levels, this repository | −1.995 / 100% | −2.901 / 100% | −7.118 / 0% | −2.284 / 100% | −1.684 / 95% | −2.229 / 100% | −3.392 / 95% | −6.955 / 0% | −6.278 / 0% | −4.783 / 50% |
| DQN, the lab (TypeScript) | −1.569 / 100 % | −5.466 / 0 % | −2.555 / 100 % | | | | | | | |


**PPO.** The notebook's PPO ends at a median of −0.077 over ten seeds (range −0.116 to −0.073), holding the pole on every fresh start in all ten runs; the lab's three seeds end at −0.083 to −0.095. The distributions overlap; the lab's three are inside the notebook's range. The notebook's median is a little better than the lab's three numbers, and its worst seeds (−0.101, −0.116) a little worse; with three lab seeds that is not a difference we can resolve. Wall time: the lab 22 s per run in Node, the notebook about 15 to 30 s here.

**DQN.** The notebook's DQN ends at a median of −3.147 over ten seeds (range −7.118 to −1.684), holds the pole on at least 95 % of the fresh starts in 6 runs and on fewer than half in 3. The lab's three seeds: two hold, one does not (−5.466, 0 %). So the lab's finding reproduces: DQN on this plant is far from the LQR, and less reliable than PPO (about one run in three does not learn within 30,000 samples, in the lab and here). The notebook's best runs (−1.68, −1.99) are close to the lab's best (−1.57); individual seeds are not comparable. Wall time: the lab about 70 s per run in Node, the notebook about 25 to 45 s here.

Why the runs differ: other random streams, float32 against float64, and PyTorch's operation order, over 40,000 or 30,000 sequential updates (see the parity section).

## What is and is not tested

- Tested here: everything in the parity table; both notebooks executed end to end in smoke mode (locally with papermill, Python 3.12.3, PyTorch 2.15.0 CPU, NumPy 2.5.5, Matplotlib 3.11.2, MuJoCo 3.14.0); full trainings on this machine, ten training seeds each.
- Not tested: Colab itself (no Colab session was available), so the Colab runtime's Python and library versions, and its run time, are assumptions: the default CPU runtime, with PyTorch, NumPy and Matplotlib preinstalled. The first cell pins MuJoCo only.
- The GitHub Actions workflow has not run yet (the repository has not been pushed); `scripts/ci.sh`, which it calls, passes locally.

## References

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016, arXiv:1506.02438.
- V. Mnih et al. *Human-level control through deep reinforcement learning.* Nature 518, 529-533, 2015. doi:10.1038/nature14236.
- H. van Hasselt, A. Guez, D. Silver. *Deep Reinforcement Learning with Double Q-Learning.* AAAI 2016. doi:10.1609/aaai.v30i1.10295.
- F. Pardo, A. Tavakoli, V. Levdik, P. Kormushev. *Time Limits in Reinforcement Learning.* ICML 2018, PMLR 80:4042-4051.
- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- A. G. Barto, R. S. Sutton, C. W. Anderson. *Neuronlike adaptive elements that can solve difficult learning control problems.* IEEE Trans. Systems, Man, and Cybernetics SMC-13(5), 834-846, 1983 (the cart-pole).

The code is written from the equations; no course's homework code was used.

## License

Apache License 2.0 (`LICENSE`), copyright Cenovec. MuJoCo is also Apache-2.0.
