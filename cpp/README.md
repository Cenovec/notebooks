# Cenovec C++

Reference C++ implementations of algorithms that the [Cenovec](https://cenovec.com) site runs in TypeScript, for learners and for an engineer who needs to read every line and defend it. This folder is a CMake project of its own inside the notebooks repository; every path below is relative to it. Each is a small library, a command-line example that prints a result, tests that hold it to the site's own code on fixed inputs, and a walkthrough that says what each function is for and why it is written the way it is.

This is the start of the track: two algorithms.

| Algorithm | Library | Walkthrough | The site's TypeScript it is held to |
| --- | --- | --- | --- |
| iLQR on the constrained cart-pole, in a receding horizon | `ilqr/` | [docs/ilqr.md](docs/ilqr.md) | `src/tasks/constrained-cartpole/ilqr.ts`, `model.ts` |
| Hybrid A* for the warehouse robot | `hybrid_astar/` | [docs/hybrid_astar.md](docs/hybrid_astar.md) | `src/tasks/warehouse/hybridAstar.ts` and the pieces of `planning.ts`, `geometry.ts`, `world.ts` it uses |

The code is written to be read: modern C++20, RAII (no raw `new` or `delete`), `const` throughout, fixed-size Eigen types where the sizes are known, comments that say why and not what, clarity before cleverness. It is built with `-Wall -Wextra -Wpedantic -Werror`.

## Build and run

Needs CMake 3.24 or later, a C++20 compiler (g++ 13 here) and network access at configure time: CMake fetches Eigen, GoogleTest and nlohmann/json at pinned tags (`cmake/dependencies.cmake`, licenses in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

```
git clone https://github.com/cenovec/notebooks.git
cd notebooks/cpp
cmake -S . -B build
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
./build/ilqr/ilqr_example
./build/hybrid_astar/hybrid_astar_example
```

Each test program, run by itself (`./build/ilqr/ilqr_tests`), prints at its end the largest difference it measured per check next to the tolerance, which is the table below.

Measured here (g++ 13.3, Release, two compile jobs): configure with the three downloads 10 to 15 s, a clean build 20 s, all 23 tests 0.3 s. `ilqr_example` replans 60 times at 15 Hz in a mean of 97 microseconds a solve (two iterations each, warm-started; a 15 Hz controller has 66,667), and `hybrid_astar_example` plans the dock to a pick slot, 841 expansions and an 11.4 m path, in about 8 ms. These are single measurements on one machine, not a benchmark (the C++ builds its grids on every call).

## Parity with the site

The C++ is a port, not a copy of a different algorithm, and it is held to the site's code, not to a textbook. What is held is every piece that is deterministic given its inputs. The reference numbers come from the site's own TypeScript, run by an opt-in test in the site's repository (`tests/cpp/fixtures.test.ts`, `CPP_FIXTURES=<dir> npx vitest run tests/cpp/fixtures.test.ts`) that writes `tests/fixtures/ilqr.json` and `tests/fixtures/hybrid_astar.json` here. Writing them again gives the same files.

Neither TypeScript function returns everything the tests compare (the backward pass runs inside `solve`; the planner returns no cost and no history of its expansions). The fixture writer therefore runs a **copy of the module's source with one-line recorder calls inserted** at fixed anchors, and checks on every recorded run that the copy returns exactly what the unpatched module returns. The site's files are not touched.

### iLQR (`tests/fixtures/ilqr.json`: 18 solves in 13 cases, 81 backward passes)

| What | Compared on | Largest difference measured | Tolerance in the test |
| --- | --- | --- | --- |
| Accelerations (rod, box, with a tap on the pole) | 5 states by 4 forces | 3.6e-15 | 1e-12 |
| RK4 step (the planner's), plant step (semi-implicit Euler) | the same 20 points | 0 (RK4), 2.2e-16 (plant) | 1e-12 |
| Jacobians A and B by central differences | the same 20 points | 1.7e-10 (A), 2.2e-10 (B) | 1e-8 |
| Jacobians along the first trajectory of a solve | 20 steps | 1.1e-10 (A), 8.9e-10 (B) | 1e-8 |
| Stage cost, terminal cost, state penalty (value, gradient, curvature) | 5 states, past and inside the limits | 0 | 1e-12 |
| Linearization, Euler discretization | A, B, Ad, Bd | 0 | 1e-12 |
| LQR gain (value iteration here, the site's Riccati solver there) | 3 weightings and sample times | 6.4e-13 | 1e-10 (relative) |
| Backward pass: feedforward, feedback, predicted decrease | every iteration of every solve (75 passes), at the recorded regularization | 2.3e-8 (k), 1.1e-8 (K), 2.2e-9 (dV) | 1e-6 (relative) |
| Which backward passes fail and are retried | 6 failed passes of 81 | equal | exact |
| Regularization mu entering each solve | 17 solves | 0 | 1e-18 |
| Whole solves: iterations, status | 18 solves | equal | exact |
| Whole solves: final cost | 18 solves | 3.9e-10 | 1e-8 (relative) |
| Whole solves: forces | 360 values | 6.5e-7 (fast spin) | 1e-5 (relative) |
| Whole solves: planned trajectory | 1512 values | 1.3e-8 | 1e-6 (relative) |

The solves include a plain start, an LQR-guessed start, a force-saturated start (the clipped steps carry no feedback), a state-limit penalty with a margin, a receding horizon of four solves (the warm start and the regularization carry over), a reference shorter than the horizon, a start where the line search backs off to half steps, one already at the optimum where it finds nothing and stops, one with no iterations, and a stress case with a negative force weight in which the regularization retry runs.

**Why not bit-identical.** The dynamics are the same operations in the same order and agree to the last bit or two (3.6e-15 comes from `sin` and `cos`, glibc here and V8's own in the browser). The Jacobians are central differences with a step of 1e-6, which multiplies that last-bit difference by about 1e6, so they agree to 1e-9; the backward pass and the solve inherit it (forces to 6.5e-7 in the worst case, a fast spin at 6 rad/s). Eigen also sums products in a different order from the TypeScript's loops. `-ffp-contract=off` keeps the compiler from fusing multiply-adds (which would change rounding on a machine that has them). The iteration counts, the statuses, the line search's decisions and the retries are discrete and are compared exactly; a solve that took a different number of iterations would fail.

### Hybrid A* (`tests/fixtures/hybrid_astar.json`: 13 plans)

| What | Compared on | Largest difference measured | Tolerance in the test |
| --- | --- | --- | --- |
| The warehouse's racks | 9 racks | 0 (bit for bit) | exact |
| Distance-grid lookups (float32 cells) | 7 points, inside and outside the map | 0 | 1e-6 |
| Cells blocked by the inflation | all 12,231 cells | 0 cells differ | exact |
| Dijkstra's distance to the goal (the heuristic) | all 12,231 cells | 0 | 1e-12 |
| Nearest free cell | 4 queries | equal | exact |
| Arc end poses, angle wrapping | 6 arcs, 10 angles | 0 (arcs), 1.1e-16 (wrap) | 1e-14 |
| Status and number of expansions | 13 plans | equal | exact |
| **The cell expanded at every step** | all 3,754 expansions of 13 plans | equal | exact |
| Path samples, length | 1,421 samples; 13 lengths | 8.9e-16; 0 | 1e-12; 1e-11 |
| Path cost (g of the goal node), the chain of nodes with their pose, cost and move | 288 nodes | 6.9e-18 | 1e-12 |

The plans: the dock to a point, to a pick slot at a rack face, and to a goal inside a rack (the goal joined on at the end); a start inside the inflated zone; a goal behind the robot in an aisle too narrow for a U-turn (a turn on the spot at the start); tighter radius, longer step and larger goal radius; a clear straight line and a detour round a block; a goal walled in (no path, nothing expanded); an L-shaped one-cell corridor the grid can pass and the arcs cannot (the open set runs dry after 72 expansions); a search cut at 50 expansions; a goal with no free cell within 1.5 m.

**Ties.** The order in which a search expands nodes of equal `f` decides which of two equally good paths it finds, and `std::priority_queue` breaks ties differently from the TypeScript's binary heap. So the heap is written out (twenty lines in `hybrid_astar.cpp`) with the TypeScript's rule, and the test compares the *entire sequence of expanded cells*, not only the final path. The tie order is therefore matched, not tolerated: flipping either comparison in the heap fails the plans test (see below). The heading's cell is rounded as JavaScript's `Math.round` does (`js_round`; `std::round` differs for negative halves).

**Why the numbers are almost bit-identical.** The path is built from `sin`, `cos`, `atan2` and `hypot`, and on this machine glibc and V8 agree to the last bit on every value these 13 plans use. That is not guaranteed on another libm, which is why the continuous quantities have a tolerance (1e-12, a thousand times the largest difference seen). The discrete ones (cells, headings, expansion order, counts) are exact; they could in principle flip if a value sits within one ulp of a rounding boundary on another libm, and nothing here does.

## What the tests were checked to catch

Each of these errors was put into the C++ one at a time (script outside the repository), the project rebuilt, and the tests run. Every one but the last is caught; the test that catches it is in the right column.

| Error put in | Caught by |
| --- | --- |
| iLQR: sign of B in the Jacobian | Jacobians, backward pass, solves |
| iLQR: Jacobian step 1e-4 for 1e-6 | solves only (the Jacobian check's tolerance is too loose for it) |
| iLQR: regularization left out of Quu | backward pass, solves |
| iLQR: RK4 weights wrong | dynamics, Jacobians, backward pass, solves |
| iLQR: feedback kept on a clipped force | backward pass, solves |
| iLQR: line search takes any step, or skips the promised-decrease test | solves |
| iLQR: penalty without curvature, or without its margin; terminal cost without the penalty | cost, backward pass, solves |
| iLQR: warm start not shifted; regularization not lowered after a good step | solves (the regularization entering each solve is checked against the TypeScript's) |
| iLQR: Euler discretization with dt/2 | LQR |
| iLQR: V_xx not symmetrised | **not caught**: the effect is rounding, far below every tolerance |
| Hybrid A*: 36 headings; heading truncated and not rounded | heading unit test, plans |
| Hybrid A*: ties in the heap broken the other way (push or pop) | plans (the order of expansions) |
| Hybrid A*: `std::round` for cell indices | the rounding unit test only (no plan has a negative half) |
| Hybrid A*: diagonal steps cut corners | Dijkstra, plans |
| Hybrid A*: inflation without the 1e-6; grid lookup in double instead of float32 | inflated cells, lookups, plans |
| Hybrid A*: no curvature-change cost; turn cost on |k| and not |k step|; heuristic without the straight-line floor; closed set ignored; arcs checked at the end only; arc's y sign; turn on the spot allowed at every node | plans (and the unit tests where they apply) |

## What differs from the TypeScript

- **Linear algebra.** Eigen's fixed-size products and the TypeScript's nested loops sum in different orders: last-bit differences, above.
- **The LQR gain** is found by iterating the Riccati recursion (a dozen lines, readable) and not by the site's solver; they agree to 6e-13.
- **iLQR options.** The TypeScript's `constraints` list is kept (`BoundedConstraint`), the guess is a `std::function`. The C++ throws on a horizon below 1 or no reference, where the TypeScript would misbehave. `Ilqr` has a public `set_regularization` so a test can run one backward pass at a recorded `mu`; it is not used by `solve`.
- **iLQR pieces are public** (`linearize`, `backward_pass`, `forward_pass`, `penalty`, the costs), the TypeScript's are private, so each can be tested and read on its own. The backward pass makes one attempt; the retry loop is in `solve`, as in the TypeScript, where the attempt is inline.
- **Hybrid A*.** `PlanResult` also returns `cost`, `nodes` and `expansion_keys`. The TypeScript caches the distance grid and the inflated map between calls; the C++ rebuilds both on each call. `Status::StartBlocked` exists in both and neither ever returns it. The node's move is an enum (start, arc, turn in place) where the TypeScript uses `undefined` and `NaN` for the first two.
- **No analytic expansion, no reverse moves**: the TypeScript has neither, so this does not either. The "case that needs a reverse move" of a planner that has none is a goal behind the robot; the test shows it turns on the spot at the start instead.

## Not verified

- Only g++ on Linux x86-64 is run: 13.3 on the machine that measured the tables, and GitHub's `ubuntu-latest` in CI (`.github/workflows/cpp.yml` at the repository's root, on every push that changes `cpp/`).
- Other compilers, other libm versions, other CPUs (fused multiply-adds, other vector widths) are untested; the tolerances above were set from one machine.
- The retry of a failed backward pass is covered only by a stress case with a negative force weight, because a real cart-pole problem never fails it.
- The fixtures are what the TypeScript computes on 18 solves and 13 plans; they are fixed inputs, not a proof the two agree everywhere.

## Licence

Apache-2.0 (`LICENSE` at the repository's root). Third-party components: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The code is a port of Cenovec's own TypeScript; the cart-pole is safe-control-gym's (MIT), written from its definitions.
