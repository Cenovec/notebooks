# Hybrid A*, function by function

This is a walkthrough of `hybrid_astar/hybrid_astar.hpp` and `hybrid_astar/hybrid_astar.cpp`. It explains what each function is for and why it is written the way it is. It assumes you know what A* is. The code is a port of the site's TypeScript (`src/tasks/warehouse/hybridAstar.ts` and the pieces of `planning.ts`, `geometry.ts` and `world.ts` it uses).

## The problem

A wheeled robot (a differential drive: two driven wheels, it can also turn on the spot) must get from a pose `(x, y, heading)` to a point on a warehouse floor with racks on it, without touching anything, along a path whose curvature never exceeds what the controller that follows it can do. Plain grid A* gives a path of straight segments and sharp corners; a robot following it has to stop and pivot at every corner. Hybrid A* (Dolgov, Thrun, Montemerlo and Diebel, 2010) fixes that by searching over *arcs*:

- A **node** is a continuous pose. The grid is only used to decide whether two nodes are "the same place": a cell is 0.1 m by 0.1 m by 5 degrees of heading (72 headings), and a cell keeps the cheapest node that reached it.
- A **move** is a circular arc 0.25 m long with one of five curvatures, `-1, -1/2, 0, 1/2, 1` divided by the tightest turning radius (0.6 m): hard right, soft right, straight, soft left, hard left. Each arc is integrated exactly and each is checked every 5 cm against the map.
- The **cost** of a path is its length, plus 0.15 per radian turned (curving is paid for), plus a little for changing curvature from one arc to the next.

What it does not have, and nor does the TypeScript: reverse moves (the robot only drives forward, apart from one turn on the spot at the start), and an *analytic expansion* (a closed-form curve tried towards the goal from every node, which the paper uses to finish quickly). The search simply ends when a node is within 15 cm of the goal.

## The map (`FloorPlan`, `map_distance`, `DistanceGrid`, `inflate`)

`FloorPlan` is a rectangle with walls round it and solid axis-aligned blocks inside. `warehouse_plan()` is the site's: 15 m by 8 m, nine racks.

`distance_to_rect` and `map_distance` give the *signed* distance from a point to the nearest obstacle (positive in free space, negative inside a block, and the walls count). Signed distance is the right quantity because the planner's only question about a point is "how close to something is it?".

`DistanceGrid` samples `map_distance` at every cell centre of a 0.1 m grid and stores it as a 32-bit float. That is on purpose: the TypeScript stores a `Float32Array`, and a path decision made on a rounded distance must be the same decision. `lookup(x, y)` returns the nearest cell's value (or the exact distance outside the grid).

`inflate` turns the distance grid into an occupancy grid: a cell is blocked if its centre is closer than `inflation` to an obstacle. `inflation` is the robot's radius plus a safety margin, so a *point* that is free in the inflated map is a place the whole robot fits. The `+ 1e-6` makes a cell exactly `inflation` away count as blocked whichever way float32 rounded it.

`js_round` is JavaScript's `Math.round`. It exists because `std::round` differs for negative halves (`-2.5` rounds to `-3` in C++ and to `-2` in JavaScript), and every cell index goes through it. A test pins this; the arcs can wander outside the map, where negative coordinates appear.

## The heuristic (`distance_to_goal`)

A* needs an estimate of the cost still to go. Here it is Dijkstra's shortest distance from every free cell to the goal cell, on the 8-connected grid of the inflated map, computed once at the start by running Dijkstra's algorithm *from the goal outwards*. It knows about the racks (a straight-line estimate would lead the robot into a rack and let it find out slowly), but it knows nothing about turning radii. A diagonal step costs `sqrt(2)` cells and may not cut a corner (both cells it passes between must be free), which matches the robot's width.

It is **not admissible** (A*'s guarantee of the cheapest path needs an estimate that never exceeds the true cost). The grid distance can be up to 8 % more than the shortest Euclidean path, so the path found is drivable and clear, not necessarily the cheapest. This is stated in the TypeScript and is the reason `cost` is reported but not claimed optimal.

## The open set (`MinHeap`)

The open set is a binary min-heap keyed by `f = g + h`. It is written out in twenty lines instead of using `std::priority_queue`, for a reason that matters for a *port*: when two nodes have exactly the same `f`, which one is expanded first decides which of two equally good paths the search finds. The TypeScript's heap has a particular rule (a new item sifts up only past parents that are strictly larger; a parent sifts down to the left child unless the right is strictly smaller), and `std::priority_queue` has another. The tests compare the *whole order of expansions* of the TypeScript's search, and they fail if either rule is changed (the README lists the mutation checks). So the C++ uses the TypeScript's rule, not a looser test.

## `nearest_free`

Scans the square of cells within `max_cells` (15, or 1.5 m) of `(i, j)` row by row and returns the free cell with the smallest squared distance; among equals, the first found in scan order (the comparison is strict). Used three times: to snap the goal to free space when it is inside the inflated zone (a pick slot right at a rack face), to find the start's cell when the robot is parked inside the inflated zone, and in the heuristic for the same reason.

## Arcs and angles (`arc_end`, `wrap_angle`, `heading_bin`)

`arc_end` gives the pose after driving an arc of length `l` at curvature `k`: the heading turns by `k l`, and the position follows the circle of radius `1/k` (`x += (sin(th2) - sin(th)) / k`, `y -= (cos(th2) - cos(th)) / k`). For `k` near zero it is a straight line, since the formula divides by `k`. Exact integration means a path of many arcs does not accumulate integration error, and the tests check a full circle comes back to its start.

`wrap_angle` maps an angle to `(-pi, pi]` through `atan2(sin a, cos a)`, which is robust for any magnitude of `a`; the `-pi` to `pi` fix makes the interval half-open.

`heading_bin` is the discretisation of the heading: wrap it to `[-pi, pi)`, shift by pi, divide by 5 degrees and **round** (not truncate: a bin is *centred* on a multiple of 5 degrees), modulo 72. Truncating would put 4.9 degrees in the wrong cell. The unit tests pin the edges and the test of whole plans fails if the bins change.

## `hybrid_astar`: the search, in order

1. **Maps.** Build the distance grid and the inflated map. (The TypeScript caches them between calls; the C++ rebuilds them, 12,000 cells, which is a small part of a call.)
2. **The goal.** Snap it to the nearest free cell (`goal blocked` if there is none within 1.5 m). If the true goal is inside the inflated zone, the search aims at the snapped cell and the true goal is appended to the path at the end.
3. **The heuristic** (Dijkstra from the goal cell), and the *start's escape rule*: near the start (the first `escape` = 0.6 m of path), a path may leave the inflated zone but never come closer to an obstacle than the robot is now (less 2 cm) and never closer than `start_clearance`. A robot parked at a rack face is already inside the inflated zone, and without this rule every arc out of it would be "blocked". The rule says: drive out, but not along the rack's corner.
4. **The heuristic function `h_of`.** Dijkstra's value at the pose's cell, or, if the cell is blocked or off the grid, its nearest free cell's value plus the straight-line distance to it; never less than the straight line to the goal.
5. **The start.** If it has no way to the goal in the grid at all (a goal walled in), stop with `no path` and zero expansions: no search can help.
6. **The main loop.** Take the node with the smallest `f` from the heap. Skip it if its cell was already closed (a cheaper node got there first: the heap may still hold the stale entry). Close the cell. If the node is within `goal_radius` of the goal, stop. Otherwise expand it: for each of the five curvatures, check the arc every 5 cm against the map (all samples must be free); if clear, make a child at the arc's end, with `g = parent g + step + turn_cost |k step| + a small cost for changing curvature`. A child is dropped if its cell is closed or already holds a node at least as cheap (`g <= new g + 1e-12`, the tolerance keeping rounding from deciding). At the **start node only**, also add the turns on the spot, seven headings in steps of 45 degrees, so a robot facing a rack can turn out into the aisle first. A turn on the spot costs twice the arc rule's price per radian, adds no length, and is not entered in the table of best nodes, so it never blocks an arc into the same cell.
7. **Giving up.** If the heap runs dry or `max_expansions` is reached: `no path`. The expansions made are still reported.
8. **The path.** Walk the parents back from the goal node, reverse, and resample each arc every 5 cm. Turns on the spot add no points (the position does not change). The last point is the goal itself.

`PlanResult` also carries three things the TypeScript does not return: `cost` (the goal node's `g`), `nodes` (the chain with each node's pose, cost and the move that reached it), and `expansion_keys` (the cell expanded at every step). They are in the result because the tests compare against them and because they are what a reader wants to look at when asking "why did it go that way?".

## What the tests hold it to

`hybrid_astar/tests/hybrid_astar_test.cpp` compares the following with what the TypeScript computed (the README has the measured differences): the racks and the dock; the distance grid's lookups; which cells the inflation blocks, *cell by cell*; Dijkstra's distance at every cell; `nearest_free`; arcs and angle wrapping; and thirteen whole plans: the status, the number of expansions and **the whole sequence of expanded cells** (exact), the path's samples, length and cost, and the chain of nodes with the move that reached each. The plans include the warehouse's dock to a point and to a pick slot, a goal inside a rack, a start inside the inflated zone, a goal behind the robot in an aisle too narrow for a U-turn (the turn on the spot), a clear straight line, a goal walled in, an L-shaped one-cell corridor the grid can pass and the arcs cannot (the open set runs dry), a search stopped by `max_expansions`, and a goal with no free cell near it.
