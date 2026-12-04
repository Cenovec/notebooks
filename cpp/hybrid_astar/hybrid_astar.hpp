// Hybrid A* for a differential-drive robot on a map of rectangles: a port, in its logic, of the site's TypeScript
// (src/tasks/warehouse/hybridAstar.ts, with the pieces of planning.ts, geometry.ts and world.ts it uses). Read
// docs/hybrid_astar.md first: it walks through every function below and says why it is written the way it is.
//
// Hybrid A* (Dolgov, Thrun, Montemerlo and Diebel, "Path planning for autonomous vehicles in unknown semi-structured
// environments", IJRR 2010) is A* over grid cells of (x, y, heading) whose nodes keep their continuous pose, and whose
// moves are arcs the robot can drive. So the path never curves tighter than 1 / min_radius, and the controller that
// follows it need not stop to pivot at a corner.
//
// What this planner does not have, and the TypeScript does not either: reverse moves (the robot drives forward only,
// apart from one turn in place at the start) and an analytic expansion (a closed-form curve tried towards the goal
// from every node). The search ends when a node is within goal_radius of the goal's position.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace cenovec::hybrid_astar {

// ---------------------------------------------------------------------------------------------------------------------
// The map

struct Rect {
  double x0, x1, y0, y1;
};

struct Pose {
  double x = 0.0;
  double y = 0.0;
  double th = 0.0;  // heading, rad, counter-clockwise from +x
};

struct Point {
  double x = 0.0;
  double y = 0.0;
};

// A rectangular floor with walls around it and solid axis-aligned blocks inside.
struct FloorPlan {
  double width = 0.0;
  double height = 0.0;
  std::vector<Rect> blocks;
};

// The site's warehouse: 15 m x 8 m with nine racks in three rows (world.ts).
FloorPlan warehouse_plan();
// Where the robot starts every run: parked at the drop-off, facing west.
Pose warehouse_dock();

// Signed distance (m) from a point to a rectangle: positive outside, negative inside.
double distance_to_rect(double px, double py, const Rect& r);
// Signed distance to the nearest wall or block.
double map_distance(double px, double py, const FloorPlan& plan);

// JavaScript's Math.round: halves go up (towards +infinity). std::round sends them away from zero, which differs for
// negative halves, and the planner's cells are indexed by it.
double js_round(double v);

// The signed distance to the map sampled on a grid. Cell (i, j) is centred at (i res, j res). Stored as float32, as
// the TypeScript stores it (a Float32Array), so a cell's value is the same rounded number.
class DistanceGrid {
 public:
  DistanceGrid(double res, const FloorPlan& plan);

  double res() const { return res_; }
  int nx() const { return nx_; }
  int ny() const { return ny_; }
  const std::vector<float>& dist() const { return dist_; }

  int cell_x(double x) const { return static_cast<int>(js_round(x / res_)); }
  int cell_y(double y) const { return static_cast<int>(js_round(y / res_)); }
  bool inside(int i, int j) const { return i >= 0 && j >= 0 && i < nx_ && j < ny_; }
  // The distance at the nearest cell centre; outside the grid, computed exactly.
  double lookup(double x, double y) const;

 private:
  double res_;
  int nx_;
  int ny_;
  FloorPlan plan_;
  std::vector<float> dist_;
};

// An occupancy grid: 1 = blocked. Cell (i, j) is at index j * nx + i.
struct GridMap {
  int nx = 0;
  int ny = 0;
  double res = 0.0;
  std::vector<std::uint8_t> blocked;
};

// Cells whose centre is within `inflation` of an obstacle are blocked (ties count as blocked).
GridMap inflate(const DistanceGrid& grid, double inflation);

using Cell = std::pair<int, int>;
// The nearest free cell to (i, j) within max_cells, by Euclidean distance; the first one found among equals.
std::optional<Cell> nearest_free(const GridMap& map, int i, int j, int max_cells = 15);

// Dijkstra's distance (m) from every free cell to the goal cell on the 8-connected grid; infinity where cut off.
std::vector<double> distance_to_goal(const GridMap& map, int goal_i, int goal_j);

// ---------------------------------------------------------------------------------------------------------------------
// The planner

struct HybridOptions {
  double min_radius = 0.6;       // the tightest turn, m
  double step = 0.25;            // arc length of one expansion, m
  double turn_cost = 0.15;       // extra cost per radian of heading change, m/rad
  double goal_radius = 0.15;     // close enough to the goal's position, m
  int max_expansions = 40'000;   // expansions before giving up
  // Within `escape` metres of the start the arcs need only the clearance the robot has now (at least this one): a robot
  // parked inside the inflated zone drives out of it. 0 keeps the inflation everywhere.
  double start_clearance = 0.0;
  double escape = 0.6;
};

enum class Status { Ok, StartBlocked, GoalBlocked, NoPath };
std::string_view to_string(Status status);

// A node of the search tree that ended on the path: its pose, the cost to reach it (g), the path length so far, and
// how it was reached.
struct PathNode {
  enum class Move { Start, Arc, TurnInPlace };
  Pose pose;
  double g = 0.0;
  double length = 0.0;
  Move move = Move::Start;
  double curvature = 0.0;  // of the arc that reached it (Move::Arc), 1/m
};

struct PlanResult {
  Status status = Status::NoPath;
  std::vector<double> xs;  // the path, an arc sampled every 5 cm, ending exactly at the goal
  std::vector<double> ys;
  double length = 0.0;     // of the polyline, m
  int expanded = 0;        // nodes taken from the open set
  // What the TypeScript does not return and the tests and the walkthrough use:
  double cost = 0.0;                         // g of the goal node
  std::vector<PathNode> nodes;               // the chain from the start to the goal node
  std::vector<std::int64_t> expansion_keys;  // the cell key of every expansion, in order
};

// The pose after driving an arc of length l at curvature k from `from` (exact: a circle, or a line when k is ~0).
Pose arc_end(const Pose& from, double k, double l);
double wrap_angle(double a);

// The heading bin of a heading, in [0, 72): 5 degree cells.
int heading_bin(double th);

// Plans from a pose to a goal position. `inflation` is the robot's radius plus a safety margin.
PlanResult hybrid_astar(const Pose& from, const Point& to, double inflation, const HybridOptions& options,
                        const FloorPlan& plan);

}  // namespace cenovec::hybrid_astar
