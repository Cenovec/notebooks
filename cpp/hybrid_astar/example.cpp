// Plans a path for the warehouse robot from the dock to a pick slot in front of a rack, and draws it.
//
//   ./hybrid_astar_example
//
// The robot's radius plus a margin is 0.4 m (the inflation); the tightest turn is 0.6 m. The drawing is the floor seen
// from above, 20 cm to a character: '#' a rack, '*' the path, 'S' the start, 'G' the goal, '.' floor.
#include "hybrid_astar.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

using namespace cenovec::hybrid_astar;

int main() {
  const FloorPlan plan = warehouse_plan();
  const Pose start = warehouse_dock();
  const Rect& rack = plan.blocks[3];  // B1, the westmost rack of the middle row
  const Point goal{(rack.x0 + rack.x1) / 2.0, rack.y0 - 0.35};  // in the aisle, 35 cm from the rack face

  HybridOptions options;
  options.min_radius = 0.6;
  options.turn_cost = 0.15;
  options.start_clearance = 0.3;

  const auto t0 = std::chrono::steady_clock::now();
  const PlanResult plan_result = hybrid_astar(start, goal, 0.4, options, plan);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::printf("status: %s\n", std::string(to_string(plan_result.status)).c_str());
  if (plan_result.status != Status::Ok) return 1;
  std::printf("expanded %d nodes, path %.2f m long (%zu samples), cost %.3f, planned in %.1f ms\n",
              plan_result.expanded, plan_result.length, plan_result.xs.size(), plan_result.cost, ms);

  // Draw: row 0 at the top is the north wall.
  const double cell = 0.2;
  const int cols = static_cast<int>(plan.width / cell) + 1;
  const int rows = static_cast<int>(plan.height / cell) + 1;
  std::vector<std::string> canvas(static_cast<std::size_t>(rows), std::string(static_cast<std::size_t>(cols), '.'));
  const auto put = [&](double x, double y, char c) {
    const int i = static_cast<int>(x / cell + 0.5);
    const int j = rows - 1 - static_cast<int>(y / cell + 0.5);
    if (i >= 0 && i < cols && j >= 0 && j < rows) canvas[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = c;
  };
  for (int j = 0; j < rows; ++j) {
    for (int i = 0; i < cols; ++i) {
      if (map_distance(i * cell, (rows - 1 - j) * cell, plan) <= 0.0) canvas[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] = '#';
    }
  }
  for (std::size_t k = 0; k < plan_result.xs.size(); ++k) put(plan_result.xs[k], plan_result.ys[k], '*');
  put(start.x, start.y, 'S');
  put(goal.x, goal.y, 'G');
  for (const std::string& row : canvas) std::printf("%s\n", row.c_str());
  return 0;
}
