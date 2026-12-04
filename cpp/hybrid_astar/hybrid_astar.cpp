#include "hybrid_astar.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cenovec::hybrid_astar {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr int kHeadings = 72;     // 5 degree heading cells
constexpr double kSample = 0.05;  // arcs are checked and resampled every 5 cm
constexpr double kPlanResolution = 0.1;

// A binary min-heap keyed by a double, written out (rather than std::priority_queue) for one reason: the order in which
// equal keys come out decides which of two equally good paths the search finds, and the TypeScript's heap is this one.
// std::priority_queue is a different binary heap and breaks ties differently; the tests compare the whole order of
// expansions, so the difference would show. See docs/hybrid_astar.md.
template <typename Payload>
class MinHeap {
 public:
  bool empty() const { return items_.empty(); }

  void push(double key, Payload payload) {
    items_.push_back({key, payload});
    std::size_t i = items_.size() - 1;
    while (i > 0) {
      const std::size_t parent = (i - 1) / 2;
      if (items_[parent].key <= key) break;  // an equal parent stays above: first in, first out among equals, roughly
      std::swap(items_[i], items_[parent]);
      i = parent;
    }
  }

  Payload pop() {
    const Payload top = items_.front().payload;
    const Item last = items_.back();
    items_.pop_back();
    if (!items_.empty()) {
      items_.front() = last;
      std::size_t i = 0;
      for (;;) {
        const std::size_t left = 2 * i + 1;
        if (left >= items_.size()) break;
        const std::size_t right = left + 1;
        const std::size_t child = (right < items_.size() && items_[right].key < items_[left].key) ? right : left;
        if (items_[child].key >= items_[i].key) break;
        std::swap(items_[i], items_[child]);
        i = child;
      }
    }
    return top;
  }

 private:
  struct Item {
    double key;
    Payload payload;
  };
  std::vector<Item> items_;
};

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------
// The map

FloorPlan warehouse_plan() {
  // Rows are lettered from the north (A, B, C); three racks in each, 2.8 m long and 0.56 m deep.
  const double row_y0[] = {6.04, 4.04, 2.04};
  const double rack_x0[] = {1.2, 4.8, 8.4};
  constexpr double length = 2.8;
  constexpr double depth = 0.56;
  FloorPlan plan;
  plan.width = 15.0;
  plan.height = 8.0;
  for (const double y0 : row_y0) {
    for (const double x0 : rack_x0) plan.blocks.push_back({x0, x0 + length, y0, y0 + depth});
  }
  return plan;
}

Pose warehouse_dock() { return {13.72, 4.0, kPi}; }

double distance_to_rect(double px, double py, const Rect& r) {
  const double dx = std::max({r.x0 - px, 0.0, px - r.x1});
  const double dy = std::max({r.y0 - py, 0.0, py - r.y1});
  if (dx > 0.0 || dy > 0.0) return std::hypot(dx, dy);
  // Inside: minus the distance to the nearest face.
  return -std::min({px - r.x0, r.x1 - px, py - r.y0, r.y1 - py});
}

double map_distance(double px, double py, const FloorPlan& plan) {
  double d = std::min({px, plan.width - px, py, plan.height - py});  // the walls
  for (const Rect& r : plan.blocks) d = std::min(d, distance_to_rect(px, py, r));
  return d;
}

double js_round(double v) {
  const double floor_v = std::floor(v);
  return (v - floor_v >= 0.5) ? floor_v + 1.0 : floor_v;
}

DistanceGrid::DistanceGrid(double res, const FloorPlan& plan)
    : res_(res),
      nx_(static_cast<int>(js_round(plan.width / res)) + 1),
      ny_(static_cast<int>(js_round(plan.height / res)) + 1),
      plan_(plan),
      dist_(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_)) {
  for (int j = 0; j < ny_; ++j) {
    for (int i = 0; i < nx_; ++i) {
      dist_[static_cast<std::size_t>(j * nx_ + i)] = static_cast<float>(map_distance(i * res, j * res, plan));
    }
  }
}

double DistanceGrid::lookup(double x, double y) const {
  const int i = cell_x(x);
  const int j = cell_y(y);
  if (!inside(i, j)) return map_distance(x, y, plan_);
  return static_cast<double>(dist_[static_cast<std::size_t>(j * nx_ + i)]);
}

GridMap inflate(const DistanceGrid& grid, double inflation) {
  GridMap map{grid.nx(), grid.ny(), grid.res(), std::vector<std::uint8_t>(grid.dist().size())};
  for (std::size_t k = 0; k < map.blocked.size(); ++k) {
    // The 1e-6 makes a cell exactly `inflation` away count as blocked, whichever way float32 rounded its distance.
    map.blocked[k] = static_cast<double>(grid.dist()[k]) < inflation + 1e-6 ? 1 : 0;
  }
  return map;
}

std::optional<Cell> nearest_free(const GridMap& map, int i, int j, int max_cells) {
  std::optional<Cell> best;
  int best_d = std::numeric_limits<int>::max();
  for (int dj = -max_cells; dj <= max_cells; ++dj) {
    for (int di = -max_cells; di <= max_cells; ++di) {
      const int ni = i + di;
      const int nj = j + dj;
      if (ni < 0 || nj < 0 || ni >= map.nx || nj >= map.ny || map.blocked[static_cast<std::size_t>(nj * map.nx + ni)]) {
        continue;
      }
      const int d = di * di + dj * dj;
      if (d < best_d) {  // strictly: the first of equally near cells wins, in this scan order
        best_d = d;
        best = Cell{ni, nj};
      }
    }
  }
  return best;
}

std::vector<double> distance_to_goal(const GridMap& map, int goal_i, int goal_j) {
  const int nx = map.nx;
  const int ny = map.ny;
  std::vector<double> d(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny), kInfinity);
  const std::size_t goal = static_cast<std::size_t>(goal_j * nx + goal_i);
  if (map.blocked[goal]) return d;
  d[goal] = 0.0;

  struct Move {
    int di, dj;
    double weight;
  };
  const Move moves[] = {{1, 0, 1.0},  {-1, 0, 1.0},  {0, 1, 1.0},  {0, -1, 1.0},
                        {1, 1, std::sqrt(2.0)}, {1, -1, std::sqrt(2.0)}, {-1, 1, std::sqrt(2.0)}, {-1, -1, std::sqrt(2.0)}};
  const auto blocked = [&](int i, int j) { return map.blocked[static_cast<std::size_t>(j * nx + i)] != 0; };

  // The queue holds (distance when queued, cell). A cell can be queued more than once as shorter routes to it are found.
  MinHeap<std::pair<double, std::size_t>> open;
  open.push(0.0, {0.0, goal});
  while (!open.empty()) {
    const auto [dc, c] = open.pop();
    if (dc > d[c]) continue;  // stale: a shorter route to this cell was found after this entry was queued
    const int ci = static_cast<int>(c % static_cast<std::size_t>(nx));
    const int cj = static_cast<int>(c / static_cast<std::size_t>(nx));
    for (const Move& m : moves) {
      const int ni = ci + m.di;
      const int nj = cj + m.dj;
      if (ni < 0 || nj < 0 || ni >= nx || nj >= ny) continue;
      if (blocked(ni, nj)) continue;
      // A diagonal step may not cut a corner: both cells it passes between must be free.
      if (m.di != 0 && m.dj != 0 && (blocked(ni, cj) || blocked(ci, nj))) continue;
      const double nd = dc + m.weight * map.res;
      const std::size_t n = static_cast<std::size_t>(nj * nx + ni);
      if (nd < d[n]) {
        d[n] = nd;
        open.push(nd, {nd, n});
      }
    }
  }
  return d;
}

// ---------------------------------------------------------------------------------------------------------------------
// The planner

std::string_view to_string(Status status) {
  switch (status) {
    case Status::Ok: return "ok";
    case Status::StartBlocked: return "start blocked";
    case Status::GoalBlocked: return "goal blocked";
    case Status::NoPath: return "no path";
  }
  return "?";
}

double wrap_angle(double a) {
  const double w = std::atan2(std::sin(a), std::cos(a));
  return w == -kPi ? kPi : w;
}

Pose arc_end(const Pose& from, double k, double l) {
  if (std::abs(k) < 1e-9) return {from.x + l * std::cos(from.th), from.y + l * std::sin(from.th), from.th};
  const double th2 = from.th + k * l;
  return {from.x + (std::sin(th2) - std::sin(from.th)) / k, from.y - (std::cos(th2) - std::cos(from.th)) / k,
          wrap_angle(th2)};
}

int heading_bin(double th) {
  return static_cast<int>(js_round((wrap_angle(th) + kPi) / ((2.0 * kPi) / kHeadings))) % kHeadings;
}

namespace {

struct Node {
  Pose pose;
  double g = 0.0;
  double len = 0.0;  // path length from the start, m
  int parent = -1;
  PathNode::Move move = PathNode::Move::Start;
  double curvature = 0.0;  // of the arc that reached it
};

}  // namespace

PlanResult hybrid_astar(const Pose& from, const Point& to, double inflation, const HybridOptions& o,
                        const FloorPlan& plan) {
  const DistanceGrid grid(kPlanResolution, plan);
  const GridMap map = inflate(grid, inflation);
  const auto fail = [](Status status, int expanded = 0) {
    PlanResult r;
    r.status = status;
    r.expanded = expanded;
    return r;
  };

  const auto goal_cell = nearest_free(map, grid.cell_x(to.x), grid.cell_y(to.y));
  if (!goal_cell) return fail(Status::GoalBlocked);
  // A goal inside the inflated zone (a pick slot at a shelf face): the search ends at its nearest free cell, and the
  // goal itself is joined on at the end.
  const Point aim = grid.lookup(to.x, to.y) > inflation ? to : Point{goal_cell->first * map.res, goal_cell->second * map.res};
  const std::vector<double> h2d = distance_to_goal(map, goal_cell->first, goal_cell->second);
  const auto h2d_at = [&](const Cell& c) { return h2d[static_cast<std::size_t>(c.second * map.nx + c.first)]; };

  // Near the start a path may leave the inflated zone, never come closer to an obstacle than the robot is now (and never
  // closer than the bare clearance): the way out of a pick slot is not a short cut past a rack's corner.
  const double escape_limit = std::min(inflation, std::max(o.start_clearance, grid.lookup(from.x, from.y) - 0.02));
  const auto is_free = [&](double x, double y, double len) {
    return grid.lookup(x, y) > (o.start_clearance > 0.0 && len < o.escape ? escape_limit : inflation);
  };

  // The heuristic: Dijkstra's distance at the cell the pose is in, but never less than the straight line to the goal.
  const auto h_of = [&](double x, double y) {
    const int i = grid.cell_x(x);
    const int j = grid.cell_y(y);
    double v = (i >= 0 && j >= 0 && i < map.nx && j < map.ny) ? h2d[static_cast<std::size_t>(j * map.nx + i)] : kInfinity;
    if (!std::isfinite(v)) {
      // Inside the inflated zone (near the start): the nearest free cell's distance plus the way there.
      const auto c = nearest_free(map, i, j);
      v = c ? h2d_at(*c) + std::hypot(c->first * map.res - x, c->second * map.res - y) : kInfinity;
    }
    return std::max(v, std::hypot(aim.x - x, aim.y - y));
  };

  // The start may sit inside the inflated zone: its heuristic is its nearest free cell's, and nothing reaches the goal
  // from there when that one is cut off.
  const auto start_cell = nearest_free(map, grid.cell_x(from.x), grid.cell_y(from.y));
  if (!start_cell || !std::isfinite(h2d_at(*start_cell))) return fail(Status::NoPath);

  const auto key_of = [&](const Pose& p) -> std::int64_t {
    return (static_cast<std::int64_t>(grid.cell_y(p.y)) * map.nx + grid.cell_x(p.x)) * kHeadings + heading_bin(p.th);
  };

  std::vector<Node> nodes;
  nodes.push_back({from, 0.0, 0.0, -1, PathNode::Move::Start, 0.0});
  std::unordered_map<std::int64_t, int> best{{key_of(from), 0}};  // the cheapest node found for each cell
  std::unordered_set<std::int64_t> closed;
  MinHeap<int> open;
  open.push(h_of(from.x, from.y), 0);

  std::vector<double> curvatures;
  for (const double s : {-1.0, -0.5, 0.0, 0.5, 1.0}) curvatures.push_back(s / o.min_radius);
  const int samples = std::max(1, static_cast<int>(std::ceil(o.step / kSample)));

  PlanResult result;
  int expanded = 0;
  int found = -1;
  while (!open.empty() && expanded < o.max_expansions) {
    const int ni = open.pop();
    const Node n = nodes[static_cast<std::size_t>(ni)];  // a copy: pushing below may move the vector's storage
    const std::int64_t nk = key_of(n.pose);
    if (closed.count(nk) && ni != 0) continue;  // a cheaper node already closed this cell
    closed.insert(nk);
    ++expanded;
    result.expansion_keys.push_back(nk);
    if (std::hypot(aim.x - n.pose.x, aim.y - n.pose.y) <= o.goal_radius) {
      found = ni;
      break;
    }

    const auto try_child = [&](const Pose& p, double g, double k) {
      const std::int64_t ck = key_of(p);
      if (closed.count(ck)) return;
      const auto prev = best.find(ck);
      if (prev != best.end() && nodes[static_cast<std::size_t>(prev->second)].g <= g + 1e-12) return;
      nodes.push_back({p, g, n.len + o.step, ni, PathNode::Move::Arc, k});
      best[ck] = static_cast<int>(nodes.size()) - 1;
      open.push(g + h_of(p.x, p.y), static_cast<int>(nodes.size()) - 1);
    };

    for (const double k : curvatures) {
      // Drive the arc in 5 cm samples; every one must be clear.
      bool ok = true;
      for (int s = 1; s <= samples && ok; ++s) {
        const double l = (o.step * s) / samples;
        const Pose at = arc_end(n.pose, k, l);
        ok = is_free(at.x, at.y, n.len + l);
      }
      if (!ok) continue;
      const Pose end = arc_end(n.pose, k, o.step);
      // A little extra for changing curvature from the arc before (not after a turn in place or at the start).
      const double change = n.move == PathNode::Move::Arc ? std::abs(k - n.curvature) * o.min_radius * 0.05 : 0.0;
      try_child(end, n.g + o.step + o.turn_cost * std::abs(k * o.step) + change, k);
    }

    // Turns in place: from the start only, once (the seven other headings at pi/4 steps). They are not entered in `best`.
    if (ni == 0) {
      for (const int m : {-1, 1, -2, 2, -3, 3, 4}) {
        const double turn = (m * kPi) / 4.0;
        const double g = o.turn_cost * std::abs(turn) * 2.0;
        nodes.push_back({{n.pose.x, n.pose.y, wrap_angle(n.pose.th + turn)}, g, 0.0, 0, PathNode::Move::TurnInPlace, 0.0});
        open.push(g + h_of(n.pose.x, n.pose.y), static_cast<int>(nodes.size()) - 1);
      }
    }
  }
  if (found < 0) {
    // Gave up: the open set ran dry or the expansion limit was reached. The expansions made are still reported.
    result.status = Status::NoPath;
    result.expanded = expanded;
    return result;
  }

  // The chain back to the start, each arc resampled every 5 cm, then the goal itself.
  std::vector<const Node*> chain;
  for (int i = found; i >= 0; i = nodes[static_cast<std::size_t>(i)].parent) chain.push_back(&nodes[static_cast<std::size_t>(i)]);
  std::reverse(chain.begin(), chain.end());
  result.xs.push_back(from.x);
  result.ys.push_back(from.y);
  for (std::size_t c = 1; c < chain.size(); ++c) {
    const Node& a = *chain[c - 1];
    const Node& b = *chain[c];
    if (b.move != PathNode::Move::Arc) continue;  // a turn in place moves nothing
    for (int s = 1; s <= samples; ++s) {
      const Pose at = arc_end(a.pose, b.curvature, (o.step * s) / samples);
      result.xs.push_back(at.x);
      result.ys.push_back(at.y);
    }
  }
  result.xs.push_back(to.x);
  result.ys.push_back(to.y);
  for (std::size_t k = 1; k < result.xs.size(); ++k) {
    result.length += std::hypot(result.xs[k] - result.xs[k - 1], result.ys[k] - result.ys[k - 1]);
  }
  for (const Node* c : chain) result.nodes.push_back({c->pose, c->g, c->len, c->move, c->curvature});
  result.cost = nodes[static_cast<std::size_t>(found)].g;
  result.status = Status::Ok;
  result.expanded = expanded;
  return result;
}

}  // namespace cenovec::hybrid_astar
