// Parity tests: the C++ Hybrid A* against the site's TypeScript (tests/fixtures/hybrid_astar.json, written by the site's
// tests/cpp/fixtures.test.ts). The search is deterministic given the map, so the counts, the order of expansions and
// the status are compared exactly; the numbers (poses, lengths, costs) with a tolerance taken from the largest
// difference measured. The program prints that difference per check when it ends.
#include "hybrid_astar.hpp"

#include "fixtures.hpp"

#include <gtest/gtest.h>

using namespace cenovec::hybrid_astar;
using namespace cenovec::test;

namespace {

// Poses and lengths are sums of sines and cosines (glibc against V8: the last bit can differ), so a path's samples
// agree to a few ulps of their size; a length adds hundreds of them.
constexpr double kPoseTol = 1e-12;
constexpr double kLengthTol = 1e-11;
constexpr double kCostTol = 1e-12;
constexpr double kArcTol = 1e-14;
constexpr double kGridTol = 1e-6;  // a signed distance stored as float32 (relative precision 6e-8)

const Json& fixture() {
  static const Json j = load_fixture("hybrid_astar.json");
  return j;
}

FloorPlan plan_of(const Json& j) {
  FloorPlan plan;
  plan.width = j.at("width").get<double>();
  plan.height = j.at("height").get<double>();
  for (const Json& b : j.at("blocks")) {
    plan.blocks.push_back({b.at("x0").get<double>(), b.at("x1").get<double>(), b.at("y0").get<double>(), b.at("y1").get<double>()});
  }
  return plan;
}

HybridOptions options_of(const Json& j) {
  HybridOptions o;
  if (j.contains("minRadius")) o.min_radius = j.at("minRadius").get<double>();
  if (j.contains("step")) o.step = j.at("step").get<double>();
  if (j.contains("turnCost")) o.turn_cost = j.at("turnCost").get<double>();
  if (j.contains("goalRadius")) o.goal_radius = j.at("goalRadius").get<double>();
  if (j.contains("maxExpansions")) o.max_expansions = j.at("maxExpansions").get<int>();
  if (j.contains("startClearance")) o.start_clearance = j.at("startClearance").get<double>();
  if (j.contains("escape")) o.escape = j.at("escape").get<double>();
  return o;
}

Pose pose_of(const Json& j) { return {j.at("x").get<double>(), j.at("y").get<double>(), j.at("th").get<double>()}; }

Status status_of(const std::string& s) {
  if (s == "ok") return Status::Ok;
  if (s == "goal blocked") return Status::GoalBlocked;
  if (s == "start blocked") return Status::StartBlocked;
  return Status::NoPath;
}

}  // namespace

TEST(HybridAstarMap, WarehousePlanMatchesTheSitesRacks) {
  const FloorPlan plan = warehouse_plan();
  const Json& racks = fixture().at("racks");
  ASSERT_EQ(plan.blocks.size(), racks.size());
  EXPECT_EQ(plan.width, 15.0);
  EXPECT_EQ(plan.height, 8.0);
  for (std::size_t i = 0; i < racks.size(); ++i) {
    // The same expressions in the same order: bit for bit.
    EXPECT_EQ(plan.blocks[i].x0, racks[i].at("x0").get<double>());
    EXPECT_EQ(plan.blocks[i].x1, racks[i].at("x1").get<double>());
    EXPECT_EQ(plan.blocks[i].y0, racks[i].at("y0").get<double>());
    EXPECT_EQ(plan.blocks[i].y1, racks[i].at("y1").get<double>());
  }
  EXPECT_EQ(warehouse_dock().x, 13.72);
}

TEST(HybridAstarMap, DistanceGridLookupsAndInflatedCells) {
  const FloorPlan plan = warehouse_plan();
  const DistanceGrid grid(0.1, plan);
  const Json& g = fixture().at("grid");
  EXPECT_EQ(grid.nx(), g.at("nx").get<int>());
  EXPECT_EQ(grid.ny(), g.at("ny").get<int>());
  for (const Json& l : g.at("lookups")) {
    expect_near("grid lookup (float32 cell or exact outside)", grid.lookup(l.at("x").get<double>(), l.at("y").get<double>()),
                number(l.at("value")), kGridTol);
  }
  // Which cells the inflation blocks decides every path: compared cell by cell.
  const GridMap map = inflate(grid, fixture().at("inflated").at("inflation").get<double>());
  const std::string blocked = fixture().at("inflated").at("blocked").get<std::string>();
  ASSERT_EQ(blocked.size(), map.blocked.size());
  int different = 0;
  for (std::size_t k = 0; k < blocked.size(); ++k) different += (blocked[k] == '1') != (map.blocked[k] != 0);
  EXPECT_EQ(different, 0) << "cells blocked differently from the TypeScript";
}

TEST(HybridAstarMap, DijkstraDistancesToTheGoal) {
  const FloorPlan plan = warehouse_plan();
  const DistanceGrid grid(0.1, plan);
  const GridMap map = inflate(grid, 0.4);
  const Json& d = fixture().at("dijkstra");
  const std::vector<double> want = numbers(d.at("dist"));
  const std::vector<double> got = distance_to_goal(map, d.at("goal")[0].get<int>(), d.at("goal")[1].get<int>());
  expect_vector_near("Dijkstra distance to the goal", got, want, 1e-12);
}

TEST(HybridAstarMap, NearestFreeCell) {
  const FloorPlan plan = warehouse_plan();
  const GridMap map = inflate(DistanceGrid(0.1, plan), 0.4);
  for (const Json& row : fixture().at("nearestFree")) {
    const auto c = nearest_free(map, row[0].get<int>(), row[1].get<int>(), row[2].get<int>());
    EXPECT_EQ(c ? c->first : -1, row[3].get<int>());
    EXPECT_EQ(c ? c->second : -1, row[4].get<int>());
  }
}

TEST(HybridAstarGeometry, ArcsAndAngleWrapping) {
  for (const Json& a : fixture().at("arcs")) {
    const Pose end = arc_end({a.at("x").get<double>(), a.at("y").get<double>(), a.at("th").get<double>()}, a.at("k").get<double>(),
                             a.at("L").get<double>());
    const std::vector<double> want = numbers(a.at("end"));
    expect_vector_near("arc end pose", {end.x, end.y, end.th}, want, kArcTol);
  }
  for (const Json& w : fixture().at("wraps")) {
    expect_near("wrap_angle", wrap_angle(w.at("a").get<double>()), number(w.at("wrapped")), 1e-14);
  }
}

TEST(HybridAstarGeometry, ArcsAgreeWithClosedForm) {
  constexpr double kPi = 3.14159265358979323846;
  const double radius = 0.6;
  // A full circle comes back to its start; a quarter turn lands on the radius.
  const Pose full = arc_end({1.0, 2.0, 0.3}, 1.0 / radius, 2.0 * kPi * radius);
  EXPECT_NEAR(full.x, 1.0, 1e-12);
  EXPECT_NEAR(full.y, 2.0, 1e-12);
  const Pose quarter = arc_end({0.0, 0.0, 0.0}, 1.0 / radius, (kPi / 2.0) * radius);
  EXPECT_NEAR(quarter.x, radius, 1e-12);
  EXPECT_NEAR(quarter.y, radius, 1e-12);
  EXPECT_NEAR(quarter.th, kPi / 2.0, 1e-12);
}

TEST(HybridAstarGeometry, HeadingsFallInFiveDegreeCells) {
  constexpr double kPi = 3.14159265358979323846;
  const double cell = kPi / 36.0;  // 5 degrees
  EXPECT_EQ(heading_bin(0.0), 36);
  EXPECT_EQ(heading_bin(cell), 37);
  EXPECT_EQ(heading_bin(0.4 * cell), 36);  // rounded to the nearest cell centre, not truncated
  EXPECT_EQ(heading_bin(0.6 * cell), 37);
  EXPECT_EQ(heading_bin(-kPi / 2.0), 18);
  EXPECT_EQ(heading_bin(kPi), 0);   // wrap_angle sends pi and -pi to the same place
  EXPECT_EQ(heading_bin(-kPi), 0);
  EXPECT_EQ(heading_bin(2.0 * kPi + 0.1 * cell), 36);  // headings are taken modulo a turn
  // Opposite headings are 36 cells apart.
  EXPECT_EQ((heading_bin(0.7) + 36) % 72, heading_bin(0.7 - kPi));
}

TEST(HybridAstarMap, JavaScriptRounding) {
  EXPECT_EQ(js_round(2.5), 3.0);
  EXPECT_EQ(js_round(-2.5), -2.0);  // std::round would give -3
  EXPECT_EQ(js_round(-0.4), -0.0);
  EXPECT_EQ(js_round(0.49999), 0.0);
}

// Every planning case: the status and the counts exactly, the order of expansions exactly, the poses within tolerance.
TEST(HybridAstarPlans, StatusExpansionsPathAndCost) {
  for (const Json& c : fixture().at("cases")) {
    const std::string name = c.at("name").get<std::string>();
    SCOPED_TRACE(name);
    const FloorPlan plan = plan_of(c.at("plan"));
    const Pose from = pose_of(c.at("from"));
    const Point to{c.at("to").at("x").get<double>(), c.at("to").at("y").get<double>()};
    const PlanResult got = hybrid_astar(from, to, c.at("inflation").get<double>(), options_of(c.at("options")), plan);
    const Json& want = c.at("result");

    EXPECT_EQ(got.status, status_of(want.at("status").get<std::string>()));
    EXPECT_EQ(got.expanded, want.at("expanded").get<int>());

    // The search's whole history, not just its end: which cell was expanded at every step. If two nodes tie on f and the
    // heap breaks the tie differently, this is where it shows.
    std::vector<std::int64_t> want_keys;
    for (const Json& k : c.at("expansions")) want_keys.push_back(k.get<std::int64_t>());
    EXPECT_EQ(got.expansion_keys, want_keys);

    const std::vector<double> want_xs = numbers(want.at("xs"));
    const std::vector<double> want_ys = numbers(want.at("ys"));
    ASSERT_EQ(got.xs.size(), want_xs.size());
    expect_vector_near("path x", got.xs, want_xs, kPoseTol);
    expect_vector_near("path y", got.ys, want_ys, kPoseTol);
    expect_near("path length", got.length, number(want.at("length")), kLengthTol);

    if (got.status != Status::Ok) continue;
    expect_near("path cost (g of the goal node)", got.cost, number(c.at("cost")), kCostTol);
    const Json& chain = c.at("chain");
    ASSERT_EQ(got.nodes.size(), chain.size());
    for (std::size_t i = 0; i < chain.size(); ++i) {
      const PathNode& n = got.nodes[i];
      expect_vector_near("node pose", {n.pose.x, n.pose.y, n.pose.th},
                         {number(chain[i].at("x")), number(chain[i].at("y")), number(chain[i].at("th"))}, kPoseTol);
      expect_near("node g", n.g, number(chain[i].at("g")), kCostTol);
      expect_near("node path length", n.length, number(chain[i].at("len")), kCostTol);
      const Json& k = chain[i].at("k");
      if (k.is_null()) {
        EXPECT_EQ(n.move, PathNode::Move::Start);
      } else if (k.is_string()) {
        EXPECT_EQ(n.move, PathNode::Move::TurnInPlace);
      } else {
        EXPECT_EQ(n.move, PathNode::Move::Arc);
        expect_near("arc curvature", n.curvature, k.get<double>(), 1e-14);
      }
    }
  }
}

// The fixture holds the cases this planner can be asked about; the tests above are vacuous without them.
TEST(HybridAstarFixtures, CoverTheBranches) {
  bool turn_in_place = false;
  bool goal_blocked = false;
  bool exhausted = false;
  bool limit = false;
  bool joined_goal = false;
  for (const Json& c : fixture().at("cases")) {
    const std::string status = c.at("result").at("status").get<std::string>();
    goal_blocked |= status == "goal blocked";
    if (status == "no path" && c.at("result").at("expanded").get<int>() > 0) {
      (c.at("options").contains("maxExpansions") ? limit : exhausted) = true;
    }
    for (const Json& n : c.at("chain")) turn_in_place |= n.at("k").is_string();
    if (c.at("name").get<std::string>() == "warehouse-goal-inside-a-rack") joined_goal = status == "ok";
  }
  EXPECT_TRUE(turn_in_place);
  EXPECT_TRUE(goal_blocked);
  EXPECT_TRUE(exhausted);
  EXPECT_TRUE(limit);
  EXPECT_TRUE(joined_goal);
}

// Properties that hold on any map, without the fixture.
TEST(HybridAstarPlans, AClearStraightLineIsTheDistance) {
  FloorPlan open;
  open.width = 12.0;
  open.height = 8.0;
  const PlanResult r = hybrid_astar({1.0, 4.0, 0.0}, {10.0, 4.0}, 0.3, {}, open);
  ASSERT_EQ(r.status, Status::Ok);
  EXPECT_NEAR(r.length, 9.0, 1e-9);
  EXPECT_EQ(r.xs.back(), 10.0);
  EXPECT_EQ(r.ys.back(), 4.0);
}

TEST(HybridAstarPlans, TurnsInPlaceAtTheStartInsteadOfReversing) {
  // The goal is directly behind the robot. The planner has no reverse move: it turns half a circle on the spot (allowed
  // at the start only, in steps of pi/4) and drives forward, so the path is as long as the straight line.
  FloorPlan open;
  open.width = 12.0;
  open.height = 8.0;
  const PlanResult r = hybrid_astar({6.0, 4.0, 0.0}, {2.0, 4.0}, 0.3, {}, open);
  ASSERT_EQ(r.status, Status::Ok);
  ASSERT_GT(r.nodes.size(), 2U);
  EXPECT_EQ(r.nodes[1].move, PathNode::Move::TurnInPlace);
  EXPECT_NEAR(std::abs(r.nodes[1].pose.th), 3.14159265358979323846, 1e-12);
  EXPECT_NEAR(r.length, 4.0, 1e-9);
}
