// Helpers for the parity tests: loading a fixture the site's TypeScript wrote, and comparing numbers with a tolerance
// while remembering the largest difference seen, so the tolerances in the tests can be audited against what is measured.
#pragma once

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cenovec::test {

using Json = nlohmann::json;

inline Json load_fixture(const std::string& name) {
  const std::string path = std::string(CENOVEC_FIXTURE_DIR) + "/" + name;
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open fixture " + path);
  return Json::parse(file);
}

// A number from the fixture; null stands for Infinity (the TypeScript writes JSON, which has no infinity).
inline double number(const Json& j) {
  return j.is_null() ? std::numeric_limits<double>::infinity() : j.get<double>();
}

inline std::vector<double> numbers(const Json& j) {
  std::vector<double> out;
  out.reserve(j.size());
  for (const Json& v : j) out.push_back(number(v));
  return out;
}

// The largest difference seen per named check, printed when the test program ends.
class ParityReport {
 public:
  static ParityReport& instance() {
    static ParityReport report;
    return report;
  }
  void record(const std::string& what, double diff, double tolerance) {
    Entry& e = entries_[what];
    e.max_diff = std::max(e.max_diff, diff);
    e.tolerance = tolerance;
    ++e.count;
  }
  ~ParityReport() {
    if (entries_.empty()) return;
    std::printf("\n[parity] %-52s %6s %14s %12s\n", "check", "values", "largest diff", "tolerance");
    for (const auto& [what, e] : entries_) {
      std::printf("[parity] %-52s %6d %14.3g %12.3g\n", what.c_str(), e.count, e.max_diff, e.tolerance);
    }
  }

 private:
  struct Entry {
    double max_diff = 0.0;
    double tolerance = 0.0;
    int count = 0;
  };
  std::map<std::string, Entry> entries_;
};

// got and want agree within `tolerance` (absolute; relative to max(1, |want|) when `relative`).
inline void expect_near(const std::string& what, double got, double want, double tolerance, bool relative = false) {
  double diff;
  if (std::isinf(got) || std::isinf(want)) {
    diff = (got == want) ? 0.0 : std::numeric_limits<double>::infinity();
  } else {
    diff = std::abs(got - want);
    if (relative) diff /= std::max(1.0, std::abs(want));
  }
  ParityReport::instance().record(what, diff, tolerance);
  EXPECT_LE(diff, tolerance) << what << ": got " << got << ", want " << want;
}

inline void expect_vector_near(const std::string& what, const std::vector<double>& got, const std::vector<double>& want,
                               double tolerance, bool relative = false) {
  ASSERT_EQ(got.size(), want.size()) << what << ": lengths differ";
  for (std::size_t i = 0; i < got.size(); ++i) {
    expect_near(what, got[i], want[i], tolerance, relative);
  }
}

}  // namespace cenovec::test
