//===-- TimerTest.cpp -----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Utility/Timer.h"
#include "lldb/Utility/StreamString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Regex.h"
#include "gtest/gtest.h"
#include <optional>
#include <thread>

using namespace lldb_private;

namespace {
struct CategoryStats {
  double seconds;
  double total;
  double child;
  int count;
};

/// Finds the line describing \p category in a DumpCategoryTimes() dump and
/// parses its statistics. A line looks like:
///   0.105202764 sec (total: 0.132s; child: 0.027s; count: 1) for CAT1
std::optional<CategoryStats> ParseCategory(llvm::StringRef dump,
                                           llvm::StringRef category) {
  llvm::Regex line_pattern(R"(^([0-9.]+) sec \(total: ([0-9.]+)s; )"
                           R"(child: ([0-9.]+)s; count: ([0-9]+)\) for (.+)$)");
  for (llvm::StringRef line : llvm::split(dump, '\n')) {
    llvm::SmallVector<llvm::StringRef, 6> matches;
    if (!line_pattern.match(line.trim(), &matches))
      continue;
    if (matches[5] != category)
      continue;
    CategoryStats stats;
    if (matches[1].getAsDouble(stats.seconds) ||
        matches[2].getAsDouble(stats.total) ||
        matches[3].getAsDouble(stats.child) ||
        matches[4].getAsInteger(10, stats.count))
      return std::nullopt;
    return stats;
  }
  return std::nullopt;
}
} // namespace

TEST(TimerTest, CategoryTimes) {
  Timer::ResetCategoryTimes();
  {
    Timer::Category &tcat = Timer::Category::Get("CAT1");
    Timer t(tcat, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  StreamString ss;
  Timer::DumpCategoryTimes(ss);
  double seconds;
  ASSERT_EQ(1, sscanf(ss.GetData(), "%lf sec for CAT1", &seconds));
  EXPECT_LT(0.001, seconds);
  EXPECT_GT(0.1, seconds);
}

TEST(TimerTest, CategoryTimesNested) {
  Timer::ResetCategoryTimes();
  {
    Timer::Category &tcat1 = Timer::Category::Get("CAT1");
    Timer t1(tcat1, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    // Explicitly testing the same category as above.
    Timer t2(tcat1, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  StreamString ss;
  Timer::DumpCategoryTimes(ss);
  double seconds;
  // It should only appear once.
  ASSERT_EQ(ss.GetString().count("CAT1"), 1U);
  ASSERT_EQ(1, sscanf(ss.GetData(), "%lf sec for CAT1", &seconds));
  EXPECT_LT(0.002, seconds);
  EXPECT_GT(0.2, seconds);
}

TEST(TimerTest, CategoryTimes2) {
  Timer::ResetCategoryTimes();
  {
    Timer::Category &tcat1 = Timer::Category::Get("CAT1");
    Timer t1(tcat1, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    Timer::Category &tcat2 = Timer::Category::Get("CAT2");
    Timer t2(tcat2, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  StreamString ss;
  Timer::DumpCategoryTimes(ss);
  std::optional<CategoryStats> cat1 = ParseCategory(ss.GetString(), "CAT1");
  std::optional<CategoryStats> cat2 = ParseCategory(ss.GetString(), "CAT2");
  ASSERT_TRUE(cat1.has_value()) << "String: " << ss.GetData();
  ASSERT_TRUE(cat2.has_value()) << "String: " << ss.GetData();
  EXPECT_LT(0.01, cat1->seconds);
  EXPECT_GT(1, cat1->seconds);
  EXPECT_LT(0.001, cat2->seconds);
  EXPECT_GT(0.1, cat2->seconds);
}

TEST(TimerTest, CategoryTimesStats) {
  Timer::ResetCategoryTimes();
  {
    Timer::Category &tcat1 = Timer::Category::Get("CAT1");
    Timer t1(tcat1, ".");
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    Timer::Category &tcat2 = Timer::Category::Get("CAT2");
    {
      Timer t2(tcat2, ".");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    {
      Timer t3(tcat2, ".");
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  StreamString ss;
  Timer::DumpCategoryTimes(ss);
  std::optional<CategoryStats> cat1 = ParseCategory(ss.GetString(), "CAT1");
  std::optional<CategoryStats> cat2 = ParseCategory(ss.GetString(), "CAT2");
  ASSERT_TRUE(cat1.has_value()) << "String: " << ss.GetData();
  ASSERT_TRUE(cat2.has_value()) << "String: " << ss.GetData();
  EXPECT_NEAR(cat1->total - cat1->child, cat1->seconds, 0.002);
  EXPECT_EQ(1, cat1->count);
  EXPECT_NEAR(cat1->child, cat2->seconds, 0.002);
  EXPECT_EQ(2, cat2->count);
}

TEST(TimerTest, CategoryNames) {
  Timer::Category &cat = Timer::Category::Get("TimerTest.CategoryNames");
  EXPECT_EQ("TimerTest.CategoryNames", cat.GetName());
  EXPECT_EQ(std::vector<std::string>({"TimerTest", "CategoryNames"}),
            cat.GetPath().vec());
  // Each name has exactly one category.
  EXPECT_EQ(&cat, &Timer::Category::Get("TimerTest.CategoryNames"));
  EXPECT_NE(&cat, &Timer::Category::Get("TimerTest.Other"));

  // Dynamic components are appended without being split at dots.
  std::vector<std::string> components = {"a b", "c.d"};
  Timer::Category &dynamic =
      Timer::Category::Get("TimerTest.Dynamic", components);
  EXPECT_EQ("TimerTest.Dynamic.a b.c.d", dynamic.GetName());
  EXPECT_EQ(std::vector<std::string>({"TimerTest", "Dynamic", "a b", "c.d"}),
            dynamic.GetPath().vec());
  EXPECT_EQ(&dynamic, &Timer::Category::Get("TimerTest.Dynamic", components));
  EXPECT_NE(&dynamic, &Timer::Category::Get("TimerTest.Dynamic.a b.c.d"));
}

static void RunScopedTimer() { LLDB_SCOPED_TIMER("TimerTest.Scoped"); }

static void RunDynamicTimer(const std::vector<std::string> &components) {
  Timer timer(Timer::Category::Get("TimerTest.Dynamic", components));
}

static void RunFormattedScopedTimers() {
  {
    LLDB_SCOPED_TIMERF("TimerTest.ScopedF", "%d", 1);
  }
  {
    LLDB_SCOPED_TIMERV("TimerTest.ScopedV", "{0}", 1);
  }
}

TEST(TimerTest, ScopedTimers) {
  Timer::ResetCategoryTimes();
  RunScopedTimer();
  RunScopedTimer();
  RunDynamicTimer({"a"});
  RunDynamicTimer({"b"});
  RunDynamicTimer({"b"});
  RunFormattedScopedTimers();

  StreamString ss;
  Timer::DumpCategoryTimes(ss);
  llvm::StringRef dump = ss.GetString();
  std::optional<CategoryStats> scoped = ParseCategory(dump, "TimerTest.Scoped");
  std::optional<CategoryStats> a = ParseCategory(dump, "TimerTest.Dynamic.a");
  std::optional<CategoryStats> b = ParseCategory(dump, "TimerTest.Dynamic.b");
  std::optional<CategoryStats> f = ParseCategory(dump, "TimerTest.ScopedF");
  std::optional<CategoryStats> v = ParseCategory(dump, "TimerTest.ScopedV");
  ASSERT_TRUE(scoped && a && b && f && v) << "String: " << ss.GetData();
  EXPECT_EQ(2, scoped->count);
  EXPECT_EQ(1, a->count);
  EXPECT_EQ(2, b->count);
  EXPECT_EQ(1, f->count);
  EXPECT_EQ(1, v->count);
}

TEST(TimerTest, CategoryStatistics) {
  Timer::ResetCategoryTimes();
  Timer::Category &leaf = Timer::Category::Get("TimerTest.Stats.Leaf");
  Timer::Category &other = Timer::Category::Get("TimerTest.Stats.Other");
  Timer::Category &nested = Timer::Category::Get("TimerTest.Stats.Leaf.Nested");
  {
    Timer t(leaf);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  {
    Timer t(leaf);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    Timer t2(nested);
  }
  {
    Timer t(other);
  }
  Timer::Category::Get("TimerTest.Stats.Unused");

  llvm::json::Value value = Timer::GetCategoryStatistics();
  llvm::json::Object *stats = value.getAsObject();
  ASSERT_TRUE(stats);
  llvm::json::Object *test_stats = stats->getObject("TimerTest");
  ASSERT_TRUE(test_stats);
  test_stats = test_stats->getObject("Stats");
  ASSERT_TRUE(test_stats);

  llvm::json::Object *leaf_stats = test_stats->getObject("Leaf");
  ASSERT_TRUE(leaf_stats);
  EXPECT_EQ(2, leaf_stats->getInteger("count"));
  std::optional<double> total = leaf_stats->getNumber("totalTime");
  std::optional<double> average = leaf_stats->getNumber("averageTime");
  std::optional<double> min = leaf_stats->getNumber("minTime");
  std::optional<double> max = leaf_stats->getNumber("maxTime");
  ASSERT_TRUE(total && average && min && max);
  // sleep_for only guarantees a minimum duration and the timers can take
  // arbitrarily longer on a loaded machine, so only check lower bounds. This
  // also means that the first timer isn't necessarily the shorter one.
  EXPECT_LE(0.04, *total);
  EXPECT_DOUBLE_EQ(*total / 2, *average);
  EXPECT_LE(0.01, *min);
  EXPECT_LE(0.03, *max);
  EXPECT_LE(*min, *max);
  EXPECT_DOUBLE_EQ(*total, *min + *max);

  // Nested categories are stored next to the statistics of the outer one.
  llvm::json::Object *nested_stats = leaf_stats->getObject("Nested");
  ASSERT_TRUE(nested_stats);
  EXPECT_EQ(1, nested_stats->getInteger("count"));

  llvm::json::Object *other_stats = test_stats->getObject("Other");
  ASSERT_TRUE(other_stats);
  EXPECT_EQ(1, other_stats->getInteger("count"));

  // Categories that were never used are not reported.
  EXPECT_FALSE(test_stats->getObject("Unused"));

  // Categories are not reported after a reset until they are used again.
  Timer::ResetCategoryTimes();
  {
    Timer t(other);
  }
  value = Timer::GetCategoryStatistics();
  test_stats = value.getAsObject()->getObject("TimerTest")->getObject("Stats");
  EXPECT_FALSE(test_stats->getObject("Leaf"));
  other_stats = test_stats->getObject("Other");
  ASSERT_TRUE(other_stats);
  EXPECT_EQ(1, other_stats->getInteger("count"));
}
