//===-- Timer.cpp ---------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "lldb/Utility/Timer.h"
#include "lldb/Utility/Locked.h"
#include "lldb/Utility/Stream.h"
#include "lldb/Utility/StreamString.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/Signposts.h"

#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cassert>
#include <cinttypes>
#include <cstdarg>
#include <cstdio>

using namespace lldb_private;

#define TIMER_INDENT_AMOUNT 2

namespace {
typedef std::vector<Timer *> TimerStack;

struct CategoryPathHash {
  size_t operator()(const std::vector<std::string> &path) const {
    return llvm::hash_combine_range(path);
  }
};

/// Owns all categories, keyed by their components.
using CategoryMap =
    std::unordered_map<std::vector<std::string>,
                       std::unique_ptr<Timer::Category>, CategoryPathHash>;
} // end of anonymous namespace

/// Allows llvm::Timer to emit signposts when supported.
static llvm::ManagedStatic<llvm::SignpostEmitter> Signposts;

std::atomic<bool> Timer::g_quiet(true);
std::atomic<unsigned> Timer::g_display_depth(0);
static std::mutex &GetFileMutex() {
  static std::mutex *g_file_mutex_ptr = new std::mutex();
  return *g_file_mutex_ptr;
}

static Guarded<CategoryMap, std::mutex> &GetCategoryRegistry() {
  // Leaked as that timers can still be used during static destruction.
  static auto *g_registry = new Guarded<CategoryMap, std::mutex>();
  return *g_registry;
}

static TimerStack &GetTimerStackForCurrentThread() {
  static thread_local TimerStack g_stack;
  return g_stack;
}

Timer::Category::Category(std::vector<std::string> path)
    : m_path(std::move(path)), m_name(llvm::join(m_path, ".")) {}

Timer::Category &Timer::Category::Get(llvm::StringRef name) {
  return Get(name, {});
}

Timer::Category &Timer::Category::Get(llvm::StringRef name,
                                      llvm::ArrayRef<std::string> components) {
  std::vector<std::string> path;
  for (llvm::StringRef component : llvm::split(name, '.')) {
    assert(!component.empty() && "timer category name has empty component");
    path.push_back(component.str());
  }
  llvm::append_range(path, components);

  auto categories = GetCategoryRegistry().Lock();
  std::unique_ptr<Category> &category = (*categories)[path];
  if (!category)
    category.reset(new Category(std::move(path)));
  return *category;
}

void Timer::SetQuiet(bool value) { g_quiet = value; }

void Timer::Start(llvm::function_ref<std::string()> start_message_func) {
  Signposts->startInterval(this, m_category.GetName());
  TimerStack &stack = GetTimerStackForCurrentThread();

  stack.push_back(this);
  if (!g_quiet && stack.size() <= g_display_depth) {
    std::lock_guard<std::mutex> lock(GetFileMutex());

    // Indent
    ::fprintf(stdout, "%*s", int(stack.size() - 1) * TIMER_INDENT_AMOUNT, "");
    // Print formatted string
    const std::string start_message = start_message_func();
    ::fprintf(stdout, "%s", start_message.c_str());
    // Newline
    ::fprintf(stdout, "\n");
  }
}

Timer::Timer(Timer::Category &category)
    : m_category(category), m_total_start(std::chrono::steady_clock::now()) {
  Start([&]() -> std::string { return category.GetName().str(); });
}

Timer::Timer(Timer::Category &category, const char *format, ...)
    : m_category(category), m_total_start(std::chrono::steady_clock::now()) {
  va_list args;
  va_start(args, format);
  Start([&]() -> std::string {
    StreamString sstr;
    sstr << category.GetName() << ' ';
    sstr.PrintfVarArg(format, args);

    return sstr.GetString().str();
  });
  va_end(args);
}

Timer::Timer(Timer::Category &category, const llvm::formatv_object_base &obj)
    : m_category(category), m_total_start(std::chrono::steady_clock::now()) {
  Start([&]() -> std::string {
    return (category.GetName() + " " + obj.str()).str();
  });
}

Timer::~Timer() {
  using namespace std::chrono;

  auto stop_time = steady_clock::now();
  auto total_dur = stop_time - m_total_start;
  auto timer_dur = total_dur - m_child_duration;

  Signposts->endInterval(this, m_category.GetName());

  TimerStack &stack = GetTimerStackForCurrentThread();
  if (!g_quiet && stack.size() <= g_display_depth) {
    std::lock_guard<std::mutex> lock(GetFileMutex());
    ::fprintf(stdout, "%*s%.9f sec (%.9f sec)\n",
              int(stack.size() - 1) * TIMER_INDENT_AMOUNT, "",
              duration<double>(total_dur).count(),
              duration<double>(timer_dur).count());
  }

  assert(stack.back() == this);
  stack.pop_back();
  if (!stack.empty())
    stack.back()->ChildDuration(total_dur);

  // Keep total results for each category so we can dump results.
  const uint64_t total_nanos = nanoseconds(total_dur).count();
  m_category.m_nanos.fetch_add(nanoseconds(timer_dur).count(),
                               std::memory_order_relaxed);
  m_category.m_nanos_total.fetch_add(total_nanos, std::memory_order_relaxed);
  m_category.m_count.fetch_add(1, std::memory_order_relaxed);
  uint64_t min = m_category.m_nanos_min.load(std::memory_order_relaxed);
  while (total_nanos < min && !m_category.m_nanos_min.compare_exchange_weak(
                                  min, total_nanos, std::memory_order_relaxed))
    ;
  uint64_t max = m_category.m_nanos_max.load(std::memory_order_relaxed);
  while (total_nanos > max && !m_category.m_nanos_max.compare_exchange_weak(
                                  max, total_nanos, std::memory_order_relaxed))
    ;
}

void Timer::SetDisplayDepth(uint32_t depth) { g_display_depth = depth; }

/* binary function predicate:
 * - returns whether a person is less than another person
 */
namespace {
struct Stats {
  llvm::StringRef name;
  uint64_t nanos;
  uint64_t nanos_total;
  uint64_t count;
};
} // namespace

static bool CategoryMapIteratorSortCriterion(const Stats &lhs,
                                             const Stats &rhs) {
  return lhs.nanos > rhs.nanos;
}

void Timer::ResetCategoryTimes() {
  auto categories = GetCategoryRegistry().Lock();
  for (auto &entry : *categories) {
    Category *i = entry.second.get();
    i->m_nanos.store(0, std::memory_order_release);
    i->m_nanos_total.store(0, std::memory_order_release);
    i->m_count.store(0, std::memory_order_release);
    // These values aren't seen by users as we don't emit timers unless they
    // have at least 0 measurement.
    i->m_nanos_min.store(UINT64_MAX, std::memory_order_release);
    i->m_nanos_max.store(0, std::memory_order_release);
  }
}

void Timer::DumpCategoryTimes(Stream &s) {
  std::vector<Stats> sorted;
  auto categories = GetCategoryRegistry().Lock();
  for (auto &entry : *categories) {
    Category *i = entry.second.get();
    // Filter on the count and not the time, as timers that finish within the
    // clock resolution (e.g., 100ns on Windows) have a time of 0.
    uint64_t count = i->m_count.load(std::memory_order_acquire);
    if (count) {
      uint64_t nanos = i->m_nanos.load(std::memory_order_acquire);
      uint64_t nanos_total = i->m_nanos_total.load(std::memory_order_acquire);
      Stats stats{i->m_name, nanos, nanos_total, count};
      sorted.push_back(stats);
    }
  }
  if (sorted.empty())
    return; // Later code will break without any elements.

  // Sort by time
  llvm::sort(sorted, CategoryMapIteratorSortCriterion);

  for (const auto &stats : sorted)
    s.Printf("%.9f sec (total: %.3fs; child: %.3fs; count: %" PRIu64
             ") for %s\n",
             stats.nanos / 1000000000., stats.nanos_total / 1000000000.,
             (stats.nanos_total - stats.nanos) / 1000000000., stats.count,
             stats.name.str().c_str());
}

llvm::json::Value Timer::GetCategoryStatistics() {
  auto to_seconds = [](uint64_t nanos) { return nanos / 1000000000.; };

  llvm::json::Object result;
  auto categories = GetCategoryRegistry().Lock();
  for (auto &entry : *categories) {
    Category &category = *entry.second;
    uint64_t count = category.m_count.load(std::memory_order_acquire);
    // No measured time.
    if (count == 0)
      continue;
    uint64_t nanos_total =
        category.m_nanos_total.load(std::memory_order_acquire);
    uint64_t nanos_min = category.m_nanos_min.load(std::memory_order_acquire);
    uint64_t nanos_max = category.m_nanos_max.load(std::memory_order_acquire);

    // Find or create the object for the category. If a category is nested in
    // another category (e.g., "A.B" and "A.B.C"), the nested category is
    // stored next to the statistics of the outer category.
    llvm::json::Object *object = &result;
    for (const std::string &component : category.GetPath()) {
      llvm::json::Value &value = (*object)[component];
      if (!value.getAsObject())
        value = llvm::json::Object();
      object = value.getAsObject();
    }
    object->try_emplace("count", count);
    object->try_emplace("totalTime", to_seconds(nanos_total));
    object->try_emplace("averageTime", to_seconds(nanos_total) / count);
    object->try_emplace("minTime", to_seconds(nanos_min));
    object->try_emplace("maxTime", to_seconds(nanos_max));
  }
  return result;
}
