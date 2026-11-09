//===-- Timer.h -------------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_UTILITY_TIMER_H
#define LLDB_UTILITY_TIMER_H

#include "lldb/lldb-defines.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Chrono.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace lldb_private {
class Stream;

/// \class Timer Timer.h "lldb/Utility/Timer.h"
/// A timer class that simplifies common timing metrics.

class Timer {
public:
  /// A named category that accumulates the times of all timers using it.
  ///
  /// The name of a category is a dot-separated list of components (e.g.,
  /// "ObjectFile.FindPlugin"). The naming convention is "Class.Method" if the
  /// timer is defined in "Class::Method".
  ///
  /// There can only be one Category object for a name, and these singletons are
  /// handed out by Category::Get.
  class Category {
  public:
    /// Returns the category with the given dot-separated name, creating it if
    /// necessary.
    static Category &Get(llvm::StringRef name);

    /// Returns the category whose name is \p name followed by the given
    /// components, creating it if necessary. This is meant for categories that
    /// are derived from a dynamic name (e.g., the name of a command). The
    /// components are taken verbatim and are not split on dots.
    static Category &Get(llvm::StringRef name,
                         llvm::ArrayRef<std::string> components);

    /// Returns the full name with all components separated by dots.
    llvm::StringRef GetName() const { return m_name; }

    /// Returns the components of the name.
    llvm::ArrayRef<std::string> GetPath() const { return m_path; }

  private:
    friend class Timer;
    explicit Category(std::vector<std::string> path);

    const std::vector<std::string> m_path;
    const std::string m_name;
    std::atomic<uint64_t> m_nanos{0};
    std::atomic<uint64_t> m_nanos_total{0};
    std::atomic<uint64_t> m_count{0};
    std::atomic<uint64_t> m_nanos_min{UINT64_MAX};
    std::atomic<uint64_t> m_nanos_max{0};

    Category(const Category &) = delete;
    const Category &operator=(const Category &) = delete;
  };

  /// Creates a timer that prints the category name when it is displayed.
  explicit Timer(Category &category);

  /// Creates a timer that prints the category name followed by the given
  /// message when it is displayed.
  Timer(Category &category, const char *format, ...)
#if !defined(_MSC_VER)
  // MSVC appears to have trouble recognizing the this argument in the constructor.
      __attribute__((format(printf, 3, 4)))
#endif
    ;

  Timer(Category &category, const llvm::formatv_object_base &obj);

  /// Destructor
  ~Timer();

  void Dump();

  static void SetDisplayDepth(uint32_t depth);

  static void SetQuiet(bool value);

  static void DumpCategoryTimes(Stream &s);

  static void ResetCategoryTimes();

  /// Returns the statistics of all categories that have been used since the
  /// last reset.
  static llvm::json::Value GetCategoryStatistics();

protected:
  using TimePoint = std::chrono::steady_clock::time_point;
  void ChildDuration(TimePoint::duration dur) { m_child_duration += dur; }

  void Start(llvm::function_ref<std::string()> start_message_func);

  Category &m_category;
  TimePoint m_total_start;
  TimePoint::duration m_child_duration{0};

  static std::atomic<bool> g_quiet;
  static std::atomic<unsigned> g_display_depth;

private:
  Timer(const Timer &) = delete;
  const Timer &operator=(const Timer &) = delete;
};

} // namespace lldb_private

// Note: The following macros use a string literal before 'name' to enforce at
// compile time that only fixed strings are passed into the macros.

/// Times the current scope in the category with the given dot-separated name
/// (e.g., LLDB_SCOPED_TIMER("ObjectFile.FindPlugin")).
#define LLDB_SCOPED_TIMER(name)                                                \
  static ::lldb_private::Timer::Category &_cat =                               \
      ::lldb_private::Timer::Category::Get("" name);                           \
  ::lldb_private::Timer _scoped_timer(_cat)
/// Like LLDB_SCOPED_TIMER but with a printf-style message that is printed
/// after the category name when the timer is displayed.
#define LLDB_SCOPED_TIMERF(name, ...)                                          \
  static ::lldb_private::Timer::Category &_cat =                               \
      ::lldb_private::Timer::Category::Get("" name);                           \
  ::lldb_private::Timer _scoped_timer(_cat, __VA_ARGS__)
/// Like LLDB_SCOPED_TIMER but with a llvm::formatv-style message that is
/// printed after the category name when the timer is displayed.
#define LLDB_SCOPED_TIMERV(name, ...)                                          \
  static ::lldb_private::Timer::Category &_cat =                               \
      ::lldb_private::Timer::Category::Get("" name);                           \
  ::lldb_private::Timer _scoped_timer(_cat, llvm::formatv(__VA_ARGS__))

#endif // LLDB_UTILITY_TIMER_H
