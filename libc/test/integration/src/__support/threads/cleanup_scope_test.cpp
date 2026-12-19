//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Integration tests for CleanupScope dismiss, destructor rollback, and
/// thread_exit LIFO drain.
///
//===----------------------------------------------------------------------===//

#include "hdr/stdint_proxy.h"
#include "src/__support/threads/cleanup_scope.h"
#include "test/IntegrationTest/test.h"
#include "test/integration/src/__support/threads/thread_test_support.h"

using LIBC_NAMESPACE::CleanupScope;
using LIBC_NAMESPACE::testing::exit_thread_with_tag;
using LIBC_NAMESPACE::testing::ScopedThread;

namespace {

struct OrderLog {
  unsigned int entries[4] = {};
  unsigned int count = 0;

  void record(unsigned int id) {
    ASSERT_TRUE(count < 4U);
    entries[count++] = id;
  }
};

struct TagRecord {
  OrderLog *log;
  unsigned int id;
};

void record_cleanup(void *arg) {
  auto *rec = static_cast<TagRecord *>(arg);
  rec->log->record(rec->id);
}

} // namespace

static void test_dismiss_skips_cleanup() {
  OrderLog log{};
  TagRecord rec{&log, 1U};
  {
    CleanupScope scope(&record_cleanup, &rec);
    scope.dismiss();
    // Repeated dismiss() calls must be a safe no-op.
    scope.dismiss();
  }
  ASSERT_EQ(log.count, 0U);
}

static void test_destructor_runs_without_dismiss() {
  OrderLog log{};
  TagRecord outer{&log, 1U};
  TagRecord inner{&log, 2U};
  {
    CleanupScope outer_scope(&record_cleanup, &outer);
    CleanupScope inner_scope(&record_cleanup, &inner);
  }
  ASSERT_EQ(log.count, 2U);
  ASSERT_EQ(log.entries[0], 2U);
  ASSERT_EQ(log.entries[1], 1U);
}

static void test_thread_exit_runs_lifo() {
  OrderLog log{};
  TagRecord outer{&log, 1U};
  TagRecord dismissed{&log, 2U};
  TagRecord inner{&log, 3U};

  ScopedThread t([&] {
    CleanupScope outer_scope(&record_cleanup, &outer);
    {
      CleanupScope skipped_scope(&record_cleanup, &dismissed);
      skipped_scope.dismiss();
    }
    CleanupScope inner_scope(&record_cleanup, &inner);
    exit_thread_with_tag(0x4444);
  });

  ASSERT_EQ(reinterpret_cast<uintptr_t>(t.join()),
            static_cast<uintptr_t>(0x4444));
  ASSERT_EQ(log.count, 2U);
  ASSERT_EQ(log.entries[0], 3U);
  ASSERT_EQ(log.entries[1], 1U);
}

static void test_null_routine_is_noop() {
  {
    CleanupScope scope(nullptr, nullptr);
  }
  {
    CleanupScope scope(nullptr, nullptr);
    scope.dismiss();
  }
}

TEST_MAIN() {
  test_dismiss_skips_cleanup();
  test_destructor_runs_without_dismiss();
  test_thread_exit_runs_lifo();
  test_null_routine_is_noop();
  return 0;
}
