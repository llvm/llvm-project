//===-- asan_report_receiver_test.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// End-to-end tests that trigger real ASan reports and check the events a
// ReportReceiver sees. The receiver prints each event to stderr, which the
// death tests match against.
//
// This test file should be compiled w/o asan instrumentation.
//===----------------------------------------------------------------------===//

#include "asan_allocator.h"
#include "asan_internal.h"
#include "asan_report.h"
#include "asan_stack.h"
#include "asan_test_utils.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_report_receiver.h"
#include "sanitizer_common/sanitizer_stackdepot.h"

using namespace __sanitizer;

namespace {

class PrintingReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override {
    buf_.clear();
    buf_.AppendF("RR: start %s %s", sanitizer, type);
  }
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind,
                 const char* desc) override {
    buf_.AppendF(" | address addr=0x%zx size=%zu kind=%d desc=%s", addr, size,
                 (int)kind, desc ? desc : "null");
  }
  void OnStack(const StackTrace& stack, ReportStackOrder order,
               ReportStackKind kind, ThreadID os_tid,
               const char* desc) override {
    buf_.AppendF(
        " | stack kind=%d order=%d os_tid!=0:%d desc=%s size=%d frame0=0x%zx",
        (int)kind, (int)order, os_tid != 0 ? 1 : 0, desc ? desc : "null",
        (int)stack.size, stack.size ? stack.trace[0] : 0);
  }
  void OnSummary(const char* summary) override {
    buf_.AppendF(" | summary %s", summary ? summary : "null");
  }
  void OnFinish() override {
    buf_.Append(" | finish\n");
    Printf("%s", buf_.data());
  }

 private:
  InternalScopedString buf_;
};

PrintingReceiver g_receiver;

void* AllocateAndFree(BufferedStackTrace* stack) {
  void* p = __asan::asan_malloc(16, stack);
  __asan::asan_free(p, stack);
  return p;
}

void DoubleFree() {
  ReportReceiverTestOnlyReset(&g_receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::asan_free(p, &stack);
}

void UseAfterFree() {
  ReportReceiverTestOnlyReset(&g_receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::ReportGenericError(0xa123, 0, 0, (uptr)p, /*is_write=*/false,
                             /*access_size=*/1, /*exp=*/0, /*fatal=*/true);
}

void NullDeref() {
  ReportReceiverTestOnlyReset(&g_receiver);
  __asan::ReportGenericError(0xa123, 0, 0, /*addr=*/0, /*is_write=*/false,
                             /*access_size=*/4, /*exp=*/0, /*fatal=*/true);
}

void ODRViolation() {
  ReportReceiverTestOnlyReset(&g_receiver);
  uptr frames1[] = {0xb101};
  uptr frames2[] = {0xb202};
  u32 id1 = StackDepotPut(StackTrace(frames1, 1));
  u32 id2 = StackDepotPut(StackTrace(frames2, 1));
  __asan_global g1 = {0x1000, 8, 8, "var1", "mod1", 0, 0, 0};
  __asan_global g2 = {0x2000, 16, 16, "var2", "mod2", 0, 0, 0};
  __asan::ReportODRViolation(&g1, id1, &g2, id2);
}

}  // namespace

TEST(AddressSanitizer, ReportReceiverDoubleFree) {
  EXPECT_DEATH(
      DoubleFree(),
      "RR: start AddressSanitizer double-free"
      " \\| address addr=0x[0-9a-f]+ size=0 kind=1 desc=fault"
      " \\| address addr=0x[0-9a-f]+ size=16 kind=2 desc=allocation"
      " \\| stack kind=3 order=0 os_tid!=0:1 desc=Freed size=1 frame0=0xa123"
      " \\| stack kind=2 order=0 os_tid!=0:1 desc=Allocated size=1 "
      "frame0=0xa123"
      " \\| stack kind=1 order=0 os_tid!=0:1 desc=fault size=1 frame0=0xa123"
      " \\| summary SUMMARY: AddressSanitizer: double-free .*"
      " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverUseAfterFree) {
  EXPECT_DEATH(
      UseAfterFree(),
      "RR: start AddressSanitizer heap-use-after-free"
      " \\| address addr=0x[0-9a-f]+ size=1 kind=1 desc=fault"
      " \\| address addr=0x[0-9a-f]+ size=16 kind=2 desc=allocation"
      " \\| stack kind=3 order=0 os_tid!=0:1 desc=Freed size=1 frame0=0xa123"
      " \\| stack kind=2 order=0 os_tid!=0:1 desc=Allocated size=1 "
      "frame0=0xa123"
      " \\| stack kind=1 order=0 os_tid!=0:1 desc=fault size=1 frame0=0xa123"
      " \\| summary SUMMARY: AddressSanitizer: heap-use-after-free .*"
      " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverNullDeref) {
  EXPECT_DEATH(
      NullDeref(),
      "RR: start AddressSanitizer unknown-crash"
      " \\| address addr=0x0 size=4 kind=1 desc=fault"
      " \\| stack kind=1 order=0 os_tid!=0:1 desc=fault size=1 frame0=0xa123"
      " \\| summary SUMMARY: AddressSanitizer: unknown-crash .*"
      " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverODRViolation) {
  EXPECT_DEATH(ODRViolation(),
               "RR: start AddressSanitizer odr-violation"
               " \\| address addr=0x1000 size=8 kind=1 desc=fault"
               " \\| address addr=0x2000 size=16 kind=1 desc=fault"
               " \\| stack kind=0 order=0 os_tid!=0:0 desc=global \\[1\\] "
               "registered at size=1 frame0=0xb101"
               " \\| stack kind=0 order=0 os_tid!=0:0 desc=global \\[2\\] "
               "registered at size=1 frame0=0xb202"
               " \\| summary SUMMARY: AddressSanitizer: odr-violation: .*"
               " \\| finish");
}
