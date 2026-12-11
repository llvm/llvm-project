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
#include "sanitizer_common/sanitizer_report_receiver.h"

using namespace __sanitizer;

namespace {

class PrintingReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override {
    Printf("RR: start %s %s\n", sanitizer, type);
  }
  void OnTitle(const char* title) override { Printf("RR: title\n"); }
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind,
                 const char* desc) override {
    Printf("RR: address kind=%d desc=%s\n", (int)kind, desc ? desc : "null");
  }
  void OnStack(const StackTrace& stack, ReportStackOrder order,
               ReportStackKind kind, Tid tid, const char* desc) override {
    Printf("RR: stack kind=%d order=%d tid=%d desc=%s size=%d frame0=0x%zx\n",
           (int)kind, (int)order, (int)tid, desc ? desc : "null",
           (int)stack.size, stack.size ? stack.trace[0] : 0);
  }
  void OnFinish() override { Printf("RR: finish\n"); }
};

PrintingReceiver g_receiver;

void* AllocateAndFree(BufferedStackTrace* stack) {
  void* p = __asan::asan_malloc(16, stack);
  __asan::asan_free(p, stack);
  return p;
}

void DoubleFree() {
  RegisterReportReceiver(&g_receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::asan_free(p, &stack);
}

void UseAfterFree() {
  RegisterReportReceiver(&g_receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::ReportGenericError(0xa123, 0, 0, (uptr)p, /*is_write=*/false,
                             /*access_size=*/1, /*exp=*/0, /*fatal=*/true);
}

}  // namespace

// These death tests match across lines of the report, which gtest's simple
// regex engine (used on Windows) can't do: '.' doesn't match '\n'.
#if !GTEST_USES_SIMPLE_RE
TEST(AddressSanitizer, ReportReceiverDoubleFree) {
  EXPECT_DEATH(
      DoubleFree(),
      "RR: start AddressSanitizer double-free.*"
      "RR: title.*"
      "RR: stack kind=0 order=0 tid=0 desc=fault size=1 frame0=0xa123.*"
      "RR: address kind=1 desc=fault.*"
      "RR: address kind=2 desc=allocation.*"
      "RR: stack kind=2 order=0 tid=0 desc=Freed size=1 frame0=0xa123.*"
      "RR: stack kind=1 order=0 tid=0 desc=Allocated size=1 frame0=0xa123.*"
      "RR: finish");
}

TEST(AddressSanitizer, ReportReceiverUseAfterFree) {
  EXPECT_DEATH(
      UseAfterFree(),
      "RR: start AddressSanitizer heap-use-after-free.*"
      "RR: title.*"
      "RR: stack kind=0 order=0 tid=0 desc=fault size=1 frame0=0xa123.*"
      "RR: address kind=1 desc=fault.*"
      "RR: address kind=2 desc=allocation.*"
      "RR: stack kind=2 order=0 tid=0 desc=Freed size=1 frame0=0xa123.*"
      "RR: stack kind=1 order=0 tid=0 desc=Allocated size=1 frame0=0xa123.*"
      "RR: finish");
}
#endif  // !GTEST_USES_SIMPLE_RE
