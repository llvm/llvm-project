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

#include <signal.h>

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
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind) override {
    buf_.AppendF(" | address addr=0x%zx size=%zu kind=%d", addr, size,
                 (int)kind);
  }
  void OnStack(const StackTrace& stack, ReportStackKind kind,
               const char* desc) override {
    buf_.AppendF(" | stack kind=%d desc=%s size=%d frame0=0x%zx", (int)kind,
                 desc ? desc : "null", (int)stack.size,
                 stack.size ? stack.trace[0] : 0);
  }
  void OnFinish() override {
    buf_.Append(" | finish\n");
    Printf("%s", buf_.data());
  }

 private:
  InternalScopedString buf_;
};

void* AllocateAndFree(BufferedStackTrace* stack) {
  void* p = __asan::asan_malloc(16, stack);
  __asan::asan_free(p, stack);
  return p;
}

void DoubleFree() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::asan_free(p, &stack);
}

void UseAfterFree() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  void* p = AllocateAndFree(&stack);
  __asan::ReportGenericError(0xa123, 0, 0, (uptr)p, /*is_write=*/false,
                             /*access_size=*/1, /*exp=*/0, /*fatal=*/true);
}

void NullDeref() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  __asan::ReportGenericError(0xa123, 0, 0, /*addr=*/0, /*is_write=*/false,
                             /*access_size=*/4, /*exp=*/0, /*fatal=*/true);
}

void CallocOverflow() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  BufferedStackTrace stack;
  stack.trace_buffer[0] = 0xa123;
  stack.size = 1;
  __asan::ReportCallocOverflow(/*count=*/1, /*size=*/2, &stack);
}

void ODRViolation() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  uptr frames1[] = {0xb101};
  uptr frames2[] = {0xb202};
  u32 id1 = StackDepotPut(StackTrace(frames1, 1));
  u32 id2 = StackDepotPut(StackTrace(frames2, 1));
  __asan_global g1 = {0x1000, 8, 8, "var1", "mod1", 0, 0, 0};
  __asan_global g2 = {0x2000, 16, 16, "var2", "mod2", 0, 0, 0};
  __asan::ReportODRViolation(&g1, id1, &g2, id2);
}

#if ASAN_NEEDS_SEGV
// Not instrumented, so these really fault and go through the signal handler.
void DeadlySignalMemoryAccess() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  volatile char* p = reinterpret_cast<volatile char*>(0x123);
  *p = 0;
}

void DeadlySignalNotMemoryAccess() {
  PrintingReceiver receiver;
  SetReportReceiver(&receiver);
  raise(SIGFPE);
}
#endif

}  // namespace

TEST(AddressSanitizer, ReportReceiverDoubleFree) {
  EXPECT_DEATH(DoubleFree(),
               "RR: start AddressSanitizer double-free"
               " \\| address addr=0x.* size=0 kind=0"
               " \\| address addr=0x.* size=16 kind=1"
               " \\| stack kind=2 desc=Freed size=1 frame0=0xa123"
               " \\| stack kind=1 desc=Allocated size=1 frame0=0xa123"
               " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverUseAfterFree) {
  EXPECT_DEATH(UseAfterFree(),
               "RR: start AddressSanitizer heap-use-after-free"
               " \\| address addr=0x.* size=1 kind=0"
               " \\| address addr=0x.* size=16 kind=1"
               " \\| stack kind=2 desc=Freed size=1 frame0=0xa123"
               " \\| stack kind=1 desc=Allocated size=1 frame0=0xa123"
               " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverNullDeref) {
  EXPECT_DEATH(NullDeref(),
               "RR: start AddressSanitizer unknown-crash"
               " \\| address addr=0x0 size=4 kind=0"
               " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverCallocOverflow) {
  EXPECT_DEATH(CallocOverflow(),
               "RR: start AddressSanitizer calloc-overflow"
               " \\| finish");
}

TEST(AddressSanitizer, ReportReceiverODRViolation) {
  EXPECT_DEATH(ODRViolation(),
               "RR: start AddressSanitizer odr-violation"
               " \\| address addr=0x1000 size=8 kind=0"
               " \\| address addr=0x2000 size=16 kind=0"
               " \\| stack kind=0 desc=global \\[1\\] "
               "registered at size=1 frame0=0xb101"
               " \\| stack kind=0 desc=global \\[2\\] "
               "registered at size=1 frame0=0xb202"
               " \\| finish");
}

#if ASAN_NEEDS_SEGV
// s390x delivers only a page-granular fault address in si_addr (the byte
// offset within the page is not recoverable from the hardware), so a fault
// at 0x123 (page 0) is reported as 0x0 there.
#  if defined(__s390x__)
#    define DEADLY_SIGNAL_FAULT_ADDR "0x0"
#  else
#    define DEADLY_SIGNAL_FAULT_ADDR "0x123"
#  endif
// OnFinish must run before the process dies.
TEST(AddressSanitizer, ReportReceiverDeadlySignalMemoryAccess) {
  EXPECT_DEATH(DeadlySignalMemoryAccess(),
               "RR: start AddressSanitizer null-deref"
               " \\| address addr=" DEADLY_SIGNAL_FAULT_ADDR
               " size=0 kind=0"
               " \\| finish");
}

// A signal that is not a memory access has no fault address.
TEST(AddressSanitizer, ReportReceiverDeadlySignalNotMemoryAccess) {
  EXPECT_DEATH(DeadlySignalNotMemoryAccess(),
               "RR: start AddressSanitizer signal"
               " \\| finish");
}
#endif
