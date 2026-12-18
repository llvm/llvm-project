//===-- sanitizer_mac_crashreport_test.cpp -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for sanitizer_mac_crashreport.cpp
//
//===----------------------------------------------------------------------===//
#include "sanitizer_common/sanitizer_platform.h"

#if SANITIZER_APPLE

#  include "gtest/gtest.h"
#  include "sanitizer_common/sanitizer_common.h"
#  include "sanitizer_common/sanitizer_mac_crashreport.h"
#  include "sanitizer_common/sanitizer_report_receiver.h"
#  include "sanitizer_common/sanitizer_stacktrace.h"

namespace __sanitizer {

namespace {

class DarwinCrashReportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    internal_memset(&darwin_sanitizer_report, 0,
                    sizeof(darwin_sanitizer_report));
    prev_ = SetReportReceiver(&receiver_);
  }
  void TearDown() override { SetReportReceiver(prev_); }

  DarwinCrashReportReceiver receiver_;
  ReportReceiver* prev_ = nullptr;
};

}  // namespace

TEST_F(DarwinCrashReportTest, PublishesReport) {
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "heap-use-after-free");
    notifier.NotifyAddress(0x1004, 4, kReportAddressFault);
    notifier.NotifyAddress(0x1000, 16, kReportAddressAllocation);
    const uptr freed[] = {0xa1, 0xa2, 0xa3};
    const uptr allocated[] = {0xb1, 0xb2};
    notifier.NotifyStack(StackTrace(freed, 3), kReportStackDeallocation,
                         "Freed");
    notifier.NotifyStack(StackTrace(allocated, 2), kReportStackAllocation,
                         "Allocated");
  }

  const darwin_sanitizer_report_payload& p = darwin_sanitizer_report;
  EXPECT_EQ(p.vers, 1u);
  EXPECT_STREQ(p.v1.category, SanitizerToolName);
  EXPECT_STREQ(p.v1.type, "heap-use-after-free");
  EXPECT_EQ(p.v1.fault_address, 0x1004u);
  EXPECT_EQ(p.v1.allocation_address, 0x1000u);
  EXPECT_EQ(p.v1.allocation_size, 16u);
  ASSERT_EQ(p.v1.nstacks, 2u);

  const darwin_sanitizer_report_payload_stack_v1& freed = p.v1.stacks[0];
  EXPECT_EQ(freed.type, DARWIN_SANITIZER_V1_STACK_TYPE_DEALLOCATION);
  EXPECT_STREQ(freed.description, "Freed");
  ASSERT_EQ(freed.stack.num_frames, 3u);
  // The receiver gets innermost-first frames; the payload is top-of-stack-last.
  EXPECT_EQ(freed.stack.frames[0], 0xa3u);
  EXPECT_EQ(freed.stack.frames[1], 0xa2u);
  EXPECT_EQ(freed.stack.frames[2], 0xa1u);

  const darwin_sanitizer_report_payload_stack_v1& alloc = p.v1.stacks[1];
  EXPECT_EQ(alloc.type, DARWIN_SANITIZER_V1_STACK_TYPE_ALLOCATION);
  EXPECT_STREQ(alloc.description, "Allocated");
  ASSERT_EQ(alloc.stack.num_frames, 2u);
  EXPECT_EQ(alloc.stack.frames[0], 0xb2u);
  EXPECT_EQ(alloc.stack.frames[1], 0xb1u);
}

TEST_F(DarwinCrashReportTest, SecondReportReplacesFirst) {
  const uptr frames[] = {1, 2};
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "first");
    notifier.NotifyAddress(0x10, 1, kReportAddressFault);
    notifier.NotifyStack(StackTrace(frames, 2), kReportStackOther, "stack");
  }
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "second");
  }
  const darwin_sanitizer_report_payload& p = darwin_sanitizer_report;
  EXPECT_STREQ(p.v1.type, "second");
  EXPECT_EQ(p.v1.fault_address, 0u);
  EXPECT_EQ(p.v1.nstacks, 0u);
}

TEST_F(DarwinCrashReportTest, TruncatesLongStacksAndStackCount) {
  uptr frames[DARWIN_SANITIZER_V1_FRAMES_PER_STACK + 10];
  for (uptr i = 0; i < ARRAY_SIZE(frames); i++) frames[i] = i + 1;
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "many-stacks");
    for (uptr i = 0; i < DARWIN_SANITIZER_V1_MAXSTACKS + 3; i++)
      notifier.NotifyStack(StackTrace(frames, ARRAY_SIZE(frames)),
                           kReportStackOther, "s");
  }
  const darwin_sanitizer_report_payload& p = darwin_sanitizer_report;
  EXPECT_EQ(p.v1.nstacks, (uint32_t)DARWIN_SANITIZER_V1_MAXSTACKS);
  EXPECT_EQ(p.v1.stacks[0].stack.num_frames,
            (uint32_t)DARWIN_SANITIZER_V1_FRAMES_PER_STACK);
}

}  // namespace __sanitizer

#endif  // SANITIZER_APPLE
