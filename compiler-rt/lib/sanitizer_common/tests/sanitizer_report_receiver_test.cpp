//===-- sanitizer_report_receiver_test.cpp --------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests for sanitizer_report_receiver.cpp
//
//===----------------------------------------------------------------------===//
#include "sanitizer_common/sanitizer_report_receiver.h"

#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sanitizer_common/sanitizer_common.h"
#include "sanitizer_common/sanitizer_stacktrace.h"

namespace __sanitizer {

namespace {

std::string Str(const char* s) { return s ? s : "<null>"; }

// Records every event as a string.
class RecordingReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override {
    events.push_back(std::string("start ") + sanitizer + " " + type);
  }
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind) override {
    events.push_back("address " + std::to_string(addr) + " " +
                     std::to_string(size) + " " + std::to_string(kind));
  }
  void OnStack(const StackTrace& stack, ReportStackKind kind, ThreadID os_tid,
               const char* desc) override {
    std::string e = "stack";
    for (uptr i = 0; i < stack.size; i++)
      e += " " + std::to_string(stack.trace[i]);
    e += " " + std::to_string(kind) + " t" + std::to_string(os_tid) + " " +
         Str(desc);
    events.push_back(e);
  }
  void OnFinish() override { events.push_back("finish"); }

  std::vector<std::string> events;
};

class ReportReceiverTest : public ::testing::Test {
 protected:
  void SetUp() override { prev_ = ReportReceiverTestOnlyReset(&receiver_); }
  void TearDown() override { ReportReceiverTestOnlyReset(prev_); }

  RecordingReceiver receiver_;
  ReportReceiver* prev_ = nullptr;
};

}  // namespace

TEST_F(ReportReceiverTest, EventsInOrder) {
  RecordingReceiver* r = &receiver_;
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "test-error");
    EXPECT_TRUE(static_cast<bool>(notifier));
    notifier.NotifyAddress(0x1000, 16, kReportAddressAllocation);
    notifier.NotifyAddress(0, 4, kReportAddressFault);
    const uptr frames[] = {1, 2, 3};
    notifier.NotifyStack(StackTrace(frames, 3), kReportStackAllocation, "alloc",
                         77);
    notifier.NotifyStack(StackTrace(frames, 1), kReportStackOther, nullptr, 5);
  }

  ASSERT_EQ(r->events.size(), 6u);
  EXPECT_EQ(r->events[0], "start TestSanitizer test-error");
  EXPECT_EQ(r->events[1], "address 4096 16 1");
  EXPECT_EQ(r->events[2], "address 0 4 0");
  EXPECT_EQ(r->events[3], "stack 1 2 3 1 t77 alloc");
  EXPECT_EQ(r->events[4], "stack 1 0 t5 <null>");
  EXPECT_EQ(r->events[5], "finish");
}

TEST_F(ReportReceiverTest, EmptyStackIsIgnored) {
  RecordingReceiver* r = &receiver_;
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "test-error");
    notifier.NotifyStack(StackTrace(), kReportStackOther, nullptr, 0);
  }
  ASSERT_EQ(r->events.size(), 2u);
  EXPECT_EQ(r->events[0], "start TestSanitizer test-error");
  EXPECT_EQ(r->events[1], "finish");
}

TEST_F(ReportReceiverTest, InactiveWithoutReceiver) {
  ReportReceiver* prev = ReportReceiverTestOnlyReset(nullptr);
  {
    ScopedErrorReportLock lock;
    ReportNotifier notifier("TestSanitizer", "test-error");
    EXPECT_FALSE(static_cast<bool>(notifier));
  }
  ReportReceiverTestOnlyReset(prev);
}

TEST_F(ReportReceiverTest, SecondRegistrationIsFatal) {
  RecordingReceiver other;
  EXPECT_DEATH(RegisterReportReceiver(&other), "only one ReportReceiver");
}

}  // namespace __sanitizer
