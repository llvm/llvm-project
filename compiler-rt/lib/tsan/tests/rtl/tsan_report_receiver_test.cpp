//===-- tsan_report_receiver_test.cpp -------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of ThreadSanitizer (TSan), a race detector.
//
// Triggers a real data race and checks the events a ReportReceiver sees.
//
//===----------------------------------------------------------------------===//
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sanitizer_common/sanitizer_report_receiver.h"
#include "sanitizer_common/sanitizer_stacktrace.h"
#include "tsan_test_util.h"

using namespace __sanitizer;

namespace {

class RecordingReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override {
    events.push_back(std::string("start ") + sanitizer + " " + type);
  }
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind,
                 const char* desc) override {
    events.push_back("address kind=" + std::to_string(kind));
  }
  void OnStack(const StackTrace& stack, ReportStackOrder order,
               ReportStackKind kind, ThreadID os_tid,
               const char* desc) override {
    events.push_back("stack kind=" + std::to_string(kind) +
                     " order=" + std::to_string(order) +
                     " os_tid=" + (os_tid ? "nonzero" : "zero") +
                     " frames=" + (stack.size ? "yes" : "no"));
  }
  void OnSummary(const char* summary) override {
    events.push_back(std::string("summary ") + (summary ? summary : "null"));
  }
  void OnFinish() override { events.push_back("finish"); }

  std::vector<std::string> events;
};

}  // namespace

TEST_F(ThreadSanitizer, ReportReceiverDataRace) {
  RecordingReceiver receiver;
  ReportReceiver* prev = ReportReceiverTestOnlyReset(&receiver);
  TestPassReportsThrough(true);
  {
    ScopedThread t1, t2;
    MemLoc l;
    t1.Write1(l);
    t2.Write1(l, true);
  }
  TestPassReportsThrough(false);
  ReportReceiverTestOnlyReset(prev);

  const std::vector<std::string>& e = receiver.events;
  ASSERT_GE(e.size(), 5u);
  EXPECT_EQ(e.front(), "start ThreadSanitizer data-race");
  EXPECT_EQ(e.back(), "finish");
  int fault_addresses = 0, fault_stacks = 0, other_stacks = 0, summaries = 0;
  for (const std::string& ev : e) {
    if (ev == "address kind=1")
      fault_addresses++;
    // TSan traces are outermost-frame first.
    if (ev == "stack kind=1 order=1 os_tid=nonzero frames=yes")
      fault_stacks++;
    if (ev == "stack kind=0 order=1 os_tid=nonzero frames=yes")
      other_stacks++;
    if (ev.rfind("summary SUMMARY: ThreadSanitizer: data race", 0) == 0)
      summaries++;
  }
  EXPECT_EQ(fault_addresses, 1);
  EXPECT_EQ(fault_stacks, 1);
  EXPECT_GE(other_stacks, 1);
  EXPECT_EQ(summaries, 1);
}
