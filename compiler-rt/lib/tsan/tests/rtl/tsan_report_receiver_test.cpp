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
#include <algorithm>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "sanitizer_common/sanitizer_ptrauth.h"
#include "sanitizer_common/sanitizer_report_receiver.h"
#include "sanitizer_common/sanitizer_stacktrace.h"
#include "tsan_test_util.h"

using namespace __sanitizer;

namespace {

static void OuterFrame() {
  volatile int x = 1;
  (void)x;
}

static void InnerFrame() {
  volatile int x = 2;
  (void)x;
}

struct RecordedAddress {
  uptr addr;
  uptr size;
  ReportAddressKind kind;
};

struct RecordedStack {
  std::vector<uptr> frames;
  ReportStackKind kind;
  std::string desc;
};

class RecordingReceiver final : public ReportReceiver {
 public:
  void OnStart(const char* sanitizer, const char* type) override {
    events.push_back(std::string("start ") + sanitizer + " " + type);
  }
  void OnAddress(uptr addr, uptr size, ReportAddressKind kind) override {
    events.push_back("address");
    addresses.push_back({addr, size, kind});
  }
  void OnStack(const StackTrace& stack, ReportStackKind kind,
               const char* desc) override {
    events.push_back("stack");
    stacks.push_back({std::vector<uptr>(stack.trace, stack.trace + stack.size),
                      kind, desc ? desc : "<null>"});
  }
  void OnFinish() override { events.push_back("finish"); }

  std::vector<std::string> events;
  std::vector<RecordedAddress> addresses;
  std::vector<RecordedStack> stacks;
};

}  // namespace

TEST_F(ThreadSanitizer, ReportReceiverDataRace) {
  RecordingReceiver receiver;
  ReportReceiver* prev = SetReportReceiver(&receiver);
  TestPassReportsThrough(true);
  MemLoc l;
  {
    ScopedThread t1, t2;
    t1.Write1(l);
    t2.Call(&OuterFrame);
    t2.Call(&InnerFrame);
    t2.Write1(l, true);
    t2.Return();
    t2.Return();
  }
  TestPassReportsThrough(false);
  SetReportReceiver(prev);

  ASSERT_GE(receiver.events.size(), 4u);
  EXPECT_EQ(receiver.events.front(), "start ThreadSanitizer data-race");
  EXPECT_EQ(receiver.events.back(), "finish");

  ASSERT_EQ(receiver.addresses.size(), 1u);
  EXPECT_EQ(receiver.addresses[0].addr, reinterpret_cast<uptr>(l.loc()));
  EXPECT_EQ(receiver.addresses[0].size, 1u);
  EXPECT_EQ(receiver.addresses[0].kind, kReportAddressFault);

  ASSERT_GE(receiver.stacks.size(), 2u);
  EXPECT_EQ(receiver.stacks[0].kind, kReportStackOther);
  EXPECT_EQ(receiver.stacks[0].desc, "Write");
  EXPECT_EQ(receiver.stacks[1].kind, kReportStackOther);
  EXPECT_EQ(receiver.stacks[1].desc, "Previous write");

  const std::vector<uptr>& write_frames = receiver.stacks[0].frames;
  auto inner_it = std::find(write_frames.begin(), write_frames.end(),
                            STRIP_PAC_PC(&InnerFrame));
  auto outer_it = std::find(write_frames.begin(), write_frames.end(),
                            STRIP_PAC_PC(&OuterFrame));
  ASSERT_NE(inner_it, write_frames.end());
  ASSERT_NE(outer_it, write_frames.end());
  EXPECT_LT(inner_it, outer_it);
}
