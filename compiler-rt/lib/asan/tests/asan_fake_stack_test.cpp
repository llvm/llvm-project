//===-- asan_fake_stack_test.cpp ------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file is a part of AddressSanitizer, an address sanity checker.
//
// Tests for FakeStack.
// This test file should be compiled w/o asan instrumentation.
//===----------------------------------------------------------------------===//

#include "asan_fake_stack.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

#include <map>
#include <vector>

#include "asan_test_utils.h"
#include "sanitizer_common/sanitizer_common.h"

namespace __asan {

#if !defined(_WIN32)  // FIXME: Fails due to OOM on Windows.
// Flaky on AArch64 Linux. See
// https://github.com/llvm/llvm-project/issues/231115.
#  if !(defined(__linux__) && defined(__aarch64__))
TEST(FakeStack, CreateDestroy) {
  for (int i = 0; i < 1000; i++) {
    FakeStack* fake_stack = FakeStack::Create();
    fake_stack->Destroy(0);
  }
}
#endif
#endif

TEST(FakeStack, InitialNumFrames) {
  for (uptr cid = 0; cid < FakeStack::kNumberOfSizeClasses; cid++) {
    uptr n = FakeStack::InitialNumFrames(cid);
    EXPECT_GE(n, 4U);
    EXPECT_EQ(n & (n - 1), 0U);
  }
}

TEST(FakeStack, AllocateAndGrow) {
  FakeStack* fs = FakeStack::Create();
  std::map<FakeFrame*, uptr> s;
  for (uptr cid = 0; cid < FakeStack::kNumberOfSizeClasses; cid++) {
    uptr n = FakeStack::InitialNumFrames(cid);
    uptr bytes_in_class = FakeStack::BytesInSizeClass(cid);
    // Exceed initial block and the first doubled block while keeping all live.
    for (uptr j = 0; j < n * 3 + 1; j++) {
      FakeFrame* ff = fs->Allocate(cid, 0);
      ASSERT_NE(ff, nullptr);
      EXPECT_EQ(reinterpret_cast<uptr>(ff) % bytes_in_class, 0U);
      uptr x = reinterpret_cast<uptr>(ff);
      EXPECT_TRUE(s.insert(std::make_pair(ff, cid)).second);
      EXPECT_EQ(x, fs->AddrIsInFakeStack(x));
      EXPECT_EQ(x, fs->AddrIsInFakeStack(x + 1));
      EXPECT_EQ(x, fs->AddrIsInFakeStack(x + bytes_in_class - 1));
      EXPECT_NE(x, fs->AddrIsInFakeStack(x + bytes_in_class));
    }
  }
  for (const auto& entry : s) {
    uptr x = reinterpret_cast<uptr>(entry.first);
    EXPECT_EQ(x, fs->AddrIsInFakeStack(x));
    FakeStack::Deallocate(x, entry.second);
  }
  fs->Destroy(0);
}

TEST(FakeStack, GrowThresholdAtHalfOccupancy) {
  const uptr cid = 0;
  const uptr n = FakeStack::InitialNumFrames(cid);
  const uptr frame_size = FakeStack::BytesInSizeClass(cid);
  const uptr block_bytes = n * frame_size;

  // Staying below 50% occupancy across wraparound reuses the initial block.
  {
    FakeStack* fs = FakeStack::Create();
    std::vector<FakeFrame*> live;
    for (uptr i = 0; i < n / 2 - 1; i++) live.push_back(fs->Allocate(cid, 0));
    uptr block_beg = reinterpret_cast<uptr>(live.front());
    for (uptr i = n / 2 - 1; i < n * 2; i++) {
      FakeFrame* ff = fs->Allocate(cid, 0);
      uptr addr = reinterpret_cast<uptr>(ff);
      EXPECT_GE(addr, block_beg);
      EXPECT_LT(addr, block_beg + block_bytes);
      FakeStack::Deallocate(addr, cid);
    }
    for (FakeFrame* ff : live)
      FakeStack::Deallocate(reinterpret_cast<uptr>(ff), cid);
    fs->Destroy(0);
  }

  // Reaching 50% occupancy triggers allocation of a new block on wraparound.
  {
    FakeStack* fs = FakeStack::Create();
    std::vector<FakeFrame*> live;
    for (uptr i = 0; i < n / 2; i++) live.push_back(fs->Allocate(cid, 0));
    uptr block_beg = reinterpret_cast<uptr>(live.front());
    for (uptr i = n / 2; i < n; i++) {
      FakeFrame* ff = fs->Allocate(cid, 0);
      FakeStack::Deallocate(reinterpret_cast<uptr>(ff), cid);
    }
    FakeFrame* after_wrap = fs->Allocate(cid, 0);
    uptr addr = reinterpret_cast<uptr>(after_wrap);
    EXPECT_TRUE(addr < block_beg || addr >= block_beg + block_bytes);
    FakeStack::Deallocate(addr, cid);
    for (FakeFrame* ff : live)
      FakeStack::Deallocate(reinterpret_cast<uptr>(ff), cid);
    fs->Destroy(0);
  }
}

static void RecursiveFunction(FakeStack *fs, int depth) {
  uptr class_id = depth / 3;
  FakeFrame* ff = fs->Allocate(class_id, 0);
  if (depth) {
    RecursiveFunction(fs, depth - 1);
    RecursiveFunction(fs, depth - 1);
  }
  fs->Deallocate(reinterpret_cast<uptr>(ff), class_id);
}

TEST(FakeStack, RecursiveStressTest) {
  FakeStack* fs = FakeStack::Create();
  RecursiveFunction(fs, 22);  // with 26 runs for 2-3 seconds.
  fs->Destroy(0);
}

}  // namespace __asan
