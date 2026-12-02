//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unit tests for sched_getaffinity and sched_setaffinity.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "hdr/types/cpu_set_t.h"
#include "hdr/types/pid_t.h"
#include "hdr/types/size_t.h"
#include "src/__support/CPP/limits.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/gettid.h"
#include "src/sched/sched_getaffinity.h"
#include "src/sched/sched_setaffinity.h"
#include "src/string/memory_utils/inline_memset.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcSchedAffinityTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcSchedAffinityTest, SmokeTest) {
  using LIBC_NAMESPACE::testing::MemoryView;
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
  pid_t tid = LIBC_NAMESPACE::linux_syscalls::gettid();
  ASSERT_GT(tid, pid_t(0));

  cpu_set_t zero_mask{};
  cpu_set_t filled_mask;
  LIBC_NAMESPACE::inline_memset(&filled_mask, 0xFF, sizeof(filled_mask));

  ASSERT_THAT(
      LIBC_NAMESPACE::sched_getaffinity(tid, sizeof(cpu_set_t), &zero_mask),
      Succeeds(0));
  ASSERT_THAT(
      LIBC_NAMESPACE::sched_getaffinity(tid, sizeof(cpu_set_t), &filled_mask),
      Succeeds(0));
  EXPECT_MEM_EQ(
      MemoryView(reinterpret_cast<const char *>(&zero_mask), sizeof(cpu_set_t)),
      MemoryView(reinterpret_cast<const char *>(&filled_mask),
                 sizeof(cpu_set_t)));
  ASSERT_THAT(
      LIBC_NAMESPACE::sched_setaffinity(tid, sizeof(cpu_set_t), &zero_mask),
      Succeeds(0));
}

TEST_F(LlvmLibcSchedAffinityTest, BadMask) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
  pid_t tid = LIBC_NAMESPACE::linux_syscalls::gettid();

  ASSERT_THAT(
      LIBC_NAMESPACE::sched_getaffinity(tid, sizeof(cpu_set_t), nullptr),
      Fails(EFAULT));

  ASSERT_THAT(
      LIBC_NAMESPACE::sched_setaffinity(tid, sizeof(cpu_set_t), nullptr),
      Fails(EFAULT));
}

TEST_F(LlvmLibcSchedAffinityTest, BadCpuSetSize) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  pid_t tid = LIBC_NAMESPACE::linux_syscalls::gettid();
  ASSERT_GT(tid, pid_t(0));

  cpu_set_t mask{};
  ASSERT_THAT(LIBC_NAMESPACE::sched_getaffinity(tid, sizeof(mask), &mask),
              Succeeds(0));

  EXPECT_THAT(LIBC_NAMESPACE::sched_getaffinity(tid, 0, &mask), Fails(EINVAL));
  EXPECT_THAT(LIBC_NAMESPACE::sched_setaffinity(tid, 0, &mask), Fails(EINVAL));

  constexpr uint64_t OVER_INT_MAX =
      static_cast<uint64_t>(LIBC_NAMESPACE::cpp::numeric_limits<int>::max()) +
      1;
  constexpr size_t MAX_SIZE =
      LIBC_NAMESPACE::cpp::numeric_limits<size_t>::max();

  if constexpr (OVER_INT_MAX <= MAX_SIZE) {
    EXPECT_THAT(LIBC_NAMESPACE::sched_getaffinity(
                    tid, static_cast<size_t>(OVER_INT_MAX), &mask),
                Fails(EINVAL));
    EXPECT_THAT(LIBC_NAMESPACE::sched_setaffinity(
                    tid, static_cast<size_t>(OVER_INT_MAX), &mask),
                Fails(EINVAL));
    EXPECT_THAT(LIBC_NAMESPACE::sched_getaffinity(tid, MAX_SIZE, &mask),
                Fails(EINVAL));
    EXPECT_THAT(LIBC_NAMESPACE::sched_setaffinity(tid, MAX_SIZE, &mask),
                Fails(EINVAL));
  }

  if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
    constexpr size_t LARGE_SIZE =
        static_cast<size_t>(uint64_t(1) << 32) + sizeof(cpu_set_t);
    ASSERT_THAT(LIBC_NAMESPACE::sched_setaffinity(tid, LARGE_SIZE, &mask),
                Fails(EINVAL));
    EXPECT_THAT(LIBC_NAMESPACE::sched_getaffinity(tid, LARGE_SIZE, &mask),
                Fails(EINVAL));
  }
}
