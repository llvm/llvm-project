//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for brk.
///
//===----------------------------------------------------------------------===//

#include "src/unistd/brk.h"

#include "hdr/errno_macros.h"
#include "hdr/stdint_proxy.h"
#include "src/__support/CPP/scope.h"
#include "src/__support/OSUtil/linux/syscall_wrappers/brk.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/Test.h"

using LlvmLibcBrkTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcBrkTest, GrowShrinkAndFailure) {
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
  using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;

  auto base_res = LIBC_NAMESPACE::linux_syscalls::brk(nullptr);
  ASSERT_TRUE(base_res.has_value());
  void *base = base_res.value();
  ASSERT_NE(base, nullptr);

  // Setting the break to its current value is a no-op that succeeds.
  EXPECT_THAT(LIBC_NAMESPACE::brk(base), Succeeds(0));

  constexpr uintptr_t STEP = 4096;
  void *grown =
      reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(base) + STEP);

  ASSERT_THAT(LIBC_NAMESPACE::brk(grown), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit restore_brk(
      [&] { LIBC_NAMESPACE::brk(base); });

  auto after_grow = LIBC_NAMESPACE::linux_syscalls::brk(nullptr);
  ASSERT_TRUE(after_grow.has_value());
  ASSERT_EQ(after_grow.value(), grown);

  volatile unsigned char *mem = static_cast<volatile unsigned char *>(base);
  mem[0] = 0x5a;
  mem[STEP - 1] = 0xa5;
  EXPECT_EQ(mem[0], static_cast<unsigned char>(0x5a));
  EXPECT_EQ(mem[STEP - 1], static_cast<unsigned char>(0xa5));

  ASSERT_THAT(LIBC_NAMESPACE::brk(base), Succeeds(0));
  auto after_shrink = LIBC_NAMESPACE::linux_syscalls::brk(nullptr);
  ASSERT_TRUE(after_shrink.has_value());
  EXPECT_EQ(after_shrink.value(), base);

  // A null address is below the initial program break and must fail with
  // ENOMEM without moving the break.
  EXPECT_THAT(LIBC_NAMESPACE::brk(nullptr), Fails(ENOMEM));

  // An unmappable high address must also fail with ENOMEM.
  EXPECT_THAT(LIBC_NAMESPACE::brk(reinterpret_cast<void *>(UINTPTR_MAX)),
              Fails(ENOMEM));

  auto after_fail = LIBC_NAMESPACE::linux_syscalls::brk(nullptr);
  ASSERT_TRUE(after_fail.has_value());
  EXPECT_EQ(after_fail.value(), base);
}
