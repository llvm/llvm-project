//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Unittests for the Linux tee(2) entrypoint.
///
//===----------------------------------------------------------------------===//

#include "hdr/errno_macros.h"
#include "hdr/fcntl_macros.h"
#include "hdr/types/size_t.h"
#include "hdr/types/ssize_t.h"
#include "src/__support/CPP/scope.h"
#include "src/fcntl/tee.h"
#include "src/unistd/close.h"
#include "src/unistd/pipe.h"
#include "src/unistd/read.h"
#include "src/unistd/write.h"
#include "test/UnitTest/ErrnoCheckingTest.h"
#include "test/UnitTest/ErrnoSetterMatcher.h"
#include "test/UnitTest/MemoryMatcher.h"
#include "test/UnitTest/Test.h"

using LIBC_NAMESPACE::testing::MemoryView;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Fails;
using LIBC_NAMESPACE::testing::ErrnoSetterMatcher::Succeeds;
using LlvmLibcTeeTest = LIBC_NAMESPACE::testing::ErrnoCheckingTest;

TEST_F(LlvmLibcTeeTest, DuplicatePipeData) {
  int p1[2] = {-1, -1};
  int p2[2] = {-1, -1};
  ASSERT_THAT(LIBC_NAMESPACE::pipe(p1), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_p1([&] {
    LIBC_NAMESPACE::close(p1[0]);
    LIBC_NAMESPACE::close(p1[1]);
  });
  ASSERT_THAT(LIBC_NAMESPACE::pipe(p2), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_p2([&] {
    LIBC_NAMESPACE::close(p2[0]);
    LIBC_NAMESPACE::close(p2[1]);
  });

  constexpr char PAYLOAD[] = "llvm-libc-tee-test";
  constexpr size_t PAYLOAD_LEN = sizeof(PAYLOAD) - 1;
  constexpr ssize_t EXPECTED_LEN = static_cast<ssize_t>(PAYLOAD_LEN);

  ASSERT_THAT(LIBC_NAMESPACE::write(p1[1], PAYLOAD, PAYLOAD_LEN),
              Succeeds(EXPECTED_LEN));

  // tee() duplicates data from p1 into p2 without consuming it from p1.
  ASSERT_THAT(LIBC_NAMESPACE::tee(p1[0], p2[1], PAYLOAD_LEN, 0),
              Succeeds(EXPECTED_LEN));

  char buf1[PAYLOAD_LEN] = {};
  char buf2[PAYLOAD_LEN] = {};
  ASSERT_THAT(LIBC_NAMESPACE::read(p1[0], buf1, PAYLOAD_LEN),
              Succeeds(EXPECTED_LEN));
  ASSERT_THAT(LIBC_NAMESPACE::read(p2[0], buf2, PAYLOAD_LEN),
              Succeeds(EXPECTED_LEN));

  MemoryView expected(PAYLOAD, PAYLOAD_LEN);
  EXPECT_MEM_EQ(expected, MemoryView(buf1, PAYLOAD_LEN));
  EXPECT_MEM_EQ(expected, MemoryView(buf2, PAYLOAD_LEN));

  // Zero-length tee succeeds immediately with 0 bytes duplicated.
  EXPECT_THAT(LIBC_NAMESPACE::tee(p1[0], p2[1], 0, 0),
              Succeeds(static_cast<ssize_t>(0)));

  // Non-blocking tee on an empty pipe fails with EAGAIN.
  EXPECT_THAT(LIBC_NAMESPACE::tee(p1[0], p2[1], 1, SPLICE_F_NONBLOCK),
              Fails<ssize_t>(EAGAIN));
}

TEST_F(LlvmLibcTeeTest, InvalidArguments) {
  EXPECT_THAT(LIBC_NAMESPACE::tee(-1, -1, 1, 0), Fails<ssize_t>(EBADF));

  int p[2] = {-1, -1};
  ASSERT_THAT(LIBC_NAMESPACE::pipe(p), Succeeds(0));
  LIBC_NAMESPACE::cpp::scope_exit close_p([&] {
    LIBC_NAMESPACE::close(p[0]);
    LIBC_NAMESPACE::close(p[1]);
  });

  // tee() rejects duplicating a pipe onto itself with EINVAL.
  EXPECT_THAT(LIBC_NAMESPACE::tee(p[0], p[1], 1, 0), Fails<ssize_t>(EINVAL));
}
