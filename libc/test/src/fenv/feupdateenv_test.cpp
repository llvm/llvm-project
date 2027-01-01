//===-- Unittests for feupdateenv -----------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "hdr/types/fenv_t.h"
#include "src/fenv/feupdateenv.h"

#include "src/__support/FPUtil/FEnvInternalImpl.h"
#include "test/UnitTest/FEnvSafeTest.h"
#include "test/UnitTest/Test.h"

using LlvmLibcFEnvTest = LIBC_NAMESPACE::testing::FEnvSafeTest;

TEST_F(LlvmLibcFEnvTest, UpdateEnvTest) {
#if defined(LIBC_TARGET_ARCH_IS_ANY_ARM) && !defined(__ARM_FP)
  // Unsupported: no fenv
#else
  LIBC_NAMESPACE::fputil::internal::disable_except(FE_ALL_EXCEPT);
  LIBC_NAMESPACE::fputil::internal::clear_except(FE_ALL_EXCEPT);

  fenv_t env;
  ASSERT_EQ(LIBC_NAMESPACE::fputil::internal::get_env(&env), 0);
  LIBC_NAMESPACE::fputil::internal::set_except(FE_INVALID | FE_INEXACT);
  ASSERT_EQ(LIBC_NAMESPACE::feupdateenv(&env), 0);
  ASSERT_EQ(
      LIBC_NAMESPACE::fputil::internal::test_except(FE_INVALID | FE_INEXACT),
      FE_INVALID | FE_INEXACT);
#endif // defined(LIBC_TARGET_ARCH_IS_ANY_ARM) && !defined(__ARM_FP)
}
