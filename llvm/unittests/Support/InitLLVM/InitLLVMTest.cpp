//===- InitLLVMTest.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/InitLLVM.h"
#include "gtest/gtest.h"

#include <array>
#include <cstdlib>

using namespace llvm;

namespace {

#if GTEST_HAS_DEATH_TEST
[[noreturn]] void checkInitializedLifetime() {
  if (InitLLVM::isInitialized())
    std::exit(1);
  {
    std::array<const char *, 2> Args = {"firstArg", "secondArg"};
    int Argc = Args.size();
    const char **Argv = Args.data();

    InitLLVM X(Argc, Argv);

    if (!InitLLVM::isInitialized())
      std::exit(2);
  }

  if (InitLLVM::isInitialized())
    std::exit(3);

  std::exit(0);
}
#endif

TEST(InitLLVMDeathTest, AssertsOnDoubleInitLLVM) {
#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
  std::array<const char *, 2> Args = {"firstArg", "secondArg"};
  EXPECT_DEATH(
      {
        int Argc = Args.size();
        const char **Argv = Args.data();

        InitLLVM X(Argc, Argv);

        InitLLVM Y(Argc, Argv);
      },
      "InitLLVM was already initialized!");
#else
  GTEST_SKIP() << "Requires assertions and death tests";
#endif
}

TEST(InitLLVMDeathTest, AssertsOnReinitAfterDestruction) {
#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
  std::array<const char *, 2> Args = {"firstArg", "secondArg"};
  EXPECT_DEATH(
      {
        int Argc = Args.size();
        const char **Argv = Args.data();
        {
          InitLLVM X(Argc, Argv);
        }

        // On Windows, X replaced Argv with storage it has now freed.
        Argc = Args.size();
        Argv = Args.data();
        InitLLVM Y(Argc, Argv);
      },
      "InitLLVM was already initialized!");
#else
  GTEST_SKIP() << "Requires assertions and death tests";
#endif
}

TEST(InitLLVMDeathTest, IsInitializedTracksLifetime) {
#if GTEST_HAS_DEATH_TEST
  EXPECT_EXIT(checkInitializedLifetime(), testing::ExitedWithCode(0), "");
#else
  GTEST_SKIP() << "Requires death tests";
#endif
}

} // namespace
