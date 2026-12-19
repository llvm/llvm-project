//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ClangTidyMain.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include <cassert>
#include <optional>
#include <string>

namespace clang {
namespace tidy {
namespace test {

struct InitLLVMWrapper final {
  InitLLVMWrapper() {
    Argc = getDefaultArgCount();
    Argv = getDefaultArgValues();
    assert(Argc > 0 && Argv && "storeDefaultArgs() must be called first!");
    InitLLVM.emplace(Argc, Argv);
  }

  InitLLVMWrapper(const InitLLVMWrapper &) = delete;
  InitLLVMWrapper &operator=(const InitLLVMWrapper &) = delete;

  InitLLVMWrapper(InitLLVMWrapper &&) = delete;
  InitLLVMWrapper &operator=(InitLLVMWrapper &&) = delete;

  static const InitLLVMWrapper &getInst() {
    static InitLLVMWrapper LLVMWrapper;
    return LLVMWrapper;
  }

  static void storeDefaultArgs(int Argc, const char **Argv) {
    getDefaultArgCount() = Argc;
    getDefaultArgValues() = Argv;
  }

  int Argc;
  const char **Argv;

private:
  static int &getDefaultArgCount() {
    static int DefaultArgc = 0;
    return DefaultArgc;
  }

  static const char **&getDefaultArgValues() {
    static const char **DefaultArgv = nullptr;
    return DefaultArgv;
  }

  std::optional<llvm::InitLLVM> InitLLVM;
};

TEST(ClangTidyMainDeathTest, AssertsOnMissingInitLLVM) {
#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
  int Argc = 0;
  const char **Argv = nullptr;
  EXPECT_DEATH(clangTidyMainWithoutInitLLVM(Argc, Argv),
               "InitLLVM has not been initialized!");
#else
  GTEST_SKIP() << "Requires assertions and death tests";
#endif
}

TEST(ClangTidyMainDeathTest, AssertsOnDoubleInitLLVM) {
#if !defined(NDEBUG) && GTEST_HAS_DEATH_TEST
  EXPECT_DEATH(
      {
        const InitLLVMWrapper &InitLLVM = InitLLVMWrapper::getInst();
        int Argc = InitLLVM.Argc;
        const char **Argv = InitLLVM.Argv;

        clangTidyMain(Argc, Argv);
      },
      "InitLLVM was already initialized!");
#else
  GTEST_SKIP() << "Requires assertions and death tests";
#endif
}

TEST(ClangTidyMainWithoutInitLLVM, CanPassCustomArgs) {
  const InitLLVMWrapper &InitLLVM = InitLLVMWrapper::getInst();
  llvm::SmallVector<const char *> Args;

  Args.append({InitLLVM.Argv[0], "--checks=-*,llvm-*", "--list-checks"});

  int Argc = Args.size();
  const char **Argv = Args.data();

  testing::internal::CaptureStdout();
  const int Result = clangTidyMainWithoutInitLLVM(Argc, Argv);

  llvm::outs().flush();
  std::string Out = testing::internal::GetCapturedStdout();

  EXPECT_EQ(0, Result);
  EXPECT_THAT(Out, testing::HasSubstr("llvm-"));
  EXPECT_THAT(Out, testing::Not(testing::HasSubstr("misc-")));
}

} // namespace test
} // namespace tidy
} // namespace clang

int main(int Argc, char **Argv) {
  testing::InitGoogleTest(&Argc, Argv);
  clang::tidy::test::InitLLVMWrapper::storeDefaultArgs(
      Argc, const_cast<const char **>(Argv));
  int Result = RUN_ALL_TESTS();
  return Result;
}
