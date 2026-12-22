//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm-c/Core.h"
#include "llvm-c/Support.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"
#include "gtest/gtest.h"

using namespace llvm;

// Prints a ret instruction in C, which -print-inst-addrs suffixes with its
// address.
static std::string printRet(LLVMContext &C) {
  std::unique_ptr<ReturnInst> Ret(ReturnInst::Create(C));
  std::string S;
  raw_string_ostream(S) << *Ret;
  return S;
}

// parseCommandLineOptions sets IR's options in the given context only, so two
// contexts in one process print instructions differently.
TEST(LibraryOptionsContextTest, IR) {
  cl::LibraryOptionsContext Options;
  const char *Args[] = {"prog", "-print-inst-addrs"};
  ASSERT_TRUE(cl::parseCommandLineOptions(Options, Args, "", &nulls()));
  LLVMContext C1, C2(&Options);
  EXPECT_EQ(printRet(C1), "  ret void");
  EXPECT_NE(printRet(C2).find("ret void ; 0x"), std::string::npos);
}

TEST(LibraryOptionsContextTest, RegisteredLibraries) {
  LLVMContext C;
  {
    cl::LibraryOptionsContext Options;
    ASSERT_EQ(
        toString(Options.parse({"-print-inst-addrs", "-unswitch-threshold=0",
                                "-vectorize-loops=false"})),
        "");
    C.setLibraryOptions(Options);
  }
  EXPECT_NE(printRet(C).find("ret void ; 0x"), std::string::npos);
  auto Args = C.getLibraryOptions().args();
  ASSERT_EQ(Args.size(), 3u);
  EXPECT_STREQ(Args[1], "-unswitch-threshold=0");
  EXPECT_STREQ(Args[2], "-vectorize-loops=false");
}

TEST(LibraryOptionsContextTest, CAPI) {
  const char *Args[] = {"prog", "-print-inst-addrs"};
  LLVMParseCommandLineOptions(std::size(Args), Args, "");
  LLVMContextRef C = LLVMContextCreate();
  EXPECT_NE(printRet(*unwrap(C)).find("ret void ; 0x"), std::string::npos);
  LLVMContextDispose(C);
  LLVMContext CXX;
  EXPECT_EQ(printRet(CXX), "  ret void");

  cl::getCAPILibraryOptions() = cl::LibraryOptionsContext();

  const char *Bad[] = {"prog", "-print-inst-addrs=x"};
  char *Msg;
  int Err = LLVMParseCommandLineOptionsWithError(std::size(Bad), Bad, "", &Msg);
  EXPECT_NE(Err, 0);
  EXPECT_STREQ(Msg, "prog: invalid value 'x' in '-print-inst-addrs=x'\n");
  LLVMDisposeMessage(Msg);

  C = LLVMContextCreate();
  EXPECT_EQ(printRet(*unwrap(C)), "  ret void");
  LLVMContextDispose(C);
}
