//===-- llvm/unittests/Target/TargetMachineOptionsTest.cpp ----------
//-----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file contains unit tests for the opaque structure describing options
/// for TargetMachine creation via the C API.
///
//===----------------------------------------------------------------------===//

#include "llvm-c/Core.h"
#include "llvm-c/Target.h"
#include "llvm-c/TargetMachine.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/TargetParser/Triple.h"
#include "gtest/gtest.h"

namespace llvm {

TEST(TargetMachineCTest, TargetMachineOptions) {
  auto *Options = LLVMCreateTargetMachineOptions();

  LLVMTargetMachineOptionsSetCPU(Options, "cortex-a53");
  LLVMTargetMachineOptionsSetFeatures(Options, "+neon");
  LLVMTargetMachineOptionsSetABI(Options, "aapcs");
  LLVMTargetMachineOptionsSetCodeGenOptLevel(Options, LLVMCodeGenLevelNone);
  LLVMTargetMachineOptionsSetRelocMode(Options, LLVMRelocStatic);
  LLVMTargetMachineOptionsSetCodeModel(Options, LLVMCodeModelKernel);

  LLVMDisposeTargetMachineOptions(Options);
}

TEST(TargetMachineCTest, TargetMachineCreation) {
  LLVMInitializeAllTargets();
  LLVMInitializeAllTargetInfos();
  LLVMInitializeAllTargetMCs();

  // Get the default target to keep the test as generic as possible. This may
  // not be a target for which we can generate code; in that case we give up.

  auto *Triple = LLVMGetDefaultTargetTriple();
  if (strlen(Triple) == 0) {
    LLVMDisposeMessage(Triple);
    GTEST_SKIP();
  }

  LLVMTargetRef Target = nullptr;
  char *Error = nullptr;
  if (LLVMGetTargetFromTriple(Triple, &Target, &Error)) {
    LLVMDisposeMessage(Error);
    LLVMDisposeMessage(Triple);
    GTEST_SKIP() << "Default target is not built";
  }

  ASSERT_NE(Target, nullptr);

  if (!LLVMTargetHasTargetMachine(Target))
    GTEST_SKIP() << "Default target doesn't support code generation";

  // We don't know which target we're creating a machine for, so don't set any
  // non-default options; they might cause fatal errors.

  auto *Options = LLVMCreateTargetMachineOptions();
  auto *TM = LLVMCreateTargetMachineWithOptions(Target, Triple, Options);
  ASSERT_NE(TM, nullptr);
  // The target machine reads the options that LLVMParseCommandLineOptions sets.
  EXPECT_EQ(
      reinterpret_cast<TargetMachine *>(TM)->Options.MCOptions.LibraryOptions,
      &cl::getCAPILibraryOptions());

  LLVMDisposeMessage(Triple);
  LLVMDisposeTargetMachineOptions(Options);
  LLVMDisposeTargetMachine(TM);
}

} // namespace llvm

namespace {

class JITAddressingTest : public testing::TestWithParam<const char *> {};

// Exercise target defaults through the same JIT flag used by ORC, without
// requiring a host of either architecture.
TEST_P(JITAddressingTest, DefaultsAndOverrides) {
  LLVMInitializeAllTargets();
  LLVMInitializeAllTargetInfos();
  LLVMInitializeAllTargetMCs();
  llvm::Triple TT(GetParam());
  std::string Error;
  const auto *Target = llvm::TargetRegistry::lookupTarget(TT, Error);
  if (!Target)
    GTEST_SKIP() << Error;
  for (bool JIT : {false, true}) {
    SCOPED_TRACE(JIT ? "JIT" : "AOT");
    std::unique_ptr<llvm::TargetMachine> TM(Target->createTargetMachine(
        TT, "", "", llvm::TargetOptions(), std::nullopt, std::nullopt,
        llvm::CodeGenOptLevel::None, JIT));
    ASSERT_NE(TM, nullptr);
    EXPECT_EQ(TM->getRelocationModel(), JIT && TT.isArch64Bit()
                                            ? llvm::Reloc::PIC_
                                            : llvm::Reloc::Static);
    EXPECT_EQ(TM->getCodeModel(),
              TT.isLoongArch64() || (JIT && TT.isArch64Bit())
                  ? llvm::CodeModel::Medium
                  : llvm::CodeModel::Small);
    // Explicit client settings must win over the JIT defaults.
    TM.reset(Target->createTargetMachine(
        TT, "", "", llvm::TargetOptions(), llvm::Reloc::Static,
        llvm::CodeModel::Small, llvm::CodeGenOptLevel::None, JIT));
    ASSERT_NE(TM, nullptr);
    EXPECT_EQ(TM->getRelocationModel(), llvm::Reloc::Static);
    EXPECT_EQ(TM->getCodeModel(), llvm::CodeModel::Small);
  }
}

INSTANTIATE_TEST_SUITE_P(Targets, JITAddressingTest,
                         testing::Values("riscv64-unknown-linux-gnu",
                                         "loongarch64-unknown-linux-gnu",
                                         "riscv32-unknown-linux-gnu"));

} // namespace
