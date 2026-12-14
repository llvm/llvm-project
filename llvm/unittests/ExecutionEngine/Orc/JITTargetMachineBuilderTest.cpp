//===----------- CoreAPIsTest.cpp - Unit tests for Core ORC APIs ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ExecutionEngine/Orc/JITTargetMachineBuilder.h"
#include "OrcTestCommon.h"

using namespace llvm;
using namespace llvm::orc;

namespace {

TEST(ExecutionUtilsTest, JITTargetMachineBuilder) {
  // Tests basic API usage.
  // Bails out on error, as it is valid to run this test without any targets
  // built.

  // Make sure LLVM has been initialized.
  OrcNativeTarget::initialize();

  auto JTMB = cantFail(JITTargetMachineBuilder::detectHost());

  // Test API by performing a bunch of no-ops.
  JTMB.setCPU("");
  JTMB.setRelocationModel(std::nullopt);
  JTMB.setCodeModel(std::nullopt);
  JTMB.setCodeGenOptLevel(CodeGenOptLevel::None);
  JTMB.addFeatures(std::vector<std::string>());
  SubtargetFeatures &STF = JTMB.getFeatures();
  (void)STF;
  TargetOptions &TO = JTMB.getOptions();
  (void)TO;
  Triple &TT = JTMB.getTargetTriple();
  (void)TT;

  auto TM = JTMB.createTargetMachine();

  if (!TM)
    consumeError(TM.takeError());
  else {
    EXPECT_NE(TM.get(), nullptr)
        << "JITTargetMachineBuilder should return a non-null TargetMachine "
           "on success";
  }
}

TEST(ExecutionUtilsTest, JITLinkPolicy) {
  using Policy = JITTargetMachineBuilder::JITLinkPolicy;
  struct TestCase {
    const char *TripleName;
    Policy Expected;
  };
  for (auto Test : {
           TestCase{"riscv64-unknown-linux-gnu", Policy::Required},
           TestCase{"loongarch64-unknown-linux-gnu", Policy::Required},
           TestCase{"riscv32-unknown-linux-gnu", Policy::Disabled},
           TestCase{"s390x-unknown-linux-gnu", Policy::Preferred},
           TestCase{"s390x-ibm-zos", Policy::Disabled},
           TestCase{"x86_64-unknown-linux-gnu", Policy::Preferred},
           TestCase{"x86_64-pc-windows-msvc", Policy::Disabled},
           TestCase{"aarch64-apple-darwin", Policy::Preferred},
           TestCase{"aarch64-pc-windows-msvc", Policy::Disabled},
           TestCase{"armv7-unknown-linux-gnueabihf", Policy::Preferred},
           TestCase{"thumbv7-apple-ios", Policy::Disabled},
           TestCase{"powerpc64-unknown-linux-gnu", Policy::Disabled},
           TestCase{"powerpc64le-unknown-linux-gnu", Policy::Preferred},
       }) {
    SCOPED_TRACE(Test.TripleName);
    EXPECT_EQ(
        JITTargetMachineBuilder::getJITLinkPolicy(Triple(Test.TripleName)),
        Test.Expected);
  }
}

} // namespace
