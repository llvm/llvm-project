//===- LiveRegUnitsTest.cpp -----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/LiveRegUnits.h"
#include "CodeGenTestBase.h"
#include "llvm/CodeGen/RegisterScavenging.h"
#include "llvm/Config/Targets.h"
#include "llvm/Support/TargetSelect.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

class LiveRegUnitsBundleTest : public CodeGenTestBase {
public:
  static void SetUpTestCase() {
#if LLVM_HAS_X86_TARGET
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
#else
    GTEST_SKIP();
#endif
  }

  void SetUp() override { setUpImpl("x86_64--", "", ""); }

  MCRegister getRegByName(const TargetRegisterInfo &TRI, StringRef WantedName) {
    for (unsigned I = 1, E = TRI.getNumRegs(); I != E; ++I) {
      if (WantedName == TRI.getName(I))
        return MCRegister(I);
    }
    llvm_unreachable("Can't find register by name");
  }
};

TEST_F(LiveRegUnitsBundleTest, BundledCallRegMask) {
  // Simulate a finalized KCFI bundle wrapping KCFI_CHECK + CALL64r where the
  // csr_64 regmask only appears on the bundled CALL64r instruction, not on the
  // BUNDLE header. Also include an internal read ($r10) and a bundled debug
  // operand ($r12) to verify they do not leak into external liveness.
  StringRef MIRString = R"MIR(
---
name:            test_bundled_call
tracksRegLiveness: true
body:             |
  bb.0:
    liveins: $rdi, $rbx
    $rcx = COPY $rbx
    BUNDLE implicit-def $r10, implicit-def $r11, implicit-def $eflags, implicit-def $rsp, implicit-def $ssp, implicit killed $rdi, implicit $rsp, implicit $ssp {
      KCFI_CHECK $rdi, 12345678, implicit-def $r10, implicit-def $r11, implicit-def $eflags
      DBG_VALUE debug-use $r12, $noreg
      CALL64r killed $rdi, csr_64, implicit internal $r10, implicit $rsp, implicit $ssp, implicit-def $rsp, implicit-def $ssp
    }
    RET64
...
)MIR";

  ASSERT_TRUE(parseMIR(MIRString));
  MachineFunction &MF = getMF("test_bundled_call");
  const TargetRegisterInfo &TRI = *MF.getSubtarget().getRegisterInfo();
  MachineBasicBlock &MBB = *MF.begin();

  MCRegister RCX = getRegByName(TRI, "RCX");
  MCRegister RBX = getRegByName(TRI, "RBX");
  MCRegister RDI = getRegByName(TRI, "RDI");
  MCRegister R12 = getRegByName(TRI, "R12");
  MCRegister R10 = getRegByName(TRI, "R10");

  auto BundleIt = std::next(MBB.begin());
  ASSERT_TRUE(BundleIt->isBundle());

  // 1. accumulate() must record caller-saved registers clobbered by the
  // bundled regmask ($rcx), external uses ($rdi), and defs ($r10), while
  // leaving untouched callee-saved registers ($rbx) and debug uses ($r12)
  // available.
  LiveRegUnits Accumulated(TRI);
  Accumulated.accumulate(*BundleIt);
  EXPECT_FALSE(Accumulated.available(RCX));
  EXPECT_FALSE(Accumulated.available(RDI));
  EXPECT_FALSE(Accumulated.available(R10));
  EXPECT_TRUE(Accumulated.available(RBX));
  EXPECT_TRUE(Accumulated.available(R12));

  // 2. stepBackward() must kill caller-saved registers clobbered by the bundled
  // regmask ($rcx), preserve callee-saved registers ($rbx), not treat internal
  // or debug reads ($r10, $r12) as live-in uses, and mark external uses ($rdi)
  // live.
  LiveRegUnits Live(TRI);
  Live.addReg(RCX);
  Live.addReg(RBX);
  Live.stepBackward(*BundleIt);
  EXPECT_TRUE(Live.available(RCX));
  EXPECT_FALSE(Live.available(RBX));
  EXPECT_FALSE(Live.available(RDI));
  EXPECT_TRUE(Live.available(R10));
  EXPECT_TRUE(Live.available(R12));
}

} // namespace
