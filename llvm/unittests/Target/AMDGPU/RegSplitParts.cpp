//===- llvm/unittests/Target/AMDGPU/RegSplitParts.cpp --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUUnitTests.h"
#include "GCNSubtarget.h"
#include "SIRegisterInfo.h"
#include "gtest/gtest.h"

using namespace llvm;

// getRegSplitParts() derives the number of sub-register parts by routing the
// register class through AMDGPU::getRegBitWidth(), whose default case is
// llvm_unreachable(). Constrained 64-bit SGPR subclasses such as
// SReg_64_XEXEC_XNULL (used for flat saddr operands) must be listed there so
// they report 64 bits and split like their SReg_64 base class, instead of
// aborting.
TEST_F(AMDGPUTestBase, TestSReg64XExecXNullRegSplitParts) {
  auto TM =
      createAMDGPUTargetMachine(Triple("amdgcn-amd-amdhsa"), "gfx900", "");
  if (!TM)
    GTEST_SKIP();

  GCNSubtarget ST(TM->getTargetTriple(), std::string(TM->getTargetCPU()),
                  std::string(TM->getTargetFeatureString()), *TM);
  const SIRegisterInfo *TRI = ST.getRegisterInfo();
  ASSERT_NE(TRI, nullptr);

  // A 64-bit class split into 32-bit elements yields two parts: sub0, sub1.
  ArrayRef<int16_t> Base =
      TRI->getRegSplitParts(&AMDGPU::SReg_64RegClass, /*EltSize=*/4);
  ArrayRef<int16_t> XNull = TRI->getRegSplitParts(
      &AMDGPU::SReg_64_XEXEC_XNULLRegClass, /*EltSize=*/4);

  ASSERT_EQ(Base.size(), 2u);
  EXPECT_EQ(Base[0], (int16_t)AMDGPU::sub0);
  EXPECT_EQ(Base[1], (int16_t)AMDGPU::sub1);

  // The constrained subclass has the same bit width, so it must split the same
  // way instead of hitting llvm_unreachable.
  EXPECT_EQ(XNull, Base);
}
