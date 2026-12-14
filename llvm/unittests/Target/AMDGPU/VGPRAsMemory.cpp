//===--------- llvm/unittests/Target/AMDGPU/VGPRAsMemory.cpp --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Properties of the VGPR "as memory" (address space 13) accesses that no lit
// test can observe: the M0 they read already keeps them in order. This check
// is what remains if that ever changes.
//
//===----------------------------------------------------------------------===//

#include "AMDGPUUnitTests.h"
#include "GCNSubtarget.h"
#include "SIInstrInfo.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "gtest/gtest.h"

#include "AMDGPUGenSubtargetInfo.inc"

using namespace llvm;

class VGPRAsMemoryTest : public AMDGPUCodeGenTestBase {
public:
  void SetUp() override { setUpImpl("amdgpu12.00-amd-", "", ""); }
};

// With M0 redefined between them, offsets 1 and 0 can still name the same
// dword, and nothing but M0 tells the two indices apart, so these may alias.
TEST_F(VGPRAsMemoryTest, M0IndexedAccessesAcrossAM0RedefMayAlias) {
  StringRef MIRString = R"MIR(
name: m0_redef
body:             |
  bb.0:
    liveins: $sgpr0, $sgpr1, $vgpr0

    $m0 = COPY $sgpr0
    $vgpr1 = V_LOAD_IDX_B32 1, implicit $m0, implicit $exec :: (load (s32), addrspace 13)
    $m0 = COPY $sgpr1
    V_STORE_IDX_B32 $vgpr0, 0, implicit $m0, implicit $exec :: (store (s32), addrspace 13)
    S_ENDPGM 0
...
)MIR";

  ASSERT_TRUE(parseMIR(MIRString));
  MachineFunction &MF = getMF("m0_redef");
  const SIInstrInfo *TII = MF.getSubtarget<GCNSubtarget>().getInstrInfo();
  MachineBasicBlock *MBB = MF.getBlockNumbered(0);

  const MachineInstr *Load = nullptr;
  const MachineInstr *Store = nullptr;
  for (MachineInstr &MI : *MBB) {
    if (MI.getOpcode() == AMDGPU::V_LOAD_IDX_B32)
      Load = &MI;
    else if (MI.getOpcode() == AMDGPU::V_STORE_IDX_B32)
      Store = &MI;
  }
  ASSERT_NE(Load, nullptr);
  ASSERT_NE(Store, nullptr);

  EXPECT_FALSE(TII->areMemAccessesTriviallyDisjoint(*Load, *Store))
      << "M0 is redefined between these accesses, so their dword indices are "
         "unrelated and they must not be reported disjoint";
}

// A lifetime marker stands for a store of its whole object, so it stays in
// order with the accesses of the address space, and only with those.
TEST_F(VGPRAsMemoryTest, LifetimeMarkersAliasOnlyVGPRAccesses) {
  StringRef MIRString = R"MIR(
name: markers
body:             |
  bb.0:
    liveins: $sgpr0, $vgpr0, $vgpr6_vgpr7

    VGPR_LIFETIME_START 4, 8, implicit-def $vgpr1, implicit-def $vgpr2 :: (store (s64) into unknown-address + 4, align 4, addrspace 13)
    $m0 = COPY $sgpr0
    V_STORE_IDX_B32 $vgpr0, 1, implicit $m0, implicit $exec :: (store (s32), addrspace 13)
    $vgpr3 = GLOBAL_LOAD_DWORD $vgpr6_vgpr7, 0, 0, implicit $exec :: (load (s32), addrspace 1)
    VGPR_LIFETIME_END 4, 8, implicit $vgpr1, implicit $vgpr2 :: (store (s64) into unknown-address + 4, align 4, addrspace 13)
    S_ENDPGM 0
...
)MIR";

  ASSERT_TRUE(parseMIR(MIRString));
  MachineFunction &MF = getMF("markers");
  const SIInstrInfo *TII = MF.getSubtarget<GCNSubtarget>().getInstrInfo();
  MachineBasicBlock *MBB = MF.getBlockNumbered(0);

  const MachineInstr *Start = nullptr;
  const MachineInstr *End = nullptr;
  const MachineInstr *Store = nullptr;
  const MachineInstr *Load = nullptr;
  for (MachineInstr &MI : *MBB) {
    switch (MI.getOpcode()) {
    case AMDGPU::VGPR_LIFETIME_START:
      Start = &MI;
      break;
    case AMDGPU::VGPR_LIFETIME_END:
      End = &MI;
      break;
    case AMDGPU::V_STORE_IDX_B32:
      Store = &MI;
      break;
    case AMDGPU::GLOBAL_LOAD_DWORD:
      Load = &MI;
      break;
    }
  }
  ASSERT_NE(Start, nullptr);
  ASSERT_NE(End, nullptr);
  ASSERT_NE(Store, nullptr);
  ASSERT_NE(Load, nullptr);

  EXPECT_FALSE(TII->areMemAccessesTriviallyDisjoint(*Start, *Store));
  EXPECT_FALSE(TII->areMemAccessesTriviallyDisjoint(*Store, *End));
  EXPECT_FALSE(TII->areMemAccessesTriviallyDisjoint(*Start, *End));
  EXPECT_TRUE(TII->areMemAccessesTriviallyDisjoint(*Start, *Load));
  EXPECT_TRUE(TII->areMemAccessesTriviallyDisjoint(*Load, *End));
}
