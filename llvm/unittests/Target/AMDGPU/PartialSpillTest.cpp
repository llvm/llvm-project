//===- PartialSpillTest.cpp - Partial SGPR spill tests --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUUnitTests.h"
#include "SIInstrInfo.h"
#include "SIMachineFunctionInfo.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {
class PartialSpillTest : public AMDGPUCodeGenTestBase {
public:
  void SetUp() override { setUpImpl("amdgcn-amd-amdhsa", "gfx1151", ""); }
};

TEST_F(PartialSpillTest, DirectStoreOffset) {
  ASSERT_TRUE(parseMIR(R"MIR(
---
name: func
stack:
  - { id: 0, type: spill-slot, size: 16, alignment: 4 }
  - { id: 1, type: spill-slot, size: 16, alignment: 4 }
body: |
  bb.0:
    liveins: $sgpr0, $sgpr4_sgpr5
    SI_SPILL_S32_SAVE_PARTIAL $sgpr0, %stack.0, 2, implicit $exec, implicit $sp_reg :: (store (s128) into %stack.0)
    SI_SPILL_S128_SAVE_OFFSET $sgpr4_sgpr5, %stack.0, 8, implicit $exec, implicit $sp_reg :: (store (s64) into %stack.0 + 8)
    INLINEASM &"", maystore attdialect :: (store (s16) into %stack.0 + 8), (store (s32) into %stack.0), (store (s16) into %stack.0 + 2), (store unknown-size into %stack.1)
    S_ENDPGM 0
...
)MIR"));
  auto &MF = getMF("func");
  const auto &TII = *MF.getSubtarget().getInstrInfo();
  auto MI = MF.front().begin();
  int FI;
  TypeSize Size = TypeSize::getZero();
  StackOffset Offset;
  ASSERT_EQ(TII.isStoreToStackSlot(*MI++, FI, Size, Offset), AMDGPU::SGPR0);
  EXPECT_EQ(FI, 0);
  EXPECT_EQ(Size, TypeSize::getFixed(4));
  EXPECT_EQ(Offset, StackOffset::getFixed(8));

  ASSERT_EQ(TII.isStoreToStackSlot(*MI++, FI, Size, Offset),
            AMDGPU::SGPR4_SGPR5);
  EXPECT_EQ(FI, 0);
  EXPECT_EQ(Size, TypeSize::getFixed(8));
  EXPECT_EQ(Offset, StackOffset::getFixed(8));

  EXPECT_FALSE(TII.isStoreToStackSlot(*MI, FI, Size, Offset));
  SmallVector<const MachineMemOperand *, 4> Stores;
  EXPECT_TRUE(TII.hasStoreToStackSlot(*MI, Stores));
  EXPECT_EQ(Stores.size(), 4u);
}

TEST_F(PartialSpillTest, ExactMasksAndSlotOffsets) {
  ASSERT_TRUE(parseMIR(R"MIR(
---
name: func
tracksRegLiveness: true
machineFunctionInfo:
  isEntryFunction: true
body: |
  bb.0:
    S_ENDPGM 0
...
)MIR"));
  MachineFunction &MF = getMF("func");
  const SIInstrInfo &TII = *MF.getSubtarget<GCNSubtarget>().getInstrInfo();
  const SIRegisterInfo &TRI = TII.getRegisterInfo();
  auto &MRI = MF.getRegInfo();
  auto &MFI = *MF.getInfo<SIMachineFunctionInfo>();

  for (auto [RC, SaveOffset] :
       {std::pair{&AMDGPU::SGPR_64RegClass, AMDGPU::SI_SPILL_S64_SAVE_OFFSET},
        std::pair{&AMDGPU::SGPR_128RegClass, AMDGPU::SI_SPILL_S128_SAVE_OFFSET},
        std::pair{&AMDGPU::SGPR_512RegClass, AMDGPU::SI_SPILL_S512_SAVE_OFFSET},
        std::pair{&AMDGPU::SGPR_1024RegClass,
                  AMDGPU::SI_SPILL_S1024_SAVE_OFFSET}}) {
    auto Parts = TRI.getRegSplitParts(RC, 4);
    Register Reg = MRI.createVirtualRegister(RC);
    bool SGPRStack =
        RC == &AMDGPU::SGPR_128RegClass || RC == &AMDGPU::SGPR_1024RegClass;
    MFI.setHasSpilledSGPRs(false);
    int FI = MF.getFrameInfo().CreateSpillStackObject(
        TRI.getSpillSize(*RC), Align(4),
        SGPRStack ? TargetStackID::SGPRSpill : TargetStackID::Default);
    LaneBitmask All = MRI.getMaxLaneMaskForVReg(Reg);
    EXPECT_EQ(TII.getPartialSpillParts(RC, All).StoreMask, All);
    EXPECT_TRUE(TII.getPartialSpillParts(RC, LaneBitmask()).StoreMask.none());
    EXPECT_EQ(TII.getPartialSpillParts(RC, LaneBitmask(1)).StoreMask,
              TRI.getSubRegIndexLaneMask(Parts.front()));

    // Include the last word to exercise the boundary of a 1024-bit tuple,
    // and a discontiguous mask to ensure lane numbers aren't packed together.
    LaneBitmask Mask = TRI.getSubRegIndexLaneMask(Parts.back());
    if (Parts.size() > 2)
      Mask |= TRI.getSubRegIndexLaneMask(Parts.front());
    MachineBasicBlock &MBB = MF.front();
    auto End = MBB.begin();
    for (bool IsKill : {false, true}) {
      TII.storeRegToStackSlot(MBB, End, Reg, IsKill, FI, RC, Register(),
                              MachineInstr::NoFlags, Mask);
      EXPECT_EQ(MFI.hasSpilledSGPRs(), SGPRStack);
      unsigned NumStores = Parts.size() > 2 ? 2 : 1;
      ASSERT_EQ(std::distance(MBB.begin(), End), NumStores);
      unsigned I = 0;
      for (MachineInstr &MI : make_range(MBB.begin(), End)) {
        unsigned Word = ++I == NumStores ? Parts.size() - 1 : 0;
        EXPECT_EQ(MI.getOpcode(), SaveOffset);
        EXPECT_EQ(MI.getOperand(0).getReg(), Reg);
        EXPECT_EQ(MI.getOperand(0).getSubReg(), unsigned(Parts[Word]));
        EXPECT_EQ(MI.getOperand(0).isKill(), IsKill && I == NumStores);
        EXPECT_EQ(MI.getOperand(1).getIndex(), FI);
        EXPECT_EQ(MI.getOperand(2).getImm(), Word * 4);
        // The partial save writes exactly one word and does not read the
        // slot, so it carries a single store memoperand.
        ASSERT_EQ(MI.memoperands().size(), 1u);
        const auto *Store = MI.memoperands()[0];
        EXPECT_TRUE(Store->isStore());
        EXPECT_FALSE(Store->isLoad());
        EXPECT_EQ(Store->getOffset(), Word * 4);
        EXPECT_EQ(Store->getSize(), LocationSize::precise(4));
        // isStoreToStackSlot recognizes the partial save and reports the word
        // size; isLoadFromStackSlot does not, because it never loads.
        int StackSlot;
        TypeSize MemBytes = TypeSize::getZero();
        StackOffset Offset;
        EXPECT_EQ(TII.isStoreToStackSlot(MI, StackSlot, MemBytes, Offset), Reg);
        EXPECT_EQ(Offset, StackOffset::getFixed(Word * 4));
        EXPECT_EQ(StackSlot, FI);
        EXPECT_EQ(MemBytes, TypeSize::getFixed(4));
        EXPECT_FALSE(TII.isLoadFromStackSlot(MI, StackSlot));
      }
      MBB.erase(MBB.begin(), End);
    }
    TII.storeRegToStackSlot(MBB, End, Reg, false, FI, RC, Register(),
                            MachineInstr::NoFlags, LaneBitmask());
    EXPECT_EQ(MBB.begin(), End);
    TII.storeRegToStackSlot(MBB, End, Reg, false, FI, RC, Register(),
                            MachineInstr::NoFlags, All);
    ASSERT_EQ(std::distance(MBB.begin(), End), 1);
    const MachineInstr &FullSave = MBB.front();
    EXPECT_EQ(FullSave.getOperand(0).getReg(), Reg);
    EXPECT_EQ(FullSave.getOperand(0).getSubReg(), 0u);
    EXPECT_FALSE(TII.getSGPRSpillStoreOffset(FullSave));
    ASSERT_TRUE(FullSave.hasOneMemOperand());
    EXPECT_EQ(FullSave.memoperands()[0]->getSize(),
              LocationSize::precise(TRI.getSpillSize(*RC)));
    MBB.erase(MBB.begin(), End);
  }
  for (const TargetRegisterClass *RC :
       {&AMDGPU::SGPR_32RegClass, &AMDGPU::VGPR_32RegClass,
        &AMDGPU::VReg_128RegClass})
    EXPECT_TRUE(TII.getPartialSpillParts(RC, LaneBitmask(3)).SubRegs.empty());
  EXPECT_TRUE(
      TII.getPartialSpillParts(&AMDGPU::SGPR_128RegClass, LaneBitmask(1u << 8))
          .StoreMask.all());
}

TEST_F(PartialSpillTest, WideStoreAtOriginalOffset) {
  ASSERT_TRUE(parseMIR(R"MIR(
---
name: func
body: |
  bb.0:
    S_ENDPGM 0
...
)MIR"));
  MachineFunction &MF = getMF("func");
  const auto &TII = *MF.getSubtarget<GCNSubtarget>().getInstrInfo();
  const auto &TRI = TII.getRegisterInfo();
  const auto *RC = &AMDGPU::SGPR_512RegClass;
  Register Reg = MF.getRegInfo().createVirtualRegister(RC);
  int FI = MF.getFrameInfo().CreateSpillStackObject(64, Align(4));
  constexpr unsigned High =
      AMDGPU::sub8_sub9_sub10_sub11_sub12_sub13_sub14_sub15;
  LaneBitmask Mask = TRI.getSubRegIndexLaneMask(High);
  MachineBasicBlock &MBB = MF.front();
  auto End = MBB.begin();

  TII.storeRegToStackSlot(MBB, End, Reg, true, FI, RC, Register(),
                          MachineInstr::NoFlags, Mask);
  ASSERT_EQ(std::distance(MBB.begin(), End), 1);
  const MachineInstr &MI = MBB.front();
  EXPECT_EQ(MI.getOpcode(), AMDGPU::SI_SPILL_S512_SAVE_OFFSET);
  EXPECT_EQ(MI.getOperand(0).getSubReg(), High);
  EXPECT_TRUE(MI.getOperand(0).isKill());
  EXPECT_EQ(MI.getOperand(2).getImm(), 32);
  ASSERT_TRUE(MI.hasOneMemOperand());
  EXPECT_EQ(MI.memoperands()[0]->getOffset(), 32);
  EXPECT_EQ(MI.memoperands()[0]->getSize(), LocationSize::precise(32));

  int StoreFI;
  TypeSize Size = TypeSize::getZero();
  StackOffset Offset;
  EXPECT_EQ(TII.isStoreToStackSlot(MI, StoreFI, Size, Offset), Reg);
  EXPECT_EQ(StoreFI, FI);
  EXPECT_EQ(Size, TypeSize::getFixed(32));
  EXPECT_EQ(Offset, StackOffset::getFixed(32));
}
} // namespace
