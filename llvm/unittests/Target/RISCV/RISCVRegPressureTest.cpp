//===- RISCVRegPressureTest.cpp - RISCVRegPressure unit tests -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RISCVRegPressure.h"
#include "RISCVSubtarget.h"
#include "RISCVTargetMachine.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetOptions.h"

#include "gtest/gtest.h"

#include <memory>
#include <string>

using namespace llvm;

namespace {

class RISCVRegPressureTest : public testing::Test {
protected:
  std::unique_ptr<RISCVTargetMachine> TM;
  std::unique_ptr<LLVMContext> Ctx;
  std::unique_ptr<Module> M;
  std::unique_ptr<MachineModuleInfo> MMI;
  std::unique_ptr<RISCVSubtarget> ST;
  std::unique_ptr<MachineFunction> MF;
  RISCVRegFileInfo RFI;

  static void SetUpTestSuite() {
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVTargetMC();
  }

  void initMF(StringRef Features = "+v") {
    MF.reset();
    ST.reset();
    MMI.reset();
    M.reset();
    Ctx.reset();
    TM.reset();
    std::string Error;
    Triple TT("riscv64-unknown-linux-gnu");
    const Target *TheTarget = TargetRegistry::lookupTarget(TT, Error);
    ASSERT_NE(TheTarget, nullptr) << Error;

    TargetOptions Options;
    TM.reset(static_cast<RISCVTargetMachine *>(TheTarget->createTargetMachine(
        TT, "generic", Features, Options, std::nullopt, std::nullopt,
        CodeGenOptLevel::Default)));
    ASSERT_NE(TM, nullptr);

    Ctx = std::make_unique<LLVMContext>();
    M = std::make_unique<Module>("Module", *Ctx);
    M->setDataLayout(TT.computeDataLayout());
    auto *FType = FunctionType::get(Type::getVoidTy(*Ctx), false);
    auto *F = Function::Create(FType, GlobalValue::ExternalLinkage, "Test", *M);
    MMI = std::make_unique<MachineModuleInfo>(TM.get());

    ST = std::make_unique<RISCVSubtarget>(
        TM->getTargetTriple(), TM->getTargetCPU(), TM->getTargetCPU(),
        TM->getTargetFeatureString(), "lp64", 0, 0, *TM);
    MF = std::make_unique<MachineFunction>(*F, *TM, *ST, MMI->getContext(), 42);
    MF->getRegInfo().freezeReservedRegs();
    RFI.init(*MF);
  }

  void addPhysReg(RISCVLiveRegSet &Live, MCRegister PhysReg) const {
    const TargetRegisterInfo *TRI = MF->getRegInfo().getTargetRegisterInfo();
    for (MCRegUnit Unit : TRI->regunits(PhysReg)) {
      auto [Kind, Idx] = RFI.getUnitInfo(Unit);
      if (Kind != RISCVRegPressure::TOTAL_KINDS)
        Live.PhysMasks[Kind] |= (RegUnitBitmask(1) << Idx);
    }
  }

  Register addVirtReg(RISCVLiveRegSet &Live, const TargetRegisterClass *RC,
                      LaneBitmask Mask = LaneBitmask::getAll()) const {
    MachineRegisterInfo &MRI = MF->getRegInfo();
    Register Reg = MRI.createVirtualRegister(RC);
    Live.VirtRegs[Reg] = Mask & MRI.getMaxLaneMaskForVReg(Reg);
    return Reg;
  }
};

TEST_F(RISCVRegPressureTest, RegFileInfoAndReservedRegs) {
  initMF("+v");
  ASSERT_TRUE(RFI.isInitialized());

  EXPECT_EQ(RFI.getAllocatableLimit(RISCVRegPressure::VR), 32u);
  EXPECT_EQ(RFI.getAllocatableLimit(RISCVRegPressure::MR), 8u);
  unsigned BaseGPRLimit = RFI.getAllocatableLimit(RISCVRegPressure::GPR);
  EXPECT_GT(BaseGPRLimit, 0u);
  EXPECT_LE(BaseGPRLimit, 28u);

  // VMV0 is a singleton pinned to V0 (bit 0).
  const RISCVRegClassAllocInfo &VMV0Info = RFI.getRCInfo(&RISCV::VMV0RegClass);
  EXPECT_EQ(VMV0Info.Kind, RISCVRegPressure::VR);
  EXPECT_EQ(VMV0Info.NumValidRegs, 1u);
  EXPECT_EQ(VMV0Info.SingletonIdx, 0u);
  EXPECT_FALSE(VMV0Info.IsTuple);

  // VRM4NoV0 is a 4-aligned tuple excluding V0.
  const RISCVRegClassAllocInfo &VRM4NoV0Info =
      RFI.getRCInfo(&RISCV::VRM4NoV0RegClass);
  EXPECT_EQ(VRM4NoV0Info.Kind, RISCVRegPressure::VR);
  EXPECT_EQ(VRM4NoV0Info.NumValidRegs, 7u);
  EXPECT_EQ(VRM4NoV0Info.ValidStartMask, 0x11111110u);
  EXPECT_TRUE(VRM4NoV0Info.IsTuple);

  // Reserving x18 removes bit 18 from GPR allocatable mask and GPRPair starts.
  initMF("+v,+reserve-x18");
  EXPECT_EQ(RFI.getAllocatableLimit(RISCVRegPressure::GPR), BaseGPRLimit - 1);
  EXPECT_EQ(RFI.getAllocatableMask(RISCVRegPressure::GPR) & (1u << 18), 0u);
  const RISCVRegClassAllocInfo &GPRPairInfo =
      RFI.getRCInfo(&RISCV::GPRPairRegClass);
  EXPECT_EQ(GPRPairInfo.ValidStartMask & (1u << 18), 0u);
}

TEST_F(RISCVRegPressureTest, PartialSubregTuplePressure) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();

  Register V = MRI.createVirtualRegister(&RISCV::VRM4RegClass);
  LaneBitmask Lane0 = TRI->getSubRegIndexLaneMask(RISCV::sub_vrm1_0);
  LaneBitmask Lane2 = TRI->getSubRegIndexLaneMask(RISCV::sub_vrm1_2);

  RISCVRegPressure RP;
  RP.inc(V, LaneBitmask::getNone(), Lane0, MRI, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 1u);
  EXPECT_EQ(RP.getTuplesWeight(RISCVRegPressure::VR), 4u);

  RP.inc(V, Lane0, Lane0 | Lane2, MRI, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 2u);
  EXPECT_EQ(RP.getTuplesWeight(RISCVRegPressure::VR), 4u);

  RP.inc(V, Lane0 | Lane2, LaneBitmask::getNone(), MRI, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 0u);
  EXPECT_EQ(RP.getTuplesWeight(RISCVRegPressure::VR), 0u);
}

TEST_F(RISCVRegPressureTest, FixedRegisterConflicts) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();

  // Two live VMV0 virtual registers conflict on $v0.
  {
    RISCVLiveRegSet Live;
    addVirtReg(Live, &RISCV::VMV0RegClass);
    addVirtReg(Live, &RISCV::VMV0RegClass);
    RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
    EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 2u);
    EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::VR), 1u);
    EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::VR), 1u);
    EXPECT_TRUE(RP.hasFixedConflict());
  }

  // Physical $v0 + virtual VMV0 conflict on $v0.
  {
    RISCVLiveRegSet Live;
    addPhysReg(Live, RISCV::V0);
    addVirtReg(Live, &RISCV::VMV0RegClass);
    RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
    EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 2u);
    EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::VR), 1u);
    EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::VR), 1u);
  }

  // Physical $x1 + virtual GPRX1 conflict on $x1.
  {
    RISCVLiveRegSet Live;
    addPhysReg(Live, RISCV::X1);
    addVirtReg(Live, &RISCV::GPRX1RegClass);
    RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
    EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::GPR), 1u);
    EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::GPR), 1u);
  }

  // Physical $m0 + virtual MR0 conflict on $m0.
  {
    RISCVLiveRegSet Live;
    addPhysReg(Live, RISCV::M0);
    addVirtReg(Live, &RISCV::MR0RegClass);
    RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
    EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::MR), 1u);
    EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::MR), 1u);
  }
}

TEST_F(RISCVRegPressureTest, CombinationalDeficitVRM8NoV0) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();

  // 4 x VRM8NoV0 uses 32 raw VR units (<= 32), but only 3 aligned non-V0 slots
  // (V8, V16, V24) exist, yielding ADEF = 8.
  RISCVLiveRegSet Live;
  for (unsigned I = 0; I < 4; ++I)
    addVirtReg(Live, &RISCV::VRM8NoV0RegClass);

  RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 32u);
  EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::VR), 0u);
  EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::VR), 8u);

  // Disabling combinational checking reports 0 deficit when raw count <= 32.
  RISCVRegPressure RPNoComb =
      getRISCVRegPressure(MRI, Live, RFI, /*CheckCombinational=*/false);
  EXPECT_EQ(RPNoComb.getAllocDeficit(RISCVRegPressure::VR), 0u);
}

TEST_F(RISCVRegPressureTest, CombinationalFragmentationVRM4AndVRN4) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();

  // 7 x VRM4NoV0 + 1 x VRN4M1NoV0 = 32 raw VRs (<= 32), but 7 aligned non-V0
  // blocks consume V4..V31, leaving only V1..V3 (3 contiguous regs) for VRN4M1.
  RISCVLiveRegSet Live;
  Register LastVRM4;
  for (unsigned I = 0; I < 7; ++I)
    LastVRM4 = addVirtReg(Live, &RISCV::VRM4NoV0RegClass);
  addVirtReg(Live, &RISCV::VRN4M1NoV0RegClass);

  RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 32u);
  EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::VR), 0u);
  EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::VR), 4u);

  // Dropping one VRM4NoV0 makes the set combinatorially allocatable.
  Live.VirtRegs.erase(LastVRM4);
  RISCVRegPressure RPFeasible = getRISCVRegPressure(MRI, Live, RFI);
  EXPECT_EQ(RPFeasible.getNumRegs(RISCVRegPressure::VR), 28u);
  EXPECT_EQ(RPFeasible.getAllocDeficit(RISCVRegPressure::VR), 0u);
}

TEST_F(RISCVRegPressureTest, PartialVRM4AlignmentDeficit) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();
  const TargetRegisterInfo *TRI = MRI.getTargetRegisterInfo();
  LaneBitmask Lane0 = TRI->getSubRegIndexLaneMask(RISCV::sub_vrm1_0);

  // 9 partially-live VRM4 values (each occupying only sub_vrm1_0) consume only
  // 9 raw VR units, but VRM4 has only 8 valid 4-aligned starts -> ADEF = 1.
  RISCVLiveRegSet Live;
  for (unsigned I = 0; I < 9; ++I)
    addVirtReg(Live, &RISCV::VRM4RegClass, Lane0);

  RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
  EXPECT_EQ(RP.getNumRegs(RISCVRegPressure::VR), 9u);
  EXPECT_EQ(RP.getTuplesWeight(RISCVRegPressure::VR), 36u);
  EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::VR), 0u);
  EXPECT_EQ(RP.getAllocDeficit(RISCVRegPressure::VR), 1u);
}

TEST_F(RISCVRegPressureTest, GPRPairAlignmentDeficit) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();

  // Fill every valid GPRPair slot plus one extra GPRPair while keeping raw
  // GPR units within the allocatable limit if odd unpaired GPRs exist (e.g.
  // x1/x5/x7/x9...).
  const RISCVRegClassAllocInfo &PairInfo =
      RFI.getRCInfo(&RISCV::GPRPairNoX0RegClass);
  ASSERT_GT(PairInfo.NumValidRegs, 0u);

  RISCVLiveRegSet Live;
  for (unsigned I = 0; I <= PairInfo.NumValidRegs; ++I)
    addVirtReg(Live, &RISCV::GPRPairNoX0RegClass);

  RISCVRegPressure RP = getRISCVRegPressure(MRI, Live, RFI);
  EXPECT_EQ(RP.getFixedConflicts(RISCVRegPressure::GPR), 0u);
  EXPECT_GE(RP.getAllocDeficit(RISCVRegPressure::GPR), 2u);
}

TEST_F(RISCVRegPressureTest, OverlayZeroCopyEvaluation) {
  initMF("+v");
  MachineRegisterInfo &MRI = MF->getRegInfo();

  RISCVLiveRegSet BaseLive;
  Register M1 = addVirtReg(BaseLive, &RISCV::VMV0RegClass);
  Register M2 = MRI.createVirtualRegister(&RISCV::VMV0RegClass);

  RISCVRegPressure BaseRP = getRISCVRegPressure(MRI, BaseLive, RFI);
  EXPECT_EQ(BaseRP.getFixedConflicts(RISCVRegPressure::VR), 0u);

  // Add a second VMV0 via VirtOverlay without mutating BaseLive.
  VirtRegOverlayMap Overlay;
  Overlay[M2] = MRI.getMaxLaneMaskForVReg(M2);
  RISCVRegPressure SpecRP = BaseRP;
  SpecRP.inc(M2, LaneBitmask::getNone(), Overlay[M2], MRI, RFI);
  RFI.evaluateAllocatability(BaseLive, MRI, SpecRP, 1u << RISCVRegPressure::VR,
                             /*CheckCombinational=*/true, &Overlay);
  EXPECT_EQ(SpecRP.getFixedConflicts(RISCVRegPressure::VR), 1u);
  EXPECT_EQ(SpecRP.getAllocDeficit(RISCVRegPressure::VR), 1u);
  EXPECT_EQ(BaseLive.VirtRegs.size(), 1u);

  // Kill M1 in Overlay while adding M2: conflict resolves to 0.
  Overlay[M1] = LaneBitmask::getNone();
  RISCVRegPressure ResolvedRP = BaseRP;
  RFI.evaluateAllocatability(BaseLive, MRI, ResolvedRP,
                             1u << RISCVRegPressure::VR,
                             /*CheckCombinational=*/true, &Overlay);
  EXPECT_EQ(ResolvedRP.getFixedConflicts(RISCVRegPressure::VR), 0u);
  EXPECT_EQ(ResolvedRP.getAllocDeficit(RISCVRegPressure::VR), 0u);

  // Override physical $v0 via PhysOverride against BaseLive's M1.
  std::array<RegUnitBitmask, RISCVRegPressure::TOTAL_KINDS> PhysOverride = {};
  PhysOverride[RISCVRegPressure::VR] = 1u;
  RISCVRegPressure PhysRP = BaseRP;
  PhysRP.incPhysUnit(RISCVRegPressure::VR, 1);
  RFI.evaluateAllocatability(BaseLive, MRI, PhysRP, 1u << RISCVRegPressure::VR,
                             /*CheckCombinational=*/true, nullptr,
                             &PhysOverride);
  EXPECT_EQ(PhysRP.getFixedConflicts(RISCVRegPressure::VR), 1u);
  EXPECT_EQ(BaseLive.PhysMasks[RISCVRegPressure::VR], 0u);
}

TEST_F(RISCVRegPressureTest, PrintAndMaxPerRegFile) {
  initMF("+v");
  RISCVRegPressure A, B;
  A.incPhysUnit(RISCVRegPressure::VR, 4);
  A.setFixedConflicts(RISCVRegPressure::VR, 1);
  B.incPhysUnit(RISCVRegPressure::GPR, 3);
  B.setAllocDeficit(RISCVRegPressure::GPR, 2);

  RISCVRegPressure M = maxPerRegFile(A, B);
  EXPECT_EQ(M.getNumRegs(RISCVRegPressure::VR), 4u);
  EXPECT_EQ(M.getNumRegs(RISCVRegPressure::GPR), 3u);
  EXPECT_EQ(M.getFixedConflicts(RISCVRegPressure::VR), 1u);
  EXPECT_EQ(M.getAllocDeficit(RISCVRegPressure::GPR), 2u);

  std::string Out;
  raw_string_ostream OS(Out);
  OS << print(M, &RFI);
  EXPECT_NE(Out.find("VRs: 4/32"), std::string::npos);
  EXPECT_NE(Out.find("FixedConflict:"), std::string::npos);
  EXPECT_NE(Out.find("AllocDeficit:"), std::string::npos);
}

} // end anonymous namespace
