//===- RISCVInstrInfoTest.cpp - RISCVInstrInfo unit tests -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RISCVInstrInfo.h"
#include "RISCVSubtarget.h"
#include "RISCVTargetMachine.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterClassInfo.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"

#include "gtest/gtest.h"

#include <memory>

using namespace llvm;

namespace {

class RISCVInstrInfoTest : public testing::TestWithParam<const char *> {
protected:
  std::unique_ptr<RISCVTargetMachine> TM;
  std::unique_ptr<LLVMContext> Ctx;
  std::unique_ptr<RISCVSubtarget> ST;
  std::unique_ptr<MachineModuleInfo> MMI;
  std::unique_ptr<MachineFunction> MF;
  std::unique_ptr<Module> M;

  static void SetUpTestSuite() {
    LLVMInitializeRISCVTargetInfo();
    LLVMInitializeRISCVTarget();
    LLVMInitializeRISCVTargetMC();
  }

  RISCVInstrInfoTest(StringRef Features = "") {
    std::string Error;
    Triple TT(GetParam());
    const Target *TheTarget = TargetRegistry::lookupTarget(TT, Error);
    TargetOptions Options;

    TM.reset(static_cast<RISCVTargetMachine *>(TheTarget->createTargetMachine(
        TT, "generic", Features, Options, std::nullopt, std::nullopt,
        CodeGenOptLevel::Default)));

    Ctx = std::make_unique<LLVMContext>();
    M = std::make_unique<Module>("Module", *Ctx);
    M->setDataLayout(TT.computeDataLayout());
    auto *FType = FunctionType::get(Type::getVoidTy(*Ctx), false);
    auto *F = Function::Create(FType, GlobalValue::ExternalLinkage, "Test", *M);
    MMI = std::make_unique<MachineModuleInfo>(TM.get());

    ST = std::make_unique<RISCVSubtarget>(
        TM->getTargetTriple(), TM->getTargetCPU(), TM->getTargetCPU(),
        TM->getTargetFeatureString(),
        TM->getTargetTriple().isArch64Bit() ? "lp64" : "ilp32", 0, 0, *TM);

    MF = std::make_unique<MachineFunction>(*F, *TM, *ST, MMI->getContext(), 42);
  }
};

class RISCVXQCIInstrInfoTest : public RISCVInstrInfoTest {
protected:
  RISCVXQCIInstrInfoTest() : RISCVInstrInfoTest("+xqci") {}
};

class RISCVVectorInstrInfoTest : public RISCVInstrInfoTest {
protected:
  RISCVVectorInstrInfoTest() : RISCVInstrInfoTest("+v") {}
};

class RISCVSFBInstrInfoTest : public RISCVInstrInfoTest {
protected:
  RISCVSFBInstrInfoTest()
      : RISCVInstrInfoTest(
            "+short-forward-branch-ialu,+short-forward-branch-iload") {}
};

TEST_P(RISCVSFBInstrInfoTest, FoldPredicatedLoadSubregisters) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  MachineRegisterInfo &MRI = MF->getRegInfo();
  MachineBasicBlock *MBB = MF->CreateMachineBasicBlock();
  MF->push_back(MBB);
  int FI =
      MF->getFrameInfo().CreateSpillStackObject(ST->getXLen() / 8, Align(4));

  // Exercise both folding entry points, both select operands, and ties between
  // scalar registers and subregisters of a pair in either direction.
  for (bool FoldStack : {false, true}) {
    for (unsigned FoldOp : {1u, 2u}) {
      for (unsigned PairOperands : {0u, 1u, 2u, 3u}) {
        SCOPED_TRACE(testing::Message()
                     << FoldStack << '/' << FoldOp << '/' << PairOperands);
        auto MakeReg = [&](bool Pair) {
          return MRI.createVirtualRegister(Pair ? &RISCV::GPRPairNoX0RegClass
                                                : &RISCV::GPRRegClass);
        };
        Register Dest = MakeReg(PairOperands & 1);
        Register Preserved = MakeReg(PairOperands & 2);
        unsigned DestSub = PairOperands & 1 ? RISCV::sub_gpr_odd : 0;
        unsigned PreservedSub = PairOperands & 2 ? RISCV::sub_gpr_odd : 0;
        Register Loaded = MakeReg(false);
        MachineInstr *LoadMI =
            BuildMI(*MBB, MBB->end(), DebugLoc(), TII->get(RISCV::LW), Loaded)
                .addFrameIndex(FI)
                .addImm(0)
                .addMemOperand(MF->getMachineMemOperand(
                    MachinePointerInfo::getFixedStack(*MF, FI),
                    MachineMemOperand::MOLoad, 4, Align(4)));
        MachineInstrBuilder MI =
            BuildMI(*MBB, MBB->end(), DebugLoc(),
                    TII->get(RISCV::PseudoCCMOVGPR))
                .addReg(Dest,
                        RegState::Define | RegState::Dead | RegState::Undef,
                        DestSub);
        for (unsigned Op : {1u, 2u}) {
          if (Op == FoldOp)
            MI.addReg(Loaded);
          else
            MI.addReg(Preserved, RegState::Undef, PreservedSub);
        }
        MI.addImm(RISCV::BEQ).addReg(RISCV::X10).addReg(RISCV::X11);
        MachineInstr *CopyMI = nullptr;
        MachineInstr *Folded =
            FoldStack ? TII->foldMemoryOperand(*MI, {FoldOp}, FI, CopyMI)
                      : TII->foldMemoryOperand(*MI, {FoldOp}, *LoadMI, CopyMI);
        ASSERT_NE(Folded, nullptr);
        EXPECT_EQ(Folded->getOpcode(), FoldStack && ST->is64Bit()
                                           ? RISCV::PseudoCCLD
                                           : RISCV::PseudoCCLW);
        EXPECT_EQ(Folded->getOperand(0).getReg(), Dest);
        EXPECT_EQ(Folded->getOperand(0).getSubReg(), DestSub);
        EXPECT_TRUE(Folded->getOperand(0).isDead());
        EXPECT_TRUE(Folded->getOperand(0).isUndef());
        EXPECT_EQ(Folded->getOperand(1).getReg(), Preserved);
        EXPECT_EQ(Folded->getOperand(1).getSubReg(), PreservedSub);
        EXPECT_TRUE(Folded->getOperand(1).isUndef());
        EXPECT_EQ(Folded->findTiedOperandIdx(0), 1u);
        EXPECT_EQ(Folded->getOperand(4).getImm(),
                  FoldOp == 1 ? RISCV::BNE : RISCV::BEQ);
        EXPECT_EQ(MRI.getRegClass(Dest), PairOperands & 1
                                             ? &RISCV::GPRPairNoX0RegClass
                                             : &RISCV::GPRRegClass);
        EXPECT_EQ(MRI.getRegClass(Preserved), PairOperands & 2
                                                  ? &RISCV::GPRPairNoX0RegClass
                                                  : &RISCV::GPRRegClass);
      }
    }
  }
}

TEST_P(RISCVSFBInstrInfoTest, RejectIncompatiblePredicatedLoadOperands) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  MachineRegisterInfo &MRI = MF->getRegInfo();
  MachineBasicBlock *MBB = MF->CreateMachineBasicBlock();
  MF->push_back(MBB);
  int FI =
      MF->getFrameInfo().CreateSpillStackObject(ST->getXLen() / 8, Align(4));
  Register Scalar = MRI.createVirtualRegister(&RISCV::GPRRegClass);
  Register Pair = MRI.createVirtualRegister(&RISCV::GPRPairNoX0RegClass);
  auto Check = [&](Register Dest, unsigned DestSub, Register Preserved,
                   unsigned PreservedSub) {
    MachineInstr *MI =
        BuildMI(*MBB, MBB->end(), DebugLoc(), TII->get(RISCV::PseudoCCMOVGPR))
            .addReg(Dest, RegState::Define, DestSub)
            .addReg(Preserved, {}, PreservedSub)
            .addReg(Scalar)
            .addImm(RISCV::BEQ)
            .addReg(RISCV::X10)
            .addReg(RISCV::X11);
    MachineInstr *CopyMI = nullptr;
    EXPECT_EQ(TII->foldMemoryOperand(*MI, {2}, FI, CopyMI), nullptr);
  };
  // A whole pair cannot be used as the scalar destination or preserved value.
  Check(Pair, 0, Scalar, 0);
  Check(Scalar, 0, Pair, 0);
  // Distinct physical registers cannot satisfy a tie.
  Check(RISCV::X10, 0, RISCV::X11, 0);
  // A tie within a virtual register must refer to the same subregister.
  Check(Pair, RISCV::sub_gpr_even, Pair, RISCV::sub_gpr_odd);
}

TEST_P(RISCVInstrInfoTest, IsAddImmediate) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  DebugLoc DL;

  MachineInstr *MI1 = BuildMI(*MF, DL, TII->get(RISCV::ADDI), RISCV::X1)
                          .addReg(RISCV::X2)
                          .addImm(-128)
                          .getInstr();
  auto MI1Res = TII->isAddImmediate(*MI1, RISCV::X1);
  ASSERT_TRUE(MI1Res.has_value());
  EXPECT_EQ(MI1Res->Reg, RISCV::X2);
  EXPECT_EQ(MI1Res->Imm, -128);
  EXPECT_FALSE(TII->isAddImmediate(*MI1, RISCV::X2).has_value());

  MachineInstr *MI2 =
      BuildMI(*MF, DL, TII->get(RISCV::LUI), RISCV::X1).addImm(-128).getInstr();
  EXPECT_FALSE(TII->isAddImmediate(*MI2, RISCV::X1));

  // Check ADDIW isn't treated as isAddImmediate.
  if (ST->is64Bit()) {
    MachineInstr *MI3 = BuildMI(*MF, DL, TII->get(RISCV::ADDIW), RISCV::X1)
                            .addReg(RISCV::X2)
                            .addImm(-128)
                            .getInstr();
    EXPECT_FALSE(TII->isAddImmediate(*MI3, RISCV::X1));
  }
}

TEST_P(RISCVInstrInfoTest, IsCopyInstrImpl) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  DebugLoc DL;

  // ADDI.

  MachineInstr *MI1 = BuildMI(*MF, DL, TII->get(RISCV::ADDI), RISCV::X1)
                          .addReg(RISCV::X2)
                          .addImm(-128)
                          .getInstr();
  auto MI1Res = TII->isCopyInstrImpl(*MI1);
  EXPECT_FALSE(MI1Res.has_value());

  MachineInstr *MI2 = BuildMI(*MF, DL, TII->get(RISCV::ADDI), RISCV::X1)
                          .addReg(RISCV::X2)
                          .addImm(0)
                          .getInstr();
  auto MI2Res = TII->isCopyInstrImpl(*MI2);
  ASSERT_TRUE(MI2Res.has_value());
  EXPECT_EQ(MI2Res->Destination->getReg(), RISCV::X1);
  EXPECT_EQ(MI2Res->Source->getReg(), RISCV::X2);

  // Partial coverage of FSGNJ_* instructions.

  MachineInstr *MI3 = BuildMI(*MF, DL, TII->get(RISCV::FSGNJ_D), RISCV::F1_D)
                          .addReg(RISCV::F2_D)
                          .addReg(RISCV::F1_D)
                          .getInstr();
  auto MI3Res = TII->isCopyInstrImpl(*MI3);
  EXPECT_FALSE(MI3Res.has_value());

  MachineInstr *MI4 = BuildMI(*MF, DL, TII->get(RISCV::FSGNJ_D), RISCV::F1_D)
                          .addReg(RISCV::F2_D)
                          .addReg(RISCV::F2_D)
                          .getInstr();
  auto MI4Res = TII->isCopyInstrImpl(*MI4);
  ASSERT_TRUE(MI4Res.has_value());
  EXPECT_EQ(MI4Res->Destination->getReg(), RISCV::F1_D);
  EXPECT_EQ(MI4Res->Source->getReg(), RISCV::F2_D);

  // ADD/OR/XOR.
  for (unsigned Opc : {RISCV::ADD, RISCV::OR, RISCV::XOR}) {
    MachineInstr *MI5 = BuildMI(*MF, DL, TII->get(Opc), RISCV::X1)
                            .addReg(RISCV::X2)
                            .addReg(RISCV::X3)
                            .getInstr();
    auto MI5Res = TII->isCopyInstrImpl(*MI5);
    EXPECT_FALSE(MI5Res.has_value());

    MachineInstr *MI6 = BuildMI(*MF, DL, TII->get(Opc), RISCV::X1)
                            .addReg(RISCV::X0)
                            .addReg(RISCV::X2)
                            .getInstr();
    auto MI6Res = TII->isCopyInstrImpl(*MI6);
    ASSERT_TRUE(MI6Res.has_value());
    EXPECT_EQ(MI6Res->Destination->getReg(), RISCV::X1);
    EXPECT_EQ(MI6Res->Source->getReg(), RISCV::X2);

    MachineInstr *MI7 = BuildMI(*MF, DL, TII->get(Opc), RISCV::X1)
                            .addReg(RISCV::X2)
                            .addReg(RISCV::X0)
                            .getInstr();
    auto MI7Res = TII->isCopyInstrImpl(*MI7);
    ASSERT_TRUE(MI7Res.has_value());
    EXPECT_EQ(MI7Res->Destination->getReg(), RISCV::X1);
    EXPECT_EQ(MI7Res->Source->getReg(), RISCV::X2);
  }

  // SUB.
  MachineInstr *MI8 = BuildMI(*MF, DL, TII->get(RISCV::SUB), RISCV::X1)
                          .addReg(RISCV::X0)
                          .addReg(RISCV::X2)
                          .getInstr();
  auto MI8Res = TII->isCopyInstrImpl(*MI8);
  EXPECT_FALSE(MI8Res.has_value());

  MachineInstr *MI9 = BuildMI(*MF, DL, TII->get(RISCV::SUB), RISCV::X1)
                          .addReg(RISCV::X2)
                          .addReg(RISCV::X0)
                          .getInstr();
  auto MI9Res = TII->isCopyInstrImpl(*MI9);
  ASSERT_TRUE(MI9Res.has_value());
  EXPECT_EQ(MI9Res->Destination->getReg(), RISCV::X1);
  EXPECT_EQ(MI9Res->Source->getReg(), RISCV::X2);

  // SH1ADD(_UW), SH2ADD(_UW), SH3ADD(_UW).
  for (unsigned Opc : {RISCV::SH1ADD, RISCV::SH1ADD_UW, RISCV::SH2ADD,
                       RISCV::SH2ADD_UW, RISCV::SH3ADD, RISCV::SH3ADD_UW}) {
    MachineInstr *MI10 = BuildMI(*MF, DL, TII->get(Opc), RISCV::X1)
                             .addReg(RISCV::X2)
                             .addReg(RISCV::X3)
                             .getInstr();
    auto MI10Res = TII->isCopyInstrImpl(*MI10);
    EXPECT_FALSE(MI10Res.has_value());

    MachineInstr *MI11 = BuildMI(*MF, DL, TII->get(Opc), RISCV::X1)
                             .addReg(RISCV::X0)
                             .addReg(RISCV::X2)
                             .getInstr();
    auto MI11Res = TII->isCopyInstrImpl(*MI11);
    ASSERT_TRUE(MI11Res.has_value());
    EXPECT_EQ(MI11Res->Destination->getReg(), RISCV::X1);
    EXPECT_EQ(MI11Res->Source->getReg(), RISCV::X2);
  }
}

TEST_P(RISCVInstrInfoTest, GetMemOperandsWithOffsetWidth) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  DebugLoc DL;

  SmallVector<const MachineOperand *> BaseOps;
  LocationSize Width = LocationSize::precise(0);
  int64_t Offset;
  bool OffsetIsScalable;

  auto MMO = MF->getMachineMemOperand(MachinePointerInfo(),
                                      MachineMemOperand::MOLoad, 1, Align(1));
  MachineInstr *MI = BuildMI(*MF, DL, TII->get(RISCV::LB), RISCV::X1)
                         .addReg(RISCV::X2)
                         .addImm(-128)
                         .addMemOperand(MMO)
                         .getInstr();
  bool Res = TII->getMemOperandsWithOffsetWidth(*MI, BaseOps, Offset,
                                                OffsetIsScalable, Width);
  ASSERT_TRUE(Res);
  ASSERT_EQ(BaseOps.size(), 1u);
  ASSERT_TRUE(BaseOps.front()->isReg());
  EXPECT_EQ(BaseOps.front()->getReg(), RISCV::X2);
  EXPECT_EQ(Offset, -128);
  EXPECT_FALSE(OffsetIsScalable);
  EXPECT_EQ(Width, 1u);

  BaseOps.clear();
  MMO = MF->getMachineMemOperand(MachinePointerInfo(),
                                 MachineMemOperand::MOStore, 4, Align(4));
  MI = BuildMI(*MF, DL, TII->get(RISCV::FSW))
           .addReg(RISCV::F3_F)
           .addReg(RISCV::X3)
           .addImm(36)
           .addMemOperand(MMO);
  Res = TII->getMemOperandsWithOffsetWidth(*MI, BaseOps, Offset,
                                           OffsetIsScalable, Width);
  ASSERT_TRUE(Res);
  ASSERT_EQ(BaseOps.size(), 1u);
  ASSERT_TRUE(BaseOps.front()->isReg());
  EXPECT_EQ(BaseOps.front()->getReg(), RISCV::X3);
  EXPECT_EQ(Offset, 36);
  EXPECT_FALSE(OffsetIsScalable);
  EXPECT_EQ(Width, 4u);

  BaseOps.clear();
  MMO = MF->getMachineMemOperand(MachinePointerInfo(),
                                 MachineMemOperand::MOStore, 16, Align(16));
  MI = BuildMI(*MF, DL, TII->get(RISCV::PseudoVLE32_V_M1), RISCV::V8)
           .addReg(RISCV::X3)
           .addMemOperand(MMO);
  Res = TII->getMemOperandsWithOffsetWidth(*MI, BaseOps, Offset,
                                           OffsetIsScalable, Width);
  ASSERT_FALSE(Res); // Vector loads/stored are not handled for now.

  BaseOps.clear();
  MI = BuildMI(*MF, DL, TII->get(RISCV::ADDI), RISCV::X4)
           .addReg(RISCV::X5)
           .addImm(16);
  Res = TII->getMemOperandsWithOffsetWidth(*MI, BaseOps, Offset,
                                           OffsetIsScalable, Width);

  BaseOps.clear();
  MMO = MF->getMachineMemOperand(MachinePointerInfo(),
                                 MachineMemOperand::MOStore, 4, Align(4));
  MI = BuildMI(*MF, DL, TII->get(RISCV::SW))
           .addReg(RISCV::X3)
           .addFrameIndex(2)
           .addImm(4)
           .addMemOperand(MMO);
  Res = TII->getMemOperandsWithOffsetWidth(*MI, BaseOps, Offset,
                                           OffsetIsScalable, Width);
  ASSERT_TRUE(Res);
  ASSERT_EQ(BaseOps.size(), 1u);
  ASSERT_TRUE(BaseOps.front()->isFI());
  EXPECT_EQ(BaseOps.front()->getIndex(), 2);
  EXPECT_EQ(Offset, 4);
  EXPECT_FALSE(OffsetIsScalable);
  EXPECT_EQ(Width, 4u);
}

static void expectDIEPrintResult(const DIExpression *Expr, StringRef Expected) {
  std::string Output;
  raw_string_ostream OS(Output);
  Expr->print(OS);
  EXPECT_EQ(Output, Expected);
}

TEST_P(RISCVInstrInfoTest, DescribeLoadedValue) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  DebugLoc DL;

  MachineBasicBlock *MBB = MF->CreateMachineBasicBlock();
  MF->getProperties().setNoVRegs();

  // Register move.
  auto *MI1 = BuildMI(*MBB, MBB->begin(), DL, TII->get(RISCV::ADDI), RISCV::X1)
                  .addReg(RISCV::X2)
                  .addImm(0)
                  .getInstr();
  EXPECT_FALSE(TII->describeLoadedValue(*MI1, RISCV::X2).has_value());
  std::optional<ParamLoadedValue> MI1Res =
      TII->describeLoadedValue(*MI1, RISCV::X1);
  ASSERT_TRUE(MI1Res.has_value());
  ASSERT_TRUE(MI1Res->first.isReg());
  EXPECT_EQ(MI1Res->first.getReg(), RISCV::X2);
  expectDIEPrintResult(MI1Res->second, "!DIExpression()");

  // Load immediate.
  auto *MI2 = BuildMI(*MBB, MBB->begin(), DL, TII->get(RISCV::ADDI), RISCV::X3)
                  .addReg(RISCV::X0)
                  .addImm(111)
                  .getInstr();
  std::optional<ParamLoadedValue> MI2Res =
      TII->describeLoadedValue(*MI2, RISCV::X3);
  ASSERT_TRUE(MI2Res.has_value());
  ASSERT_TRUE(MI2Res->first.isReg());
  EXPECT_EQ(MI2Res->first.getReg(), RISCV::X0);
  // TODO: Could be a DW_OP_constu if this is recognised as a immediate load
  // rather than just an addi.
  expectDIEPrintResult(MI2Res->second, "!DIExpression(DW_OP_plus_uconst, 111)");

  // Add immediate.
  auto *MI3 = BuildMI(*MBB, MBB->begin(), DL, TII->get(RISCV::ADDI), RISCV::X2)
                  .addReg(RISCV::X3)
                  .addImm(222)
                  .getInstr();
  std::optional<ParamLoadedValue> MI3Res =
      TII->describeLoadedValue(*MI3, RISCV::X2);
  ASSERT_TRUE(MI3Res.has_value());
  ASSERT_TRUE(MI3Res->first.isReg());
  EXPECT_EQ(MI3Res->first.getReg(), RISCV::X3);
  expectDIEPrintResult(MI3Res->second, "!DIExpression(DW_OP_plus_uconst, 222)");

  // Load value from memory.
  // It would be better (more reflective of real-world describeLoadedValue
  // usage) to test using MachinePointerInfo::getFixedStack, but
  // unfortunately it would be overly fiddly to make this work.
  auto MMO = MF->getMachineMemOperand(MachinePointerInfo::getConstantPool(*MF),
                                      MachineMemOperand::MOLoad, 1, Align(1));
  auto *MI4 = BuildMI(*MBB, MBB->begin(), DL, TII->get(RISCV::LB), RISCV::X1)
                  .addReg(RISCV::X2)
                  .addImm(-128)
                  .addMemOperand(MMO)
                  .getInstr();
  std::optional<ParamLoadedValue> MI4Res =
      TII->describeLoadedValue(*MI4, RISCV::X1);
  ASSERT_TRUE(MI4Res.has_value());
  ASSERT_TRUE(MI4Res->first.isReg());
  EXPECT_EQ(MI4Res->first.getReg(), RISCV::X2);
  expectDIEPrintResult(
      MI4Res->second,
      "!DIExpression(DW_OP_constu, 128, DW_OP_minus, DW_OP_deref_size, 1)");

  MF->deleteMachineBasicBlock(MBB);
}

TEST_P(RISCVInstrInfoTest, GetDestEEW) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VADD_VV), 3), 3u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VWADD_VV), 3), 4u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VLE32_V), 5), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VLSE32_V), 5), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VREDSUM_VS), 4), 4u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VWREDSUM_VS), 4), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VFWREDOSUM_VS), 5), 6u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VFCVT_RTZ_XU_F_V), 4), 4u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VFWCVT_RTZ_XU_F_V), 4), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VSLL_VI), 4), 4u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VWSLL_VI), 4), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VMSEQ_VV), 4), 0u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VMAND_MM), 0), 0u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::VIOTA_M), 3), 3u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::SF_VQMACCU_2x8x2), 3), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::SF_VFWMACC_4x4x4), 4), 5u);
  EXPECT_EQ(RISCV::getDestLog2EEW(TII->get(RISCV::TH_VMAQA_VV), 5), 5u);
}

TEST_P(RISCVInstrInfoTest, ZvbdotaFPProperties) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();

  auto CheckProperties = [&](unsigned Opcode, bool UsesFRM) {
    const MCInstrDesc &Desc = TII->get(Opcode);
    EXPECT_TRUE(Desc.mayRaiseFPException());
    EXPECT_EQ(Desc.hasImplicitUseOfPhysReg(RISCV::FRM), UsesFRM);
    EXPECT_TRUE(Desc.hasImplicitUseOfPhysReg(RISCV::VL));
    EXPECT_TRUE(Desc.hasImplicitUseOfPhysReg(RISCV::VTYPE));
  };

  CheckProperties(RISCV::VFWBDOTA_VV, false);
  CheckProperties(RISCV::VFQWBDOTA_VV, false);
  CheckProperties(RISCV::VFQWBDOTA_ALT_VV, false);
  CheckProperties(RISCV::VFBDOTA_VV, true);
}

TEST_P(RISCVVectorInstrInfoTest, VMV0PressureSetLimit) {
  const RISCVRegisterInfo *TRI = ST->getRegisterInfo();
  constexpr int VMV0 = RISCV::RegisterPressureSets::VMV0;
  EXPECT_EQ(TRI->getRegPressureSetLimit(*MF, VMV0), 1u);

  MF->getRegInfo().freezeReservedRegs();
  RegisterClassInfo RCI;
  RCI.runOnMachineFunction(*MF);
  EXPECT_EQ(RCI.getRegPressureSetLimit(VMV0), 1u);

  auto HasVMV0 = [](const int *PSets) {
    for (; *PSets != -1; ++PSets)
      if (*PSets == VMV0)
        return true;
    return false;
  };

  // Tuple classes starting at V0 must not contribute to mask pressure.
  for (const TargetRegisterClass &RC : TRI->regclasses())
    EXPECT_EQ(HasVMV0(TRI->getRegClassPressureSets(&RC)),
              &RC == &RISCV::VMV0RegClass)
        << TRI->getRegClassName(&RC);
  for (MCRegUnit Unit : TRI->regunits())
    EXPECT_EQ(HasVMV0(TRI->getRegUnitPressureSets(Unit)),
              TRI->hasRegUnit(RISCV::V0, Unit))
        << static_cast<unsigned>(Unit);
}

TEST_P(RISCVXQCIInstrInfoTest, XQCIEInstSize) {
  const RISCVInstrInfo *TII = ST->getInstrInfo();
  MachineBasicBlock *MBB = MF->CreateMachineBasicBlock();
  MF->push_back(MBB);

  auto MakeLoad = [&](unsigned Opcode) {
    MachineMemOperand *MMO = MF->getMachineMemOperand(
        MachinePointerInfo(), MachineMemOperand::MOLoad, 4, Align(4));
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode), RISCV::X0)
        .addReg(RISCV::X14)
        .addImm(0)
        .addMemOperand(MMO)
        .getInstr();
  };

  auto MakeStore = [&](unsigned Opcode) {
    MachineMemOperand *MMO = MF->getMachineMemOperand(
        MachinePointerInfo(), MachineMemOperand::MOStore, 4, Align(4));
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode))
        .addReg(RISCV::X0)
        .addReg(RISCV::X14)
        .addImm(0)
        .addMemOperand(MMO)
        .getInstr();
  };

  auto MakeEAI = [&](unsigned Opcode) {
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode), RISCV::X31)
        .addReg(RISCV::X31)
        .addImm(100)
        .getInstr();
  };

  auto MakeEI = [&](unsigned Opcode) {
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode), RISCV::X31)
        .addReg(RISCV::X30)
        .addImm(1)
        .getInstr();
  };

  auto MakeBranch = [&](unsigned Opcode) {
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode))
        .addReg(RISCV::X14)
        .addImm(1)
        .addImm(2)
        .getInstr();
  };

  auto MakeJump = [&](unsigned Opcode) {
    return BuildMI(MBB, DebugLoc(), TII->get(Opcode)).addImm(4096).getInstr();
  };

  auto CheckSize = [&](MachineInstr *MI) {
    EXPECT_EQ(4u, TII->getInstSizeInBytes(*MI));
  };

  CheckSize(MakeLoad(RISCV::QC_E_LW));
  CheckSize(MakeLoad(RISCV::QC_E_LB));
  CheckSize(MakeLoad(RISCV::QC_E_LH));
  CheckSize(MakeLoad(RISCV::QC_E_LBU));
  CheckSize(MakeLoad(RISCV::QC_E_LHU));
  CheckSize(MakeStore(RISCV::QC_E_SW));
  CheckSize(MakeStore(RISCV::QC_E_SB));
  CheckSize(MakeStore(RISCV::QC_E_SH));
  CheckSize(MakeJump(RISCV::QC_E_JAL));
  CheckSize(MakeJump(RISCV::QC_E_J));
  CheckSize(BuildMI(MBB, DebugLoc(), TII->get(RISCV::QC_E_LI), RISCV::X31)
                .addImm(123)
                .getInstr());
  CheckSize(MakeEI(RISCV::QC_E_ADDI));
  CheckSize(MakeEI(RISCV::QC_E_ANDI));
  CheckSize(MakeEI(RISCV::QC_E_ORI));
  CheckSize(MakeEI(RISCV::QC_E_XORI));
  CheckSize(MakeEAI(RISCV::QC_E_ADDAI));
  CheckSize(MakeEAI(RISCV::QC_E_ANDAI));
  CheckSize(MakeEAI(RISCV::QC_E_ORAI));
  CheckSize(MakeEAI(RISCV::QC_E_XORAI));
  CheckSize(MakeBranch(RISCV::QC_E_BEQI));
  CheckSize(MakeBranch(RISCV::QC_E_BNEI));
  CheckSize(MakeBranch(RISCV::QC_E_BLTI));
  CheckSize(MakeBranch(RISCV::QC_E_BGEUI));
  CheckSize(MakeBranch(RISCV::QC_E_BLTUI));
  CheckSize(MakeBranch(RISCV::QC_E_BGEI));
}

} // namespace

INSTANTIATE_TEST_SUITE_P(RV32And64, RISCVInstrInfoTest,
                         testing::Values("riscv32", "riscv64"));
INSTANTIATE_TEST_SUITE_P(RV32, RISCVXQCIInstrInfoTest,
                         testing::Values("riscv32"));
INSTANTIATE_TEST_SUITE_P(RV32And64, RISCVVectorInstrInfoTest,
                         testing::Values("riscv32", "riscv64"));
INSTANTIATE_TEST_SUITE_P(RV32And64, RISCVSFBInstrInfoTest,
                         testing::Values("riscv32", "riscv64"));
