//===- InlineAsmBrBranchTest.cpp - Branch hooks on an asm goto's block ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exceptions
//
//===----------------------------------------------------------------------===//
//
// An INLINEASM_BR is a terminator and a branch, so a target's branch hooks see
// it at the end of its block. analyzeBranch() has to call that block
// unanalyzable, since no condition or pair of destinations describes the asm,
// and it can't change the asm even when it may change the block: passes that
// rewrite branches trust it to say which instructions they can replace. A
// removeBranch() that erases every branch at the end of a block would erase
// the asm too. Callers only remove the branches of a block that
// analyzeBranch() understands, but no target should erase the asm: it isn't a
// branch that insertBranch() can put back. The tests build the block by hand
// on each target, since no lit test reaches every target's hooks with an asm
// in the block.
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

/// Builds a block that ends in an INLINEASM_BR for the target that the
/// parameter's triple selects. A test whose target isn't built is skipped.
class InlineAsmBrBranchTest : public testing::TestWithParam<const char *> {
protected:
  LLVMContext Context;
  std::unique_ptr<TargetMachine> TM;
  std::unique_ptr<Module> M;
  std::unique_ptr<MachineModuleInfo> MMI;
  const TargetInstrInfo *TII = nullptr;
  MachineBasicBlock *AsmBB = nullptr;
  MachineBasicBlock *DefaultDest = nullptr;

  static void SetUpTestSuite() {
    InitializeAllTargetInfos();
    InitializeAllTargets();
    InitializeAllTargetMCs();
  }

  void SetUp() override {
    Triple TT(GetParam());
    std::string Error;
    const Target *T = TargetRegistry::lookupTarget(TT, Error);
    if (!T)
      GTEST_SKIP() << Error;

    TM.reset(T->createTargetMachine(TT, "", "", TargetOptions(), std::nullopt));
    ASSERT_TRUE(TM);

    M = std::make_unique<Module>("m", Context);
    M->setTargetTriple(TT);
    M->setDataLayout(TM->createDataLayout());
    Function *F =
        Function::Create(FunctionType::get(Type::getVoidTy(Context), false),
                         GlobalValue::ExternalLinkage, "f", *M);
    ReturnInst::Create(Context, BasicBlock::Create(Context, "entry", F));

    MMI = std::make_unique<MachineModuleInfo>(TM.get());
    MachineFunction &MF = MMI->getOrCreateMachineFunction(*F);
    TII = MF.getSubtarget().getInstrInfo();

    // The asm's block, its default destination, and its indirect target.
    AsmBB = MF.CreateMachineBasicBlock();
    DefaultDest = MF.CreateMachineBasicBlock();
    MachineBasicBlock *IndirectDest = MF.CreateMachineBasicBlock();
    MF.push_back(AsmBB);
    MF.push_back(IndirectDest);
    MF.push_back(DefaultDest);

    BuildMI(*AsmBB, AsmBB->end(), DebugLoc(),
            TII->get(TargetOpcode::INLINEASM_BR))
        .addExternalSymbol("")
        .addImm(InlineAsm::Extra_HasSideEffects)
        .addImm(InlineAsm::Flag(InlineAsm::Kind::Imm, 1))
        .addMBB(IndirectDest);
    IndirectDest->setIsInlineAsmBrIndirectTarget();
    IndirectDest->setMachineBlockAddressTaken();
    AsmBB->addSuccessor(IndirectDest);
    AsmBB->addSuccessor(DefaultDest);
  }

  /// Checks that analyzeBranch() calls AsmBB unanalyzable whether or not it
  /// may change the block, and that the block still holds \p Size
  /// instructions, starting with the asm.
  void expectUnanalyzable(unsigned Size) {
    for (bool AllowModify : {false, true}) {
      MachineBasicBlock *TBB = nullptr, *FBB = nullptr;
      SmallVector<MachineOperand, 4> Cond;
      EXPECT_TRUE(TII->analyzeBranch(*AsmBB, TBB, FBB, Cond, AllowModify))
          << "AllowModify=" << AllowModify;
      ASSERT_EQ(AsmBB->size(), Size) << "AllowModify=" << AllowModify;
      EXPECT_EQ(AsmBB->front().getOpcode(), TargetOpcode::INLINEASM_BR);
    }
  }
};

// The default destination isn't the layout successor, so a branch to it
// follows the asm, and analyzeBranch() has to keep it.
TEST_P(InlineAsmBrBranchTest, AnalyzeBranchKeepsTheBranchAfterTheAsm) {
  if (!TII->insertBranch(*AsmBB, DefaultDest, nullptr, {}, DebugLoc()))
    GTEST_SKIP() << "the target has no unconditional branch";

  expectUnanalyzable(2);
}

// The default destination is the layout successor, so analyzeBranch() may
// remove the branch to it when it's allowed to change the block, as X86's
// does, but it still can't describe the asm or remove it.
TEST_P(InlineAsmBrBranchTest,
       AnalyzeBranchMayRemoveABranchToTheLayoutSuccessor) {
  DefaultDest->moveAfter(AsmBB);
  if (!TII->insertBranch(*AsmBB, DefaultDest, nullptr, {}, DebugLoc()))
    GTEST_SKIP() << "the target has no unconditional branch";

  MachineBasicBlock *TBB = nullptr, *FBB = nullptr;
  SmallVector<MachineOperand, 4> Cond;
  EXPECT_TRUE(
      TII->analyzeBranch(*AsmBB, TBB, FBB, Cond, /*AllowModify=*/false));
  EXPECT_EQ(AsmBB->size(), 2u);
  EXPECT_TRUE(TII->analyzeBranch(*AsmBB, TBB, FBB, Cond, /*AllowModify=*/true));
  ASSERT_FALSE(AsmBB->empty());
  EXPECT_LE(AsmBB->size(), 2u);
  EXPECT_EQ(AsmBB->front().getOpcode(), TargetOpcode::INLINEASM_BR);
}

// Nothing follows the asm, so there's nothing for analyzeBranch() to remove.
TEST_P(InlineAsmBrBranchTest, AnalyzeBranchLeavesAnAsmThatEndsTheBlock) {
  expectUnanalyzable(1);
}

// The default destination isn't the layout successor, so a branch to it
// follows the asm. removeBranch() removes only that branch.
TEST_P(InlineAsmBrBranchTest, RemovesOnlyTheBranchAfterTheAsm) {
  if (!TII->insertBranch(*AsmBB, DefaultDest, nullptr, {}, DebugLoc()))
    GTEST_SKIP() << "the target has no unconditional branch";

  EXPECT_EQ(TII->removeBranch(*AsmBB), 1u);
  ASSERT_EQ(AsmBB->size(), 1u);
  EXPECT_EQ(AsmBB->back().getOpcode(), TargetOpcode::INLINEASM_BR);
}

// Nothing follows the asm, so there's no branch to remove.
TEST_P(InlineAsmBrBranchTest, LeavesAnAsmThatEndsTheBlock) {
  EXPECT_EQ(TII->removeBranch(*AsmBB), 0u);
  ASSERT_EQ(AsmBB->size(), 1u);
  EXPECT_EQ(AsmBB->back().getOpcode(), TargetOpcode::INLINEASM_BR);
}

// One triple for each target that implements analyzeBranch() or
// removeBranch(), with a second one where a subtarget has branches of its own.
INSTANTIATE_TEST_SUITE_P(
    AllTargets, InlineAsmBrBranchTest,
    testing::Values(
        "aarch64-linux-gnu", "amdgcn-amd-amdhsa", "r600-unknown-unknown",
        "arc-unknown-unknown", "armv7-linux-gnueabihf",
        "thumbv7-linux-gnueabihf", "thumbv6m-none-eabi", "avr-unknown-unknown",
        "bpfel-unknown-unknown", "csky-unknown-linux-gnu",
        "hexagon-unknown-linux-musl", "lanai-unknown-unknown",
        "loongarch64-linux-gnu", "m68k-unknown-linux-gnu", "mips-linux-gnu",
        "mips64el-linux-gnuabi64", "msp430-unknown-unknown",
        "nvptx64-nvidia-cuda", "pisa", "powerpc-linux-gnu",
        "powerpc64le-linux-gnu", "riscv64-linux-gnu", "sparc-linux-gnu",
        "sparcv9-linux-gnu", "spirv64-unknown-unknown", "s390x-linux-gnu",
        "ve-unknown-unknown", "wasm32-unknown-unknown", "x86_64-linux-gnu",
        "i686-linux-gnu", "xcore-unknown-unknown", "xtensa-unknown-unknown"));

} // end anonymous namespace
