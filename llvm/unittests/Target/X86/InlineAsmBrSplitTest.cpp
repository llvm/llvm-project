//===- InlineAsmBrSplitTest.cpp -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Tests splitting the edges out of a block that ends in an INLINEASM_BR, and
// updating its terminators after a layout change.
//
// An INLINEASM_BR is a terminator, and analyzeBranch can't analyze its block,
// so MachineBasicBlock handles these blocks itself, as it does jump tables.
// The test calls SplitCriticalEdge and updateTerminator directly, so that it
// can aim at each case. (PHIElimination with -phi-elim-split-all-critical-edges
// reaches the splits from a lit test too.) Each test runs the machine verifier
// on the result.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/X86MCTargetDesc.h"
#include "llvm/CodeGen/MIRParser/MIRParser.h"
#include "llvm/CodeGen/MachineBasicBlock.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "gtest/gtest.h"

using namespace llvm;

namespace {

class InlineAsmBrSplitTest : public testing::Test {
protected:
  LLVMContext Context;
  std::unique_ptr<TargetMachine> TM;
  std::unique_ptr<MachineModuleInfo> MMI;
  std::unique_ptr<MIRParser> Parser;
  std::unique_ptr<Module> M;

  static void SetUpTestCase() {
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
  }

  void SetUp() override {
    Triple TT("x86_64-unknown-linux-gnu");
    std::string Error;
    const Target *T = TargetRegistry::lookupTarget(TT, Error);
    if (!T)
      GTEST_SKIP() << Error;
    TM.reset(T->createTargetMachine(TT, "", "", TargetOptions(), std::nullopt,
                                    std::nullopt, CodeGenOptLevel::Default));

    // Each function's edge to split is critical: its successor has another
    // predecessor.
    static const char *MIRString = R"MIR(
---
name: test_split_indirect_edge
body: |
  bb.0:
    successors: %bb.1, %bb.2

    INLINEASM_BR &"", attdialect, imm, %bb.2
    JMP_1 %bb.1

  bb.1:
    successors: %bb.2

    JMP_1 %bb.2

  bb.2 (inlineasm-br-indirect-target):
    RET 0
...
---
name: test_split_default_fallthrough
body: |
  bb.0:
    successors: %bb.1, %bb.2

    INLINEASM_BR &"", attdialect, imm, %bb.2

  bb.1:
    RET 0

  bb.2 (inlineasm-br-indirect-target):
    successors: %bb.1

    JMP_1 %bb.1
...
---
name: test_split_default_with_branch
body: |
  bb.0:
    successors: %bb.2, %bb.1

    INLINEASM_BR &"", attdialect, imm, %bb.1
    JMP_1 %bb.2

  bb.1 (inlineasm-br-indirect-target):
    successors: %bb.2

    JMP_1 %bb.2

  bb.2:
    RET 0
...
---
name: test_split_default_equals_indirect
body: |
  bb.0:
    successors: %bb.1, %bb.2
    liveins: $edi

    TEST32rr $edi, $edi, implicit-def $eflags
    JCC_1 %bb.2, 4, implicit $eflags
    JMP_1 %bb.1

  bb.1:
    successors: %bb.2

    INLINEASM_BR &"", attdialect, imm, %bb.2
    JMP_1 %bb.2

  bb.2 (inlineasm-br-indirect-target):
    RET 0
...
---
name: test_live_in_before_regalloc
body: |
  bb.0:
    successors: %bb.1, %bb.2

    INLINEASM_BR &"", attdialect, regdef:GR32, def $eax, imm, %bb.2
    JMP_1 %bb.1

  bb.1:
    successors: %bb.2
    liveins: $eax

    %0:gr32 = COPY $eax
    JMP_1 %bb.2

  bb.2 (inlineasm-br-indirect-target):
    liveins: $eax

    %1:gr32 = COPY $eax
    RET 0
...
---
name: test_live_in_after_regalloc
body: |
  bb.0:
    successors: %bb.1, %bb.2

    INLINEASM_BR &"", attdialect, regdef:GR32, def $eax, imm, %bb.2
    JMP_1 %bb.1

  bb.1:
    successors: %bb.2
    liveins: $eax

    JMP_1 %bb.2

  bb.2 (inlineasm-br-indirect-target):
    liveins: $eax

    RET 0, $eax
...
---
name: test_update_terminator_after_relayout
body: |
  bb.0:
    successors: %bb.1, %bb.2

    INLINEASM_BR &"", attdialect, imm, %bb.2

  bb.1:
    RET 0

  bb.2 (inlineasm-br-indirect-target):
    RET 0
...
)MIR";

    Parser = createMIRParser(MemoryBuffer::getMemBuffer(MIRString), Context);
    ASSERT_TRUE(Parser);
    M = Parser->parseIRModule();
    ASSERT_TRUE(M);
    M->setTargetTriple(TM->getTargetTriple());
    M->setDataLayout(TM->getTargetTriple().computeDataLayout());
    MMI = std::make_unique<MachineModuleInfo>(TM.get());
    ASSERT_FALSE(Parser->parseMachineFunctions(*M, *MMI));
  }

  MachineFunction &getMF(StringRef Name) {
    return *MMI->getMachineFunction(*M->getFunction(Name));
  }

  /// Splits the edge from \p From to \p To with no analyses to update, as a
  /// pass that runs after register allocation would.
  static MachineBasicBlock *split(MachineBasicBlock &From,
                                  MachineBasicBlock &To) {
    return From.SplitCriticalEdge(
        &To, MachineBasicBlock::SplitCriticalEdgeAnalyses{nullptr, nullptr,
                                                          nullptr});
  }

  /// Returns the block's INLINEASM_BR.
  static MachineInstr &getAsm(MachineBasicBlock &MBB) {
    for (MachineInstr &MI : MBB)
      if (MI.getOpcode() == TargetOpcode::INLINEASM_BR)
        return MI;
    llvm_unreachable("no INLINEASM_BR in block");
  }

  /// Returns the indirect target named by the asm's only label operand.
  static MachineBasicBlock *getLabel(MachineBasicBlock &MBB) {
    MachineBasicBlock *Label = nullptr;
    for (const MachineOperand &MO : getAsm(MBB).operands())
      if (MO.isMBB()) {
        EXPECT_EQ(Label, nullptr) << "more than one label operand";
        Label = MO.getMBB();
      }

    return Label;
  }

  /// Returns where the block goes when the asm doesn't branch: the target of
  /// the branch after the asm, or else the layout successor.
  static MachineBasicBlock *getDefaultDest(MachineBasicBlock &MBB) {
    MachineInstr &Last = MBB.back();
    if (Last.getOpcode() == TargetOpcode::INLINEASM_BR)
      return &*std::next(MBB.getIterator());

    EXPECT_EQ(Last.getOpcode(), X86::JMP_1);
    EXPECT_EQ(std::prev(Last.getIterator())->getOpcode(),
              TargetOpcode::INLINEASM_BR)
        << "only the branch to the default destination may follow the asm";
    return Last.getOperand(0).getMBB();
  }

  static bool verify(MachineFunction &MF) {
    return MF.verify(nullptr, nullptr, &errs(), /*AbortOnError=*/false);
  }
};

// The asm's label operand names the new block, which takes over the
// indirect-target flag and the emitted label. The old target loses the flag,
// since no INLINEASM_BR names it now.
TEST_F(InlineAsmBrSplitTest, SplitIndirectEdge) {
  MachineFunction &MF = getMF("test_split_indirect_edge");
  MachineBasicBlock &BB0 = *MF.getBlockNumbered(0);
  MachineBasicBlock &BB2 = *MF.getBlockNumbered(2);

  MachineBasicBlock *NMBB = split(BB0, BB2);
  ASSERT_NE(NMBB, nullptr);
  EXPECT_EQ(getLabel(BB0), NMBB);
  EXPECT_TRUE(NMBB->isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(NMBB->hasLabelMustBeEmitted());
  EXPECT_FALSE(BB2.isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(BB0.isSuccessor(NMBB));
  EXPECT_FALSE(BB0.isSuccessor(&BB2));
  EXPECT_TRUE(NMBB->isSuccessor(&BB2));
  EXPECT_EQ(getDefaultDest(BB0), MF.getBlockNumbered(1));
  EXPECT_TRUE(verify(MF));
}

// The asm falls through to its default destination. The new block goes right
// after the asm's block, so the asm still falls through, now to the new block.
TEST_F(InlineAsmBrSplitTest, SplitDefaultFallthrough) {
  MachineFunction &MF = getMF("test_split_default_fallthrough");
  MachineBasicBlock &BB0 = *MF.getBlockNumbered(0);
  MachineBasicBlock &BB1 = *MF.getBlockNumbered(1);
  MachineBasicBlock &BB2 = *MF.getBlockNumbered(2);

  MachineBasicBlock *NMBB = split(BB0, BB1);
  ASSERT_NE(NMBB, nullptr);
  EXPECT_EQ(getDefaultDest(BB0), NMBB);
  EXPECT_EQ(getLabel(BB0), &BB2);
  EXPECT_FALSE(NMBB->isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(NMBB->isSuccessor(&BB1));
  EXPECT_TRUE(verify(MF));
}

// The asm branches to its default destination. Afterward it reaches the new
// block, by the branch or by falling through, and its label is unchanged.
TEST_F(InlineAsmBrSplitTest, SplitDefaultWithBranch) {
  MachineFunction &MF = getMF("test_split_default_with_branch");
  MachineBasicBlock &BB0 = *MF.getBlockNumbered(0);
  MachineBasicBlock &BB1 = *MF.getBlockNumbered(1);
  MachineBasicBlock &BB2 = *MF.getBlockNumbered(2);

  MachineBasicBlock *NMBB = split(BB0, BB2);
  ASSERT_NE(NMBB, nullptr);
  EXPECT_EQ(getDefaultDest(BB0), NMBB);
  EXPECT_EQ(getLabel(BB0), &BB1);
  EXPECT_TRUE(BB1.isInlineAsmBrIndirectTarget());
  EXPECT_FALSE(NMBB->isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(NMBB->isSuccessor(&BB2));
  EXPECT_TRUE(verify(MF));
}

// `callbr ... to label %x [label %x]`: one MIR edge stands for both the
// default and the indirect destination. Splitting it rewrites both the label
// and the branch to name the new block, which is then an indirect target.
TEST_F(InlineAsmBrSplitTest, SplitDefaultEqualsIndirect) {
  MachineFunction &MF = getMF("test_split_default_equals_indirect");
  MachineBasicBlock &BB1 = *MF.getBlockNumbered(1);
  MachineBasicBlock &BB2 = *MF.getBlockNumbered(2);

  MachineBasicBlock *NMBB = split(BB1, BB2);
  ASSERT_NE(NMBB, nullptr);
  EXPECT_EQ(getLabel(BB1), NMBB);
  EXPECT_EQ(getDefaultDest(BB1), NMBB);
  EXPECT_EQ(BB1.succ_size(), 1u);
  EXPECT_TRUE(NMBB->isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(NMBB->hasLabelMustBeEmitted());
  EXPECT_FALSE(BB2.isInlineAsmBrIndirectTarget());
  EXPECT_TRUE(verify(MF));
}

// Before register allocation, a physical register that's live into the asm's
// successor holds one of the asm's outputs, which the successor copies at its
// top, so no block can go on the edge. After it, the register is live into
// the block like any other, and the edge can be split.
TEST_F(InlineAsmBrSplitTest, LiveInSuccessorSplitsOnlyAfterRegAlloc) {
  MachineFunction &PreRA = getMF("test_live_in_before_regalloc");
  EXPECT_FALSE(PreRA.getBlockNumbered(0)->canSplitCriticalEdge(
      PreRA.getBlockNumbered(2)));

  MachineFunction &PostRA = getMF("test_live_in_after_regalloc");
  EXPECT_TRUE(PostRA.getBlockNumbered(0)->canSplitCriticalEdge(
      PostRA.getBlockNumbered(2)));
}

// Moving the default destination away from the asm's block needs a branch to
// it after the asm. Moving it back makes the branch redundant again.
TEST_F(InlineAsmBrSplitTest, UpdateTerminatorAfterRelayout) {
  MachineFunction &MF = getMF("test_update_terminator_after_relayout");
  MachineBasicBlock &BB0 = *MF.getBlockNumbered(0);
  MachineBasicBlock &BB1 = *MF.getBlockNumbered(1);
  MachineBasicBlock &BB2 = *MF.getBlockNumbered(2);

  BB1.moveAfter(&BB2);
  BB0.updateTerminator(&BB1);
  EXPECT_EQ(BB0.back().getOpcode(), X86::JMP_1);
  EXPECT_EQ(getDefaultDest(BB0), &BB1);
  EXPECT_EQ(getLabel(BB0), &BB2);
  EXPECT_TRUE(verify(MF));

  BB1.moveAfter(&BB0);
  BB0.updateTerminator(&BB2);
  EXPECT_EQ(BB0.back().getOpcode(), TargetOpcode::INLINEASM_BR);
  EXPECT_EQ(getDefaultDest(BB0), &BB1);
  EXPECT_TRUE(verify(MF));
}

} // end anonymous namespace
