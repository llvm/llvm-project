// RUN: llvm-tblgen -gen-macro-fusion-pred -I %p/../../include %s | FileCheck %s
// RUN: llvm-tblgen -gen-subtarget -I %p/../../include %s | FileCheck %s --check-prefix=SUBTARGET
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DBAD_INDEX %s 2>&1 | FileCheck %s --check-prefix=INDEX
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DBAD_NAME %s 2>&1 | FileCheck %s --check-prefix=NAME
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DBAD_LAYOUT %s 2>&1 | FileCheck %s --check-prefix=LAYOUT
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DEMPTY_BOUND %s 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DUNBOUNDED %s 2>&1 | FileCheck %s --check-prefix=UNBOUNDED
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DBAD_STAGE %s 2>&1 | FileCheck %s --check-prefix=STAGE
// RUN: not llvm-tblgen -gen-macro-fusion-pred -I %p/../../include -DDUPLICATE %s 2>&1 | FileCheck %s --check-prefix=DUP

include "llvm/Target/Target.td"

def TestInstrInfo : InstrInfo;
def Test : Target {
  let InstructionSet = TestInstrInfo;
}

let Namespace = "Test" in {
  def R0 : Register<"r0">;
  def GPR : RegisterClass<"GPR", [i32], 32, (add R0)>;

  class TestInst<dag outs, dag ins> : Instruction {
    let OutOperandList = outs;
    let InOperandList = ins;
  }

  def Inst0 : TestInst<(outs GPR:$rd), (ins GPR:$rs, i32imm:$imm)>;
  def Inst1 : TestInst<(outs GPR:$rd), (ins GPR:$rs, i32imm:$imm)>;
  def Inst2 : TestInst<(outs GPR:$other, GPR:$rd), (ins)>;
}

def TestFusion
    : SubtargetFeature<"fusion-test", "HasTestFusion", "true", "Test fusion",
                   [], InlineIgnore>;

// Inst2 has a different $rd index, but the second conjunct excludes it.
// FalsePred contributes no opcodes to the disjunction.
let RunPostRA = false in
def : FusionFor<TestFusion,
                CheckAll<[CheckOpcode<[Inst0, Inst1, Inst2]>,
                          CheckAny<[CheckOpcode<[Inst0]>, FalsePred,
                                    CheckOpcode<[Inst1]>]>]>,
                CheckOpcode<[Inst1]>,
                [SameReg<FirstNamedOp<"rd">, SecondNamedOp<"rs">>,
                 FusionAny<[
                   FusionAll<[ImmLE<FirstOp<2>, SecondOp<2>>,
                              OneUseAt<SecondOp<0>>]>,
                   FusionPredicateWithFn<"hasTargetProperty">
                 ]>]>;

def TestFusionBoth
    : FusionFor<TestFusion, TruePred, TruePred,
                [BothInstPredicate<CheckRegOperand<0, R0>>,
                 WithCommute<FirstOp<1>, [FirstInstHasSameReg<0, 1>]>]>;

let RunPreRA = false, AllowNonDataDep = true in
def TestFusionCommuted
    : FusionFor<TestFusion, CheckOpcode<[Inst0]>, CheckOpcode<[Inst1]>,
                [WithCommute<SecondOp<1>,
                             [SecondInstHasSameReg<0, 1>, TieReg<0, 1>]>]>;

// CHECK:      bool isTestFusion(const TargetInstrInfo &
// CHECK-NEXT: bool isTestFusionBoth(const TargetInstrInfo &
// CHECK-NEXT: bool isTestFusionCommuted(const TargetInstrInfo &
// CHECK:      #include "llvm/CodeGen/MacroFusionHelpers.h"
// CHECK:      STATISTIC(NumTestFusionPreRA,
// CHECK-NEXT: bool isTestFusion(
// CHECK:        if (SecondMI.getMF()->getProperties().hasNoVRegs())
// CHECK:          const MachineInstr *MI = &SecondMI;
// CHECK:        if (!FirstMI)
// CHECK-NEXT:     return true;
// CHECK-NEXT:   if (isNonDataDep(Dep))
// CHECK:          const MachineInstr *MI = FirstMI;
// CHECK:        if (!MacroFusionHelpers::checkSameReg(
// CHECK-NEXT:       *FirstMI, 0,
// CHECK-NEXT:       SecondMI, 1))
// CHECK:        if (![&] {
// CHECK:              if (!MacroFusionHelpers::checkImmLE(
// CHECK-NEXT:             *FirstMI, 2,
// CHECK-NEXT:             SecondMI, 2))
// CHECK:              if (!MacroFusionHelpers::checkOneUse(SecondMI, 0, MRI))
// CHECK:            if (!hasTargetProperty(TII, STI, *FirstMI, SecondMI, Dep))
// CHECK:        ++NumTestFusionPreRA;
// CHECK:      STATISTIC(NumTestFusionBothPreRA,
// CHECK-NEXT: STATISTIC(NumTestFusionBothPostRA,
// CHECK-NEXT: bool isTestFusionBoth(
// CHECK:        if (!FirstMI)
// CHECK:        auto &MRI = SecondMI.getMF()->getRegInfo();
// CHECK:          const MachineInstr *MI = FirstMI;
// CHECK-NEXT:     if (!(MI->getOperand(0).isReg() && MI->getOperand(0).getReg() == Test::R0))
// CHECK:          const MachineInstr *MI = &SecondMI;
// CHECK-NEXT:     if (!(MI->getOperand(0).isReg() && MI->getOperand(0).getReg() == Test::R0))
// CHECK:        if (!MacroFusionHelpers::matchWithCommute(
// CHECK-NEXT:       TII, *FirstMI, 1,
// CHECK:              *FirstMI, MacroFusionHelpers::getCommutedOperandIndex(1, SrcOpIdx1, SrcOpIdx2), /*SkipVirtualLHS=*/true))
// CHECK:        ++NumTestFusionBothPostRA;
// CHECK:        ++NumTestFusionBothPreRA;
// CHECK-NOT:  STATISTIC(NumTestFusionCommutedPreRA,
// CHECK:      STATISTIC(NumTestFusionCommutedPostRA,
// CHECK-NEXT: bool isTestFusionCommuted(
// CHECK:        if (!SecondMI.getMF()->getProperties().hasNoVRegs())
// CHECK:        if (!FirstMI)
// CHECK-NEXT:     return true;
// CHECK-NOT:    isNonDataDep
// CHECK:        if (!MacroFusionHelpers::matchWithCommute(
// CHECK-NEXT:       TII, SecondMI, 1,
// CHECK:            if (!MacroFusionHelpers::checkSameReg(
// CHECK-NEXT:           SecondMI, MacroFusionHelpers::getCommutedOperandIndex(0, SrcOpIdx1, SrcOpIdx2),
// CHECK-NEXT:           SecondMI, MacroFusionHelpers::getCommutedOperandIndex(1, SrcOpIdx1, SrcOpIdx2), /*SkipVirtualLHS=*/true))
// CHECK:            if (!MacroFusionHelpers::checkSameReg(
// CHECK-NEXT:           *FirstMI, 0,
// CHECK-NEXT:           SecondMI, MacroFusionHelpers::getCommutedOperandIndex(1, SrcOpIdx1, SrcOpIdx2)))
// CHECK:        ++NumTestFusionCommutedPostRA;

// SUBTARGET:      TestGenSubtargetInfo::getMacroFusions() const {
// SUBTARGET:        if (hasFeature(Test::TestFusion)) Fusions.push_back(llvm::isTestFusion);
// SUBTARGET-NEXT:   if (hasFeature(Test::TestFusion)) Fusions.push_back(llvm::isTestFusionBoth);
// SUBTARGET-NEXT:   if (hasFeature(Test::TestFusion)) Fusions.push_back(llvm::isTestFusionCommuted);

// SUBTARGET:      TestGenSubtargetInfo::getInlineIgnoreFeatures() const {
// SUBTARGET-NEXT:   static constexpr FeatureBitset Features = {
// SUBTARGET-NEXT:   Test::TestFusion,
// SUBTARGET-NEXT:   };

#ifdef BAD_INDEX
def BadIndex : FusionFor<TestFusion, TruePred, TruePred, [TieReg<-1, 0>]>;
// INDEX: error: fusion operand index is out of range
#endif

#ifdef BAD_NAME
def BadName : FusionFor<TestFusion, CheckOpcode<[Inst0]>, TruePred,
                       [OneUseAt<FirstNamedOp<"missing">>]>;
// NAME: error: no fusion operand named 'missing' in 'Inst0'
#endif

#ifdef BAD_LAYOUT
def BadLayout : FusionFor<TestFusion, CheckOpcode<[Inst0, Inst2]>, TruePred,
                         [OneUseAt<FirstNamedOp<"rd">>]>;
// LAYOUT: error: fusion operand 'rd' has inconsistent indices
#endif

#ifdef BAD_STAGE
let RunPreRA = false, RunPostRA = false in
def BadStage : FusionFor<TestFusion, TruePred, TruePred>;
// STAGE: error: Fusion 'BadStage' must run in at least one of the pre-RA and post-RA scheduling stages
#endif

#ifdef EMPTY_BOUND
def EmptyBound : FusionFor<TestFusion,
                           CheckAll<[CheckOpcode<[Inst0]>, CheckOpcode<[Inst1]>]>,
                           TruePred, [OneUseAt<FirstNamedOp<"rd">>]>;
// EMPTY: error: named fusion operand requires a non-empty opcode set
#endif

#ifdef UNBOUNDED
def Unbounded : FusionFor<TestFusion,
                          CheckAny<[CheckOpcode<[Inst0]>, TruePred]>,
                          TruePred, [OneUseAt<FirstNamedOp<"rd">>]>;
// UNBOUNDED: error: named fusion operand requires a bounded opcode set
#endif

#ifdef DUPLICATE
def : FusionFor<TestFusion, TruePred, TruePred>;
// DUP: error: duplicate macro fusion for 'TestFusion'
// DUP: note: previous definition here
#endif
