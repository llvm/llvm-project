//===- NVPTXLowerFDiv.cpp - Lower fdivs that allow some error ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Replaces an fdiv whose !fpmath allows the error of div.full with
// llvm.nvvm.div.full[.ftz]. SelectionDAG does not carry !fpmath, so this has to
// run on the IR, just before instruction selection.
//
//===----------------------------------------------------------------------===//

#include "NVPTX.h"
#include "NVPTXTargetMachine.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/CodeGen/StackProtector.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/InitializePasses.h"

#define DEBUG_TYPE "nvptx-lower-fdiv"

using namespace llvm;

static bool canUseDivFull(const BinaryOperator &FDiv) {
  const Type *Ty = FDiv.getType();
  if (isa<ScalableVectorType>(Ty))
    return false;
  const Type *EltTy = Ty->getScalarType();
  // afn allows the faster div.approx.
  if (FDiv.hasApproxFunc())
    return false;

  // div.full has a maximum error of 2 ulp, which is within 1 ulp after rounding
  // to a 16-bit type.
  const float Accuracy = cast<FPMathOperator>(FDiv).getFPAccuracy();
  return (EltTy->isFloatTy() && Accuracy >= 2.0f) ||
         (EltTy->is16bitFPTy() && Accuracy >= 1.0f);
}

static void replaceWithDivFull(BinaryOperator &FDiv, bool Ftz) {
  const Intrinsic::ID IID =
      Ftz ? Intrinsic::nvvm_div_full_ftz : Intrinsic::nvvm_div_full;
  IRBuilder<> Builder(&FDiv);
  Type *Ty = FDiv.getType();
  Type *EltTy = Ty->getScalarType();
  Type *FloatTy = Builder.getFloatTy();

  auto BuildScalar = [&](Value *Num, Value *Den) {
    Value *Div = Builder.CreateIntrinsic(
        IID,
        {Builder.CreateFPExt(Num, FloatTy), Builder.CreateFPExt(Den, FloatTy)},
        &FDiv);
    return Builder.CreateFPTrunc(Div, EltTy);
  };

  Value *Num = FDiv.getOperand(0);
  Value *Den = FDiv.getOperand(1);
  Value *Result;
  if (auto *VecTy = dyn_cast<FixedVectorType>(Ty)) {
    Result = PoisonValue::get(VecTy);
    for (unsigned I : seq(VecTy->getNumElements())) {
      Value *Elt = BuildScalar(Builder.CreateExtractElement(Num, I),
                               Builder.CreateExtractElement(Den, I));
      Result = Builder.CreateInsertElement(Result, Elt, I);
    }
  } else {
    Result = BuildScalar(Num, Den);
  }

  FDiv.replaceAllUsesWith(Result);
  Result->takeName(&FDiv);
  FDiv.eraseFromParent();
}

static bool lowerFDivs(Function &F, const NVPTXTargetMachine &TM) {
  // -nvptx-prec-divf32 overrides what the IR allows.
  if (TM.getCLOpts().prec_divf32)
    return false;

  const bool Ftz = F.getDenormalMode(APFloat::IEEEsingle()).Input ==
                   DenormalMode::PreserveSign;
  bool Changed = false;
  for (Instruction &I : make_early_inc_range(instructions(F))) {
    auto *FDiv = dyn_cast<BinaryOperator>(&I);
    if (!FDiv || FDiv->getOpcode() != Instruction::FDiv ||
        !canUseDivFull(*FDiv))
      continue;
    replaceWithDivFull(*FDiv, Ftz);
    Changed = true;
  }
  return Changed;
}

namespace {

class NVPTXLowerFDivLegacyPass : public FunctionPass {
public:
  static char ID;
  NVPTXLowerFDivLegacyPass() : FunctionPass(ID) {}

  StringRef getPassName() const override { return "NVPTX lower fdiv"; }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
    AU.addPreserved<StackProtector>();
    AU.setPreservesCFG();
  }

  bool runOnFunction(Function &F) override {
    return lowerFDivs(
        F, getAnalysis<TargetPassConfig>().getTM<NVPTXTargetMachine>());
  }
};

} // namespace

char NVPTXLowerFDivLegacyPass::ID = 0;

INITIALIZE_PASS_BEGIN(NVPTXLowerFDivLegacyPass, DEBUG_TYPE, "NVPTX lower fdiv",
                      false, false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(NVPTXLowerFDivLegacyPass, DEBUG_TYPE, "NVPTX lower fdiv",
                    false, false)

FunctionPass *llvm::createNVPTXLowerFDivLegacyPass() {
  return new NVPTXLowerFDivLegacyPass();
}

PreservedAnalyses NVPTXLowerFDivPass::run(Function &F,
                                          FunctionAnalysisManager &) {
  if (!lowerFDivs(F, static_cast<const NVPTXTargetMachine &>(TM)))
    return PreservedAnalyses::all();
  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
