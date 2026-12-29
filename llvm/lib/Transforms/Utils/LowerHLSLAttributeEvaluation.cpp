//===- LowerHLSLAttributeEvaluation.cpp
//------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Utils/LowerHLSLAttributeEvaluation.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/Loads.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Frontend/HLSL/SemanticSignatures.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsDirectX.h"
#include "llvm/IR/IntrinsicsSPIRV.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/Error.h"

using namespace llvm;

namespace {

class AttributeEvaluator {
  CallInst &Call;
  AAResults &AA;
  SmallVector<OperandBundleDef> Bundles;
  IRBuilder<> B;

  Error inputError(StringRef Reason) {
    return createStringError("EvaluateAttributeCentroid requires %s",
                             Reason.str().c_str());
  }

  Error checkDXILInput(CallInst &Load) {
    NamedMDNode *Signatures =
        Call.getModule()->getNamedMetadata("dx.semantic.signatures");
    if (!Signatures)
      return inputError("an input semantic");

    uint64_t ID = cast<ConstantInt>(Load.getArgOperand(0))->getZExtValue();
    for (MDNode *Record : Signatures->operands()) {
      if (cast<ValueAsMetadata>(Record->getOperand(0))->getValue() !=
          Call.getFunction())
        continue;
      auto *Inputs = cast<MDNode>(Record->getOperand(1));
      if (ID >= Inputs->getNumOperands())
        break;
      auto Element = hlsl::SemanticSignatureElement::fromMetadata(
          cast<MDNode>(Inputs->getOperand(ID)));
      if (!Element)
        return Element.takeError();
      if (Element->SemanticKind == dxbc::PSV::SemanticKind::Position)
        return inputError("a non-Position input semantic");
      if (Element->InterpMode == hlsl::InterpolationMode::Undefined ||
          Element->InterpMode == hlsl::InterpolationMode::Constant)
        return inputError("an input semantic with linear interpolation");
      return Error::success();
    }
    return inputError("an input semantic");
  }

  Error checkSPIRVInput(LoadInst &Load) {
    const auto *GV =
        dyn_cast<GlobalVariable>(getUnderlyingObject(Load.getPointerOperand()));
    if (!GV || GV->getAddressSpace() != 7)
      return inputError("an input semantic");
    if (MDNode *Decorations = GV->getMetadata("spirv.Decorations")) {
      for (const MDOperand &Operand : Decorations->operands()) {
        auto *Decoration = cast<MDNode>(Operand);
        unsigned Kind = mdconst::extract<ConstantInt>(Decoration->getOperand(0))
                            ->getZExtValue();
        if (Kind == 14)
          return inputError("an input semantic with linear interpolation");
        if (Kind == 11 &&
            mdconst::extract<ConstantInt>(Decoration->getOperand(1))
                    ->getZExtValue() == 15)
          return inputError("a non-Position input semantic");
      }
    }
    return Error::success();
  }

  Expected<Value *> evaluateLocalLoad(LoadInst &Load,
                                      ArrayRef<unsigned> Indices) {
    // SROA leaves dynamically indexed arrays in memory. Evaluate each stored
    // input, then select the result with the original byte offset.
    const DataLayout &DL = Call.getDataLayout();
    Value *Pointer = Load.getPointerOperand();
    auto *Allocation = dyn_cast<AllocaInst>(getUnderlyingObject(Pointer));
    if (!Allocation || !Load.isSimple())
      return inputError("an input semantic");

    unsigned Width = DL.getIndexTypeSizeInBits(Pointer->getType());
    APInt ConstantOffset(Width, 0);
    SmallMapVector<Value *, APInt, 4> VariableOffsets;
    while (Pointer != Allocation) {
      auto *GEP = dyn_cast<GEPOperator>(Pointer);
      if (!GEP)
        return inputError("an input semantic");
      APInt Offset(Width, 0);
      SmallMapVector<Value *, APInt, 4> Variables;
      if (!GEP->collectOffset(DL, Width, Variables, Offset))
        return inputError("an input semantic");
      ConstantOffset += Offset;
      for (auto &[Index, Scale] : Variables) {
        auto [It, Inserted] = VariableOffsets.try_emplace(Index, Scale);
        if (!Inserted)
          It->second += Scale;
      }
      Pointer = GEP->getPointerOperand();
    }

    Value *Offset = B.getInt(ConstantOffset);
    for (auto &[Index, Scale] : VariableOffsets)
      Offset = B.CreateAdd(
          Offset, B.CreateMul(B.CreateSExtOrTrunc(Index, Offset->getType()),
                              B.getInt(Scale)));

    Value *Result = nullptr;
    SmallSet<int64_t, 8> SeenOffsets;
    BatchAAResults BatchAA(AA);
    for (BasicBlock &BB : *Load.getFunction())
      for (Instruction &I : BB) {
        auto *Store = dyn_cast<StoreInst>(&I);
        if (!Store || Store->getValueOperand()->getType() != Load.getType())
          continue;
        int64_t StoreOffset;
        if (GetPointerBaseWithConstantOffset(Store->getPointerOperand(),
                                             StoreOffset, DL) != Allocation ||
            (VariableOffsets.empty() &&
             StoreOffset != ConstantOffset.getSExtValue()) ||
            !SeenOffsets.insert(StoreOffset).second)
          continue;

        auto *Probe = cast<LoadInst>(Load.clone());
        Probe->setOperand(0, Store->getPointerOperand());
        Probe->insertBefore(Load.getIterator());
        BasicBlock *ScanBB = Load.getParent();
        auto ScanFrom = Probe->getIterator();
        SmallPtrSet<BasicBlock *, 8> Visited;
        Value *Available = nullptr;
        while (Visited.insert(ScanBB).second) {
          Available =
              FindAvailableLoadedValue(Probe, ScanBB, ScanFrom, 0, &BatchAA);
          if (Available || ScanFrom != ScanBB->begin())
            break;
          ScanBB = ScanBB->getSinglePredecessor();
          if (!ScanBB)
            break;
          ScanFrom = ScanBB->end();
        }
        Probe->eraseFromParent();
        if (!Available || Available->getType() != Load.getType())
          return inputError("an input semantic");
        auto Element = evaluate(Available, Indices);
        if (!Element)
          return Element.takeError();
        if (!Result)
          Result = PoisonValue::get((*Element)->getType());
        Result = B.CreateSelect(
            B.CreateICmpEQ(Offset,
                           ConstantInt::get(Offset->getType(), StoreOffset)),
            *Element, Result);
      }
    if (!Result)
      return inputError("an input semantic");
    return Result;
  }

  Expected<Value *> evaluate(Value *V, ArrayRef<unsigned> Indices) {
    if (auto *Extract = dyn_cast<ExtractValueInst>(V)) {
      SmallVector<unsigned> Path(Extract->getIndices());
      llvm::append_range(Path, Indices);
      return evaluate(Extract->getAggregateOperand(), Path);
    }
    if (auto *Insert = dyn_cast<InsertValueInst>(V)) {
      ArrayRef<unsigned> Path = Insert->getIndices();
      if (Indices.size() >= Path.size() &&
          Indices.take_front(Path.size()) == Path)
        return evaluate(Insert->getInsertedValueOperand(),
                        Indices.drop_front(Path.size()));
      return evaluate(Insert->getAggregateOperand(), Indices);
    }
    if (auto *Extract = dyn_cast<ExtractElementInst>(V)) {
      if (auto *Index = dyn_cast<ConstantInt>(Extract->getIndexOperand())) {
        unsigned Lane = Index->getZExtValue();
        return evaluate(Extract->getVectorOperand(), {Lane});
      }
      auto Vector = evaluateVector(Extract->getVectorOperand());
      if (!Vector)
        return Vector.takeError();
      return B.CreateExtractElement(*Vector, Extract->getIndexOperand());
    }
    if (auto *Insert = dyn_cast<InsertElementInst>(V)) {
      auto *Index = dyn_cast<ConstantInt>(Insert->getOperand(2));
      if (!Index || Indices.empty())
        return inputError("an input semantic");
      if (Indices.front() == Index->getZExtValue())
        return evaluate(Insert->getOperand(1), Indices.drop_front());
      return evaluate(Insert->getOperand(0), Indices);
    }
    if (auto *Shuffle = dyn_cast<ShuffleVectorInst>(V)) {
      if (Indices.empty())
        return inputError("an input semantic");
      int Lane = Shuffle->getMaskValue(Indices.front());
      if (Lane < 0)
        return inputError("an input semantic");
      unsigned Width = cast<FixedVectorType>(Shuffle->getOperand(0)->getType())
                           ->getNumElements();
      return evaluate(Shuffle->getOperand(Lane >= static_cast<int>(Width)),
                      {static_cast<unsigned>(Lane) % Width});
    }
    if (auto *Load = dyn_cast<IntrinsicInst>(V)) {
      if (Load->getIntrinsicID() == Intrinsic::matrix_transpose &&
          Indices.size() == 1) {
        unsigned Rows =
            cast<ConstantInt>(Load->getArgOperand(1))->getZExtValue();
        unsigned Cols =
            cast<ConstantInt>(Load->getArgOperand(2))->getZExtValue();
        unsigned Lane = Indices.front();
        return evaluate(Load->getArgOperand(0),
                        {(Lane % Cols) * Rows + Lane / Cols});
      }
      if (Load->getIntrinsicID() != Intrinsic::dx_load_input)
        return inputError("an input semantic");
      if (Error E = checkDXILInput(*Load))
        return std::move(E);
      unsigned Lane = Indices.empty() ? 0 : Indices.front();
      Value *Col = B.CreateAdd(Load->getArgOperand(2), B.getInt8(Lane));
      return B.CreateIntrinsic(
          Intrinsic::dx_eval_centroid, {V->getType()->getScalarType()},
          {Load->getArgOperand(0), Load->getArgOperand(1), Col}, {}, "",
          Bundles);
    }
    if (auto *Load = dyn_cast<LoadInst>(V)) {
      if (isa<AllocaInst>(getUnderlyingObject(Load->getPointerOperand())))
        return evaluateLocalLoad(*Load, Indices);
      if (Error E = checkSPIRVInput(*Load))
        return std::move(E);
      Value *Pointer = Load->getPointerOperand();
      Type *Ty = Load->getType();
      if (!Indices.empty()) {
        SmallVector<Value *> Path{B.getInt32(0)};
        for (unsigned Index : Indices)
          Path.push_back(B.getInt32(Index));
        Ty = GetElementPtrInst::getIndexedType(Ty, Path);
        Pointer = B.CreateGEP(Load->getType(), Pointer, Path);
      }
      return B.CreateIntrinsic(Intrinsic::spv_eval_centroid,
                               {Ty, Pointer->getType()}, {Pointer}, {}, "",
                               Bundles);
    }
    return inputError("an input semantic");
  }

  Expected<Value *> evaluateVector(Value *V) {
    auto *Ty = cast<FixedVectorType>(V->getType());
    Value *Result = PoisonValue::get(Ty);
    for (unsigned I = 0; I < Ty->getNumElements(); ++I) {
      auto Element = evaluate(V, {I});
      if (!Element)
        return Element.takeError();
      Result = B.CreateInsertElement(Result, *Element, I);
    }
    return Result;
  }

public:
  AttributeEvaluator(CallInst &Call, AAResults &AA)
      : Call(Call), AA(AA), B(&Call) {
    if (auto Bundle = Call.getOperandBundle(LLVMContext::OB_convergencectrl))
      Bundles.emplace_back(*Bundle);
  }

  Error run() {
    StringRef Stage =
        Call.getFunction()->getFnAttribute("hlsl.shader").getValueAsString();
    if (Stage != "pixel")
      return inputError("a pixel shader");
    Value *Input = Call.getArgOperand(0);
    Expected<Value *> Result = Input->getType()->isVectorTy()
                                   ? evaluateVector(Input)
                                   : evaluate(Input, {});
    if (!Result)
      return Result.takeError();
    Call.replaceAllUsesWith(*Result);
    Call.eraseFromParent();
    return Error::success();
  }
};

} // namespace

PreservedAnalyses
LowerHLSLAttributeEvaluationPass::run(Module &M, ModuleAnalysisManager &AM) {
  auto &FAM = AM.getResult<FunctionAnalysisManagerModuleProxy>(M).getManager();
  SmallVector<CallInst *> Calls;
  SmallPtrSet<Function *, 8> Helpers;
  for (Function &F : M)
    if (F.getIntrinsicID() == Intrinsic::hlsl_evaluate_attribute_centroid)
      for (User *U : F.users())
        if (auto *Call = dyn_cast<CallInst>(U)) {
          if (Call->getFunction()->hasFnAttribute("hlsl.shader"))
            Calls.push_back(Call);
          else
            Helpers.insert(Call->getFunction());
        }
  for (CallInst *Call : Calls)
    if (Error E = AttributeEvaluator(
                      *Call, FAM.getResult<AAManager>(*Call->getFunction()))
                      .run())
      M.getContext().diagnose(DiagnosticInfoUnsupported(
          *Call->getFunction(), toString(std::move(E)), Call->getDebugLoc()));
  for (Function *Helper : Helpers) {
    if (!Helper->use_empty()) {
      M.getContext().diagnose(DiagnosticInfoUnsupported(
          *Helper, "EvaluateAttributeCentroid requires an input semantic "
                   "visible after inlining"));
      continue;
    }
    FAM.clear(*Helper, Helper->getName());
    Helper->eraseFromParent();
  }
  return Calls.empty() && Helpers.empty() ? PreservedAnalyses::all()
                                          : PreservedAnalyses::none();
}
