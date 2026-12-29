//===- SLPCostAnalysis.cpp - SLP Vectorizer free cost helpers -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SLPCostAnalysis.h"
#include "SLPTypeUtils.h"
#include "SLPUtils.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/IVDescriptors.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"
#include "llvm/IR/VectorTypeUtils.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MathExtras.h"

#include <cassert>
#include <utility>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace llvm::slpvectorizer {

ConstantInt *getStrideBytesForConstant(ConstantInt *Stride, Type *ScalarTy,
                                       const DataLayout &DL, bool IsReverse) {
  assert(Stride && "Expected a valid Stride");
  uint64_t ElementSize = DL.getTypeAllocSize(ScalarTy).getFixedValue();
  APInt Bytes = Stride->getValue() * ElementSize;
  return ConstantInt::get(Stride->getContext(), IsReverse ? -Bytes : Bytes);
}

InstructionCost getShuffleCost(const TargetTransformInfo &TTI,
                               TTI::ShuffleKind Kind, VectorType *Tp,
                               const TTI::TargetCostKind CostKind,
                               ArrayRef<int> Mask, int Index, VectorType *SubTp,
                               ArrayRef<const Value *> Args,
                               TTI::VectorInstrContext VIC) {
  VectorType *DstTy = Tp;
  if (!Mask.empty())
    DstTy = FixedVectorType::get(Tp->getScalarType(), Mask.size());

  if (Kind != TTI::SK_PermuteTwoSrc)
    return TTI.getShuffleCost(Kind, DstTy, Tp, CostKind, Mask, Index, SubTp,
                              Args, /*CtxI=*/nullptr, VIC);
  int NumSrcElts = Tp->getElementCount().getKnownMinValue();
  int NumSubElts;
  if (Mask.size() > 2 && ShuffleVectorInst::isInsertSubvectorMask(
                             Mask, NumSrcElts, NumSubElts, Index)) {
    if (Index + NumSubElts > NumSrcElts &&
        Index + NumSrcElts <= static_cast<int>(Mask.size()))
      return TTI.getShuffleCost(TTI::SK_InsertSubvector, DstTy, Tp, CostKind,
                                Mask, Index, Tp);
  }
  return TTI.getShuffleCost(Kind, DstTy, Tp, CostKind, Mask, Index, SubTp, Args,
                            /*CtxI=*/nullptr, VIC);
}

InstructionCost getStridedLoadCost(
    const TargetTransformInfo &TTI, const DataLayout &DL, Value *StrideVal,
    Type *StridedLoadTy, Type *VecTy, Type *ScalarTy, Value *Ptr,
    Align CommonAlignment, TargetTransformInfo::CastContextHint Ctx,
    TargetTransformInfo::TargetCostKind CostKind, bool IsReverse) {
  Value *Stride = nullptr;
  if (auto *ConstStrideVal = dyn_cast_if_present<ConstantInt>(StrideVal))
    Stride = getStrideBytesForConstant(ConstStrideVal, ScalarTy, DL, IsReverse);
  InstructionCost StridedCost = TTI.getMemIntrinsicInstrCost(
      MemIntrinsicCostAttributes(Intrinsic::experimental_vp_strided_load,
                                 StridedLoadTy, Ptr,
                                 /*VariableMask=*/false, CommonAlignment,
                                 /*I=*/nullptr, Stride),
      CostKind);
  if (StridedLoadTy != VecTy)
    StridedCost +=
        getWidenedStridedCastCost(TTI, StridedLoadTy, VecTy, DL, Ctx, CostKind);
  return StridedCost;
}

InstructionCost
getCompressedLoadCost(const TargetTransformInfo &TTI, const LoadInst *LI0,
                      const CompressedLoadInfo &Info,
                      TargetTransformInfo::TargetCostKind CostKind) {
  if (Info.InterleaveFactor) {
    assert(!Info.IsMasked && "Masked interleaved loads are not supported");
    return TTI.getInterleavedMemoryOpCost(
        Instruction::Load, Info.LoadVecTy, Info.InterleaveFactor, {},
        LI0->getAlign(), LI0->getPointerAddressSpace(), CostKind);
  }

  InstructionCost Cost;
  if (Info.IsMasked) {
    Cost = TTI.getMemIntrinsicInstrCost(
        MemIntrinsicCostAttributes(Intrinsic::masked_load, Info.LoadVecTy,
                                   LI0->getAlign(),
                                   LI0->getPointerAddressSpace()),
        CostKind);
  } else {
    Cost = TTI.getMemoryOpCost(
        Instruction::Load, Info.LoadVecTy, LI0->getAlign(),
        LI0->getPointerAddressSpace(), CostKind,
        TargetTransformInfo::getOperandInfo(LI0->getPointerOperand()));
  }
  // For REVEC the emitted shuffle uses the compress mask expanded to the
  // individual elements of the vector scalars.
  SmallVector<int> CompressCostMask(Info.CompressMask);
  transformScalarShuffleIndiciesToVector(getNumElements(LI0->getType()),
                                         CompressCostMask);
  // TODO: include this cost into CommonCost.
  Cost += getShuffleCost(TTI, TTI::SK_PermuteSingleSrc, Info.LoadVecTy,
                         CostKind, CompressCostMask);
  return Cost;
}

std::pair<InstructionCost, InstructionCost>
getGEPCosts(const TargetTransformInfo &TTI, ArrayRef<Value *> Ptrs,
            Value *BasePtr, unsigned Opcode, const TTI::TargetCostKind CostKind,
            Type *ScalarTy, VectorType *VecTy) {
  InstructionCost ScalarCost = 0;
  InstructionCost VecCost = 0;
  // Here we differentiate two cases: (1) when Ptrs represent a regular
  // vectorization tree node (as they are pointer arguments of scattered
  // loads) or (2) when Ptrs are the arguments of loads or stores being
  // vectorized as plane wide unit-stride load/store since all the
  // loads/stores are known to be from/to adjacent locations.
  if (Opcode == Instruction::Load || Opcode == Instruction::Store) {
    // Case 2: estimate costs for pointer related costs when vectorizing to
    // a wide load/store.
    // Scalar cost is estimated as a set of pointers with known relationship
    // between them.
    // For vector code we will use BasePtr as argument for the wide load/store
    // but we also need to account all the instructions which are going to
    // stay in vectorized code due to uses outside of these scalar
    // loads/stores.
    ScalarCost = TTI.getPointersChainCost(
        Ptrs, BasePtr, TTI::PointersChainInfo::getUnitStride(), ScalarTy,
        CostKind);

    SmallVector<const Value *> PtrsRetainedInVecCode;
    for (Value *V : Ptrs) {
      if (V == BasePtr) {
        PtrsRetainedInVecCode.push_back(V);
        continue;
      }
      auto *Ptr = dyn_cast<GetElementPtrInst>(V);
      // For simplicity assume Ptr to stay in vectorized code if it's not a
      // GEP instruction. We don't care since it's cost considered free.
      // TODO: We should check for any uses outside of vectorizable tree
      // rather than just single use.
      if (!Ptr || !Ptr->hasOneUse())
        PtrsRetainedInVecCode.push_back(V);
    }

    if (PtrsRetainedInVecCode.size() == Ptrs.size()) {
      // If all pointers stay in vectorized code then we don't have
      // any savings on that.
      return std::make_pair(TTI::TCC_Free, TTI::TCC_Free);
    }
    VecCost = TTI.getPointersChainCost(PtrsRetainedInVecCode, BasePtr,
                                       TTI::PointersChainInfo::getKnownStride(),
                                       VecTy, CostKind);
  } else {
    // Case 1: Ptrs are the arguments of loads that we are going to transform
    // into masked gather load intrinsic.
    // All the scalar GEPs will be removed as a result of vectorization.
    // For any external uses of some lanes extract element instructions will
    // be generated (which cost is estimated separately).
    TTI::PointersChainInfo PtrsInfo =
        all_of(Ptrs,
               [](const Value *V) {
                 auto *Ptr = dyn_cast<GetElementPtrInst>(V);
                 return Ptr && !Ptr->hasAllConstantIndices();
               })
            ? TTI::PointersChainInfo::getUnknownStride()
            : TTI::PointersChainInfo::getKnownStride();

    const bool IsSameBase =
        !all_of(Ptrs, IsaPred<GetElementPtrInst>) ||
        all_equal(map_range(Ptrs, [](Value *V) {
          return cast<GetElementPtrInst>(V)->getPointerOperand();
        }));
    // The GEPs of the masked gather loads are accessed with the loaded type
    // and form a chain only if the lanes share the base.
    Type *AccessTy = ScalarTy;
    if (all_of(Ptrs, [](const Value *V) {
          auto *Ptr = dyn_cast<GetElementPtrInst>(V);
          return Ptr && Ptr->hasOneUse() && isa<LoadInst>(Ptr->user_back());
        })) {
      PtrsInfo.IsSameBaseAddress = IsSameBase;
      AccessTy = Ptrs.front()->user_back()->getType();
    }
    ScalarCost =
        TTI.getPointersChainCost(Ptrs, BasePtr, PtrsInfo, AccessTy, CostKind);
    auto *BaseGEP = dyn_cast<GEPOperator>(BasePtr);
    if (!BaseGEP) {
      auto *It = find_if(Ptrs, IsaPred<GEPOperator>);
      if (It != Ptrs.end())
        BaseGEP = cast<GEPOperator>(*It);
    }
    if (!IsSameBase) {
      // The different bases are not folded into the addressing of the vector
      // access, the scaled indices are added to them.
      const DataLayout &DL = cast<Instruction>(Ptrs.front())->getDataLayout();
      Type *IdxTy = DL.getIndexType(VecTy);
      VecCost = TTI.getArithmeticInstrCost(Instruction::Add, IdxTy, CostKind);
      uint64_t Stride = DL.getTypeAllocSize(BaseGEP->getSourceElementType())
                            .getKnownMinValue();
      if (Stride != 1 && !all_of(Ptrs, [](Value *V) {
            return isa<Constant>(cast<GetElementPtrInst>(V)->getOperand(1));
          }))
        VecCost += TTI.getArithmeticInstrCost(
            isPowerOf2_64(Stride) ? Instruction::Shl : Instruction::Mul, IdxTy,
            CostKind, {}, {TTI::OK_UniformConstantValue, TTI::OP_None});
    } else if (BaseGEP) {
      SmallVector<const Value *> Indices(BaseGEP->indices());
      VecCost = TTI.getGEPCost(BaseGEP->getSourceElementType(),
                               BaseGEP->getPointerOperand(), Indices, CostKind,
                               VecTy);
    }
  }

  return std::make_pair(ScalarCost, VecCost);
}

InstructionCost getBlendedLoadCost(const TargetTransformInfo &TTI, Type *VecTy,
                                   Align Alignment, unsigned AddressSpace,
                                   const TTI::TargetCostKind CostKind) {
  Type *CmpTy = CmpInst::makeCmpResultType(VecTy);
  return 2 * TTI.getMemIntrinsicInstrCost(
                 MemIntrinsicCostAttributes(Intrinsic::masked_load, VecTy,
                                            Alignment, AddressSpace),
                 CostKind) +
         TTI.getArithmeticInstrCost(Instruction::Xor, CmpTy, CostKind) +
         TTI.getCmpSelInstrCost(Instruction::Select, VecTy, CmpTy,
                                CmpInst::BAD_ICMP_PREDICATE, CostKind);
}

InstructionCost getWidenedStridedCastCost(const TargetTransformInfo &TTI,
                                          Type *SrcTy, Type *DstTy,
                                          const DataLayout &DL,
                                          TTI::CastContextHint CCH,
                                          TTI::TargetCostKind CostKind) {
  bool ToPtr = cast<VectorType>(DstTy)->getElementType()->isPointerTy();
  if (ToPtr == cast<VectorType>(SrcTy)->getElementType()->isPointerTy())
    return TTI.getCastInstrCost(Instruction::BitCast, DstTy, SrcTy, CCH,
                                CostKind);
  // The ptr/int conversion keeps the vector shape, the bitcast transforms the
  // resulting integer vector.
  if (ToPtr) {
    Type *IntVecTy = DL.getIntPtrType(DstTy);
    return TTI.getCastInstrCost(Instruction::IntToPtr, DstTy, IntVecTy, CCH,
                                CostKind) +
           TTI.getCastInstrCost(Instruction::BitCast, IntVecTy, SrcTy, CCH,
                                CostKind);
  }
  Type *IntVecTy = DL.getIntPtrType(SrcTy);
  return TTI.getCastInstrCost(Instruction::PtrToInt, IntVecTy, SrcTy, CCH,
                              CostKind) +
         TTI.getCastInstrCost(Instruction::BitCast, DstTy, IntVecTy, CCH,
                              CostKind);
}

InstructionCost getDemotedTypeCastCost(const TargetTransformInfo &TTI,
                                       VectorType *VecTy,
                                       const std::pair<uint64_t, bool> &MinBW,
                                       TTI::CastContextHint CCH,
                                       TTI::TargetCostKind CostKind) {
  unsigned BWSz = MinBW.first;
  unsigned DstBWSz = VecTy->getScalarSizeInBits();
  unsigned VecOpcode;
  if (DstBWSz < BWSz)
    VecOpcode = Instruction::Trunc;
  else
    VecOpcode = MinBW.second ? Instruction::SExt : Instruction::ZExt;
  return TTI.getCastInstrCost(VecOpcode, VecTy, VecTy->getWithNewBitWidth(BWSz),
                              CCH, CostKind);
}

InstructionCost getMaskedDivRemCost(const TargetTransformInfo &TTI, bool ReVec,
                                    unsigned Opcode, Type *ScalarTy,
                                    unsigned NumElts,
                                    const TTI::TargetCostKind CostKind,
                                    FixedVectorType **PaddedTy) {
  FixedVectorType *PaddedVecTy =
      getMaskedDivRemType(TTI, Opcode, ScalarTy, NumElts, ReVec);
  if (!PaddedVecTy)
    return InstructionCost::getInvalid();
  // One mask bit per element of the padded vector, not per padded lane.
  auto *MaskTy =
      FixedVectorType::get(IntegerType::getInt1Ty(ScalarTy->getContext()),
                           PaddedVecTy->getNumElements());
  InstructionCost DirectCost = TTI.getArithmeticInstrCost(
      Opcode, getWidenedType(ScalarTy, NumElts), CostKind);
  IntrinsicCostAttributes ICA(getMaskedDivRemIntrinsic(Opcode), PaddedVecTy,
                              {PaddedVecTy, PaddedVecTy, MaskTy});
  InstructionCost MaskedCost = TTI.getIntrinsicInstrCost(ICA, CostKind);
  if (!MaskedCost.isValid() || MaskedCost >= DirectCost)
    return InstructionCost::getInvalid();
  if (PaddedTy)
    *PaddedTy = PaddedVecTy;
  return MaskedCost;
}

InstructionCost
getScalarizationOverhead(const TargetTransformInfo &TTI, bool ReVec,
                         Type *ScalarTy, VectorType *Ty,
                         const APInt &DemandedElts, bool Insert, bool Extract,
                         const TTI::TargetCostKind CostKind, bool ForPoisonSrc,
                         ArrayRef<Value *> VL, TTI::VectorInstrContext VIC) {
  assert(!isa<ScalableVectorType>(Ty) &&
         "ScalableVectorType is not supported.");
  assert(getNumElements(ScalarTy) * DemandedElts.getBitWidth() ==
             getNumElements(Ty) &&
         "Incorrect usage.");
  if (auto *VecTy = dyn_cast<FixedVectorType>(ScalarTy)) {
    assert(ReVec && "Only supported by REVEC.");
    // If ScalarTy is FixedVectorType, we should use CreateInsertVector instead
    // of CreateInsertElement.
    unsigned ScalarTyNumElements = VecTy->getNumElements();
    InstructionCost Cost = 0;
    for (unsigned I : seq(DemandedElts.getBitWidth())) {
      if (!DemandedElts[I])
        continue;
      if (Insert)
        Cost += getShuffleCost(TTI, TTI::SK_InsertSubvector, Ty, CostKind, {},
                               I * ScalarTyNumElements, VecTy);
      if (Extract)
        Cost += getShuffleCost(TTI, TTI::SK_ExtractSubvector, Ty, CostKind, {},
                               I * ScalarTyNumElements, VecTy);
    }
    return Cost;
  }
  return TTI.getScalarizationOverhead(Ty, DemandedElts, Insert, Extract,
                                      CostKind, ForPoisonSrc, VL, VIC);
}

InstructionCost getVectorInstrCost(
    const TargetTransformInfo &TTI, bool ReVec, Type *ScalarTy, unsigned Opcode,
    Type *Val, const TTI::TargetCostKind CostKind, unsigned Index,
    Value *Scalar,
    ArrayRef<std::tuple<Value *, User *, unsigned>> ScalarUserAndIdx,
    TTI::VectorInstrContext VIC) {
  if (Opcode == Instruction::ExtractElement) {
    if (auto *VecTy = dyn_cast<FixedVectorType>(ScalarTy)) {
      assert(ReVec && "Only supported by REVEC.");
      assert(isa<VectorType>(Val) && "Val must be a vector type.");
      return getShuffleCost(TTI, TTI::SK_ExtractSubvector,
                            cast<VectorType>(Val), CostKind, {},
                            Index * VecTy->getNumElements(), VecTy);
    }
  }
  return TTI.getVectorInstrCost(Opcode, Val, CostKind, Index, Scalar,
                                ScalarUserAndIdx, VIC);
}

InstructionCost getExtractWithExtendCost(const TargetTransformInfo &TTI,
                                         bool ReVec, unsigned Opcode, Type *Dst,
                                         VectorType *VecTy, unsigned Index,
                                         const TTI::TargetCostKind CostKind) {
  if (isVectorizedTy(Dst)) {
    assert(ReVec && "Only supported by REVEC.");
    auto *SubTp = cast<FixedVectorType>(
        getWidenedType(toScalarizedTy(VecTy), getNumElements(Dst)));
    return getShuffleCost(TTI, TTI::SK_ExtractSubvector, VecTy, CostKind, {},
                          Index * getNumElements(Dst), SubTp) +
           TTI.getCastInstrCost(Opcode, Dst, SubTp, TTI::CastContextHint::None,
                                CostKind);
  }
  return TTI.getExtractWithExtendCost(Opcode, Dst, VecTy, Index, CostKind);
}

/// Returns the cast context hint for the trunc of the booleanized reduction
/// result, which inherits the uses of the reduction root \p Root.
static TTI::CastContextHint getBoolReduxResultCCH(const Value *Root) {
  if (!Root->hasOneUse())
    return TTI::CastContextHint::None;
  const Value *U = *Root->user_begin();
  if (isa<StoreInst>(U))
    return TTI::CastContextHint::Normal;
  if (match(U, m_Intrinsic<Intrinsic::masked_store>()))
    return TTI::CastContextHint::Masked;
  if (match(U, m_Intrinsic<Intrinsic::masked_scatter>()))
    return TTI::CastContextHint::GatherScatter;
  return TTI::CastContextHint::None;
}

InstructionCost getBoolReduxWideRdxCost(const TargetTransformInfo &TTI,
                                        RecurKind RdxKind,
                                        FixedVectorType *VecTy,
                                        const Value *Root, FastMathFlags FMF,
                                        const TTI::TargetCostKind CostKind) {
  Type *I1Ty = Type::getInt1Ty(VecTy->getContext());
  return TTI.getArithmeticReductionCost(
             RecurrenceDescriptor::getOpcode(RdxKind), VecTy, FMF, CostKind) +
         TTI.getCastInstrCost(Instruction::Trunc, I1Ty, VecTy->getScalarType(),
                              getBoolReduxResultCCH(Root), CostKind);
}

InstructionCost getBoolReduxBitcastCmpCost(const TargetTransformInfo &TTI,
                                           RecurKind RdxKind,
                                           FixedVectorType *VecTy,
                                           const Value *Root,
                                           ArrayRef<Instruction *> ChainInsts,
                                           const TTI::TargetCostKind CostKind) {
  // The new instructions are costed in the context of the replaced cast chain
  // instructions.
  auto TruncIt =
      find_if(ChainInsts, [](Instruction *I) { return isa<TruncInst>(I); });
  const Instruction *TruncI = TruncIt == ChainInsts.end() ? nullptr : *TruncIt;
  auto CmpIt =
      find_if(ChainInsts, [](Instruction *I) { return isa<ICmpInst>(I); });
  const Instruction *CmpI = CmpIt == ChainInsts.end() ? nullptr : *CmpIt;
  unsigned VF = VecTy->getNumElements();
  auto *I1VecTy =
      FixedVectorType::get(Type::getInt1Ty(VecTy->getContext()), VF);
  Type *IntTy = IntegerType::get(VecTy->getContext(), VF);
  Constant *CmpRHS = RdxKind == RecurKind::And
                         ? Constant::getAllOnesValue(IntTy)
                         : Constant::getNullValue(IntTy);
  return TTI.getCastInstrCost(Instruction::Trunc, I1VecTy, VecTy,
                              TTI.getCastContextHint(TruncI), CostKind,
                              TruncI) +
         TTI.getCastInstrCost(Instruction::BitCast, IntTy, I1VecTy,
                              TTI.getCastContextHint(TruncI), CostKind) +
         TTI.getCmpSelInstrCost(
             Instruction::ICmp, IntTy, CmpInst::makeCmpResultType(IntTy),
             RdxKind == RecurKind::And ? CmpInst::ICMP_EQ : CmpInst::ICMP_NE,
             CostKind, TTI.getOperandInfo(Root), TTI.getOperandInfo(CmpRHS),
             CmpI);
}

static InstructionCost
getBoolLogicRdxBitcastCost(RecurKind Kind, const TargetTransformInfo &TTI,
                           FixedVectorType *VectorTy, TTI::CastContextHint Ctx,
                           TTI::TargetCostKind CostKind) {
  assert((Kind == RecurKind::And || Kind == RecurKind::Or) &&
         VectorTy->getElementType()->isIntegerTy(1) &&
         "Expected and/or reduction of i1");
  auto *IntTy =
      IntegerType::get(VectorTy->getContext(), getNumElements(VectorTy));
  CmpInst::Predicate Pred =
      Kind == RecurKind::And ? CmpInst::ICMP_EQ : CmpInst::ICMP_NE;
  // The compare is against the all-ones (and) or zero (or) constant.
  return TTI.getCastInstrCost(Instruction::BitCast, IntTy, VectorTy, Ctx,
                              CostKind) +
         TTI.getCmpSelInstrCost(Instruction::ICmp, IntTy,
                                CmpInst::makeCmpResultType(IntTy), Pred,
                                CostKind, /*Op1Info=*/{},
                                {TTI::OK_UniformConstantValue, TTI::OP_None});
}

std::pair<InstructionCost, bool>
getI1ReductionCost(RecurKind Kind, const TargetTransformInfo &TTI,
                   FixedVectorType *VectorTy, Type *ScalarTy,
                   TTI::CastContextHint Ctx, TTI::TargetCostKind CostKind) {
  unsigned RdxOpcode = RecurrenceDescriptor::getOpcode(Kind);
  if (Kind == RecurKind::And || Kind == RecurKind::Or) {
    InstructionCost RdxCost = TTI.getArithmeticReductionCost(
        RdxOpcode, VectorTy, std::nullopt, CostKind);
    InstructionCost BitcastCost =
        getBoolLogicRdxBitcastCost(Kind, TTI, VectorTy, Ctx, CostKind);
    return {std::min(RdxCost, BitcastCost), BitcastCost < RdxCost};
  }
  assert(Kind == RecurKind::Add && !ScalarTy->isIntegerTy(1) &&
         "Expected add reduction of zexted i1 values");
  // The bitcast+ctpop form is estimated as the cheaper of the extended
  // reduction cost, which models it for the zexted i1 add reduction, and the
  // explicitly priced components, including the cast of the ctpop result to
  // the destination type.
  auto *IntTy =
      IntegerType::get(VectorTy->getContext(), getNumElements(VectorTy));
  InstructionCost ExplicitCost =
      TTI.getCastInstrCost(Instruction::BitCast, IntTy, VectorTy, Ctx,
                           CostKind) +
      TTI.getIntrinsicInstrCost(
          IntrinsicCostAttributes(Intrinsic::ctpop, IntTy, {IntTy}), CostKind);
  if (IntTy != ScalarTy)
    ExplicitCost += TTI.getCastInstrCost(IntTy->getBitWidth() <
                                                 ScalarTy->getIntegerBitWidth()
                                             ? Instruction::ZExt
                                             : Instruction::Trunc,
                                         ScalarTy, IntTy, Ctx, CostKind);
  InstructionCost CtpopCost = std::min(
      TTI.getExtendedReductionCost(RdxOpcode, /*IsUnsigned=*/true, ScalarTy,
                                   VectorTy, std::nullopt, CostKind),
      ExplicitCost);
  // The plain form is the zext to the wide vector type plus the reduction.
  auto *ExtTy = VectorType::get(ScalarTy, VectorTy);
  InstructionCost ExtRdxCost =
      TTI.getCastInstrCost(Instruction::ZExt, ExtTy, VectorTy, Ctx, CostKind) +
      TTI.getArithmeticReductionCost(RdxOpcode, ExtTy, std::nullopt, CostKind);
  return {std::min(ExtRdxCost, CtpopCost), CtpopCost <= ExtRdxCost};
}

InstructionCost getBitPackCost(const TargetTransformInfo &TTI,
                               FixedVectorType *SrcTy, Type *ResultTy,
                               const BitPackInfo &Info, unsigned ZExtSrcWidth,
                               TTI::CastContextHint CCH,
                               TTI::TargetCostKind CostKind,
                               const TargetLibraryInfo *TLI,
                               const Instruction *CtxI, unsigned &ShiftWidth) {
  unsigned BitWidth = SrcTy->getScalarSizeInBits();
  unsigned NumElts = SrcTy->getNumElements();
  uint64_t MaxAmt = *max_element(Info.LShrAmts);
  // The shift amounts form a constant vector.
  TTI::OperandValueInfo ShiftAmtInfo = {
      all_equal(Info.LShrAmts) ? TTI::OK_UniformConstantValue
                               : TTI::OK_NonUniformConstantValue,
      all_of(Info.LShrAmts,
             [](uint64_t A) { return A == 0 || isPowerOf2_64(A); })
          ? TTI::OP_PowerOf2
          : TTI::OP_None};
  // After the shift the field content of each lane sits in the low bits of
  // the lane, so the packing is a single byte shuffle of the shifted lanes.
  // Pick the cheapest shift width: the narrowest type still holding the field
  // content is not always the cheapest (e.g. missing narrow variable shifts).
  Type *Int8Ty = Type::getInt8Ty(SrcTy->getContext());
  assert(BitWidth % 8 == 0 &&
         "The byte-multiple field width divides the result bit width.");
  unsigned OutBytes = ResultTy->getScalarSizeInBits() / 8;
  auto *PackTy = FixedVectorType::get(Int8Ty, OutBytes);
  unsigned MinShiftWidth = 8;
  while (MinShiftWidth < MaxAmt + Info.FieldWidth)
    MinShiftWidth *= 2;
  bool IsReversed = equal(Info.LaneOfField, reverse(seq<unsigned>(NumElts)));
  bool IsTrunc = IsReversed || equal(Info.LaneOfField, seq<unsigned>(NumElts));
  auto *FieldTy = FixedVectorType::get(
      IntegerType::get(SrcTy->getContext(), Info.FieldWidth), NumElts);
  // Keep the source load context only when no trunc, shift, or general shuffle
  // sits between the source and the bitcast.
  TTI::CastContextHint BitCastCCH = TTI::CastContextHint::None;
  if (IsTrunc && !Info.needsShift() && Info.FieldWidth == BitWidth)
    BitCastCCH = IsReversed && Info.FieldWidth != 8
                     ? TTI::getReversedCastContextHint(CCH)
                     : CCH;
  InstructionCost NewCost = InstructionCost::getInvalid();
  ShiftWidth = 0;
  for (unsigned W2 = MinShiftWidth; W2 <= BitWidth; W2 *= 2) {
    auto *ShiftTy = FixedVectorType::get(
        IntegerType::get(SrcTy->getContext(), W2), NumElts);
    unsigned BytesPerLane = W2 / 8;
    unsigned InBytes = NumElts * BytesPerLane;
    SmallVector<int> Mask =
        getBitPackMask(Info, OutBytes, NumElts, BytesPerLane);
    InstructionCost C = TTI.getCastInstrCost(Instruction::BitCast, ResultTy,
                                             PackTy, BitCastCCH, CostKind);
    if (IsTrunc) {
      // Fields in lane order, possibly reversed, are a truncation of the
      // shifted lanes. A reversal of byte fields is a bswap.
      if (Info.FieldWidth < W2)
        C += TTI.getCastInstrCost(Instruction::Trunc, FieldTy, ShiftTy,
                                  TTI::CastContextHint::None, CostKind);
      if (IsReversed && Info.FieldWidth == 8) {
        IntrinsicCostAttributes CostAttrs(Intrinsic::bswap, ResultTy,
                                          {ResultTy});
        C += TTI.getIntrinsicInstrCost(CostAttrs, CostKind);
      } else if (IsReversed) {
        C += TTI.getShuffleCost(TargetTransformInfo::SK_Reverse, FieldTy,
                                FieldTy, CostKind);
      }
    } else {
      // A narrowing shuffle is a shuffle at the source width followed by an
      // extract of the low elements.
      auto *SrcByteTy = FixedVectorType::get(Int8Ty, InBytes);
      SmallVector<int> WideMask(Mask);
      WideMask.resize(std::max(InBytes, OutBytes), PoisonMaskElem);
      C += TTI.getShuffleCost(
          is_contained(Info.LaneOfField, BitPackInfo::NoLane)
              ? TargetTransformInfo::SK_PermuteTwoSrc
              : TargetTransformInfo::SK_PermuteSingleSrc,
          FixedVectorType::get(Int8Ty, WideMask.size()), SrcByteTy, CostKind,
          WideMask, /*Index=*/0, /*SubTp=*/nullptr, /*Args=*/{}, CtxI);
      if (InBytes > OutBytes)
        C += TTI.getShuffleCost(TargetTransformInfo::SK_ExtractSubvector,
                                PackTy, SrcByteTy, CostKind, /*Mask=*/{},
                                /*Index=*/0, PackTy, /*Args=*/{}, CtxI);
    }
    if (W2 != BitWidth && W2 != ZExtSrcWidth)
      C += TTI.getCastInstrCost(Instruction::Trunc, ShiftTy, SrcTy, CCH,
                                CostKind);
    if (Info.needsShift())
      C += TTI.getArithmeticInstrCost(Instruction::LShr, ShiftTy, CostKind,
                                      /*Opd1Info=*/{}, ShiftAmtInfo,
                                      /*Args=*/{}, CtxI, TLI);
    if (C.isValid() && (!NewCost.isValid() || C < NewCost)) {
      NewCost = C;
      ShiftWidth = W2;
    }
  }
  return NewCost;
}

InstructionCost getBoolBitmaskCost(const TargetTransformInfo &TTI,
                                   bool NeedMask, Type *NarrowScalarTy,
                                   Type *WideTy, unsigned VF,
                                   ArrayRef<int> PermMask, const Value *Root,
                                   const TTI::TargetCostKind CostKind) {
  auto *NarrowVecTy = cast<VectorType>(getWidenedType(NarrowScalarTy, VF));
  Type *CmpTy = CmpInst::makeCmpResultType(NarrowVecTy);
  auto *MaskTy = IntegerType::get(WideTy->getContext(), VF);
  // The result cast inherits the uses of the reduction root.
  TTI::CastContextHint CCH = getBoolReduxResultCCH(Root);
  const auto *CtxI = cast<Instruction>(Root);
  InstructionCost Cost = 0;
  if (NeedMask)
    Cost += TTI.getArithmeticInstrCost(
        Instruction::And, NarrowVecTy, CostKind,
        {TTI::OK_AnyValue, TTI::OP_None},
        {TTI::OK_NonUniformConstantValue, TTI::OP_None}, {}, CtxI);
  if (!ShuffleVectorInst::isIdentityMask(PermMask, VF))
    Cost += getShuffleCost(TTI, TTI::SK_PermuteSingleSrc, NarrowVecTy, CostKind,
                           PermMask);
  if (!NarrowScalarTy->isIntegerTy(1))
    Cost += TTI.getCmpSelInstrCost(
        Instruction::ICmp, NarrowVecTy, CmpTy, CmpInst::ICMP_NE, CostKind,
        {TTI::OK_AnyValue, TTI::OP_None},
        {TTI::OK_UniformConstantValue, TTI::OP_None});
  // Only the final cast inherits the uses of the reduction root.
  Cost += TTI.getCastInstrCost(
      Instruction::BitCast, MaskTy, CmpTy,
      MaskTy == WideTy ? CCH : TTI::CastContextHint::None, CostKind);
  if (MaskTy != WideTy)
    Cost +=
        TTI.getCastInstrCost(Instruction::ZExt, WideTy, MaskTy, CCH, CostKind);
  return Cost;
}

InstructionCost getNarrowedLeafOpsCost(
    const TargetTransformInfo &TTI,
    const SmallDenseMap<Value *, NarrowedLeafInfo> &NarrowedLeafShifts,
    VectorType *NarrowVecTy, VectorType *WideVecTy, const Instruction *CtxI,
    const TTI::TargetCostKind CostKind) {
  InstructionCost Cost = 0;
  if (any_of(NarrowedLeafShifts,
             [](const auto &P) { return P.second.Shift != 0; }))
    Cost += TTI.getArithmeticInstrCost(
        Instruction::Shl, WideVecTy, CostKind, {TTI::OK_AnyValue, TTI::OP_None},
        {TTI::OK_NonUniformConstantValue, TTI::OP_None}, {}, CtxI);
  if (any_of(NarrowedLeafShifts,
             [](const auto &P) { return !P.second.Mask.isAllOnes(); }))
    Cost += TTI.getArithmeticInstrCost(
        Instruction::And, NarrowVecTy, CostKind,
        {TTI::OK_AnyValue, TTI::OP_None},
        {TTI::OK_NonUniformConstantValue, TTI::OP_None}, {}, CtxI);
  return Cost;
}

SmallVector<Type *> buildIntrinsicArgTypes(const CallInst *CI,
                                           const Intrinsic::ID ID,
                                           const unsigned VF, unsigned MinBW,
                                           const TargetTransformInfo &TTI) {
  SmallVector<Type *> ArgTys;
  for (auto [Idx, Arg] : enumerate(CI->args())) {
    if (ID != Intrinsic::not_intrinsic) {
      if (isVectorIntrinsicWithScalarOpAtArg(ID, Idx, &TTI)) {
        ArgTys.push_back(Arg->getType());
        continue;
      }
      if (MinBW > 0) {
        ArgTys.push_back(
            getWidenedType(IntegerType::get(CI->getContext(), MinBW), VF));
        continue;
      }
    }
    ArgTys.push_back(getWidenedType(Arg->getType(), VF));
  }
  return ArgTys;
}

std::pair<InstructionCost, InstructionCost>
getVectorCallCosts(CallInst *CI, Type *VecTy, const TargetTransformInfo &TTI,
                   const TargetLibraryInfo &TLI, ArrayRef<Type *> ArgTys,
                   const TTI::TargetCostKind CostKind, ArrayRef<Value *> VL,
                   ScalarEvolution &SE, bool AllowLinear) {
  Intrinsic::ID ID = getVectorIntrinsicIDForCall(CI, &TLI);
  auto LibCost = InstructionCost::getInvalid();
  unsigned VF = getNumElements(VecTy);
  // The demoted calls and the intrinsics with scalar operands are vectorized
  // as intrinsics, not as vector function calls.
  std::optional<VFInfo> Variant;
  if (ID == Intrinsic::not_intrinsic ||
      ((!CI->getType()->isIntOrIntVectorTy() ||
        VecTy->getScalarType() == CI->getType()->getScalarType()) &&
       none_of(seq<unsigned>(CI->arg_size()), [&](unsigned Idx) {
         return isVectorIntrinsicWithScalarOpAtArg(ID, Idx, &TTI);
       })))
    Variant = getCallVectorVariant(CI, VF, VL, SE, TLI, AllowLinear);
  if (Variant) {
    // Calculate the cost of the vector library call.
    // If the corresponding vector call is cheaper, return its cost.
    // The linear arguments are passed as the scalars.
    SmallVector<Type *> LibArgTys(ArgTys);
    for (const VFParameter &P : Variant->Shape.Parameters)
      if (P.ParamKind == VFParamKind::OMP_Linear)
        LibArgTys[P.ParamPos] = CI->getArgOperand(P.ParamPos)->getType();
    Type *RetTy = CI->getType()->isVoidTy() ? CI->getType() : VecTy;
    LibCost = TTI.getCallInstrCost(nullptr, RetTy, LibArgTys, CostKind);
    // The padded lanes are added to the arguments and dropped from the result.
    unsigned PaddedVF = Variant->Shape.VF.getFixedValue();
    if (PaddedVF > VF) {
      SmallVector<int> WidenMask = createPaddingMask(VF, PaddedVF);
      for (auto *ArgTy : make_isa_range<VectorType>(ArgTys)) {
        LibCost += TTI.getShuffleCost(
            TTI::SK_PermuteSingleSrc,
            FixedVectorType::get(ArgTy->getScalarType(), PaddedVF), ArgTy,
            CostKind, WidenMask);
      }
      if (!RetTy->isVoidTy())
        LibCost += TTI.getShuffleCost(
            TTI::SK_PermuteSingleSrc, cast<VectorType>(VecTy),
            FixedVectorType::get(VecTy->getScalarType(), PaddedVF), CostKind,
            createSequentialMask(0, VF, 0));
    }
  }

  // Calculate the cost of the vector intrinsic call.
  FastMathFlags FMF;
  if (auto *FPCI = dyn_cast<FPMathOperator>(CI))
    FMF = FPCI->getFastMathFlags();
  const InstructionCost ScalarLimit = 10000;
  IntrinsicCostAttributes CostAttrs(ID, VecTy, ArgTys, FMF,
                                    dyn_cast<IntrinsicInst>(CI),
                                    LibCost.isValid() ? LibCost : ScalarLimit);
  auto IntrinsicCost = TTI.getIntrinsicInstrCost(CostAttrs, CostKind);
  if (LibCost.isValid()) {
    if (IntrinsicCost > LibCost)
      IntrinsicCost = InstructionCost::getInvalid();
  } else if (IntrinsicCost > ScalarLimit) {
    // A type-based query always scalarizes struct-returning intrinsics (e.g.
    // llvm.sincos), which do not have a VFDatabase name mapping. Retry with an
    // argument-aware query (as the loop vectorizer does) so such lowerings are
    // taken into account.
    SmallVector<const Value *> Args(CI->args());
    IntrinsicCostAttributes ArgAwareAttrs(
        ID, VecTy, Args, ArgTys, FMF, dyn_cast<IntrinsicInst>(CI), ScalarLimit);
    IntrinsicCost = TTI.getIntrinsicInstrCost(ArgAwareAttrs, CostKind);
    if (IntrinsicCost > ScalarLimit)
      IntrinsicCost = InstructionCost::getInvalid();
  }
  if (ID == Intrinsic::sincos &&
      shouldSplitVectorSinCos(TLI,
                              CI->getArgOperand(0)->getType()->getScalarType(),
                              ElementCount::getFixed(VF), CI->getModule()))
    IntrinsicCost =
        2 * TTI.getCallInstrCost(nullptr, ArgTys.front(), ArgTys, CostKind);

  return {IntrinsicCost, LibCost};
}

/// \returns the reciprocal-throughput cost of \p I widened to \p VF lanes (an
/// arithmetic op or a vectorizable call).
static InstructionCost getVectorOpCost(Instruction *I, unsigned VF,
                                       const TargetTransformInfo &TTI,
                                       const TargetLibraryInfo &TLI,
                                       ScalarEvolution &SE,
                                       const TTI::TargetCostKind CostKind) {
  assert((isa<BinaryOperator, CallInst>(I)) &&
         "getVectorOpCost expects an arithmetic op or a vectorizable call.");
  Type *VecTy = getWidenedType(I->getType(), VF);
  if (auto *CI = dyn_cast<CallInst>(I)) {
    Intrinsic::ID ID = getVectorIntrinsicIDForCall(CI, &TLI);
    SmallVector<Type *> ArgTys = buildIntrinsicArgTypes(CI, ID, VF, 0, TTI);
    auto [IntrCost, LibCost] =
        getVectorCallCosts(CI, VecTy, TTI, TLI, ArgTys, CostKind,
                           /*VL=*/{}, SE);
    return std::min(IntrCost, LibCost);
  }
  SmallVector<const Value *, 2> Args{I->getOperand(0), I->getOperand(1)};
  return TTI.getArithmeticInstrCost(
      I->getOpcode(), VecTy, CostKind, TTI::getOperandInfo(I->getOperand(0)),
      TTI::getOperandInfo(I->getOperand(1)), Args, I);
}

/// Packs a type's kind and scalar width into one key, so an opcode/intrinsic
/// id reused across scalar widths (e.g. fdiv float vs. fdiv double) is cached
/// per width instead of sharing one verdict.
static unsigned getPoorThroughputTypeKey(Type *Ty) {
  return (static_cast<unsigned>(Ty->getTypeID()) << 16) |
         Ty->getScalarSizeInBits();
}

bool isPoorThroughputOp(bool ReVec, Instruction *I,
                        const TargetTransformInfo &TTI,
                        const TargetLibraryInfo &TLI, ScalarEvolution &SE,
                        PoorThroughputOpCache &Cache,
                        const TTI::TargetCostKind CostKind,
                        unsigned MaxVecRegSize) {
  if (!isa<BinaryOperator, CallInst>(I))
    return false;
  Type *Ty = I->getType();
  if ((Ty->isVectorTy() && !ReVec) || Ty->isAggregateType() ||
      !isValidElementType(Ty, ReVec))
    return false;
  auto Analyze = [&]() {
    InstructionCost ScalarCost = TTI.getInstructionCost(I, CostKind);
    if (ScalarCost < TTI::TCC_Expensive)
      return false;
    constexpr unsigned MinVF = 2;
    if (getVectorOpCost(I, MinVF, TTI, TLI, SE, CostKind) < ScalarCost * MinVF)
      return true;
    // Some ops (e.g. div by constant) scalarize at VF=2 but have a cheap
    // vector form at the full register width.
    unsigned TyBits = Ty->getPrimitiveSizeInBits().getFixedValue();
    unsigned MaxVF = TyBits ? llvm::bit_floor(MaxVecRegSize / TyBits) : 0;
    return MaxVF > MinVF && getVectorOpCost(I, MaxVF, TTI, TLI, SE, CostKind) <
                                ScalarCost * MaxVF;
  };
  auto CheckCached = [&](bool IsCheap, llvm::function_ref<void()> MarkCheap) {
    if (IsCheap)
      return false;
    if (Analyze())
      return true;
    MarkCheap();
    return false;
  };
  if (auto *CI = dyn_cast<CallInst>(I)) {
    if (any_of(CI->args(), [&](const Value *Arg) {
          return !isValidElementType(Arg->getType(), ReVec);
        }))
      return false;
    // A call, used only as a select operand, may get the values rejected by the
    // select condition, which the vector library call handles on its slow path.
    if (!CI->use_empty() && !CI->hasNUsesOrMore(UsesLimit) &&
        all_of(CI->users(), [&](User *U) {
          return match(
              U, m_Select(m_Unless(m_Specific(CI)), m_Value(), m_Value()));
        }))
      return false;
    if (Intrinsic::ID ID = getVectorIntrinsicIDForCall(CI, &TLI)) {
      auto Key = std::make_pair(ID, getPoorThroughputTypeKey(Ty));
      return CheckCached(Cache.CheapIntrinsics.contains(Key),
                         [&] { Cache.CheapIntrinsics.insert(Key); });
    }
    // A call without the vector variants is never vectorized.
    if (VFDatabase::getMappings(*CI).empty())
      return false;
    const Function *Callee = CI->getCalledFunction();
    if (!Callee)
      return Analyze();
    return CheckCached(Cache.CheapCallees.contains(Callee),
                       [&] { Cache.CheapCallees.insert(Callee); });
  }
  auto Key = std::make_pair(I->getOpcode(), getPoorThroughputTypeKey(Ty));
  return CheckCached(Cache.CheapOpcodes.contains(Key),
                     [&] { Cache.CheapOpcodes.insert(Key); });
}

bool isFusableFMulOperand(Value *Op, Instruction *I,
                          const TargetTransformInfo &TTI) {
  Instruction *FMul;
  if (!match(Op, m_Instruction(FMul, m_OneUse(m_AllowContract(
                                         m_FMul(m_Value(), m_Value()))))))
    return false;
  if (FMul->getParent() == I->getParent())
    return true;
  SmallVector<Use *> OpsToSink;
  return TTI.isProfitableToSinkOperands(I, OpsToSink) &&
         any_of(OpsToSink, [&](const Use *U) { return U->get() == FMul; });
}

bool hasHighRegisterPressure(unsigned ScheduleBudget, const BasicBlock &BB,
                             Type *Ty, const TargetTransformInfo &TTI) {
  if (hasNItemsOrMore(BB, ScheduleBudget))
    return false;
  const unsigned NumRegs = TTI.getNumberOfRegisters(
      TTI.getRegisterClassForType(/*Vector=*/false, Ty));
  auto IsLiveCandidate = [&](const Value *V) {
    return isa<Instruction, Argument>(V) && V->getType()->getScalarType() == Ty;
  };
  SmallPtrSet<const Value *, 32> Live;
  for (const Instruction &I : reverse(BB)) {
    // The operands of the PHIs are live in the predecessors.
    if (isa<PHINode>(I))
      break;
    Live.erase(&I);
    Live.insert_range(make_filter_range(I.operand_values(), IsLiveCandidate));
    if (Live.size() > NumRegs)
      return true;
  }
  return false;
}

SmallBitVector selectBSwapGathers(
    ArrayRef<SmallVector<Value *>> GatheredScalars, const DataLayout &DL,
    const TargetTransformInfo &TTI, bool ReVec,
    TargetTransformInfo::TargetCostKind CostKind,
    function_ref<std::optional<
        std::tuple<const void *, FixedVectorType *, unsigned>>(Value *)>
        GetVectorizedSource) {
  struct SourceVector {
    FixedVectorType *VecTy = nullptr;
    APInt DemandedElts;
    InstructionCost Cost = 0;
    SmallVector<unsigned> Gathers;
  };
  SmallDenseMap<const void *, SourceVector> SourceVectors;
  SmallBitVector BSwapGathers(GatheredScalars.size());
  for (auto [Idx, VL] : enumerate(GatheredScalars)) {
    std::optional<std::tuple<Value *, unsigned, SmallVector<int>>> Fields =
        matchGatheredExtractedFields(VL, DL);
    if (!Fields)
      continue;
    auto &[Src, FieldWidth, Mask] = *Fields;
    Type *SrcTy = Src->getType();
    unsigned NumFields = SrcTy->getIntegerBitWidth() / FieldWidth;
    if (FieldWidth != 8 || NumFields % 2 != 0 ||
        !ShuffleVectorInst::isReverseMask(Mask, NumFields))
      continue;
    Type *ByteTy = Type::getInt8Ty(SrcTy->getContext());
    auto *FieldVecTy = cast<VectorType>(getWidenedType(ByteTy, NumFields));
    IntrinsicCostAttributes CostAttrs(Intrinsic::bswap, SrcTy, {SrcTy});
    InstructionCost BSwapCost = TTI.getIntrinsicInstrCost(CostAttrs, CostKind);
    InstructionCost PermuteCost = getShuffleCost(TTI, TTI::SK_PermuteSingleSrc,
                                                 FieldVecTy, CostKind, Mask);
    std::optional<std::tuple<const void *, FixedVectorType *, unsigned>>
        Source = GetVectorizedSource(Src);
    if (!Source)
      if (std::optional<unsigned> Lane = getElementIndex(Src)) {
        auto *EE = cast<ExtractElementInst>(Src);
        Source = std::make_tuple(
            EE->getVectorOperand(),
            cast<FixedVectorType>(EE->getVectorOperandType()), *Lane);
      }
    if (!Source) {
      if (BSwapCost <= PermuteCost)
        BSwapGathers.set(Idx);
      continue;
    }
    auto &[Vec, VecTy, Lane] = *Source;
    // The bytes of the scalar are either extracted from the vector as a
    // subvector and permuted, or permuted from the whole vector directly.
    auto *VecBytesTy = cast<VectorType>(
        getWidenedType(ByteTy, NumFields * VecTy->getNumElements()));
    for (int &I : Mask)
      if (I != PoisonMaskElem)
        I += Lane * NumFields;
    PermuteCost =
        std::min(PermuteCost + getShuffleCost(TTI, TTI::SK_ExtractSubvector,
                                              VecBytesTy, CostKind, {},
                                              Lane * NumFields, FieldVecTy),
                 getShuffleCost(TTI, TTI::SK_PermuteSingleSrc, VecBytesTy,
                                CostKind, Mask));
    auto [It, Inserted] = SourceVectors.try_emplace(Vec);
    SourceVector &Info = It->second;
    if (Inserted) {
      Info.VecTy = VecTy;
      Info.DemandedElts = APInt::getZero(VecTy->getNumElements());
    }
    Info.DemandedElts.setBit(Lane);
    Info.Cost += BSwapCost - PermuteCost;
    Info.Gathers.push_back(Idx);
  }
  for (const SourceVector &Info : make_second_range(SourceVectors)) {
    InstructionCost ExtractCost = getScalarizationOverhead(
        TTI, ReVec, Info.VecTy->getElementType(), Info.VecTy, Info.DemandedElts,
        /*Insert=*/false, /*Extract=*/true, CostKind);
    if (Info.Cost + ExtractCost <= 0)
      for (unsigned Idx : Info.Gathers)
        BSwapGathers.set(Idx);
  }
  return BSwapGathers;
}
} // namespace llvm::slpvectorizer
