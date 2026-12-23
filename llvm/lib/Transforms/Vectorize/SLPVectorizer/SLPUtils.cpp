//===- SLPUtils.cpp - SLP Vectorizer free utility helpers -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SLPUtils.h"
#include "SLPMemoryUtils.h"
#include "SLPTypeUtils.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ScalarEvolutionExpressions.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Analysis/VectorUtils.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DebugLoc.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/VectorTypeUtils.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>

using namespace llvm;
using namespace llvm::PatternMatch;

namespace llvm::slpvectorizer {

bool isConstant(Value *V) {
  return isa<Constant>(V) && !isa<ConstantExpr, GlobalValue>(V);
}

Constant *getReassocIdentity(unsigned Opcode, Type *Ty, bool Negated) {
  // Subtracting -0.0 turns a -0.0 total into +0.0.
  if (Negated && Opcode == Instruction::FAdd)
    Opcode = Instruction::FSub;
  return ConstantExpr::getBinOpIdentity(Opcode, Ty, /*AllowRHSConstant=*/true);
}

bool isBinOpIdentityConstant(const Value *V, unsigned Opcode, bool Negated) {
  return isa<ConstantInt, ConstantFP>(V) &&
         V == getReassocIdentity(Opcode, V->getType(), Negated);
}

bool isUndefTolerantBinOp(const Value *V) {
  const BinaryOperator *BO;
  return match(V, m_BinOp(BO)) && BO->getType()->isIntOrIntVectorTy() &&
         !BO->isShift() && !BO->isIntDivRem();
}

const LoadInst *getLoadOfUndefTolerantBinOp(const Value *V) {
  if (!isUndefTolerantBinOp(V))
    return nullptr;
  for (const Value *Op : cast<BinaryOperator>(V)->operands())
    if (const auto *LI = dyn_cast<LoadInst>(Op))
      return LI;
  return nullptr;
}

unsigned getReassocCombineOpcode(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::Sub:
    return Instruction::Add;
  case Instruction::FSub:
    return Instruction::FAdd;
  default:
    return Opcode;
  }
}

bool isReassocChainLink(const Instruction *I) {
  if (I->getOpcode() == Instruction::Sub)
    return true;
  if (I->getOpcode() == Instruction::FSub)
    return I->hasAllowReassoc();
  return I->isAssociative();
}

bool isVectorLikeInstWithConstOps(Value *V) {
  auto *I = dyn_cast<Instruction>(V);
  // Non-instructions are vector-like only if they are undef.
  if (!I)
    return isa<UndefValue>(V);
  switch (I->getOpcode()) {
  case Instruction::ExtractValue:
  case Instruction::InsertValue:
    return true;
  case Instruction::ExtractElement:
    return isa<FixedVectorType>(I->getOperand(0)->getType()) &&
           isConstant(I->getOperand(1));
  case Instruction::InsertElement:
    return isa<FixedVectorType>(I->getOperand(0)->getType()) &&
           isConstant(I->getOperand(2));
  default:
    return false;
  }
}

unsigned getNumElements(Type *Ty) {
  assert(!isa<ScalableVectorType>(Ty) &&
         "ScalableVectorType is not supported.");
  if (isVectorizedTy(Ty))
    return getVectorizedTypeVF(Ty).getFixedValue();
  return 1;
}

unsigned getPartNumElems(unsigned Size, unsigned NumParts) {
  return std::min<unsigned>(Size, bit_ceil(divideCeil(Size, NumParts)));
}

unsigned getNumElems(unsigned Size, unsigned PartNumElems, unsigned Part) {
  return std::min<unsigned>(PartNumElems, Size - Part * PartNumElems);
}

#if !defined(NDEBUG)
std::string shortBundleName(ArrayRef<Value *> VL, int Idx) {
  std::string Result;
  raw_string_ostream OS(Result);
  if (Idx >= 0)
    OS << "Idx: " << Idx << ", ";
  OS << "n=" << VL.size() << " [" << *VL.front() << ", ..]";
  return Result;
}
#endif

bool allSameBlock(ArrayRef<Value *> VL) {
  auto *It = find_if(VL, IsaPred<Instruction>);
  if (It == VL.end())
    return false;
  Instruction *I0 = cast<Instruction>(*It);
  if (all_of(VL, isVectorLikeInstWithConstOps))
    return true;

  BasicBlock *BB = I0->getParent();
  for (Value *V : make_filter_range(iterator_range(It, VL.end()), [](Value *V) {
         return !isa<PoisonValue>(V);
       })) {
    auto *II = dyn_cast<Instruction>(V);
    if (!II)
      return false;

    if (BB != II->getParent())
      return false;
  }
  return true;
}

bool allConstant(ArrayRef<Value *> VL) {
  // Constant expressions and globals can't be vectorized like normal integer/FP
  // constants.
  return all_of(VL, isConstant);
}

bool isSplat(ArrayRef<Value *> VL) {
  Value *FirstNonUndef = nullptr;
  for (Value *V :
       make_filter_range(VL, [](Value *V) { return !isa<UndefValue>(V); })) {
    if (!FirstNonUndef) {
      FirstNonUndef = V;
      continue;
    }
    if (V != FirstNonUndef)
      return false;
  }
  return FirstNonUndef != nullptr;
}

Intrinsic::ID isEquivalentIntrinsicID(Intrinsic::ID LHS, Intrinsic::ID RHS) {
  if (LHS == RHS)
    return RHS;
  if ((LHS == Intrinsic::fma || LHS == Intrinsic::fmuladd) &&
      (RHS == Intrinsic::fma || RHS == Intrinsic::fmuladd))
    return Intrinsic::fma;
  return Intrinsic::not_intrinsic;
}

bool isVectorizableArgMemCall(const CallInst *CI, const TargetLibraryInfo &TLI,
                              bool ReVec) {
  return !isa<IntrinsicInst>(CI) && !CI->isMustTailCall() &&
         CI->onlyAccessesArgMemory() &&
         (CI->hasFnAttr(VFABI::MappingsAttrName) ||
          (ReVec && TLI.getScalarizedMappingInfo(*CI)));
}

/// Returns true if the trailing arguments of the calls \p VL are the linear
/// arguments of the vector variant \p Info, which advance by the linear steps
/// for each \p LaneVF elements across the lanes.
static bool isLinearVariant(const VFInfo &Info, ArrayRef<Value *> VL,
                            unsigned LaneVF, ScalarEvolution &SE) {
  ArrayRef<VFParameter> Params = Info.Shape.Parameters;
  const VFParameter *FirstLinear = find_if(Params, [](const VFParameter &P) {
    return P.ParamKind != VFParamKind::Vector;
  });
  if (FirstLinear == Params.end() ||
      any_of(make_range(FirstLinear, Params.end()), [](const VFParameter &P) {
        return P.ParamKind != VFParamKind::OMP_Linear || P.LinearStepOrPos == 0;
      }))
    return false;
  // The vector function may require the aligned pointers. The linear arguments
  // are passed by the first lane, the vector ones by all the lanes.
  const DataLayout &DL = SE.getDataLayout();
  for (const VFParameter &P : Params) {
    if (P.Alignment == Align())
      continue;
    ArrayRef<Value *> Lanes =
        P.ParamKind == VFParamKind::OMP_Linear ? VL.take_front() : VL;
    if (any_of(Lanes, [&](Value *V) {
          Value *Arg = cast<CallInst>(V)->getArgOperand(P.ParamPos);
          return !Arg->getType()->isPointerTy() ||
                 getKnownAlignment(Arg, DL) < P.Alignment;
        }))
      return false;
  }
  for (const VFParameter &P : make_range(FirstLinear, Params.end())) {
    Value *Lane0Arg = cast<CallInst>(VL.front())->getArgOperand(P.ParamPos);
    if (!SE.isSCEVable(Lane0Arg->getType()))
      return false;
    const SCEV *Lane0SCEV = SE.getSCEV(Lane0Arg);
    int64_t Step = static_cast<int64_t>(LaneVF) * P.LinearStepOrPos;
    for (auto [Lane, V] : drop_begin(enumerate(VL))) {
      std::optional<APInt> Diff = SE.computeConstantDifference(
          SE.getSCEV(cast<CallInst>(V)->getArgOperand(P.ParamPos)), Lane0SCEV);
      if (!Diff || Diff->trySExtValue() != static_cast<int64_t>(Lane) * Step)
        return false;
    }
  }
  return true;
}

/// Returns true if the vector function of \p Info is declared in the module of
/// \p CI with the function type matching \p Info.
static bool hasMatchingVectorDecl(const VFInfo &Info, const CallInst *CI) {
  const Function *VecF = CI->getModule()->getFunction(Info.VectorName);
  return VecF && VecF->getFunctionType() ==
                     VFABI::createFunctionType(Info, CI->getFunctionType());
}

/// Returns the narrowest variant of \p Mappings for more than \p VF elements
/// with all the arguments of \p CI vectorized, or nullptr if there is none.
static const VFInfo *getPaddedVariant(ArrayRef<VFInfo> Mappings,
                                      const CallInst *CI, unsigned VF) {
  const VFInfo *Padded = nullptr;
  for (const VFInfo &Info : Mappings) {
    ElementCount InfoVF = Info.Shape.VF;
    if (InfoVF.isScalable() || InfoVF.getFixedValue() <= VF ||
        (Padded &&
         Padded->Shape.VF.getFixedValue() <= InfoVF.getFixedValue()) ||
        !(Info.Shape == VFShape::get(CI->getFunctionType(), InfoVF,
                                     /*HasGlobalPred=*/false)) ||
        !hasMatchingVectorDecl(Info, CI))
      continue;
    Padded = &Info;
  }
  return Padded;
}

std::optional<VFInfo> getCallVectorVariant(const CallInst *CI, unsigned VF,
                                           ArrayRef<Value *> VL,
                                           ScalarEvolution &SE,
                                           const TargetLibraryInfo &TLI,
                                           bool AllowLinear) {
  if (CI->isNoBuiltin() || CI->getFunctionType()->isVarArg())
    return std::nullopt;
  // The calls of the vector function, processing LaneVF elements each, use the
  // vector function of the same scalar function for all the elements.
  unsigned LaneVF = 1;
  bool HasScalarizedMapping = false;
  ElementCount EC = ElementCount::getFixed(VF);
  SmallVector<VFInfo, 8> Mappings;
  if (const VecDesc *VD = TLI.getScalarizedMappingInfo(*CI)) {
    HasScalarizedMapping = true;
    LaneVF = VD->getVectorizationFactor().getFixedValue();
    if (VF <= LaneVF || VF % LaneVF != 0)
      return std::nullopt;
    const VecDesc *WideVD =
        TLI.getVectorMappingInfo(VD->getScalarFnName(), EC, /*Masked=*/false);
    if (!WideVD)
      return std::nullopt;
    FunctionType *ScalarFTy = toScalarizedFunctionTy(CI->getFunctionType());
    std::optional<VFInfo> Info = VFABI::tryDemangleForVFABI(
        WideVD->getVectorFunctionABIVariantString(), ScalarFTy);
    if (!Info)
      return std::nullopt;
    // The wider vector function, if declared, must be the external function
    // matching the variant and its calling convention. Its name must not be
    // taken by another global.
    const GlobalValue *WideGV =
        CI->getModule()->getNamedValue(Info->VectorName);
    const auto *WideF = dyn_cast_if_present<Function>(WideGV);
    CallingConv::ID WideCC = WideVD->getCallingConv().value_or(CallingConv::C);
    if (!WideGV ? CI->getCalledFunction()->getCallingConv() != WideCC
                : (!WideF || WideF->hasLocalLinkage() ||
                   WideF->getCallingConv() != WideCC ||
                   WideF->getFunctionType() !=
                       VFABI::createFunctionType(*Info, ScalarFTy)))
      return std::nullopt;
    Mappings.push_back(*Info);
  } else if (CI->hasFnAttr(VFABI::MappingsAttrName) &&
             (CI->getType()->isVoidTy() ||
              isValidElementType(CI->getType(), /*ReVec=*/false)) &&
             all_of(CI->getFunctionType()->params(), [](Type *Ty) {
               return VectorType::isValidElementType(Ty) &&
                      isValidElementType(Ty, /*ReVec=*/false);
             })) {
    // The vector variants are defined for the scalar functions of the
    // vectorizable types only.
    Mappings = VFDatabase::getMappings(*CI);
  }
  if (Mappings.empty() || any_of(VL, [](Value *V) {
        auto *Call = dyn_cast<CallInst>(V);
        return Call && Call->isNoBuiltin();
      }))
    return std::nullopt;
  auto IsValidMapping = [&](const VFInfo &Info) {
    return HasScalarizedMapping || hasMatchingVectorDecl(Info, CI);
  };
  // Each lane of the vector call accesses the memory through the linear
  // pointers, so all the lanes must be the calls to the same function. The
  // intrinsic calls are vectorized without the linear arguments.
  if (AllowLinear && VL.size() * LaneVF == VF &&
      getVectorIntrinsicIDForCall(CI, &TLI) == Intrinsic::not_intrinsic &&
      all_of(VL, [&](Value *V) {
        auto *Call = dyn_cast<CallInst>(V);
        return Call && Call->getCalledFunction() == CI->getCalledFunction();
      })) {
    const auto *It = find_if(Mappings, [&](const VFInfo &Info) {
      return Info.Shape.VF == EC && !Info.isMasked() &&
             isLinearVariant(Info, VL, LaneVF, SE) && IsValidMapping(Info);
    });
    if (It != Mappings.end())
      return *It;
  }
  VFShape Shape =
      VFShape::get(CI->getFunctionType(), EC, /*HasGlobalPred=*/false);
  const auto *It = find_if(Mappings, [&](const VFInfo &Info) {
    return Info.Shape == Shape && IsValidMapping(Info);
  });
  if (It != Mappings.end())
    return *It;
  // The non-power-of-2 lanes of the calls without memory accesses are padded
  // up to the narrowest wider variant with all the arguments vectorized. The
  // padded lanes repeat a lane, so none of the calls may access memory or be
  // non-duplicable.
  auto CanPadCall = [](const CallInst *Call) {
    return Call->doesNotAccessMemory() && !Call->cannotDuplicate() &&
           !Call->isConvergent();
  };
  if (!HasScalarizedMapping && !has_single_bit(VF) &&
      !CI->getType()->isStructTy() && CanPadCall(CI) &&
      all_of(VL, [&](Value *V) {
        auto *Call = dyn_cast<CallInst>(V);
        return !Call || CanPadCall(Call);
      })) {
    if (const VFInfo *Padded = getPaddedVariant(Mappings, CI, VF))
      return *Padded;
  }
  return std::nullopt;
}

/// Returns the number of the elements, processed by the calls \p VL.
static unsigned getNumCallElements(ArrayRef<Value *> VL) {
  return VL.size() * getNumElements(getValueType(VL.front(), /*ReVec=*/true));
}

unsigned getCallVariantPartVF(ArrayRef<Value *> VL, ScalarEvolution &SE,
                              const TargetLibraryInfo &TLI) {
  auto *CI = cast<CallInst>(VL.front());
  if (getCallVectorVariant(CI, getNumCallElements(VL), VL, SE, TLI))
    return VL.size();
  if (VL.size() < 4)
    return 0;
  for (unsigned PartVF = bit_floor(VL.size() - 2); PartVF >= 2; PartVF /= 2) {
    ArrayRef<Value *> Part = VL.take_front(PartVF);
    if (getCallVectorVariant(CI, getNumCallElements(Part), Part, SE, TLI))
      return getCallVariantPartVF(VL.drop_front(PartVF), SE, TLI) ? PartVF : 0;
  }
  return 0;
}

unsigned getNumVectorCallArgs(const CallInst *CI, ArrayRef<Value *> VL,
                              ScalarEvolution &SE,
                              const TargetLibraryInfo &TLI) {
  std::optional<VFInfo> Variant =
      getCallVectorVariant(CI, getNumCallElements(VL), VL, SE, TLI);
  if (!Variant)
    return CI->arg_size();
  const auto *It = find_if(Variant->Shape.Parameters, [](const VFParameter &P) {
    return P.ParamKind == VFParamKind::OMP_Linear;
  });
  return It == Variant->Shape.Parameters.end() ? CI->arg_size() : It->ParamPos;
}

bool mayOverlapCallPointers(const CallInst *CI, ArrayRef<Value *> VL,
                            BatchAAResults &BatchAA,
                            const TargetLibraryInfo &TLI) {
  SmallVector<unsigned> PtrArgs;
  for (auto [Idx, Arg] : enumerate(CI->args()))
    if (Arg->getType()->isPointerTy())
      PtrArgs.push_back(Idx);
  if (PtrArgs.size() < 2)
    return false;
  return any_of(VL, [&](Value *V) {
    auto *Call = dyn_cast<CallInst>(V);
    if (!Call || !Call->mayWriteToMemory())
      return false;
    for (auto [Idx, I] : enumerate(PtrArgs)) {
      MemoryLocation LocI = MemoryLocation::getForArgument(Call, I, &TLI);
      for (unsigned J : drop_begin(PtrArgs, Idx + 1)) {
        if (!BatchAA.isNoAlias(LocI,
                               MemoryLocation::getForArgument(Call, J, &TLI)))
          return true;
      }
    }
    return false;
  });
}

SmallVector<int> createPaddingMask(unsigned VF, unsigned PaddedVF) {
  assert(VF <= PaddedVF && "Expected wider padded VF.");
  SmallVector<int> Mask(PaddedVF, 0);
  std::iota(Mask.begin(), Mask.begin() + VF, 0);
  return Mask;
}

bool isCommutative(const Instruction *I, const Value *ValWithUses,
                   bool IsCopyable) {
  // The trunc X to i1 lanes of a compare have the single operand X.
  if (auto *Cmp = dyn_cast<CmpInst>(I))
    return isa<CmpInst>(ValWithUses) && Cmp->isCommutative();
  if (auto *BO = dyn_cast<BinaryOperator>(I))
    return BO->isCommutative() ||
           (BO->getOpcode() == Instruction::Sub && ValWithUses->hasUseList() &&
            !ValWithUses->hasNUsesOrMore(UsesLimit) &&
            all_of(
                ValWithUses->uses(),
                [&](const Use &U) {
                  // Commutative, if icmp eq/ne sub, 0
                  CmpPredicate Pred;
                  if (match(U.getUser(),
                            m_ICmp(Pred, m_Specific(U.get()), m_Zero())) &&
                      (Pred == ICmpInst::ICMP_EQ || Pred == ICmpInst::ICMP_NE))
                    return true;
                  // Commutative, if abs(sub nsw, true) or abs(sub, false).
                  // A lane without wrap flags, like an or converted to sub,
                  // does not clear nsw of the vector sub.
                  ConstantInt *Flag;
                  auto *I = dyn_cast<OverflowingBinaryOperator>(U.get());
                  return match(U.getUser(),
                               m_Intrinsic<Intrinsic::abs>(
                                   m_Specific(U.get()), m_ConstantInt(Flag))) &&
                         ((!IsCopyable && I && !I->hasNoSignedWrap()) ||
                          Flag->isOne());
                })) ||
           (BO->getOpcode() == Instruction::FSub && ValWithUses->hasUseList() &&
            !ValWithUses->hasNUsesOrMore(UsesLimit) &&
            all_of(ValWithUses->uses(), [](const Use &U) {
              return match(U.getUser(),
                           m_Intrinsic<Intrinsic::fabs>(m_Specific(U.get())));
            }));
  return I->isCommutative();
}

bool isCommutative(const Instruction *I) { return isCommutative(I, I); }

bool isCommutableOperand(const Instruction *I, Value *ValWithUses, unsigned Op,
                         bool IsCopyable) {
  assert(isCommutative(I, ValWithUses, IsCopyable) &&
         "The instruction is not commutative.");
  if (isa<CmpInst>(I))
    return true;
  if (auto *BO = dyn_cast<BinaryOperator>(I)) {
    switch (BO->getOpcode()) {
    case Instruction::Sub:
    case Instruction::FSub:
      return true;
    default:
      break;
    }
  }
  return I->isCommutableOperand(Op);
}

unsigned getNumberOfPotentiallyCommutativeOps(Instruction *I) {
  if (isa<IntrinsicInst>(I) && isCommutative(I)) {
    // IntrinsicInst::isCommutative returns true if swapping the first "two"
    // arguments to the intrinsic produces the same result.
    constexpr unsigned IntrinsicNumOperands = 2;
    return IntrinsicNumOperands;
  }
  return I->getNumOperands();
}

std::optional<unsigned> getElementIndex(const Value *Inst, unsigned Offset) {
  if (auto Index = getInsertExtractIndex<InsertElementInst>(Inst, Offset))
    return Index;
  if (auto Index = getInsertExtractIndex<ExtractElementInst>(Inst, Offset))
    return Index;

  unsigned Index = Offset;

  const auto *IV = dyn_cast<InsertValueInst>(Inst);
  if (!IV)
    return std::nullopt;

  Type *CurrentType = IV->getType();
  for (unsigned I : IV->indices()) {
    if (const auto *ST = dyn_cast<StructType>(CurrentType)) {
      Index *= ST->getNumElements();
      CurrentType = ST->getElementType(I);
    } else if (const auto *AT = dyn_cast<ArrayType>(CurrentType)) {
      Index *= AT->getNumElements();
      CurrentType = AT->getElementType();
    } else {
      return std::nullopt;
    }
    Index += I;
  }
  return Index;
}

bool allSameOpcode(ArrayRef<Value *> VL) {
  auto *It = find_if(VL, IsaPred<Instruction>);
  if (It == VL.end())
    return true;
  Instruction *MainOp = cast<Instruction>(*It);
  unsigned Opcode = MainOp->getOpcode();
  bool IsCmpOp = isa<CmpInst>(MainOp);
  CmpInst::Predicate BasePred = IsCmpOp ? cast<CmpInst>(MainOp)->getPredicate()
                                        : CmpInst::BAD_ICMP_PREDICATE;
  return all_of(make_range(It, VL.end()), [&](Value *V) {
    if (auto *CI = dyn_cast<CmpInst>(V))
      return BasePred == CI->getPredicate();
    if (auto *I = dyn_cast<Instruction>(V))
      return I->getOpcode() == Opcode;
    return isa<PoisonValue>(V);
  });
}

std::optional<unsigned> getExtractIndex(const Instruction *E) {
  unsigned Opcode = E->getOpcode();
  assert((Opcode == Instruction::ExtractElement ||
          Opcode == Instruction::ExtractValue) &&
         "Expected extractelement or extractvalue instruction.");
  if (Opcode == Instruction::ExtractElement)
    return getInsertExtractIndex<ExtractElementInst>(E, /*Offset=*/0);
  auto *EI = cast<ExtractValueInst>(E);
  if (EI->getNumIndices() != 1)
    return std::nullopt;
  return *EI->idx_begin();
}

Value *getFullWidthExtractSource(ArrayRef<Value *> Lanes) {
  auto *Ext = dyn_cast<ExtractElementInst>(Lanes.front());
  if (!Ext)
    return nullptr;
  Value *Src = Ext->getVectorOperand();
  auto *Ty = dyn_cast<FixedVectorType>(Src->getType());
  if (!Ty || Ty->getNumElements() != Lanes.size() ||
      any_of(enumerate(Lanes), [&](const auto &P) {
        return !match(P.value(),
                      m_ExtractElt(m_Specific(Src), m_SpecificInt(P.index())));
      }))
    return nullptr;
  return Src;
}

void inversePermutation(ArrayRef<unsigned> Indices,
                        SmallVectorImpl<int> &Mask) {
  Mask.clear();
  const unsigned E = Indices.size();
  Mask.resize(E, PoisonMaskElem);
  for (unsigned I = 0; I < E; ++I)
    Mask[Indices[I]] = I;
}

void reorderScalars(SmallVectorImpl<Value *> &Scalars, ArrayRef<int> Mask) {
  assert(!Mask.empty() && "Expected non-empty mask.");
  SmallVector<Value *> Prev(Scalars.size(),
                            PoisonValue::get(Scalars.front()->getType()));
  Prev.swap(Scalars);
  for (unsigned I = 0, E = Prev.size(); I < E; ++I)
    if (Mask[I] != PoisonMaskElem)
      Scalars[Mask[I]] = Prev[I];
}

void reorderReuses(SmallVectorImpl<int> &Reuses, ArrayRef<int> Mask) {
  assert(!Mask.empty() && Reuses.size() == Mask.size() &&
         "Expected non-empty mask.");
  SmallVector<int> Prev(Reuses.begin(), Reuses.end());
  Prev.swap(Reuses);
  for (unsigned I = 0, E = Prev.size(); I < E; ++I)
    if (Mask[I] != PoisonMaskElem)
      Reuses[Mask[I]] = Prev[I];
}

void reorderOrder(SmallVectorImpl<unsigned> &Order, ArrayRef<int> Mask,
                  bool BottomOrder) {
  assert(!Mask.empty() && "Expected non-empty mask.");
  unsigned Sz = Mask.size();
  if (BottomOrder) {
    SmallVector<unsigned> PrevOrder;
    if (Order.empty()) {
      PrevOrder.resize(Sz);
      std::iota(PrevOrder.begin(), PrevOrder.end(), 0);
    } else {
      PrevOrder.swap(Order);
    }
    Order.assign(Sz, Sz);
    for (unsigned I = 0; I < Sz; ++I)
      if (Mask[I] != PoisonMaskElem)
        Order[I] = PrevOrder[Mask[I]];
    if (all_of(enumerate(Order), [&](const auto &Data) {
          return Data.value() == Sz || Data.index() == Data.value();
        })) {
      Order.clear();
      return;
    }
    fixupOrderingIndices(Order);
    return;
  }
  SmallVector<int> MaskOrder;
  if (Order.empty()) {
    MaskOrder.resize(Sz);
    std::iota(MaskOrder.begin(), MaskOrder.end(), 0);
  } else {
    inversePermutation(Order, MaskOrder);
  }
  reorderReuses(MaskOrder, Mask);
  if (ShuffleVectorInst::isIdentityMask(MaskOrder, Sz)) {
    Order.clear();
    return;
  }
  Order.assign(Sz, Sz);
  for (unsigned I = 0; I < Sz; ++I)
    if (MaskOrder[I] != PoisonMaskElem)
      Order[MaskOrder[I]] = I;
  fixupOrderingIndices(Order);
}

bool isReverseOrder(ArrayRef<unsigned> Order) {
  assert(!Order.empty() &&
         "Order is empty. Please check it before using isReverseOrder.");
  unsigned Sz = Order.size();
  return all_of(enumerate(Order), [&](const auto &Pair) {
    return Pair.value() == Sz || Sz - Pair.index() - 1 == Pair.value();
  });
}

bool isRepeatedNonIdentityClusteredMask(ArrayRef<int> Mask, unsigned Sz) {
  ArrayRef<int> FirstCluster = Mask.slice(0, Sz);
  if (ShuffleVectorInst::isIdentityMask(FirstCluster, Sz))
    return false;
  for (unsigned I = Sz, E = Mask.size(); I < E; I += Sz) {
    ArrayRef<int> Cluster = Mask.slice(I, Sz);
    if (Cluster != FirstCluster)
      return false;
  }
  return true;
}

void combineOrders(MutableArrayRef<unsigned> Order,
                   ArrayRef<unsigned> SecondaryOrder) {
  assert((SecondaryOrder.empty() || Order.size() == SecondaryOrder.size()) &&
         "Expected same size of orders");
  size_t Sz = Order.size();
  SmallBitVector UsedIndices(Sz);
  for (unsigned Idx : seq<unsigned>(0, Sz)) {
    if (Order[Idx] != Sz)
      UsedIndices.set(Order[Idx]);
  }
  if (SecondaryOrder.empty()) {
    for (unsigned Idx : seq<unsigned>(0, Sz))
      if (Order[Idx] == Sz && !UsedIndices.test(Idx))
        Order[Idx] = Idx;
  } else {
    for (unsigned Idx : seq<unsigned>(0, Sz))
      if (SecondaryOrder[Idx] != Sz && Order[Idx] == Sz &&
          !UsedIndices.test(SecondaryOrder[Idx]))
        Order[Idx] = SecondaryOrder[Idx];
  }
}

bool allSameType(ArrayRef<Value *> VL) {
  assert(!VL.empty() && "Expected non-empty list of values.");
  Type *Ty = VL.consume_front()->getType();
  return all_of(VL, [&](Value *V) { return V->getType() == Ty; });
}

template <typename T>
std::optional<unsigned> getInsertExtractIndex(const Value *Inst,
                                              unsigned Offset) {
  static_assert(std::is_same_v<T, InsertElementInst> ||
                    std::is_same_v<T, ExtractElementInst>,
                "unsupported T");
  const auto *IE = dyn_cast<T>(Inst);
  if (!IE)
    return std::nullopt;
  // InsertElement: result is the vector, index is op 2.
  // ExtractElement: result is scalar, vector is op 0, index is op 1.
  constexpr bool IsInsert = std::is_same_v<T, InsertElementInst>;
  Type *VecTy = IsInsert ? IE->getType() : IE->getOperand(0)->getType();
  const auto *VT = dyn_cast<FixedVectorType>(VecTy);
  if (!VT)
    return std::nullopt;
  const auto *CI = dyn_cast<ConstantInt>(IE->getOperand(IsInsert ? 2 : 1));
  if (!CI)
    return std::nullopt;
  if (CI->getValue().uge(VT->getNumElements()))
    return std::nullopt;
  unsigned Index = Offset;
  Index *= VT->getNumElements();
  Index += CI->getZExtValue();
  return Index;
}

// Only these two specializations are used; instantiate them here so the
// definition can stay out of the header.
template std::optional<unsigned>
getInsertExtractIndex<InsertElementInst>(const Value *, unsigned);
template std::optional<unsigned>
getInsertExtractIndex<ExtractElementInst>(const Value *, unsigned);

bool areAllOperandsNonInsts(Value *V) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return true;
  return all_of(make_isa_range<Instruction>(I->operands()),
                [I](Instruction *IO) {
                  return isa<PHINode>(IO) || IO->getParent() != I->getParent();
                }) &&
         !mayHaveNonDefUseDependency(*I);
}

bool isUsedOutsideBlock(Value *V) {
  auto *I = dyn_cast<Instruction>(V);
  if (!I)
    return true;
  // Limits the number of uses to save compile time.
  return !I->hasNUsesOrMore(UsesLimit) && all_of(I->users(), [I](User *U) {
    auto *IU = dyn_cast<Instruction>(U);
    if (!IU)
      return true;
    return IU->getParent() != I->getParent() || isa<PHINode>(IU);
  }) && !I->mayReadOrWriteMemory();
}

bool doesNotNeedToBeScheduled(Value *V) {
  return areAllOperandsNonInsts(V) && isUsedOutsideBlock(V);
}

bool doesNotNeedToSchedule(ArrayRef<Value *> VL) {
  return !VL.empty() &&
         (all_of(VL, isUsedOutsideBlock) || all_of(VL, areAllOperandsNonInsts));
}

void transformScalarShuffleIndiciesToVector(unsigned VecTyNumElements,
                                            SmallVectorImpl<int> &Mask) {
  // The ShuffleBuilder implementation use shufflevector to splat an "element".
  // But the element have different meaning for SLP (scalar) and REVEC
  // (vector). We need to expand Mask into masks which shufflevector can use
  // directly.
  SmallVector<int> NewMask(Mask.size() * VecTyNumElements);
  for (unsigned I : seq<unsigned>(Mask.size()))
    for (auto [J, MaskV] : enumerate(MutableArrayRef(NewMask).slice(
             I * VecTyNumElements, VecTyNumElements)))
      MaskV = Mask[I] == PoisonMaskElem ? PoisonMaskElem
                                        : Mask[I] * VecTyNumElements + J;
  Mask.swap(NewMask);
}

unsigned getShufflevectorNumGroups(ArrayRef<Value *> VL) {
  if (VL.empty())
    return 0;
  if (!all_of(VL, IsaPred<ShuffleVectorInst>))
    return 0;
  auto *SV = cast<ShuffleVectorInst>(VL.front());
  unsigned SVNumElements =
      cast<FixedVectorType>(SV->getOperand(0)->getType())->getNumElements();
  unsigned ShuffleMaskSize = SV->getShuffleMask().size();
  if (SVNumElements % ShuffleMaskSize != 0)
    return 0;
  unsigned GroupSize = SVNumElements / ShuffleMaskSize;
  if (GroupSize == 0 || (VL.size() % GroupSize) != 0)
    return 0;
  unsigned NumGroup = 0;
  for (size_t I = 0, E = VL.size(); I != E; I += GroupSize) {
    auto *SV = cast<ShuffleVectorInst>(VL[I]);
    Value *Src = SV->getOperand(0);
    ArrayRef<Value *> Group = VL.slice(I, GroupSize);
    SmallBitVector ExpectedIndex(GroupSize);
    if (!all_of(Group, [&](Value *V) {
          auto *SV = cast<ShuffleVectorInst>(V);
          // From the same source.
          if (SV->getOperand(0) != Src)
            return false;
          int Index;
          if (!SV->isExtractSubvectorMask(Index))
            return false;
          ExpectedIndex.set(Index / ShuffleMaskSize);
          return true;
        }))
      return 0;
    if (!ExpectedIndex.all())
      return 0;
    ++NumGroup;
  }
  assert(NumGroup == (VL.size() / GroupSize) && "Unexpected number of groups");
  return NumGroup;
}

SmallVector<int> calculateShufflevectorMask(ArrayRef<Value *> VL) {
  assert(getShufflevectorNumGroups(VL) && "Not supported shufflevector usage.");
  auto *SV = cast<ShuffleVectorInst>(VL.front());
  unsigned SVNumElements =
      cast<FixedVectorType>(SV->getOperand(0)->getType())->getNumElements();
  SmallVector<int> Mask;
  unsigned AccumulateLength = 0;
  for (Value *V : VL) {
    auto *SV = cast<ShuffleVectorInst>(V);
    for (int M : SV->getShuffleMask())
      Mask.push_back(M == PoisonMaskElem ? PoisonMaskElem
                                         : AccumulateLength + M);
    AccumulateLength += SVNumElements;
  }
  return Mask;
}

/// Checks if the vector of instructions can be represented as a shuffle, like:
/// %x0 = extractelement <4 x i8> %x, i32 0
/// %x3 = extractelement <4 x i8> %x, i32 3
/// %y1 = extractelement <4 x i8> %y, i32 1
/// %y2 = extractelement <4 x i8> %y, i32 2
/// %x0x0 = mul i8 %x0, %x0
/// %x3x3 = mul i8 %x3, %x3
/// %y1y1 = mul i8 %y1, %y1
/// %y2y2 = mul i8 %y2, %y2
/// %ins1 = insertelement <4 x i8> poison, i8 %x0x0, i32 0
/// %ins2 = insertelement <4 x i8> %ins1, i8 %x3x3, i32 1
/// %ins3 = insertelement <4 x i8> %ins2, i8 %y1y1, i32 2
/// %ins4 = insertelement <4 x i8> %ins3, i8 %y2y2, i32 3
/// ret <4 x i8> %ins4
/// can be transformed into:
/// %1 = shufflevector <4 x i8> %x, <4 x i8> %y, <4 x i32> <i32 0, i32 3, i32 5,
///                                                         i32 6>
/// %2 = mul <4 x i8> %1, %1
/// ret <4 x i8> %2
/// Mask will return the Shuffle Mask equivalent to the extracted elements.
/// TODO: Can we split off and reuse the shuffle mask detection from
/// ShuffleVectorInst/getShuffleCost?
std::optional<TargetTransformInfo::ShuffleKind>
isFixedVectorShuffle(ArrayRef<Value *> VL, SmallVectorImpl<int> &Mask,
                     AssumptionCache *AC, SLPAnalysisCache &Cache) {
  const auto *It = find_if(VL, IsaPred<ExtractElementInst>);
  if (It == VL.end())
    return std::nullopt;
  unsigned Size = 0;
  Value *Vec1 = nullptr;
  Value *Vec2 = nullptr;
  // The poison analysis is expensive, it is required only for the undef
  // vectors.
  std::optional<bool> HasNonUndefVec;
  auto IsNonUndefVecPresent = [&]() {
    if (!HasNonUndefVec)
      HasNonUndefVec = any_of(make_isa_range<ExtractElementInst>(VL),
                              [&](ExtractElementInst *EE) {
                                Value *Vec = EE->getVectorOperand();
                                if (isa<UndefValue>(Vec))
                                  return false;
                                return Cache.isGuaranteedNotToBePoison(Vec, AC);
                              });
    return *HasNonUndefVec;
  };
  enum ShuffleMode { Unknown, Select, Permute };
  ShuffleMode CommonShuffleMode = Unknown;
  Mask.assign(VL.size(), PoisonMaskElem);
  for (unsigned I = 0, E = VL.size(); I < E; ++I) {
    // Undef, or a copyable lane modeled on an extract main op, can be
    // represented as an undef element in a vector.
    if (isa<UndefValue>(VL[I]))
      continue;
    auto *EI = dyn_cast<ExtractElementInst>(VL[I]);
    if (!EI)
      continue;
    if (isa<ScalableVectorType>(EI->getVectorOperandType()))
      return std::nullopt;
    auto *Vec = EI->getVectorOperand();
    // We can extractelement from undef or poison vector.
    if (isUndefVector</*isPoisonOnly=*/true>(Vec).all())
      continue;
    // All vector operands must have the same number of vector elements.
    if (isa<UndefValue>(Vec)) {
      Mask[I] = I;
    } else {
      if (isa<UndefValue>(EI->getIndexOperand()))
        continue;
      auto *Idx = dyn_cast<ConstantInt>(EI->getIndexOperand());
      if (!Idx)
        return std::nullopt;
      // Undefined behavior if Idx is negative or out of bounds.
      if (Idx->getValue().uge(getNumElements(Vec->getType())))
        continue;
      unsigned IntIdx = Idx->getValue().getZExtValue();
      Mask[I] = IntIdx;
    }
    // The width is defined only by the lanes that are present in the mask.
    Size = std::max(Size, getNumElements(Vec->getType()));
    if (isUndefVector(Vec).all() && IsNonUndefVecPresent())
      continue;
    // For correct shuffling we have to have at most 2 different vector operands
    // in all extractelement instructions.
    if (!Vec1 || Vec1 == Vec) {
      Vec1 = Vec;
    } else if (!Vec2 || Vec2 == Vec) {
      Vec2 = Vec;
    } else {
      return std::nullopt;
    }
  }
  if (Vec2 && Size != std::max(getNumElements(Vec1->getType()),
                               getNumElements(Vec2->getType())))
    return std::nullopt;
  for (auto [I, Idx] : enumerate(Mask)) {
    if (Idx == PoisonMaskElem)
      continue;
    auto *Vec = cast<ExtractElementInst>(VL[I])->getVectorOperand();
    if (Vec == Vec2)
      Idx += Size;
    else if (Vec != Vec1)
      continue;
    if (CommonShuffleMode == Permute)
      continue;
    // If the extract index is not the same as the operation number, it is a
    // permutation.
    if (Idx % Size != I) {
      CommonShuffleMode = Permute;
      continue;
    }
    CommonShuffleMode = Select;
  }
  // If we're not crossing lanes in different vectors, consider it as blending.
  if (CommonShuffleMode == Select && Vec2)
    return TargetTransformInfo::SK_Select;
  // If Vec2 was never used, we have a permutation of a single vector, otherwise
  // we have permutation of 2 vectors.
  return Vec2 ? TargetTransformInfo::SK_PermuteTwoSrc
              : TargetTransformInfo::SK_PermuteSingleSrc;
}

Value *createInsertVector(
    IRBuilderBase &Builder, Value *Vec, Value *V, unsigned Index,
    function_ref<Value *(Value *, Value *, ArrayRef<int>)> Generator) {
  if (isa<PoisonValue>(Vec) && isa<PoisonValue>(V))
    return Vec;
  const unsigned SubVecVF = getNumElements(V->getType());
  // Create shuffle, insertvector requires that index is multiple of
  // the subvector length.
  const unsigned VecVF = getNumElements(Vec->getType());
  SmallVector<int> Mask(VecVF, PoisonMaskElem);
  if (isa<PoisonValue>(Vec)) {
    auto *Begin = std::next(Mask.begin(), Index);
    std::iota(Begin, std::next(Begin, SubVecVF), 0);
    Vec = Builder.CreateShuffleVector(V, Mask);
    return Vec;
  }
  std::iota(Mask.begin(), Mask.end(), 0);
  std::iota(std::next(Mask.begin(), Index),
            std::next(Mask.begin(), Index + SubVecVF), VecVF);
  if (Generator)
    return Generator(Vec, V, Mask);
  // 1. Resize V to the size of Vec.
  SmallVector<int> ResizeMask(VecVF, PoisonMaskElem);
  std::iota(ResizeMask.begin(), std::next(ResizeMask.begin(), SubVecVF), 0);
  V = Builder.CreateShuffleVector(V, ResizeMask);
  // 2. Insert V into Vec.
  return Builder.CreateShuffleVector(Vec, V, Mask);
}

Value *createExtractVector(IRBuilderBase &Builder, Value *Vec,
                           unsigned SubVecVF, unsigned Index) {
  SmallVector<int> Mask(SubVecVF, PoisonMaskElem);
  std::iota(Mask.begin(), Mask.end(), Index);
  return Builder.CreateShuffleVector(Vec, Mask);
}

bool dominatesAllUses(const DominatorTree &DT, const Instruction &InsertPt,
                      const Instruction &I) {
  assert(InsertPt.getParent() == I.getParent() && "Expected same block.");
  assert(DT.isReachableFromEntry(InsertPt.getParent()) &&
         "Expected reachable block.");
  // The uses of the instruction after InsertPt are dominated by InsertPt.
  if (InsertPt.comesBefore(&I))
    return true;
  return !I.hasNUsesOrMore(UsesLimit) && all_of(I.uses(), [&](const Use &U) {
    return DT.dominates(&InsertPt, U);
  });
}

Instruction *findPairedDivision(unsigned Opcode, Value *X, Value *Y,
                                const BasicBlock *BB,
                                function_ref<bool(Instruction *)> Pred) {
  assert((Opcode == Instruction::URem || Opcode == Instruction::SRem) &&
         "Expected remainder.");
  // The paired division is another user of both operands.
  if (X->hasOneUse() || Y->hasOneUse())
    return nullptr;
  // Constants have context-wide use lists, walk the variable operand. The
  // dividend usually has fewer users than the divisor, the divisor is walked
  // only if the dividend has too many.
  Value *Op = X;
  if (isa<Constant>(X) || X->hasNUsesOrMore(UsesLimit)) {
    if (isa<Constant>(Y) || Y->hasNUsesOrMore(UsesLimit))
      return nullptr;
    Op = Y;
  }
  const unsigned DivOpcode =
      Opcode == Instruction::URem ? Instruction::UDiv : Instruction::SDiv;
  for (User *U : Op->users()) {
    auto *I = dyn_cast<Instruction>(U);
    if (I && match(I, m_BinOp(DivOpcode, m_Specific(X), m_Specific(Y))) &&
        I->getParent() == BB && Pred(I))
      return I;
  }
  return nullptr;
}

SmallBitVector buildUseMask(int VF, ArrayRef<int> Mask, UseMask MaskArg) {
  SmallBitVector UseMask(VF, true);
  for (auto [Idx, Value] : enumerate(Mask)) {
    if (Value == PoisonMaskElem) {
      if (MaskArg == UseMask::UndefsAsMask)
        UseMask.reset(Idx);
      continue;
    }
    if (MaskArg == UseMask::FirstArg && Value < VF)
      UseMask.reset(Value);
    else if (MaskArg == UseMask::SecondArg && Value >= VF)
      UseMask.reset(Value - VF);
  }
  return UseMask;
}

template <bool IsPoisonOnly>
SmallBitVector isUndefVector(const Value *V, const SmallBitVector &UseMask) {
  SmallBitVector Res(UseMask.empty() ? 1 : UseMask.size(), true);
  using T = std::conditional_t<IsPoisonOnly, PoisonValue, UndefValue>;
  if (isa<T>(V))
    return Res;
  auto *VecTy = dyn_cast<FixedVectorType>(V->getType());
  if (!VecTy)
    return Res.reset();
  auto *C = dyn_cast<Constant>(V);
  if (!C) {
    if (!UseMask.empty()) {
      const Value *Base = V;
      while (auto *II = dyn_cast<InsertElementInst>(Base)) {
        Base = II->getOperand(0);
        if (isa<T>(II->getOperand(1)))
          continue;
        std::optional<unsigned> Idx = getElementIndex(II);
        if (!Idx)
          return UseMask;
        if (*Idx < UseMask.size() && !UseMask.test(*Idx))
          Res.reset(*Idx);
      }
      // TODO: Add analysis for shuffles here too.
      if (V == Base)
        return UseMask;
      Res &= isUndefVector<IsPoisonOnly>(Base, UseMask);
    } else {
      Res.reset();
    }
    return Res;
  }
  for (unsigned I = 0, E = VecTy->getNumElements(); I != E; ++I) {
    if (Constant *Elem = C->getAggregateElement(I))
      if (!isa<T>(Elem) &&
          (UseMask.empty() || (I < UseMask.size() && !UseMask.test(I))))
        Res.reset(I);
  }
  return Res;
}

template SmallBitVector isUndefVector<false>(const Value *,
                                             const SmallBitVector &);
template SmallBitVector isUndefVector<true>(const Value *,
                                            const SmallBitVector &);

bool doesInTreeUserNeedToExtract(Value *Scalar, Instruction *UserInst,
                                 unsigned NumVecArgs, TargetLibraryInfo *TLI,
                                 const TargetTransformInfo *TTI) {
  if (!UserInst)
    return false;
  unsigned Opcode = UserInst->getOpcode();
  switch (Opcode) {
  case Instruction::Load: {
    LoadInst *LI = cast<LoadInst>(UserInst);
    return (LI->getPointerOperand() == Scalar);
  }
  case Instruction::Store: {
    StoreInst *SI = cast<StoreInst>(UserInst);
    return (SI->getPointerOperand() == Scalar);
  }
  case Instruction::Call: {
    CallInst *CI = cast<CallInst>(UserInst);
    Intrinsic::ID ID = getVectorIntrinsicIDForCall(CI, TLI);
    if (ID == Intrinsic::not_intrinsic)
      return NumVecArgs < CI->arg_size() &&
             is_contained(drop_begin(CI->args(), NumVecArgs), Scalar);
    return any_of(enumerate(CI->args()), [&](auto &&Arg) {
      return Arg.value().get() == Scalar &&
             isVectorIntrinsicWithScalarOpAtArg(ID, Arg.index(), TTI);
    });
  }
  default:
    return false;
  }
}

MemoryLocation getLocation(Instruction *I) {
  if (StoreInst *SI = dyn_cast<StoreInst>(I))
    return MemoryLocation::get(SI);
  if (LoadInst *LI = dyn_cast<LoadInst>(I))
    return MemoryLocation::get(LI);
  return MemoryLocation();
}

bool isSimple(Instruction *I) {
  if (LoadInst *LI = dyn_cast<LoadInst>(I))
    return LI->isSimple();
  if (StoreInst *SI = dyn_cast<StoreInst>(I))
    return SI->isSimple();
  if (MemIntrinsic *MI = dyn_cast<MemIntrinsic>(I))
    return !MI->isVolatile();
  return true;
}

bool isSelectedBaseLoad(Type *ScalarTy, ArrayRef<Value *> PointerOps,
                        const DataLayout &DL, Value *&TrueBase,
                        Value *&FalseBase,
                        SmallVectorImpl<Value *> &Conditions) {
  TrueBase = nullptr;
  FalseBase = nullptr;
  uint64_t ScalarSize = DL.getTypeStoreSize(ScalarTy);
  Conditions.assign(PointerOps.size(), nullptr);
  for (auto [Idx, P] : enumerate(PointerOps)) {
    Value *Base = P;
    uint64_t Offset = 0;
    if (auto *GEP = dyn_cast<GetElementPtrInst>(P)) {
      APInt OffsetAP(DL.getIndexTypeSizeInBits(GEP->getType()), 0);
      if (!GEP->accumulateConstantOffset(DL, OffsetAP) || OffsetAP.isNegative())
        return false;
      Offset = OffsetAP.getZExtValue();
      Base = GEP->getPointerOperand();
    }
    auto *Sel = dyn_cast<SelectInst>(Base);
    if (!Sel)
      return false;
    Value *T = Sel->getTrueValue();
    Value *F = Sel->getFalseValue();
    if (!TrueBase) {
      if (T == F)
        return false;
      TrueBase = T;
      FalseBase = F;
    } else if (TrueBase != T || FalseBase != F) {
      return false;
    }
    // Lane Idx must be at exactly Base + Idx * sizeof(ScalarTy); codegen reads
    // contiguously from TrueBase/FalseBase starting at lane 0.
    if (Offset != static_cast<uint64_t>(Idx) * ScalarSize)
      return false;
    Conditions[Idx] = Sel->getCondition();
  }
  return TrueBase != nullptr;
}

Align computeBlendedLoadBaseAlignment(ArrayRef<Value *> VL,
                                      const DataLayout &DL) {
  assert(all_of(VL, IsaPred<LoadInst>) &&
         "Expected only load lanes in a blended load.");
  const uint64_t ScalarSize = DL.getTypeStoreSize(VL.front()->getType());
  Align BaseAlignment = cast<LoadInst>(VL.front())->getAlign();
  for (auto [Idx, V] : enumerate(VL))
    BaseAlignment =
        std::min(BaseAlignment, commonAlignment(cast<LoadInst>(V)->getAlign(),
                                                Idx * ScalarSize));
  return BaseAlignment;
}

SelectInst *getBlendedLoadSelect(ArrayRef<Value *> VL) {
  Value *Ptr = cast<LoadInst>(VL.front())->getPointerOperand();
  if (auto *GEP = dyn_cast<GetElementPtrInst>(Ptr))
    Ptr = GEP->getPointerOperand();
  return cast<SelectInst>(Ptr);
}

unsigned SelectOperandAlignment::getSelectOperandIndex(const SelectInst &SI,
                                                       unsigned OpIdx) const {
  constexpr unsigned ConditionIdx = 0;
  constexpr unsigned TrueIdx = 1;
  constexpr unsigned FalseIdx = 2;
  if (OpIdx == ConditionIdx || !InvertedConditions.contains(SI.getCondition()))
    return OpIdx;
  return OpIdx == TrueIdx ? FalseIdx : TrueIdx;
}

Constant *
SelectOperandAlignment::getInversionMask(ArrayRef<Value *> Conditions) const {
  return ConstantVector::get(
      map_to_vector(Conditions, [&](Value *V) -> Constant * {
        return ConstantInt::getBool(V->getContext(),
                                    InvertedConditions.contains(V));
      }));
}

/// Match select condition \p V as a direct comparison or a lane extracted from
/// a vector comparison. Return {Cmp, IsInverted}, where IsInverted is true if
/// a constant XOR mask flips the extracted lane. Cmp is null on failure.
static PointerIntPair<CmpInst *, 1, bool> getSelectConditionCmp(Value *V) {
  if (auto *Cmp = dyn_cast<CmpInst>(V))
    return {Cmp, false};

  Value *Mask;
  uint64_t Lane;
  if (!match(V, m_ExtractElt(m_Value(Mask), m_ConstantInt(Lane))))
    return {nullptr, false};

  // An earlier SLP tree may have used an XOR to restore the original scalar
  // predicates before extracting lanes from its vector comparison.
  Constant *FlipMask;
  Value *Uniform;
  if (match(Mask, m_Xor(m_Value(Uniform), m_Constant(FlipMask)))) {
    auto *Ty = dyn_cast<FixedVectorType>(Mask->getType());
    if (!Ty || Lane >= Ty->getNumElements())
      return {nullptr, false};
    auto *Bit =
        dyn_cast_or_null<ConstantInt>(FlipMask->getAggregateElement(Lane));
    if (!Bit || !Bit->getType()->isIntegerTy(1))
      return {nullptr, false};
    return {dyn_cast<CmpInst>(Uniform), Bit->isOne()};
  }

  return {dyn_cast<CmpInst>(Mask), false};
}

/// Check whether the mask is available as a vector and both select arms
/// are already packed in a common lane order. Swapping arms would mix two
/// source vectors in each arm, even when only the mask needs a shuffle.
static bool hasPackedSelectOperands(ArrayRef<Value *> Conditions,
                                    ArrayRef<Value *> TrueVals,
                                    ArrayRef<Value *> FalseVals) {
  // Collect a full-width vector source for each operand column.
  const std::array Operands{Conditions, TrueVals, FalseVals};
  std::array<Value *, Operands.size()> Sources;
  for (const auto &[Column, Src] : zip_equal(Operands, Sources)) {
    auto *Ext = dyn_cast<ExtractElementInst>(Column.front());
    if (!Ext || Ext->getVectorOperandType()->getElementCount() !=
                    ElementCount::getFixed(Column.size()))
      return false;
    Src = Ext->getVectorOperand();
  }

  // Unpack the sources in operand order for the per-lane extract checks.
  const auto &[MaskSource, TrueSource, FalseSource] = Sources;
  for (auto [Cond, T, F] : zip_equal(Conditions, TrueVals, FalseVals)) {
    uint64_t Idx;
    if (!match(Cond, m_ExtractElt(m_Specific(MaskSource), m_Value())) ||
        !match(T, m_ExtractElt(m_Specific(TrueSource), m_ConstantInt(Idx))) ||
        !match(F, m_ExtractElt(m_Specific(FalseSource), m_SpecificInt(Idx))))
      return false;
  }

  return true;
}

std::unique_ptr<SelectOperandAlignment>
alignSelectOperands(ArrayRef<Value *> VL, ArrayRef<Value *> Conditions,
                    MutableArrayRef<Value *> TrueVals,
                    MutableArrayRef<Value *> FalseVals,
                    const TargetTransformInfo &TTI,
                    TargetTransformInfo::TargetCostKind CostKind) {
  if (!all_of(VL, IsaPred<SelectInst>))
    return nullptr;

  auto *FirstLaneCmp = getSelectConditionCmp(Conditions.front()).getPointer();
  if (!FirstLaneCmp || !Conditions.front()->getType()->isIntegerTy(1) ||
      VL.front()->getType()->isVectorTy())
    return nullptr;

  CmpInst::Predicate NormP = FirstLaneCmp->getNormalizedPredicate();
  CmpInst::Predicate SwappedPred = CmpInst::getSwappedPredicate(NormP);
  CmpInst::Predicate InversePred = CmpInst::getInversePredicate(NormP);
  CmpInst::Predicate SwappedInverse = CmpInst::getSwappedPredicate(InversePred);
  SmallBitVector InvertLane(VL.size());
  for (auto [I, Cond] : enumerate(Conditions)) {
    auto [Cmp, IsInverted] = getSelectConditionCmp(Cond);
    if (!Cmp || Cmp->getParent() != FirstLaneCmp->getParent() ||
        Cmp->getOperand(0)->getType()->getScalarType() !=
            FirstLaneCmp->getOperand(0)->getType()->getScalarType())
      return nullptr;
    CmpInst::Predicate Pred =
        IsInverted ? Cmp->getInversePredicate() : Cmp->getPredicate();
    if (Pred == NormP || Pred == SwappedPred)
      continue;
    if (Pred != InversePred && Pred != SwappedInverse)
      return nullptr;
    InvertLane.set(I);
  }
  if (InvertLane.none() || InvertLane.all() ||
      canConvertToMinOrMaxIntrinsic(VL).first != Intrinsic::not_intrinsic ||
      hasPackedSelectOperands(Conditions, TrueVals, FalseVals))
    return nullptr;

  // As with poor-throughput call seeding, a vector library routine can take
  // its slow path on inputs discarded by the selects. Cheap native intrinsics
  // do not need this safeguard.
  for (ArrayRef<Value *> Arm : {TrueVals, FalseVals})
    for (CallInst *CI : make_isa_range<CallInst>(Arm))
      if (isCallUsedOnlyAsSelectArm(*CI) &&
          TTI.getInstructionCost(CI, CostKind) >= TTI::TCC_Expensive)
        return nullptr;

  auto Alignment = std::make_unique<SelectOperandAlignment>();
  for (unsigned I : InvertLane.set_bits()) {
    std::swap(TrueVals[I], FalseVals[I]);
    Alignment->InvertedConditions.insert(Conditions[I]);
  }
  return Alignment;
}

Value *lookThroughSelectInversion(Value *Cond, Constant *FlipMask) {
  Value *Uniform;
  if (match(Cond, m_Xor(m_Value(Uniform), m_Specific(FlipMask))))
    return Uniform;
  return nullptr;
}

bool isCallUsedOnlyAsSelectArm(const CallInst &CI) {
  return !CI.use_empty() && !CI.hasNUsesOrMore(UsesLimit) &&
         all_of(CI.users(), [&](const User *U) {
           const auto *SI = dyn_cast<SelectInst>(U);
           return SI && SI->getCondition() != &CI;
         });
}

Type *getCommonGEPIndexType(ArrayRef<Value *> VL, Instruction *VL0,
                            function_ref<bool(Value *)> IsGEPLane,
                            const DataLayout &DL) {
  constexpr unsigned IndexIdx = 1;
  Type *VL0Ty = VL0->getOperand(IndexIdx)->getType();
  Type *PtrIdxTy =
      DL.getIndexType(VL0->getOperand(0)->getType()->getScalarType());
  bool AllSameTy = true;
  bool HasNonConstIdx = false;
  bool ConstsFitVL0Ty = true;
  for (Value *V : make_filter_range(VL, IsGEPLane)) {
    Value *Op = cast<GetElementPtrInst>(V)->getOperand(IndexIdx);
    if (Op->getType() != VL0Ty)
      AllSameTy = false;
    auto *CI = dyn_cast<ConstantInt>(Op);
    if (!CI) {
      // Non-constant indices are not cast, they must have the main op type.
      if (Op->getType() != VL0Ty)
        return nullptr;
      HasNonConstIdx = true;
      continue;
    }
    if (!CI->getValue().isSignedIntN(VL0Ty->getIntegerBitWidth()))
      ConstsFitVL0Ty = false;
  }
  if (AllSameTy)
    return VL0Ty;
  if (!HasNonConstIdx || VL0Ty == PtrIdxTy)
    return PtrIdxTy;
  return ConstsFitVL0Ty ? VL0Ty : nullptr;
}

bool isCopyableGEPAddressVector(ArrayRef<Value *> PointerOps) {
  SmallPtrSet<Value *, 16> UniquePtrs(llvm::from_range, PointerOps);
  if (UniquePtrs.size() != PointerOps.size())
    return false;
  auto IsConstantOffsetPtr = [](Value *P) {
    auto *GEP = dyn_cast<GetElementPtrInst>(P);
    return !GEP ||
           (GEP->getNumOperands() == 2 && isConstant(GEP->getOperand(1)));
  };
  auto *RefIt = find_if_not(PointerOps, IsConstantOffsetPtr);
  if (RefIt == PointerOps.end())
    return false;
  auto *RefGEP = dyn_cast<GetElementPtrInst>(*RefIt);
  if (!RefGEP || RefGEP->getNumOperands() != 2)
    return false;
  Value *Base = RefGEP->getPointerOperand();
  Type *PtrTy = RefGEP->getType();
  Type *SrcElemTy = RefGEP->getSourceElementType();
  // The stride and the (optional) cast opcode of the runtime indices.
  Value *Stride = nullptr;
  unsigned CastOpcode = 0;
  for (Value *P : PointerOps) {
    if (P->getType() != PtrTy)
      return false;
    if (P == Base)
      continue;
    auto *GEP = dyn_cast<GetElementPtrInst>(P);
    if (!GEP || GEP->getNumOperands() != 2 ||
        GEP->getPointerOperand() != Base ||
        GEP->getSourceElementType() != SrcElemTy)
      return false;
    Value *Idx = GEP->getOperand(1);
    if (isConstant(Idx))
      continue;
    unsigned LaneCastOpcode = 0;
    if (auto *Cast = dyn_cast<CastInst>(Idx)) {
      LaneCastOpcode = Cast->getOpcode();
      Idx = Cast->getOperand(0);
    }
    Value *LaneStride = Idx;
    if (auto *BO = dyn_cast<BinaryOperator>(Idx)) {
      if (isa<Constant>(BO->getOperand(1)))
        LaneStride = BO->getOperand(0);
      else if (isa<Constant>(BO->getOperand(0)))
        LaneStride = BO->getOperand(1);
    }
    if (!Stride) {
      Stride = LaneStride;
      CastOpcode = LaneCastOpcode;
      continue;
    }
    if (LaneStride != Stride || LaneCastOpcode != CastOpcode)
      return false;
  }
  return Stride != nullptr;
}

void addMask(SmallVectorImpl<int> &Mask, ArrayRef<int> SubMask,
             bool ExtendingManyInputs) {
  if (SubMask.empty())
    return;
  assert(
      (!ExtendingManyInputs || SubMask.size() > Mask.size() ||
       // Check if input scalars were extended to match the size of other node.
       (SubMask.size() == Mask.size() && Mask.back() == PoisonMaskElem)) &&
      "SubMask with many inputs support must be larger than the mask.");
  if (Mask.empty()) {
    Mask.append(SubMask.begin(), SubMask.end());
    return;
  }
  SmallVector<int> NewMask(SubMask.size(), PoisonMaskElem);
  int TermValue = std::min(Mask.size(), SubMask.size());
  for (int I = 0, E = SubMask.size(); I < E; ++I) {
    if (SubMask[I] == PoisonMaskElem ||
        (!ExtendingManyInputs &&
         (SubMask[I] >= TermValue || Mask[SubMask[I]] >= TermValue)))
      continue;
    NewMask[I] = Mask[SubMask[I]];
  }
  Mask.swap(NewMask);
}

void fixupOrderingIndices(MutableArrayRef<unsigned> Order) {
  const size_t Sz = Order.size();
  SmallBitVector UnusedIndices(Sz, /*t=*/true);
  SmallBitVector MaskedIndices(Sz);
  for (unsigned I = 0; I < Sz; ++I) {
    if (Order[I] < Sz)
      UnusedIndices.reset(Order[I]);
    else
      MaskedIndices.set(I);
  }
  if (MaskedIndices.none())
    return;
  assert(UnusedIndices.count() == MaskedIndices.count() &&
         "Non-synced masked/available indices.");
  int Idx = UnusedIndices.find_first();
  int MIdx = MaskedIndices.find_first();
  while (MIdx >= 0) {
    assert(Idx >= 0 && "Indices must be synced.");
    Order[MIdx] = Idx;
    Idx = UnusedIndices.find_next(Idx);
    MIdx = MaskedIndices.find_next(MIdx);
  }
}

SmallBitVector getAltInstrMask(ArrayRef<Value *> VL, Type *ScalarTy,
                               unsigned Opcode0, unsigned Opcode1) {
  unsigned ScalarTyNumElements = getNumElements(ScalarTy);
  SmallBitVector OpcodeMask(VL.size() * ScalarTyNumElements, false);
  for (unsigned Lane : seq<unsigned>(VL.size())) {
    if (isa<PoisonValue>(VL[Lane]))
      continue;
    if (cast<Instruction>(VL[Lane])->getOpcode() == Opcode1)
      OpcodeMask.set(Lane * ScalarTyNumElements,
                     Lane * ScalarTyNumElements + ScalarTyNumElements);
  }
  return OpcodeMask;
}

SmallVector<Constant *> replicateMask(ArrayRef<Constant *> Val, unsigned VF) {
  assert(none_of(Val, [](Constant *C) { return C->getType()->isVectorTy(); }) &&
         "Expected scalar constants.");
  SmallVector<Constant *> NewVal(Val.size() * VF);
  for (auto [I, V] : enumerate(Val))
    std::fill_n(NewVal.begin() + I * VF, VF, V);
  return NewVal;
}

Intrinsic::ID getMaskedDivRemIntrinsic(unsigned Opcode) {
  switch (Opcode) {
  case Instruction::UDiv:
    return Intrinsic::masked_udiv;
  case Instruction::SDiv:
    return Intrinsic::masked_sdiv;
  case Instruction::URem:
    return Intrinsic::masked_urem;
  case Instruction::SRem:
    return Intrinsic::masked_srem;
  default:
    llvm_unreachable("Unexpected opcode");
  }
}

/// Returns true if \p I is a part of a single-use chain, computing an address,
/// which does not pay off the vectorization: all the lanes are extracted for
/// the scalar addresses, the extracts delay the memory accesses.
static bool isNonProfitableIndex(const Instruction *I) {
  constexpr unsigned MaxIndexChainLength = 3;
  const User *U = I->user_back();
  for ([[maybe_unused]] unsigned _ : seq<unsigned>(MaxIndexChainLength)) {
    if (isa<GetElementPtrInst>(U))
      return true;
    if (!isa<Instruction>(U) || !U->hasOneUse())
      return false;
    U = U->user_back();
  }
  return false;
}

bool isOnceUsedSeed(const Instruction *I) {
  if (!I->hasOneUse() || isNonProfitableIndex(I))
    return false;
  // The operation with the identity or the absorbing constant is folded away
  // before the codegen, the vector node only repacks the lanes.
  if (const auto *BO = dyn_cast<BinaryOperator>(I)) {
    unsigned Opcode = BO->getOpcode();
    Type *Ty = BO->getType();
    for (unsigned Idx : seq<unsigned>(2)) {
      const auto *C = dyn_cast<Constant>(BO->getOperand(Idx));
      if (C && (C == ConstantExpr::getBinOpIdentity(
                         Opcode, Ty, /*AllowRHSConstant=*/Idx == 1) ||
                C == ConstantExpr::getBinOpAbsorber(
                         Opcode, Ty, /*AllowLHSConstant=*/Idx == 0)))
        return false;
    }
  }
  const User *U = I->user_back();
  if (isa<ExtractElementInst, ExtractValueInst>(I))
    return isa<InsertElementInst, InsertValueInst>(U);
  if (isa<CastInst>(I))
    return !isa<FPToSIInst, FPToUIInst>(I) &&
           (!isa<CastInst>(U) || U->hasOneUse());
  return isa<BinaryOperator, UnaryOperator, SelectInst, FreezeInst, CallInst>(
      I);
}

Instruction *lookThroughCastRoundTrip(Value *V, bool MustBeElidable) {
  auto *Wide = dyn_cast<FPExtInst>(V);
  if (!Wide || !Wide->hasOneUse())
    return nullptr;
  auto *Narrow = dyn_cast<FPTruncInst>(Wide->getOperand(0));
  if (!Narrow || !Narrow->hasOneUse())
    return nullptr;
  Value *Src = Narrow->getOperand(0);
  if (!isa<Instruction>(Src) || Src->getType() != Wide->getType())
    return nullptr;
  if (MustBeElidable && !(Wide->hasAllowContract() && Wide->hasNoNaNs() &&
                          Wide->hasNoInfs() && Narrow->hasAllowContract()))
    return nullptr;
  return Narrow;
}

namespace {

/// Shifts and the mask accumulated from the narrow ops on the current path:
/// the shifts above and at the narrow level, the bitwidth of the narrow ops
/// (0 if none) and the mask from the absorbed narrow ands.
struct NarrowedChainState {
  unsigned Shift = 0;
  unsigned NarrowShift = 0;
  unsigned NarrowBW = 0;
  APInt NarrowMask = APInt(1, 0);

  /// The mask for the absorbed narrow ops in the leaf type, applied before
  /// widening and shifting; all-ones if nothing was absorbed.
  APInt getMask(unsigned LeafBW) const {
    if (NarrowBW == 0)
      return APInt::getAllOnes(LeafBW);
    return (NarrowMask & (APInt::getAllOnes(NarrowBW) << NarrowShift))
        .lshr(NarrowShift)
        .trunc(LeafBW);
  }
};

} // namespace

static void
collectNarrowedLeavesImpl(Value *V, unsigned RdxOpcode, unsigned WideBW,
                          NarrowedChainState S, unsigned Depth,
                          unsigned MaxDepth,
                          SmallVectorImpl<NarrowedLeafInfo> &Leaves,
                          SmallVectorImpl<Instruction *> &ChainInsts) {
  if (Depth < MaxDepth) {
    if (auto *Z = dyn_cast<ZExtInst>(V);
        Z && Z->getSrcTy()->isIntegerTy() && !Z->getSrcTy()->isIntegerTy(1)) {
      ChainInsts.push_back(Z);
      return collectNarrowedLeavesImpl(Z->getOperand(0), RdxOpcode, WideBW, S,
                                       Depth + 1, MaxDepth, Leaves, ChainInsts);
    }
    if (auto *BO = dyn_cast<BinaryOperator>(V)) {
      if (BO->getOpcode() == RdxOpcode) {
        ChainInsts.push_back(BO);
        collectNarrowedLeavesImpl(BO->getOperand(0), RdxOpcode, WideBW, S,
                                  Depth + 1, MaxDepth, Leaves, ChainInsts);
        collectNarrowedLeavesImpl(BO->getOperand(1), RdxOpcode, WideBW, S,
                                  Depth + 1, MaxDepth, Leaves, ChainInsts);
        return;
      }
      const APInt *Amt;
      unsigned BW = V->getType()->getScalarSizeInBits();
      auto *Z = dyn_cast<ZExtInst>(BO->getOperand(0));
      if (BO->getOpcode() == Instruction::Shl && Z && S.NarrowBW == 0 &&
          match(BO->getOperand(1), m_APInt(Amt)) && Amt->ult(BW) &&
          Z->getSrcTy()->isIntegerTy() && !Z->getSrcTy()->isIntegerTy(1) &&
          (BW == WideBW ||
           Z->getSrcTy()->getIntegerBitWidth() + Amt->getZExtValue() <= BW) &&
          S.Shift + Amt->getZExtValue() < WideBW) {
        ChainInsts.push_back(BO);
        ChainInsts.push_back(Z);
        S.Shift += Amt->getZExtValue();
        return collectNarrowedLeavesImpl(Z->getOperand(0), RdxOpcode, WideBW, S,
                                         Depth + 1, MaxDepth, Leaves,
                                         ChainInsts);
      }
      // Narrow shls fold into the shift and narrow ands into the mask; the
      // mask clears the bits the shls shift out. Only same-width ops compose
      // on one path, and the combined shift must stay a valid shift amount in
      // both types.
      if (BW < WideBW && (S.NarrowBW == 0 || BW == S.NarrowBW)) {
        if (BO->getOpcode() == Instruction::Shl &&
            match(BO->getOperand(1), m_APInt(Amt)) && Amt->ult(BW) &&
            S.NarrowShift + Amt->getZExtValue() < BW &&
            S.Shift + S.NarrowShift + Amt->getZExtValue() < WideBW) {
          ChainInsts.push_back(BO);
          if (BO->hasNoUnsignedWrap() && S.NarrowBW == 0) {
            S.Shift += Amt->getZExtValue();
            // Lossless shls shift out only known-zero bits; record them as
            // the mask so matching lanes can form a splat.
            S.NarrowBW = BW;
            S.NarrowMask = APInt::getLowBitsSet(BW, BW - Amt->getZExtValue());
          } else {
            if (S.NarrowBW == 0) {
              S.NarrowBW = BW;
              S.NarrowMask = APInt::getAllOnes(BW);
            }
            S.NarrowShift += Amt->getZExtValue();
          }
          return collectNarrowedLeavesImpl(BO->getOperand(0), RdxOpcode, WideBW,
                                           S, Depth + 1, MaxDepth, Leaves,
                                           ChainInsts);
        }
        Value *X;
        if (match(BO, m_c_And(m_Value(X), m_APInt(Amt)))) {
          ChainInsts.push_back(BO);
          if (S.NarrowBW == 0) {
            S.NarrowBW = BW;
            S.NarrowMask = APInt::getAllOnes(BW);
          }
          S.NarrowMask &= *Amt << S.NarrowShift;
          return collectNarrowedLeavesImpl(X, RdxOpcode, WideBW, S, Depth + 1,
                                           MaxDepth, Leaves, ChainInsts);
        }
      }
    }
  }
  Leaves.emplace_back(V, S.Shift + S.NarrowShift,
                      S.getMask(V->getType()->getScalarSizeInBits()));
}

void collectNarrowedLeaves(Value *V, unsigned RdxOpcode, unsigned WideBW,
                           unsigned MaxDepth,
                           SmallVectorImpl<NarrowedLeafInfo> &Leaves,
                           SmallVectorImpl<Instruction *> &ChainInsts) {
  collectNarrowedLeavesImpl(V, RdxOpcode, WideBW, NarrowedChainState(),
                            /*Depth=*/0, MaxDepth, Leaves, ChainInsts);
}

TargetTransformInfo::TargetCostKind getSLPCostKind(const Function *F) {
  assert(F && "Expected function.");
  return F->hasOptSize() ? TTI::TCK_CodeSize : TTI::TCK_RecipThroughput;
}

/// Checks if \p V is a zero-extended sub-field of a wider integer scalar.
/// Returns the source scalar, the field width and the field offset.
static std::optional<std::tuple<Value *, unsigned, unsigned>>
matchExtractedField(Value *V) {
  if (!V->getType()->isIntegerTy())
    return std::nullopt;
  // Field offset for the field-aligned shift amount, if the shifted value of
  // the given bit width keeps at least one full field.
  auto GetFieldOffset = [](const APInt *Amt, unsigned BitWidth,
                           unsigned FieldWidth) -> std::optional<unsigned> {
    uint64_t ShAmt = Amt->getLimitedValue(BitWidth);
    if (ShAmt % FieldWidth != 0 || ShAmt + FieldWidth > BitWidth)
      return std::nullopt;
    return ShAmt / FieldWidth;
  };
  // Checks if the low bits of Val are a sub-field of the given width of a
  // wider integer scalar. Val is a scalar integer, since V is one, and so is
  // the matched source.
  auto MatchLowField =
      [&](Value *Val,
          unsigned FieldWidth) -> std::optional<std::pair<Value *, unsigned>> {
    Value *Src;
    const APInt *Amt;
    // Only the low bits of Val are observed, so lshr and ashr are equivalent.
    if (match(Val, m_Trunc(m_Shr(m_Value(Src), m_APInt(Amt)))) ||
        match(Val, m_Shr(m_Value(Src), m_APInt(Amt)))) {
      if (std::optional<unsigned> Offset = GetFieldOffset(
              Amt, Src->getType()->getIntegerBitWidth(), FieldWidth)) {
        // The truncation of the shifted value keeps the field, look through it.
        match(Src, m_Trunc(m_Value(Src)));
        return std::make_pair(Src, *Offset);
      }
      return std::nullopt;
    }
    if (match(Val, m_Trunc(m_Value(Src))) &&
        Src->getType()->getIntegerBitWidth() >= FieldWidth)
      return std::make_pair(Src, 0u);
    // Val itself is the source of its low field.
    if (Val->getType()->getIntegerBitWidth() > FieldWidth)
      return std::make_pair(Val, 0u);
    return std::nullopt;
  };
  Value *Val;
  const APInt *Mask;
  // and Val, (1 << FieldWidth) - 1 or zext i<FieldWidth> Val - the low bits of
  // Val.
  unsigned FieldWidth = 0;
  if (match(V, m_c_And(m_Value(Val), m_APInt(Mask))) && Mask->isMask())
    FieldWidth = Mask->popcount();
  else if (match(V, m_ZExt(m_Value(Val))))
    FieldWidth = Val->getType()->getIntegerBitWidth();
  if (FieldWidth != 0) {
    if (std::optional<std::pair<Value *, unsigned>> Field =
            MatchLowField(Val, FieldWidth))
      return std::make_tuple(Field->first, FieldWidth, Field->second);
    return std::nullopt;
  }
  unsigned LaneWidth = V->getType()->getIntegerBitWidth();
  Value *Src;
  const APInt *Amt;
  if (match(V, m_Trunc(m_LShr(m_Value(Src), m_APInt(Amt))))) {
    unsigned SrcWidth = Src->getType()->getIntegerBitWidth();
    uint64_t ShAmt = Amt->getLimitedValue(SrcWidth);
    // The field itself, if the lane width is the field width.
    if (std::optional<unsigned> Offset =
            GetFieldOffset(Amt, SrcWidth, LaneWidth))
      return std::make_tuple(Src, LaneWidth, *Offset);
    // The zero-extended top field of the source.
    unsigned FieldWidth = SrcWidth - ShAmt;
    if (FieldWidth > 0 && FieldWidth < LaneWidth && ShAmt % FieldWidth == 0)
      return std::make_tuple(Src, FieldWidth, ShAmt / FieldWidth);
    return std::nullopt;
  }
  if (match(V, m_LShr(m_Value(Src), m_APInt(Amt)))) {
    // The zero-extended top field of the source, if the result keeps exactly
    // one field. Look through a truncation of the shifted value.
    unsigned ShfWidth = Src->getType()->getIntegerBitWidth();
    uint64_t ShAmt = Amt->getLimitedValue(ShfWidth);
    unsigned FieldWidth = ShfWidth - ShAmt;
    if (FieldWidth > 0 && ShAmt % FieldWidth == 0) {
      match(Src, m_Trunc(m_Value(Src)));
      return std::make_tuple(Src, FieldWidth, ShAmt / FieldWidth);
    }
    return std::nullopt;
  }
  if (match(V, m_Trunc(m_Value(Src))))
    return std::make_tuple(Src, LaneWidth, 0u);
  return std::nullopt;
}

std::optional<std::tuple<Value *, unsigned, SmallVector<int>>>
matchGatheredExtractedFields(ArrayRef<Value *> VL, const DataLayout &DL) {
  // Splats are emitted as broadcasts, sub-fields of a constant are folded.
  // The bitcast to the field vector maps lane 0 to the least significant
  // field on little-endian targets only.
  if (VL.size() < 2 || !VL.front()->getType()->isIntegerTy() || isSplat(VL) ||
      DL.isBigEndian())
    return std::nullopt;
  Value *Src = nullptr;
  unsigned FieldWidth = 0;
  SmallVector<int> Mask(VL.size(), PoisonMaskElem);
  for (auto [Idx, V] : make_filter_range(enumerate(VL), [](const auto &P) {
         return !isa<UndefValue>(P.value());
       })) {
    if (V->getType() != VL.front()->getType())
      return std::nullopt;
    std::optional<std::tuple<Value *, unsigned, unsigned>> Field =
        matchExtractedField(V);
    if (!Field || (Src && (Src != std::get<0>(*Field) ||
                           FieldWidth != std::get<1>(*Field))))
      return std::nullopt;
    Src = std::get<0>(*Field);
    FieldWidth = std::get<1>(*Field);
    Mask[Idx] = std::get<2>(*Field);
  }
  // The field width is a whole number of bytes and divides the source
  // exactly, same as for the packing layout, so the source bitcasts to the
  // field vector.
  if (!Src || isa<Constant>(Src) || FieldWidth % 8 != 0 ||
      Src->getType()->getIntegerBitWidth() % FieldWidth != 0)
    return std::nullopt;
  // The same field in every lane is a splat, emitted as a broadcast.
  if (all_of(Mask, [First = *find_if(Mask, not_equal_to(PoisonMaskElem))](
                       int MaskElt) {
        return MaskElt == PoisonMaskElem || MaskElt == First;
      }))
    return std::nullopt;
  return std::make_tuple(Src, FieldWidth, std::move(Mask));
}

/// Deeper than the standard analysis recursion depth to keep the numeric
/// bound precise through arithmetic carry chains.
constexpr unsigned MaxBitPackAnalysisDepth = MaxAnalysisRecursionDepth + 2;

APInt getScalarMaxValue(const Value *V, unsigned Depth) {
  unsigned BitWidth = V->getType()->getScalarSizeInBits();
  const APInt Unknown = APInt::getAllOnes(BitWidth);
  if (Depth > MaxBitPackAnalysisDepth || !V->getType()->isIntegerTy())
    return Unknown;
  const APInt *C, *Amt;
  if (match(V, m_APInt(C)))
    return *C;
  Value *L, *R;
  if (match(V, m_Add(m_Value(L), m_Value(R))) ||
      match(V, m_Or(m_Value(L), m_Value(R))) ||
      match(V, m_Xor(m_Value(L), m_Value(R))))
    return getScalarMaxValue(L, Depth + 1)
        .uadd_sat(getScalarMaxValue(R, Depth + 1));
  if (match(V, m_NUWSub(m_Value(L), m_Value(R))))
    return getScalarMaxValue(L, Depth + 1);
  if (match(V, m_Mul(m_Value(L), m_Value(R))))
    return getScalarMaxValue(L, Depth + 1)
        .umul_sat(getScalarMaxValue(R, Depth + 1));
  if (match(V, m_And(m_Value(L), m_Value(R))))
    return APIntOps::umin(getScalarMaxValue(L, Depth + 1),
                          getScalarMaxValue(R, Depth + 1));
  if (match(V, m_LShr(m_Value(L), m_APInt(Amt))) && Amt->ult(BitWidth))
    return getScalarMaxValue(L, Depth + 1).lshr(*Amt);
  if (match(V, m_Shl(m_Value(L), m_APInt(Amt))) && Amt->ult(BitWidth)) {
    APInt LMax = getScalarMaxValue(L, Depth + 1);
    return LMax.getActiveBits() + Amt->getZExtValue() <= BitWidth
               ? LMax.shl(*Amt)
               : Unknown;
  }
  if (match(V, m_ZExt(m_Value(L))))
    return getScalarMaxValue(L, Depth + 1).zext(BitWidth);
  if (match(V, m_Trunc(m_Value(L)))) {
    APInt Max = getScalarMaxValue(L, Depth + 1);
    return Max.getActiveBits() <= BitWidth ? Max.trunc(BitWidth) : Unknown;
  }
  if (match(V, m_SExt(m_Value(L)))) {
    APInt Max = getScalarMaxValue(L, Depth + 1);
    return Max.isNonNegative() ? Max.zext(BitWidth) : Unknown;
  }
  Value *F;
  if (match(V, m_Select(m_Value(), m_Value(L), m_Value(F))))
    return APIntOps::umax(getScalarMaxValue(L, Depth + 1),
                          getScalarMaxValue(F, Depth + 1));
  return Unknown;
}

std::optional<BitPackInfo> computeBitPackInfo(unsigned BitWidth,
                                              ArrayRef<APInt> PossibleBits,
                                              ArrayRef<uint64_t> ShlAmts,
                                              ArrayRef<APInt> Masks) {
  unsigned NumElts = PossibleBits.size();
  BitPackInfo Info;
  Info.LShrAmts.assign(NumElts, 0);
  for (unsigned Idx : seq(NumElts)) {
    APInt Possible = PossibleBits[Idx].shl(ShlAmts[Idx]) & Masks[Idx];
    if (Possible.isZero())
      continue;
    unsigned Lo, W;
    if (!Possible.isShiftedMask(Lo, W))
      return std::nullopt;
    if (Info.FieldWidth == 0) {
      if (W % 8 != 0 || BitWidth % W != 0)
        return std::nullopt;
      Info.FieldWidth = W;
      Info.LaneOfField.assign(BitWidth / W, BitPackInfo::NoLane);
    }
    if (W != Info.FieldWidth || Lo % W != 0)
      return std::nullopt;
    unsigned Field = Lo / W;
    if (Info.LaneOfField[Field] != BitPackInfo::NoLane)
      return std::nullopt;
    Info.LaneOfField[Field] = Idx;
    Info.LShrAmts[Idx] = Lo - ShlAmts[Idx];
  }
  if (Info.FieldWidth == 0)
    return std::nullopt;
  return Info;
}

SmallVector<int> getBitPackMask(const BitPackInfo &Info, unsigned NumBytes,
                                unsigned NumElts, unsigned BytesPerLane) {
  unsigned BytesPerField = Info.FieldWidth / 8;
  SmallVector<int> Mask;
  for (unsigned J : seq(NumBytes)) {
    unsigned Lane = Info.LaneOfField[J / BytesPerField];
    Mask.push_back(Lane == BitPackInfo::NoLane
                       ? (int)(NumElts * BytesPerLane)
                       : (int)(Lane * BytesPerLane + J % BytesPerField));
  }
  return Mask;
}

Value *buildBitPack(IRBuilderBase &Builder, Value *X, const BitPackInfo &Info,
                    Type *ResultTy, unsigned ShiftWidth, unsigned &NumInsts) {
  NumInsts = 0;
  auto *VecTy = cast<FixedVectorType>(X->getType());
  unsigned BitWidth = VecTy->getScalarSizeInBits();
  assert(BitWidth % 8 == 0 &&
         "The byte-multiple field width divides the result bit width.");
  unsigned NumElts = VecTy->getNumElements();
  Value *Y = X;
  if (ShiftWidth != BitWidth) {
    // Compacting a zext back to its source is free, use it directly.
    if (auto *Z = dyn_cast<ZExtInst>(X);
        Z && Z->getSrcTy()->getScalarSizeInBits() == ShiftWidth)
      Y = Z->getOperand(0);
    else {
      Y = Builder.CreateTrunc(
          Y, FixedVectorType::get(IntegerType::get(X->getContext(), ShiftWidth),
                                  NumElts));
      ++NumInsts;
    }
  }
  if (Info.needsShift()) {
    SmallVector<Constant *> Amts;
    for (uint64_t A : Info.LShrAmts)
      Amts.push_back(
          ConstantInt::get(IntegerType::get(X->getContext(), ShiftWidth), A));
    Y = Builder.CreateLShr(Y, ConstantVector::get(Amts));
    ++NumInsts;
  }
  unsigned InBytes = NumElts * (ShiftWidth / 8);
  auto *ByteTy = FixedVectorType::get(Builder.getInt8Ty(), InBytes);
  SmallVector<int> Mask = getBitPackMask(
      Info, ResultTy->getScalarSizeInBits() / 8, NumElts, ShiftWidth / 8);
  // Fields in lane order, possibly reversed, are a truncation of the shifted
  // lanes. A reversal of byte fields is a bswap.
  bool IsReversed = equal(Info.LaneOfField, reverse(seq<unsigned>(NumElts)));
  if (IsReversed || equal(Info.LaneOfField, seq<unsigned>(NumElts))) {
    Value *Fields = Builder.CreateTrunc(
        Y, Y->getType()->getWithNewBitWidth(Info.FieldWidth));
    NumInsts += 1 + (Info.FieldWidth != ShiftWidth) + IsReversed;
    if (IsReversed && Info.FieldWidth == 8)
      return Builder.CreateUnaryIntrinsic(
          Intrinsic::bswap, Builder.CreateBitCast(Fields, ResultTy));
    if (IsReversed)
      Fields = Builder.CreateVectorReverse(Fields);
    return Builder.CreateBitCast(Fields, ResultTy);
  }
  Value *Packed = Builder.CreateShuffleVector(
      Builder.CreateBitCast(Y, ByteTy),
      is_contained(Info.LaneOfField, BitPackInfo::NoLane)
          ? Constant::getNullValue(ByteTy)
          : PoisonValue::get(ByteTy),
      Mask);
  NumInsts += 3;
  return Builder.CreateBitCast(Packed, ResultTy);
}

void redirectDbgValues(Instruction &From, Value &To) {
  SmallVector<DbgVariableRecord *, 2> DVRs;
  findDbgValues(&From, DVRs);
  auto *ExI = dyn_cast<Instruction>(&To);
  for (DbgVariableRecord *DVR : DVRs) {
    if (!DVR->isDbgValue())
      continue;
    Instruction *MarkedI = DVR->getInstruction();
    if (ExI && MarkedI->getParent() != ExI->getParent())
      continue;
    if (!ExI || ExI->comesBefore(MarkedI)) {
      DVR->replaceVariableLocationOp(&From, &To);
      continue;
    }
    DebugVariableAggregate Var(DVR);
    auto HasSameVar = [&](auto Records) {
      return any_of(filterDbgVars(Records),
                    [&](const DbgVariableRecord &Other) {
                      return DebugVariableAggregate(&Other) == Var;
                    });
    };
    if (HasSameVar(make_range(std::next(DVR->getIterator()),
                              MarkedI->getDbgRecordRange().end())) ||
        any_of(make_range(std::next(MarkedI->getIterator()),
                          std::next(ExI->getIterator())),
               [&](const Instruction &I) {
                 return HasSameVar(I.getDbgRecordRange());
               }))
      continue;
    DbgVariableRecord *NewDVR = DVR->clone();
    NewDVR->replaceVariableLocationOp(&From, &To);
    ExI->getParent()->insertDbgRecordAfter(NewDVR, ExI);
  }
}

bool isFirstInsertElement(const InsertElementInst *IE1,
                          const InsertElementInst *IE2) {
  if (IE1 == IE2)
    return false;
  const auto *I1 = IE1;
  const auto *I2 = IE2;
  const InsertElementInst *PrevI1;
  const InsertElementInst *PrevI2;
  unsigned Idx1 = *getElementIndex(IE1);
  unsigned Idx2 = *getElementIndex(IE2);
  do {
    if (I2 == IE1)
      return true;
    if (I1 == IE2)
      return false;
    PrevI1 = I1;
    PrevI2 = I2;
    if (I1 && (I1 == IE1 || I1->hasOneUse()) &&
        getElementIndex(I1).value_or(Idx2) != Idx2)
      I1 = dyn_cast<InsertElementInst>(I1->getOperand(0));
    if (I2 && ((I2 == IE2 || I2->hasOneUse())) &&
        getElementIndex(I2).value_or(Idx1) != Idx1)
      I2 = dyn_cast<InsertElementInst>(I2->getOperand(0));
  } while ((I1 && PrevI1 != I1) || (I2 && PrevI2 != I2));
  llvm_unreachable("Two different buildvectors not expected.");
}

DebugLoc getDebugLocFromPHI(const PHINode &PN) {
  if (DebugLoc DL = PN.getDebugLoc())
    return DL;
  return DebugLoc::getUnknown();
}

std::optional<unsigned> getAggregateSize(Instruction *InsertInst) {
  if (auto *IE = dyn_cast<InsertElementInst>(InsertInst))
    return cast<FixedVectorType>(IE->getType())->getNumElements();

  unsigned AggregateSize = 1;
  auto *IV = cast<InsertValueInst>(InsertInst);
  Type *CurrentType = IV->getType();
  do {
    if (auto *ST = dyn_cast<StructType>(CurrentType)) {
      for (auto *Elt : ST->elements())
        if (Elt != ST->getElementType(0)) // check homogeneity
          return std::nullopt;
      AggregateSize *= ST->getNumElements();
      CurrentType = ST->getElementType(0);
    } else if (auto *AT = dyn_cast<ArrayType>(CurrentType)) {
      AggregateSize *= AT->getNumElements();
      CurrentType = AT->getElementType();
    } else if (auto *VT = dyn_cast<FixedVectorType>(CurrentType)) {
      AggregateSize *= VT->getNumElements();
      return AggregateSize;
    } else if (CurrentType->isSingleValueType()) {
      return AggregateSize;
    } else {
      return std::nullopt;
    }
  } while (true);
}

const Loop *findInnermostNonInvariantLoop(const Loop *L, ArrayRef<Value *> VL) {
  assert(L && "Expected valid loop");
  auto IsLoopInvariant = [&](const Loop *L, ArrayRef<Value *> VL) {
    return all_of(make_isa_range<Instruction>(VL),
                  [L](Instruction *I) { return L->isLoopInvariant(I); });
  };
  while (L && IsLoopInvariant(L, VL))
    L = L->getParentLoop();
  return L;
}

unsigned getLoopTripCount(const Loop *L, ScalarEvolution &SE,
                          unsigned LoopAwareTripCount) {
  if (LoopAwareTripCount == 0)
    return 1;
  unsigned Scale = SE.getSmallConstantTripCount(L);
  if (Scale == 0)
    Scale = getLoopEstimatedTripCount(const_cast<Loop *>(L)).value_or(0);
  if (Scale != 0) {
    // Multiple exiting blocks - choose the minimum between trip count (scale)
    // and LoopAwareTripCount, since the multiple exit loops can be terminated
    // early.
    if (!L->getExitingBlock())
      return std::min<unsigned>(LoopAwareTripCount, Scale);
    return Scale;
  }
  return LoopAwareTripCount;
}

/// Checks if the instructions in \p Blocks (by the block numbers) use the
/// values of \p L, directly or through the other instructions.
static bool usesLoopValues(const Loop &L, const SmallBitVector &Blocks) {
  SmallVector<const Instruction *> Worklist;
  for (BasicBlock *BB : L.blocks())
    for (const Instruction &I : *BB)
      Worklist.push_back(&I);
  SmallPtrSet<const Instruction *, 16> Visited;
  while (!Worklist.empty()) {
    for (const Instruction *UI :
         map_range(Worklist.pop_back_val()->users(), CastTo<Instruction>)) {
      if (L.contains(UI) || !Visited.insert(UI).second)
        continue;
      if (Blocks.test(UI->getParent()->getNumber()))
        return true;
      Worklist.push_back(UI);
    }
  }
  return false;
}

SmallVector<SiblingLoopRegions> collectSiblingLoopRegions(const LoopInfo &LI,
                                                          ScalarEvolution &SE) {
  SmallVector<SiblingLoopRegions> Regions;
  if (LI.empty())
    return Regions;
  SmallVector<Loop *, 4> Loops = LI.getLoopsInPreorder();
  unsigned NumBlocks =
      Loops.front()->getHeader()->getParent()->getMaxBlockNumber();
  // The walks below visit the blocks after each sibling loop, so the loops of
  // the headers are looked up by the block numbers.
  SmallVector<const Loop *> HeaderLoops(NumBlocks);
  for (const Loop *L : Loops)
    HeaderLoops[L->getHeader()->getNumber()] = L;
  // The trip counts of the loops with the exits, not affine in them, need the
  // brute force evaluation, too expensive for the visit order only, so such
  // loops are not compared.
  SmallDenseMap<const Loop *, const SCEV *> TripCounts;
  auto GetTripCount = [&](const Loop *L) -> const SCEV * {
    auto [It, Inserted] = TripCounts.try_emplace(L);
    if (!Inserted)
      return It->second;
    auto IsAffineIn = [&](const SCEV *S) {
      const auto *AR = dyn_cast<SCEVAddRecExpr>(S);
      return AR && AR->getLoop() == L && AR->isAffine();
    };
    SmallVector<BasicBlock *> Exiting;
    L->getExitingBlocks(Exiting);
    if (all_of(Exiting, [&](BasicBlock *BB) {
          Value *LHS, *RHS;
          if (!match(BB->getTerminator(),
                     m_Br(m_ICmp(m_Value(LHS), m_Value(RHS)), m_BasicBlock(),
                          m_BasicBlock())))
            return false;
          const SCEV *LHSS = SE.getSCEV(LHS);
          const SCEV *RHSS = SE.getSCEV(RHS);
          return (IsAffineIn(LHSS) && SE.isLoopInvariant(RHSS, L)) ||
                 (IsAffineIn(RHSS) && SE.isLoopInvariant(LHSS, L));
        })) {
      if (const SCEV *BTC = SE.getBackedgeTakenCount(L);
          !isa<SCEVCouldNotCompute>(BTC))
        It->second = BTC;
    }
    return It->second;
  };
  auto CollectRegions = [&](ArrayRef<Loop *> Siblings, const Loop *Parent) {
    if (Siblings.size() < 2)
      return;
    for (Loop *Producer : Siblings) {
      // The values, used only inside of the producer, are not gathered.
      if (none_of(Producer->blocks(), [&](BasicBlock *BB) {
            return any_of(*BB, [&](Instruction &I) {
              return any_of(I.users(), [&](User *U) {
                return !Producer->contains(cast<Instruction>(U));
              });
            });
          }))
        continue;
      // The blocks, reachable from Starts, not crossing the producer and the
      // headers of the parent loops. With StopAt, only the blocks of the parent
      // loop up to the sibling headers, collected in StopAt, except for the
      // sibling loops with the trip count, equal to BTC.
      auto CollectReachable =
          [&](ArrayRef<BasicBlock *> Starts, SmallBitVector &Reachable,
              SmallSetVector<BasicBlock *, 4> *StopAt, const SCEV *BTC) {
            Reachable.resize(NumBlocks);
            SmallVector<BasicBlock *> Worklist(Starts);
            while (!Worklist.empty()) {
              BasicBlock *BB = Worklist.pop_back_val();
              const Loop *L = HeaderLoops[BB->getNumber()];
              if (Reachable.test(BB->getNumber()) || L == Producer ||
                  (Parent && ((StopAt && !Parent->contains(BB)) ||
                              (L && L->contains(Parent)))))
                continue;
              if (StopAt && L && L->getParentLoop() == Parent &&
                  (!BTC || BTC != GetTripCount(L))) {
                StopAt->insert(BB);
                continue;
              }
              Reachable.set(BB->getNumber());
              append_range(Worklist, successors(BB));
            }
          };
      SmallVector<BasicBlock *> Exits;
      Producer->getExitBlocks(Exits);
      SmallBitVector Between;
      SmallSetVector<BasicBlock *, 4> ConsumerHeaders;
      SiblingLoopRegions R;
      // Only the trees, which use the producer values, gather them. The early
      // visited producer may gather the values of the later loops, carried by
      // the parent loop, so it is not visited early without such trees.
      auto CollectConsumers = [&](const SCEV *BTC) {
        Between.clear();
        ConsumerHeaders.clear();
        R.Consumer.clear();
        CollectReachable(Exits, Between, &ConsumerHeaders, BTC);
        if (ConsumerHeaders.empty())
          return false;
        CollectReachable(ConsumerHeaders.getArrayRef(), R.Consumer,
                         /*StopAt=*/nullptr, /*BTC=*/nullptr);
        return usesLoopValues(*Producer, R.Consumer);
      };
      // The trip counts are expensive: they are computed only if the producer
      // values are used after the next sibling loops. The next sibling loops
      // with the proven equal trip count join the producer trees, so the
      // consumers are collected again over them.
      if (!CollectConsumers(/*BTC=*/nullptr))
        continue;
      const SCEV *BTC = GetTripCount(Producer);
      if (BTC &&
          any_of(ConsumerHeaders,
                 [&](BasicBlock *Header) {
                   return BTC == GetTripCount(HeaderLoops[Header->getNumber()]);
                 }) &&
          !CollectConsumers(BTC))
        continue;
      Between.reset(R.Consumer);
      R.Producer = std::move(Between);
      for (BasicBlock *BB : Producer->blocks())
        R.Producer.set(BB->getNumber());
      Regions.push_back(std::move(R));
    }
  };
  CollectRegions(LI.getTopLevelLoops(), /*Parent=*/nullptr);
  for (Loop *L : Loops)
    CollectRegions(L->getSubLoops(), L);
  return Regions;
}

bool areTwoInsertFromSameBuildVector(
    InsertElementInst *VU, InsertElementInst *V,
    function_ref<Value *(InsertElementInst *)> GetBaseOperand) {
  // Instructions must be from the same basic blocks.
  if (VU->getParent() != V->getParent())
    return false;
  // Checks if 2 insertelements are from the same buildvector.
  if (VU->getType() != V->getType())
    return false;
  // Multiple used inserts are separate nodes.
  if (!VU->hasOneUse() && !V->hasOneUse())
    return false;
  auto *IE1 = VU;
  auto *IE2 = V;
  std::optional<unsigned> Idx1 = getElementIndex(IE1);
  std::optional<unsigned> Idx2 = getElementIndex(IE2);
  if (Idx1 == std::nullopt || Idx2 == std::nullopt)
    return false;
  // Go through the vector operand of insertelement instructions trying to find
  // either VU as the original vector for IE2 or V as the original vector for
  // IE1.
  SmallBitVector ReusedIdx(VU->getType()->getElementCount().getKnownMinValue());
  bool IsReusedIdx = false;
  do {
    if (IE2 == VU && !IE1)
      return VU->hasOneUse();
    if (IE1 == V && !IE2)
      return V->hasOneUse();
    if (IE1 && IE1 != V) {
      unsigned Idx1 = getElementIndex(IE1).value_or(*Idx2);
      IsReusedIdx |= ReusedIdx.test(Idx1);
      ReusedIdx.set(Idx1);
      if ((IE1 != VU && !IE1->hasOneUse()) || IsReusedIdx)
        IE1 = nullptr;
      else
        IE1 = dyn_cast_if_present<InsertElementInst>(GetBaseOperand(IE1));
    }
    if (IE2 && IE2 != VU) {
      unsigned Idx2 = getElementIndex(IE2).value_or(*Idx1);
      IsReusedIdx |= ReusedIdx.test(Idx2);
      ReusedIdx.set(Idx2);
      if ((IE2 != V && !IE2->hasOneUse()) || IsReusedIdx)
        IE2 = nullptr;
      else
        IE2 = dyn_cast_if_present<InsertElementInst>(GetBaseOperand(IE2));
    }
  } while (!IsReusedIdx && (IE1 || IE2));
  return false;
}

Value *createFreezeAfterDef(IRBuilderBase &Builder, Value *V, Function &F,
                            const Twine &Name) {
  IRBuilderBase::InsertPointGuard Guard(Builder);
  if (auto *I = dyn_cast<Instruction>(V))
    Builder.SetInsertPoint(*I->getInsertionPointAfterDef());
  else
    Builder.SetInsertPoint(F.getEntryBlock().getFirstInsertionPt());
  return Builder.CreateFreeze(V, Name);
}

} // namespace llvm::slpvectorizer
