//===- LoadStoreVec.cpp - Vectorizer pass short load-store chains ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Vectorize/SandboxVectorizer/Passes/LoadStoreVec.h"
#include "../../VectorizeOptions.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/SandboxIR/Constant.h"
#include "llvm/SandboxIR/Instruction.h"
#include "llvm/SandboxIR/Module.h"
#include "llvm/SandboxIR/Region.h"
#include "llvm/Support/InstructionCost.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Debug.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/LLVMWrapper.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/Legality.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/RegionWithScore.h"
#include "llvm/Transforms/Vectorize/SandboxVectorizer/VecUtils.h"

namespace llvm {

namespace sandboxir {

#define DEBUG_PREFIX_LOCAL DEBUG_PREFIX "LoadStoreVec: "

/// \returns true if \p Ty is a pointer, or a vector of pointers, in a
/// non-integral address space, which has no stable integer representation.
static bool isNonIntegralPtr(Type *Ty, const DataLayout &DL) {
  Type *ScalarTy = Ty->getScalarType();
  return ScalarTy->isPointerTy() &&
         DL.isNonIntegralAddressSpace(ScalarTy->getPointerAddressSpace());
}

std::optional<Type *> LoadStoreVec::canVectorize(BndlRef<Value *> Bndl) {
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX << "canVectorize() Bundle:\n";
             VecUtils::dump(Bndl));
  const auto &LegalityRes = Legality->canVectorizeLSV(Bndl);
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX << "Legality: " << LegalityRes << "\n");

  if (LegalityRes.getSubclassID() != LegalityResultID::Widen)
    return std::nullopt;
  return VecUtils::getCombinedVectorTypeFor(Bndl, *DL);
}

void LoadStoreVec::saveIR(Region &R) {
  Rgn = &R;
  const auto &SB = cast<RegionWithScore>(Rgn)->getScoreboard();
  CostBefore = SB.getAfterCost() - SB.getBeforeCost();
  Rgn->getContext().save();
}

bool LoadStoreVec::acceptOrRevert() {
  const auto &SB = cast<RegionWithScore>(*Rgn).getScoreboard();
  InstructionCost CostAfter = SB.getAfterCost() - SB.getBeforeCost();
  InstructionCost CostGain = CostAfter - CostBefore;
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX_LOCAL << "CostGain=" << CostGain
                    << " (After=" << CostAfter << " Before=" << CostBefore
                    << ")\n");
  const VectorizeOptions &Opts = getVectorizeOptions(*Ctx);
  if (CostGain > Opts.sbvec_cost_threshold) {
    LLVM_DEBUG(dbgs() << DEBUG_PREFIX_LOCAL << "Not profitable, reverting.\n");
    Ctx->revert();
    return false;
  }
  LLVM_DEBUG(dbgs() << DEBUG_PREFIX_LOCAL << "Profitable accepting.\n");
  Ctx->accept();
  return true;
}

/// \returns \p ElemTy if \p N is 1, otherwise < \p N x \p ElemTy >.
static Type *getWidenedType(Type *ElemTy, unsigned N) {
  assert(!ElemTy->isVectorTy() && "Expected a scalar element type!");
  return N == 1 ? ElemTy : FixedVectorType::get(ElemTy, N);
}

template <typename TypeRangeT>
bool LoadStoreVec::canUnpack(FixedVectorType *FromTy, TypeRangeT ToTypes) {
  Type *VecElemTy = FromTy->getElementType();
  return all_of(ToTypes, [this, VecElemTy](Type *ToTy) {
    unsigned NumElems =
        Utils::getNumBits(ToTy, *DL) / Utils::getNumBits(VecElemTy, *DL);
    return SameSizeReinterpret::canReinterpret(
        getWidenedType(VecElemTy, NumElems), ToTy, *DL);
  });
}

/// Replaces the uses of \p V for which \p ShouldReplace returns true with the
/// value returned by \p NewValBuilder.
static void lazyRAUWIf(Value *V, function_ref<bool(const Use &)> ShouldReplace,
                       function_ref<Value *()> NewValBuilder) {
  Value *NewVal = nullptr;
  for (Use U : make_early_inc_range(V->uses())) {
    if (!ShouldReplace(U))
      continue;
    if (NewVal == nullptr)
      NewVal = NewValBuilder();
    U.set(NewVal);
  }
}

void LoadStoreVec::unpackIfNeeded(LoadInst *VecLoad, BndlRef<Value *> OrigLoads,
                                  BndlRef<Value *> SkipUsers) {
  Type *VecElemTy = cast<FixedVectorType>(VecLoad->getType())->getElementType();
  BasicBlock::iterator WhereIt = std::next(VecLoad->getIterator());
  unsigned Lane = 0;
  for (Value *V : OrigLoads) {
    auto *Orig = cast<LoadInst>(V);
    unsigned NumElems = Utils::getNumBits(Orig->getType(), *DL) /
                        Utils::getNumBits(VecElemTy, *DL);
    Type *LanesTy = getWidenedType(VecElemTy, NumElems);
    auto CreateUnpack = [&, Lane]() -> Value * {
      Value *Unpacked = VecUtils::unpack(VecLoad, LanesTy, Lane, WhereIt);
      return SameSizeReinterpret::reinterpretValue(Unpacked, Orig->getType(),
                                                   WhereIt, *Ctx, *DL);
    };

    // This is used instead of the usual `Value::replaceUsesWithIf()` because
    // that API takes the replacement value up front. Here the replacement (an
    // unpack plus possible reinterpret casts) is materialized as new
    // instructions, so building it eagerly would leave dead instructions behind
    // whenever no use ends up being replaced (e.g. all users are in the skip
    // list). Instead,
    // \p NewValBuilder is invoked lazily, at most once, only when the first use
    // that needs replacing is found.
    lazyRAUWIf(
        Orig,
        [&SkipUsers](const Use &U) {
          return !is_contained(SkipUsers, U.getUser());
        },
        CreateUnpack);
    Lane += VecUtils::getNumLanes(LanesTy);
  }
}

LoadInst *LoadStoreVec::createVectorLoad(BndlRef<Value *> Loads) {
  Type *Ty = VecUtils::getCombinedVectorTypeFor(Loads, *DL);
  Value *LdPtr = cast<LoadInst>(Loads[0])->getPointerOperand();
  Align LdAlign = VecUtils::getVecAlignment(Loads);
  auto LdWhereIt = std::next(VecUtils::getLowest(Loads)->getIterator());
  auto *VecL =
      LoadInst::create(Ty, LdPtr, LdAlign, LdWhereIt, *Ctx, "VecIinitL");
  LLVMWrapper::propagateMetadataForVectorization(VecL, Loads);
  return VecL;
}

StoreInst *LoadStoreVec::createVectorStore(BndlRef<Value *> Stores,
                                           Value *VecOp) {
  Value *StPtr = cast<StoreInst>(Stores[0])->getPointerOperand();
  Align StAlign = VecUtils::getVecAlignment(Stores);
  auto StWhereIt = std::next(VecUtils::getLowest(Stores)->getIterator());
  auto *VecS = StoreInst::create(VecOp, StPtr, StAlign, StWhereIt, *Ctx);
  LLVMWrapper::propagateMetadataForVectorization(VecS, Stores);
  return VecS;
}

bool SameSizeReinterpret::canReinterpret(Type *SrcTy, Type *DestTy,
                                         const DataLayout &DL) {
  return !isNonIntegralPtr(SrcTy, DL) && !isNonIntegralPtr(DestTy, DL);
}

Type *SameSizeReinterpret::getIntTypeFor(Type *Ty, const DataLayout &DL) {
  Context &Ctx = Ty->getContext();
  if (auto *VecTy = dyn_cast<FixedVectorType>(Ty)) {
    auto *ElmIntTy =
        IntegerType::get(Ctx, Utils::getNumBits(VecTy->getElementType(), DL));
    return FixedVectorType::get(ElmIntTy, VecTy->getNumElements());
  }
  return IntegerType::get(Ctx, Utils::getNumBits(Ty, DL));
}

SmallVector<SameSizeReinterpret::CastStep, 3>
SameSizeReinterpret::getCastChain(Type *SrcTy, Type *DestTy,
                                  const DataLayout &DL) {
  assert(canReinterpret(SrcTy, DestTy, DL) &&
         "Cannot reinterpret a non-integral pointer!");
  assert(Utils::getNumBits(SrcTy, DL) == Utils::getNumBits(DestTy, DL) &&
         "Expected types of the same size!");
  SmallVector<CastStep, 3> Chain;
  if (SrcTy == DestTy)
    return Chain;
  Type *Ty = SrcTy;
  if (Ty->getScalarType()->isPointerTy()) {
    Ty = getIntTypeFor(Ty, DL);
    Chain.emplace_back(Instruction::Opcode::PtrToInt, Ty);
  }
  bool DestIsPtr = DestTy->getScalarType()->isPointerTy();
  Type *BitCastTy = DestIsPtr ? getIntTypeFor(DestTy, DL) : DestTy;
  if (Ty != BitCastTy)
    Chain.emplace_back(Instruction::Opcode::BitCast, BitCastTy);
  if (DestIsPtr)
    Chain.emplace_back(Instruction::Opcode::IntToPtr, DestTy);
  // ptrtoint, bitcast, and inttoptr, with any step omitted. A vector of
  // pointers and a scalar pointer of the same width need all three.
  assert(Chain.size() <= 3 && "Unexpected reinterpret cast chain!");
  return Chain;
}

Value *SameSizeReinterpret::reinterpretValue(Value *V, Type *DestTy,
                                             BasicBlock::iterator WhereIt,
                                             Context &Ctx,
                                             const DataLayout &DL) {
  if (!canReinterpret(V->getType(), DestTy, DL))
    return nullptr;
  Value *NewV = V;
  for (auto [Opc, Ty] : getCastChain(V->getType(), DestTy, DL))
    NewV = CastInst::create(Ty, Opc, NewV, WhereIt, Ctx, "VCast");
  return NewV;
}

Constant *SameSizeReinterpret::reinterpretConstant(Constant *C, Type *DestTy,
                                                   const DataLayout &DL) {
  if (!canReinterpret(C->getType(), DestTy, DL))
    return nullptr;
  Constant *NewC = C;
  for (auto [Opc, Ty] : getCastChain(C->getType(), DestTy, DL)) {
    switch (Opc) {
    case Instruction::Opcode::PtrToInt:
      NewC = ConstantExpr::getPtrToInt(NewC, Ty);
      break;
    case Instruction::Opcode::BitCast:
      NewC = ConstantExpr::getBitCast(NewC, Ty);
      break;
    case Instruction::Opcode::IntToPtr:
      NewC = ConstantExpr::getIntToPtr(NewC, Ty);
      break;
    default:
      llvm_unreachable("Unexpected cast in reinterpret chain!");
    }
  }
  return NewC;
}

Constant *LoadStoreVec::createConstantVector(BndlRef<Constant *> Constants) {
  auto *VecTy =
      cast<FixedVectorType>(VecUtils::getCombinedVectorTypeFor(Constants, *DL));
  auto *LaneTy = VecTy->getScalarType();
  unsigned LaneBits = Utils::getNumBits(LaneTy, *DL);
  assert(all_of(Constants,
                [&](Value *V) {
                  return Utils::getNumBits(V, *DL) % LaneBits == 0;
                }) &&
         "Chain contains a constant which cannot be converted or split");

  // Some of the contents of Constants may be vectors, like <i8 1, i8 2>.
  // Collect each scalar element in ConstantElements.
  SmallVector<Constant *, 4> ConstantElements;
  for (Constant *COp : Constants) {
    if (auto *AggrCOp = dyn_cast<ConstantAggregate>(COp)) {
      // If the operand is a constant aggregate, then append all its elements.
      // TODO: Flatten nested aggregates such as {i32, {i32, <2 x i32>}} in a
      // follow-up.
      for (Value *Elm : AggrCOp->operands())
        ConstantElements.push_back(cast<Constant>(Elm));
    } else if (auto *SeqCOp = dyn_cast<ConstantDataSequential>(COp)) {
      for (auto ElmIdx : seq<unsigned>(SeqCOp->getNumElements()))
        ConstantElements.push_back(SeqCOp->getElementAsConstant(ElmIdx));
    } else if (auto *Zero = dyn_cast<ConstantAggregateZero>(COp)) {
      auto *ZeroElm = Zero->getSequentialElement();
      for ([[maybe_unused]] auto Cnt :
           seq<unsigned>(Zero->getElementCount().getFixedValue()))
        ConstantElements.push_back(ZeroElm);
    } else if (isa<ConstantInt>(COp) && isa<VectorType>(COp->getType())) {
      auto *Elm = ConstantInt::get(*Ctx, cast<ConstantInt>(COp)->getValue());
      for ([[maybe_unused]] auto Cnt :
           seq<unsigned>(cast<VectorType>(COp->getType())
                             ->getElementCount()
                             .getFixedValue()))
        ConstantElements.push_back(Elm);
    } else if (isa<ConstantFP>(COp) && isa<VectorType>(COp->getType())) {
      auto *Elm = ConstantFP::get(cast<ConstantFP>(COp)->getValue(), *Ctx);
      for ([[maybe_unused]] auto Cnt :
           seq<unsigned>(cast<VectorType>(COp->getType())
                             ->getElementCount()
                             .getFixedValue()))
        ConstantElements.push_back(Elm);
    } else if (isa<PoisonValue>(COp) && isa<VectorType>(COp->getType())) {
      auto *Elm =
          PoisonValue::get(cast<VectorType>(COp->getType())->getElementType());
      for ([[maybe_unused]] auto Cnt :
           seq<unsigned>(cast<VectorType>(COp->getType())
                             ->getElementCount()
                             .getFixedValue()))
        ConstantElements.push_back(Elm);
    } else if (isa<VectorType>(COp->getType())) {
      // TODO: Flatten the remaining vector constants.
      return nullptr;
    } else {
      ConstantElements.push_back(COp);
    }
  }

  // The elements in ConstantElements may not be of the same type, so we need to
  // convert them to LaneTy such that we end up getting a vector
  // <ConstantElements.size() x LaneTy>. This may involve converting integers to
  // floats (e.g., float 1.0 to i32 0x3f800000), widening or slicing values if
  // not at LaneTy bit-width (e.g., i16 0x0101 to i8 0x01, i8 0x01 on
  // little-endian), or a combination of the two.
  SmallVector<Constant *, 8> LaneTyConstants;
  LaneTyConstants.reserve(ConstantElements.size());
  for (Constant *C : ConstantElements) {
    unsigned Bits = Utils::getNumBits(C, *DL);
    if (Bits == LaneBits) {
      Constant *Lane = SameSizeReinterpret::reinterpretConstant(C, LaneTy, *DL);
      if (Lane == nullptr)
        return nullptr;
      LaneTyConstants.push_back(Lane);
    } else if (Bits > LaneBits) {
      // C is wider than LaneTy, so slice it into LaneTy-sized pieces. That
      // needs a known bit pattern. A ConstantExpr (for example, ptrtoint of a
      // global) or a global's address is only known at link time and cannot
      // be sliced.
      if (!isa<ConstantInt, ConstantFP, ConstantPointerNull>(C))
        return nullptr;
      APInt Val;
      if (auto *CI = dyn_cast<ConstantInt>(C))
        Val = CI->getValue();
      else if (auto *CFP = dyn_cast<ConstantFP>(C))
        Val = CFP->getValue().bitcastToAPInt();
      else
        Val = APInt::getZero(Bits);
      unsigned NumSlices = Bits / LaneBits;
      for (unsigned SliceIdx : seq<unsigned>(NumSlices)) {
        unsigned EndianAwareSlice =
            DL->isLittleEndian() ? SliceIdx : NumSlices - 1 - SliceIdx;
        // extractBits returns an integer. Convert that slice back to LaneTy
        // without changing its bits, so a float lane stays a float.
        Constant *SliceCInt = ConstantInt::get(
            *Ctx, Val.extractBits(LaneBits, EndianAwareSlice * LaneBits));
        Constant *SliceC =
            SameSizeReinterpret::reinterpretConstant(SliceCInt, LaneTy, *DL);
        if (SliceC == nullptr)
          return nullptr;
        LaneTyConstants.push_back(SliceC);
      }
    } else {
      llvm_unreachable("Vector element type size was calculated incorrectly");
    }
  }
  return ConstantVector::get(LaneTyConstants);
}

bool LoadStoreVec::vectorizeStores(BndlRef<Value *> Stores, Region &Rgn) {
  if (!canVectorize(Stores))
    return false;
  SmallVector<Value *, 4> Operands;
  Operands.reserve(Stores.size());
  for (auto *I : Stores) {
    auto *Op = cast<StoreInst>(I)->getValueOperand();
    Operands.push_back(Op);
  }
  BasicBlock *BB = cast<StoreInst>(Stores[0])->getParent();

  // Vectorizing mixed floats and integers with external uses may not be
  // profitable on some targets, so save state here.
  saveIR(Rgn);
  Value *VecOp = nullptr;
  if (isa<LoadInst>(Operands[0])) {
    if (std::optional<Type *> LoadsVecTy = canVectorize(Operands)) {
      // TODO: This is a legality check that should be moved to Legality.
      SmallVector<Type *, 8> TypeVec;
      for (Value *Op : Operands)
        TypeVec.push_back(Op->getType());
      if (!canUnpack(cast<FixedVectorType>(*LoadsVecTy), TypeVec)) {
        Ctx->accept();
        return false;
      }
      VecOp = createVectorLoad(Operands);
      assert(VecOp != nullptr && "Expected vector value!");
    } else {
      VecOp = VecUtils::createPack(Operands, BB, *IMaps);
    }

  } else if (all_of(Operands, [](Value *Op) { return isa<Constant>(Op); })) {
    SmallVector<Constant *, 8> Constants;
    Constants.reserve(Operands.size());
    for (Value *Op : Operands)
      Constants.push_back(cast<Constant>(Op));
    VecOp = createConstantVector(Constants);
    if (VecOp == nullptr) {
      LLVM_DEBUG(
          dbgs()
          << DEBUG_PREFIX_LOCAL
          << "Can't pack constants, giving up vectorizing the stores.\n");
      Ctx->accept();
      return false;
    }
  } else {
    // Mixed bag of operands.
    VecOp = VecUtils::createPack(Operands, BB, *IMaps);
  }

  createVectorStore(Stores, VecOp);

  if (VecOp) {
    // The scalar stores are about to be erased, so only unpack the loads for
    // their other users. If the loads are packed then VecOp won't be a
    // LoadInst, in which case we don't need to unpack.
    if (isa<LoadInst>(VecOp))
      unpackIfNeeded(cast<LoadInst>(VecOp), Operands, Stores);
    DeadInstrMorgue.collectPotentiallyDeadInstrs<Value>(Operands);
  }
  DeadInstrMorgue.collectPotentiallyDeadInstrs(Stores);
  DeadInstrMorgue.tryEraseDeadInstrs();

  return acceptOrRevert();
}

LoadInst *LoadStoreVec::vectorizeLoads(BndlRef<Value *> Loads, Region &Rgn) {
  auto VecTy = canVectorize(Loads);
  if (!VecTy)
    return nullptr;

  // Each load is unpacked from the lanes it occupies in the vector and, for a
  // chain of mixed types, reinterpreted back as the type of the load.
  if (!canUnpack(cast<FixedVectorType>(*VecTy),
                 map_range(Loads, [](Value *I) { return I->getType(); })))
    return nullptr;

  saveIR(Rgn);

  auto *VecLoad = createVectorLoad(Loads);
  if (VecLoad == nullptr) {
    Ctx->accept();
    return nullptr;
  }

  DeadInstrMorgue.collectPotentiallyDeadInstrs(Loads);

  // Try to match a simple Load->Store pattern.
  InstrMaps IMaps;
  SmallPtrSet<Instruction *, 4> Claimed;
  SmallVector<Value *, 4> VectorizedStores;
  for (const auto &UserBndl :
       VecUtils::getNextUserBundles(Loads, IMaps, Claimed)) {
    if (!all_of(UserBndl, [](Value *V) { return isa<StoreInst>(V); }))
      break;
    if (!canVectorize(UserBndl))
      break;

    createVectorStore(UserBndl, VecLoad);
    VectorizedStores.insert(VectorizedStores.end(), UserBndl.begin(),
                            UserBndl.end());
    DeadInstrMorgue.collectPotentiallyDeadInstrs(BndlRef<Value *>(UserBndl));
  }

  assert(VecLoad != nullptr && "Expected vector load");
  unpackIfNeeded(VecLoad, Loads, /*SkipUpsers=*/VectorizedStores);

  DeadInstrMorgue.collectPotentiallyDeadInstrs(Loads);
  DeadInstrMorgue.tryEraseDeadInstrs();

  if (!acceptOrRevert())
    return nullptr;
  return VecLoad;
}

bool LoadStoreVec::runOnRegion(Region &Rgn, const Analyses &RegionAnalyses) {
  SmallVector<Value *, 8> Bndl(Rgn.getAux().begin(), Rgn.getAux().end());
  if (Bndl.size() < 2)
    return false;
  Function &F = *cast<Instruction>(Bndl[0])->getParent()->getParent();
  DL = &F.getParent()->getDataLayout();
  Ctx = &F.getContext();
  A = &RegionAnalyses;
  InstrMaps InstrMaps;
  IMaps = &InstrMaps;
  auto Opc = cast<Instruction>(Bndl[0])->getOpcode();
  assert(all_of(Bndl,
                [Opc](Value *V) {
                  return cast<Instruction>(V)->getOpcode() == Opc;
                }) &&
         "Expected a homogeneous seed slice!");

  SchedDirection Dir;
  switch (Opc) {
  case Instruction::Opcode::Load:
    Dir = SchedDirection::TopDown;
    break;
  case Instruction::Opcode::Store:
    Dir = SchedDirection::BottomUp;
    break;
  default:
    llvm_unreachable("Expected Load or Store");
  }

  LegalityAnalysis L(A->getAA(), A->getScalarEvolution(),
                     F.getParent()->getDataLayout(), A->getTTI(),
                     F.getContext(), *IMaps, Dir);
  Legality = &L;

  // Save state for the top-level roll-back if not Changed (below).
  Ctx->save();

  bool Changed = false;
  switch (Opc) {
  case Instruction::Opcode::Load:
    Changed = vectorizeLoads(Bndl, Rgn) != nullptr;
    break;
  case Instruction::Opcode::Store:
    Changed = vectorizeStores(Bndl, Rgn);
    break;
  default:
    llvm_unreachable("Expected Load or Store");
  }

  // The IR may have changed even if Changed == false, because of scheduling.
  // So to be save revert the state.
  if (!Changed)
    Ctx->revert();
  else
    Ctx->accept();
  return Changed;
}

} // namespace sandboxir

} // namespace llvm
