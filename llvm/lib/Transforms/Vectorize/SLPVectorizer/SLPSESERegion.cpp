//===- SLPSESERegion.cpp - SLP SESE region model --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SLPSESERegion.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"

#include <algorithm>

using namespace llvm;

namespace llvm::slpvectorizer {

static bool isExecutionBarrier(const Instruction *I) {
  if (isa<AllocaInst>(I) || !isGuaranteedToTransferExecutionToSuccessor(I))
    return true;
  if (const auto *II = dyn_cast<IntrinsicInst>(I))
    return II->getIntrinsicID() == Intrinsic::stacksave ||
           II->getIntrinsicID() == Intrinsic::stackrestore;
  return false;
}

static bool hasExecutionBarrier(BasicBlock::const_iterator Begin,
                                BasicBlock::const_iterator End) {
  return any_of(make_range(Begin, End),
                [](const Instruction &I) { return isExecutionBarrier(&I); });
}

InstructionCost
SESELaneMaskExpr::getCost(Type *MaskTy, const TargetTransformInfo &TTI,
                          TargetTransformInfo::TargetCostKind CostKind) const {
  InstructionCost Cost = 0;
  for (const Node &N : Nodes) {
    switch (N.Kind) {
    case Node::Leaf:
      if (!N.InvertBits.isZero())
        Cost += TTI.getArithmeticInstrCost(Instruction::Xor, MaskTy, CostKind);
      break;
    case Node::LogicalAnd:
    case Node::LogicalOr:
      Cost += TTI.getCmpSelInstrCost(Instruction::Select, MaskTy, MaskTy,
                                     CmpInst::BAD_ICMP_PREDICATE, CostKind);
      break;
    }
  }
  return Cost;
}

Value *SESELaneMaskExpr::emit(ArrayRef<Value *> LeafVecs,
                              IRBuilderBase &Builder) const {
  assert(!isAllTrue() && "Expected non-trivial SESE mask.");
  assert(LeafVecs.size() == LeafValues.size() &&
         "Leaf vector count must match mask expression leaves.");
  SmallVector<Value *> Eval(Nodes.size(), nullptr);
  for (auto [Idx, N] : enumerate(Nodes)) {
    switch (N.Kind) {
    case Node::Leaf: {
      Value *V = LeafVecs[N.LeafIdx];
      if (!N.InvertBits.isZero()) {
        if (N.InvertBits.isAllOnes()) {
          V = Builder.CreateNot(V);
        } else {
          unsigned NumElts =
              cast<FixedVectorType>(V->getType())->getNumElements();
          assert(N.InvertBits.getBitWidth() == NumElts &&
                 "Invert bitmask width must match vector element count.");
          SmallVector<Constant *> Consts(NumElts);
          for (unsigned Lane : seq<unsigned>(NumElts))
            Consts[Lane] = Builder.getInt1(N.InvertBits[Lane]);
          V = Builder.CreateXor(V, ConstantVector::get(Consts));
        }
      }
      Eval[Idx] = V;
      break;
    }
    case Node::LogicalAnd:
      Eval[Idx] = Builder.CreateLogicalAnd(Eval[N.LHS], Eval[N.RHS]);
      break;
    case Node::LogicalOr:
      Eval[Idx] = Builder.CreateLogicalOr(Eval[N.LHS], Eval[N.RHS]);
      break;
    }
  }
  return Eval.back();
}

bool canMaterializeSESEPointerAt(Value *Ptr, const Instruction *InsertPt,
                                 const DominatorTree &DT,
                                 SmallVectorImpl<Value *> *Leaves) {
  constexpr unsigned MaxGEPDepth = 4;
  size_t OrigSize = Leaves ? Leaves->size() : 0;
  for (unsigned Depth = 0;; ++Depth) {
    if (DT.dominates(Ptr, InsertPt)) {
      if (Leaves)
        Leaves->push_back(Ptr);
      return true;
    }
    if (Depth >= MaxGEPDepth)
      break;
    auto *GEP = dyn_cast<GetElementPtrInst>(Ptr);
    if (!GEP || !all_of(GEP->indices(), [&](Value *Idx) {
          return DT.dominates(Idx, InsertPt);
        }))
      break;
    if (Leaves)
      append_range(*Leaves, GEP->indices());
    Ptr = GEP->getPointerOperand();
  }
  if (Leaves)
    Leaves->truncate(OrigSize);
  return false;
}

Value *materializeSESEPointerAt(Value *Ptr, const Instruction *InsertPt,
                                bool IsConditional, const DominatorTree &DT,
                                IRBuilderBase &Builder) {
  if (DT.dominates(Ptr, InsertPt))
    return Ptr;
  auto *GEP = cast<GetElementPtrInst>(Ptr);
  Value *Base = materializeSESEPointerAt(GEP->getPointerOperand(), InsertPt,
                                         IsConditional, DT, Builder);
  SmallVector<Value *> Indices(GEP->indices());
  assert(all_of(Indices,
                [&](Value *Idx) { return DT.dominates(Idx, InsertPt); }) &&
         "Expected GEP indices to dominate InsertPt.");
  return Builder.CreateGEP(GEP->getSourceElementType(), Base, Indices, "",
                           IsConditional ? GEPNoWrapFlags::none()
                                         : GEP->getNoWrapFlags());
}

unsigned SLPSESERegion::internPredicate(PredicateExpr Expr) {
  if (auto *It = find(Predicates, Expr); It != Predicates.end())
    return std::distance(Predicates.begin(), It);
  Predicates.push_back(Expr);
  return Predicates.size() - 1;
}

unsigned SLPSESERegion::makeCond(Value *V, bool Inverted) {
  if (auto *CI = dyn_cast<ConstantInt>(V))
    return (CI->isOne() != Inverted) ? TruePredIdx : FalsePredIdx;
  return internPredicate({PredicateExpr::Cond, Inverted, V});
}

bool SLPSESERegion::isComplementPred(unsigned LHS, unsigned RHS) const {
  const PredicateExpr &LP = Predicates[LHS];
  const PredicateExpr &RP = Predicates[RHS];
  return LP.Kind == PredicateExpr::Cond && RP.Kind == PredicateExpr::Cond &&
         LP.Condition == RP.Condition && LP.Inverted != RP.Inverted;
}

unsigned SLPSESERegion::makeLogicalOp(PredicateExpr::PredKind Kind,
                                      unsigned LHS, unsigned RHS) {
  const bool IsOr = Kind == PredicateExpr::LogicalOr;
  const unsigned Absorbing = IsOr ? TruePredIdx : FalsePredIdx;
  const unsigned Identity = IsOr ? FalsePredIdx : TruePredIdx;
  if (LHS == Absorbing || RHS == Absorbing)
    return Absorbing;
  if (LHS == Identity)
    return RHS;
  if (RHS == Identity || LHS == RHS)
    return LHS;
  if (isComplementPred(LHS, RHS))
    return Absorbing;

  if (IsOr) {
    // Absorption: A || (!A && B) -> A || B, keeping the unconditional guard on
    // the LHS so the conditional operand stays short-circuited against poison.
    auto TryAbsorb = [&](unsigned Guard,
                         unsigned AndIdx) -> std::optional<unsigned> {
      const PredicateExpr And = Predicates[AndIdx];
      if (And.Kind != PredicateExpr::LogicalAnd)
        return std::nullopt;
      if (isComplementPred(Guard, And.LHS))
        return makeLogicalOp(Kind, Guard, And.RHS);
      if (isComplementPred(Guard, And.RHS))
        return makeLogicalOp(Kind, Guard, And.LHS);
      return std::nullopt;
    };
    if (std::optional<unsigned> Res = TryAbsorb(LHS, RHS))
      return *Res;
    if (std::optional<unsigned> Res = TryAbsorb(RHS, LHS))
      return *Res;
  }
  return internPredicate({Kind, false, nullptr, LHS, RHS});
}

std::unique_ptr<SLPSESERegion>
SLPSESERegion::build(ArrayRef<Value *> Roots, const DominatorTree &DT,
                     const LoopInfo &LI,
                     function_ref<bool(const BasicBlock *)> IsExcludedBlock) {
  auto IsInvalidBlock = [&](const BasicBlock *BB) {
    return BB->isEHPad() || (IsExcludedBlock && IsExcludedBlock(BB));
  };

  SmallPtrSet<BasicBlock *, 8> TargetSet;
  const Loop *L = nullptr;
  BasicBlock *Entry = nullptr;
  for (Instruction *I : make_isa_range<Instruction>(Roots)) {
    BasicBlock *BB = I->getParent();
    if (!TargetSet.insert(BB).second)
      continue;
    if (IsInvalidBlock(BB) || !DT.isReachableFromEntry(BB))
      return nullptr;
    const Loop *BBLoop = LI.getLoopFor(BB);
    if (!Entry) {
      L = BBLoop;
      Entry = BB;
    } else {
      if (BBLoop != L)
        return nullptr;
      Entry = DT.findNearestCommonDominator(Entry, BB);
      assert(Entry && "Expected common dominator for reachable blocks.");
    }
  }
  if (TargetSet.size() <= 1 || IsInvalidBlock(Entry) ||
      LI.getLoopFor(Entry) != L)
    return nullptr;

  // Collect the minimal closed acyclic block set from Entry to Exit.
  SmallVector<BasicBlock *> Blocks;
  SmallDenseMap<const BasicBlock *, unsigned, 16> BlockIndices;
  SmallDenseMap<BasicBlock *, unsigned, 8> PendingPreds;
  SmallVector<BasicBlock *> Ready = {Entry};
  BasicBlock *Exit = nullptr;

  while (!Ready.empty()) {
    BasicBlock *BB = Ready.pop_back_val();
    unsigned Idx = Blocks.size();
    if (Idx >= MaxBlocks)
      return nullptr;
    Blocks.push_back(BB);
    BlockIndices[BB] = Idx;
    TargetSet.erase(BB);

    if (TargetSet.empty() && Ready.empty() && PendingPreds.empty()) {
      Exit = BB;
      break;
    }

    Instruction *Term = BB->getTerminator();
    if (!isa<UncondBrInst, CondBrInst>(Term))
      return nullptr;
    for (BasicBlock *Succ : successors(Term)) {
      auto [It, Inserted] = PendingPreds.try_emplace(Succ, 0);
      if (Inserted) {
        if (BlockIndices.contains(Succ) || IsInvalidBlock(Succ) ||
            LI.getLoopFor(Succ) != L || !DT.dominates(Entry, Succ))
          return nullptr;
        It->second = pred_size(Succ);
      }
      if (--It->second == 0) {
        PendingPreds.erase(It);
        Ready.push_back(Succ);
      }
    }
  }

  if (!Exit || isa<UnreachableInst>(Exit->getTerminator()))
    return nullptr;
  assert(Blocks.size() >= 2 && "Expected multi-block SESE region.");

  auto R = std::make_unique<SLPSESERegion>();
  R->Blocks = std::move(Blocks);
  R->BlockIndices = std::move(BlockIndices);

  const unsigned NumBlocks = R->Blocks.size();
  R->ReachableFrom.assign(NumBlocks, 0);
  SmallVector<uint64_t> PostDom(NumBlocks, 0);
  const uint64_t ExitBit = uint64_t(1) << (NumBlocks - 1);
  R->ReachableFrom[NumBlocks - 1] = ExitBit;
  PostDom[NumBlocks - 1] = ExitBit;
  for (unsigned I = NumBlocks - 1; I-- > 0;) {
    uint64_t Bit = uint64_t(1) << I;
    uint64_t Reach = Bit;
    uint64_t PDom = ~uint64_t(0);
    for (BasicBlock *Succ : successors(R->Blocks[I]->getTerminator())) {
      unsigned SuccIdx = R->getBlockIndex(Succ);
      Reach |= R->ReachableFrom[SuccIdx];
      PDom &= PostDom[SuccIdx];
    }
    R->ReachableFrom[I] = Reach;
    PostDom[I] = Bit | PDom;
  }
  R->ControlEquivBlocks = PostDom[0];

  R->Predicates.push_back({PredicateExpr::True});
  R->Predicates.push_back({PredicateExpr::False});
  R->BlockMask.assign(NumBlocks, FalsePredIdx);
  R->BlockMask[0] = TruePredIdx;
  auto PushEdge = [&](BasicBlock *Succ, unsigned EdgeMask) {
    unsigned &DstMask = R->BlockMask[R->getBlockIndex(Succ)];
    DstMask = R->makeLogicalOp(PredicateExpr::LogicalOr, DstMask, EdgeMask);
  };
  for (unsigned I : seq<unsigned>(0, NumBlocks)) {
    BasicBlock *BB = R->Blocks[I];
    if (I > 0) {
      uint64_t Bit = uint64_t(1) << I;
      unsigned IDomIdx =
          R->getBlockIndex(DT.getNode(BB)->getIDom()->getBlock());
      if ((PostDom[IDomIdx] & Bit) != 0)
        R->BlockMask[I] = R->BlockMask[IDomIdx];
      R->HasConditionalBlocks |= R->BlockMask[I] != TruePredIdx;
      if (hasExecutionBarrier(BB->begin(),
                              BB->getTerminator()->getIterator())) {
        R->BlockHasBarrier |= Bit;
        R->ReachableFromBarrier |= R->ReachableFrom[I] & ~Bit;
      }
    }
    if (I + 1 == NumBlocks || R->BlockMask[I] == FalsePredIdx)
      continue;
    unsigned Mask = R->BlockMask[I];
    Instruction *Term = BB->getTerminator();
    if (auto *BI = dyn_cast<CondBrInst>(Term);
        BI && BI->getSuccessor(0) != BI->getSuccessor(1)) {
      Value *Cond = BI->getCondition();
      PushEdge(BI->getSuccessor(0),
               R->makeLogicalOp(PredicateExpr::LogicalAnd, Mask,
                                R->makeCond(Cond, /*Inverted=*/false)));
      PushEdge(BI->getSuccessor(1),
               R->makeLogicalOp(PredicateExpr::LogicalAnd, Mask,
                                R->makeCond(Cond, /*Inverted=*/true)));
    } else {
      PushEdge(Term->getSuccessor(0), Mask);
    }
  }

  return R;
}

bool SLPSESERegion::hasConditionalLane(ArrayRef<Value *> VL) const {
  if (!HasConditionalBlocks)
    return false;
  return any_of(make_isa_range<Instruction>(VL), [&](const Instruction *I) {
    return isConditionalBlock(I->getParent());
  });
}

bool SLPSESERegion::containsNonEntryInsts(ArrayRef<Value *> VL) const {
  const BasicBlock *Entry = getEntry();
  bool HasNonEntry = false;
  for (const Instruction *I : make_isa_range<Instruction>(VL)) {
    const BasicBlock *BB = I->getParent();
    if (BB == Entry)
      continue;
    if (!contains(BB))
      return false;
    HasNonEntry = true;
  }
  return HasNonEntry;
}

bool SLPSESERegion::canExecuteBefore(const Instruction *A,
                                     const Instruction *B) const {
  assert(contains(A->getParent()) && contains(B->getParent()) &&
         "Expected instructions inside the SESE region.");
  if (A->getParent() == B->getParent())
    return A->comesBefore(B);
  return canReach(A->getParent(), B->getParent());
}

bool SLPSESERegion::canExecuteBetween(const Instruction *InsertPt,
                                      const Instruction *Inst,
                                      const Instruction *Other) const {
  const BasicBlock *Entry = getEntry();
  const BasicBlock *InstBB = Inst->getParent();
  const BasicBlock *OtherBB = Other->getParent();
  assert(InsertPt->getParent() == Entry && contains(InstBB) &&
         contains(OtherBB) && "Expected instructions inside the SESE region.");
  if (InstBB == Entry) {
    if (OtherBB != Entry)
      return false;
    if (Inst->comesBefore(InsertPt))
      return Inst->comesBefore(Other) && Other->comesBefore(InsertPt);
    return !Other->comesBefore(InsertPt) && Other->comesBefore(Inst);
  }
  return OtherBB == Entry ? !Other->comesBefore(InsertPt)
                          : canExecuteBefore(Other, Inst);
}

bool SLPSESERegion::hasExecutionBarrierBetween(const Instruction *InsertPt,
                                               const Instruction *Inst) const {
  const BasicBlock *Entry = getEntry();
  const BasicBlock *TargetBB = Inst->getParent();
  assert(InsertPt->getParent() == Entry && contains(TargetBB) &&
         "Expected instructions inside the SESE region.");
  if (TargetBB == Entry) {
    if (Inst == InsertPt)
      return false;
    bool InstBeforePt = Inst->comesBefore(InsertPt);
    const Instruction *From = InstBeforePt ? Inst->getNextNode() : InsertPt;
    const Instruction *To = InstBeforePt ? InsertPt : Inst;
    return hasExecutionBarrier(From->getIterator(), To->getIterator());
  }
  uint64_t TargetBit = uint64_t(1) << getBlockIndex(TargetBB);
  if ((ReachableFromBarrier & TargetBit) != 0)
    return true;
  if (hasExecutionBarrier(InsertPt->getIterator(),
                          Entry->getTerminator()->getIterator()))
    return true;
  return (BlockHasBarrier & TargetBit) != 0 &&
         hasExecutionBarrier(TargetBB->begin(), Inst->getIterator());
}

std::optional<SESELaneMaskExpr>
SLPSESERegion::buildLaneMask(ArrayRef<unsigned> LanePreds,
                             LLVMContext &Ctx) const {
  assert(!LanePreds.empty() && "Expected non-empty lane predicate list.");
  if (all_of(LanePreds, [](unsigned P) { return P == TruePredIdx; }))
    return SESELaneMaskExpr{};

  SESELaneMaskExpr Expr;
  const unsigned VF = LanePreds.size();
  Constant *TrueVal = ConstantInt::getTrue(Ctx);
  Constant *FalseVal = ConstantInt::getFalse(Ctx);

  auto BuildRec = [&](auto &Self, ArrayRef<unsigned> Preds,
                      unsigned Depth) -> std::optional<unsigned> {
    PredicateExpr::PredKind SplitKind = PredicateExpr::Cond;
    for (unsigned P : Preds)
      SplitKind = std::max(SplitKind, Predicates[P].Kind);

    if (SplitKind == PredicateExpr::Cond) {
      unsigned LeafIdx = Expr.LeafValues.size();
      SmallVector<Value *> &LeafVL = Expr.LeafValues.emplace_back(VF);
      APInt InvertBits = APInt::getZero(VF);
      for (auto [I, P] : enumerate(Preds)) {
        const PredicateExpr &PE = Predicates[P];
        if (PE.Kind == PredicateExpr::Cond) {
          LeafVL[I] = PE.Condition;
          if (PE.Inverted)
            InvertBits.setBit(I);
        } else {
          LeafVL[I] = PE.Kind == PredicateExpr::True ? TrueVal : FalseVal;
        }
      }
      Expr.Nodes.push_back(
          {SESELaneMaskExpr::Node::Leaf, LeafIdx, std::move(InvertBits), 0, 0});
      return Expr.Nodes.size() - 1;
    }

    if (Depth == MaxMaskDepth)
      return std::nullopt;

    const bool IsOr = SplitKind == PredicateExpr::LogicalOr;
    const unsigned IdentityPred = IsOr ? FalsePredIdx : TruePredIdx;
    SmallVector<unsigned> LeftPreds(VF);
    SmallVector<unsigned> RightPreds(VF);
    for (auto [I, P] : enumerate(Preds)) {
      const PredicateExpr &PE = Predicates[P];
      if (PE.Kind == SplitKind) {
        LeftPreds[I] = PE.LHS;
        RightPreds[I] = PE.RHS;
      } else {
        LeftPreds[I] = P;
        RightPreds[I] = IdentityPred;
      }
    }

    std::optional<unsigned> LHSIdx = Self(Self, LeftPreds, Depth + 1);
    if (!LHSIdx)
      return std::nullopt;
    std::optional<unsigned> RHSIdx = Self(Self, RightPreds, Depth + 1);
    if (!RHSIdx)
      return std::nullopt;
    Expr.Nodes.push_back({IsOr ? SESELaneMaskExpr::Node::LogicalOr
                               : SESELaneMaskExpr::Node::LogicalAnd,
                          0, APInt(), *LHSIdx, *RHSIdx});
    return Expr.Nodes.size() - 1;
  };

  if (!BuildRec(BuildRec, LanePreds, /*Depth=*/0))
    return std::nullopt;
  return Expr;
}

std::optional<SESELaneMaskExpr>
SLPSESERegion::buildBlockLaneMask(ArrayRef<Value *> VL,
                                  LLVMContext &Ctx) const {
  assert(!VL.empty() && "Expected non-empty value list.");
  SmallVector<unsigned> LanePreds(VL.size(), TruePredIdx);
  for (auto [I, V] : enumerate(VL)) {
    if (auto *Inst = dyn_cast<Instruction>(V)) {
      auto It = BlockIndices.find(Inst->getParent());
      if (It == BlockIndices.end())
        return std::nullopt;
      LanePreds[I] = BlockMask[It->second];
    }
  }
  return buildLaneMask(LanePreds, Ctx);
}

} // namespace llvm::slpvectorizer
