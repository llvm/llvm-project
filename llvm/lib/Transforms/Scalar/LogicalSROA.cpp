//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This transformation implements the well known scalar replacement of
/// aggregates transformation but for logical pointers.
/// It tries to identify promotable elements of an aggregate alloca, and
/// promote them to multiple allocas of scalar type.
///
//===----------------------------------------------------------------------===//

#include "llvm/Transforms/Scalar/LogicalSROA.h"
#include "ScalarOptions.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Pass.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Utils/PromoteMemToReg.h"

using namespace llvm;

#define DEBUG_TYPE "logical-sroa"

// Return all lifetime intrinsics with the instruction I as operand.
static SmallVector<LifetimeIntrinsic *>
collectLifetimeIntrinsicsUsing(Instruction &I) {
  SmallVector<LifetimeIntrinsic *> Output;

  for (User *U : I.users()) {
    if (auto *LI = dyn_cast<LifetimeIntrinsic>(U))
      Output.push_back(LI);
  }

  return Output;
}

// Returns true if all direct and indirect users of the alloca
// allow the split.
static bool isAllocaSplittable(StructuredAllocaInst &SAI) {
  SmallVector<Value *> WorkList(SAI.users());
  DenseSet<Value *> Visited;

  // Helper function to enqueue all non-visited users of `I`.
  auto enqueueAllUsers = [&](Instruction *I) {
    for (auto *U : I->users()) {
      if (Visited.contains(U))
        continue;
      WorkList.push_back(U);
    }
  };

  while (!WorkList.empty()) {
    Instruction *I = dyn_cast<Instruction>(WorkList.back());
    WorkList.pop_back();

    // User is not an instruction. Not sure what it it, in
    // doubt, don't split.
    if (!I)
      return false;

    Visited.insert(I);

    // Those allow the alloca split.
    if (isa<LifetimeIntrinsic>(I))
      continue;

    // If we load the whole alloca, we cannot split,
    // otherwise, we can stop looking into derived users.
    if (auto *LI = dyn_cast<LoadInst>(I)) {
      if (LI->getPointerOperand() == &SAI)
        return false;
      continue;
    }

    // If we store to whole alloca, we cannot split,
    // otherwise, we can stop looking into derived users.
    if (auto *SI = dyn_cast<StoreInst>(I)) {
      if (SI->getPointerOperand() == &SAI)
        return false;
      continue;
    }

    // PHI and Select instruction are not inherently preventing
    // the split, but correctly handling those requires more testing,
    // so postponing this (See #193749)
    if (isa<PHINode>(I) || isa<SelectInst>(I))
      return false;

    if (auto *SGEP = dyn_cast<StructuredGEPInst>(I)) {
      // If the SGEP has no indices and is still there, this probably means the
      // ptr is escaping or uses as-is. For now, we bail out.
      if (SGEP->getNumIndices() == 0)
        return false;

      enqueueAllUsers(SGEP);
      continue;
    }

    // Any other users prevents the split (call, escape, etc).
    return false;
  }

  return true;
}

namespace {
struct FieldSGEPs {
  /// All GEPs that access this specific field.
  SmallVector<StructuredGEPInst *, 1> SGEPs;
  /// Type of the field that is accessed by the shared indices.
  Type *Ty;
  /// The number of index arguments common to the collection of GEPs.
  unsigned NumSharedIndices;
};
} // namespace

/// Returns a vector with one element for each field that is independently
/// accessed of an SAI. Each element catalogues the list of GEPs for this field
/// as well as the information needed to rewrite the GEP to a smaller alloca.
/// This function ignores lifetime intrinsics.
static SmallVector<FieldSGEPs> collectPerFieldSGEPs(StructuredAllocaInst &SAI) {
  SmallVector<FieldSGEPs> PerFieldSGEPs;
  SmallVector<FieldSGEPs> Worklist;

  if (SAI.user_empty())
    return PerFieldSGEPs;

  Worklist.push_back({{}, SAI.getAllocationType(), /*NumSharedIndices=*/0});
  for (User *U : SAI.users())
    if (auto *SGEP = dyn_cast<StructuredGEPInst>(U))
      Worklist.back().SGEPs.push_back(SGEP);

  SmallVector<std::pair<uint64_t, StructuredGEPInst *>> IndexedSGEPs;
  while (!Worklist.empty()) {
    FieldSGEPs Cur = Worklist.pop_back_val();

    // When we run out of constant indices we're at the maximum depth we can
    // split accesses at.
    if (llvm::any_of(Cur.SGEPs, [&Cur](const auto *SGEP) {
          return SGEP->getNumIndices() == Cur.NumSharedIndices ||
                 !isa<ConstantInt>(SGEP->getIndexOperand(Cur.NumSharedIndices));
        })) {
      PerFieldSGEPs.push_back(std::move(Cur));
      continue;
    }

    IndexedSGEPs.clear();
    for (StructuredGEPInst *SGEP : Cur.SGEPs)
      IndexedSGEPs.emplace_back(
          cast<ConstantInt>(SGEP->getIndexOperand(Cur.NumSharedIndices))
              ->getZExtValue(),
          SGEP);

    // We need to operate on the unique indices that are accessed at this level
    // of the GEPs. We group by integer value rather than pointer identity here
    // so that the order we process these later will be deterministic even if we
    // have a mix of `i32` and `i64` indices.
    llvm::stable_sort(IndexedSGEPs, llvm::less_first());

    // Enqueue the next level of indices in pre-order.
    uint64_t PrevIndex = ~0ULL;
    for (const auto &[Index, SGEP] : llvm::reverse(IndexedSGEPs)) {
      if (PrevIndex != Index) {
        Type *Ty = StructuredGEPInst::getTypeAtIndex(
            Cur.Ty, SGEP->getIndexOperand(Cur.NumSharedIndices));
        assert(Ty && "SGEP has Invalid index");
        Worklist.push_back({{}, Ty, Cur.NumSharedIndices + 1});
        PrevIndex = Index;
      }
      Worklist.back().SGEPs.push_back(SGEP);
    }
  }

  return PerFieldSGEPs;
}

// For each lifetime intrinsic in LifetimeIntrinsics, creates a new one, but
// uses V as operand.
static void copyLifetimeIntrinsicFor(IRBuilder<> &B, LifetimeIntrinsic *II,
                                     Value *V) {
  B.SetInsertPoint(II);

  if (II->getIntrinsicID() == Intrinsic::lifetime_start) {
    B.CreateLifetimeStart(V);
  } else if (II->getIntrinsicID() == Intrinsic::lifetime_end) {
    B.CreateLifetimeEnd(V);
  } else
    llvm_unreachable("invalid argument: expected a lifetime intrinsic");
}

static void rewriteSGEPChain(IRBuilder<> &B, StructuredAllocaInst *FieldAlloca,
                             StructuredGEPInst *SGEP,
                             unsigned NumSharedIndices) {
  LLVM_DEBUG(dbgs() << "Rewriting SGEP: " << *SGEP << "\n");

  if (SGEP->getNumIndices() == NumSharedIndices) {
    LLVM_DEBUG(dbgs() << "            to: " << *FieldAlloca << "\n");
    SGEP->replaceAllUsesWith(FieldAlloca);
    SGEP->eraseFromParent();
    return;
  }

  SmallVector<Value *, 4> Indices(
      llvm::drop_begin(SGEP->indices(), NumSharedIndices));
  B.SetInsertPoint(SGEP);
  auto *I = B.CreateStructuredGEP(FieldAlloca->getAllocationType(), FieldAlloca,
                                  Indices, SGEP->getName());
  LLVM_DEBUG(dbgs() << "            to: " << *I << "\n");
  SGEP->replaceAllUsesWith(I);
  SGEP->eraseFromParent();
}

static bool
runOnStructuredAlloca(StructuredAllocaInst &SAI,
                      SmallVectorImpl<StructuredAllocaInst *> &Worklist,
                      SmallVectorImpl<Instruction *> &PromotableAllocas) {
  Type *AllocaTy = SAI.getAllocationType();
  // We only need to do anything with aggregate types.
  if (!isa<ArrayType, StructType, VectorType>(AllocaTy))
    return false;

  LLVM_DEBUG(dbgs() << "LSROA alloca: " << SAI << "\n");
  if (!isAllocaSplittable(SAI)) {
    LLVM_DEBUG(dbgs() << "    (not splittable)\n");
    return false;
  }

  SmallVector<FieldSGEPs> PerFieldSGEPs = collectPerFieldSGEPs(SAI);

  // If there are no GEPs at all or if all accesses are dynamic, there's nothing
  // to do here.
  if (PerFieldSGEPs.empty())
    return false;
  if (PerFieldSGEPs.size() == 1 && PerFieldSGEPs[0].NumSharedIndices == 0)
    return false;

  SmallVector<LifetimeIntrinsic *> LifetimeIntrinsics =
      collectLifetimeIntrinsicsUsing(SAI);

  IRBuilder B(&SAI);
  for (const FieldSGEPs &Field : PerFieldSGEPs) {
    B.SetInsertPoint(&SAI);
    auto *FieldAlloca =
        cast<StructuredAllocaInst>(B.CreateStructuredAlloca(Field.Ty));
    LLVM_DEBUG(dbgs() << "Creating alloca with " << Field.NumSharedIndices
                      << " shared index(s): " << *FieldAlloca << "\n");

    for (auto II : LifetimeIntrinsics)
      copyLifetimeIntrinsicFor(B, II, FieldAlloca);

    for (StructuredGEPInst *SGEP : Field.SGEPs)
      rewriteSGEPChain(B, FieldAlloca, SGEP, Field.NumSharedIndices);

    if (isAllocaPromotable(FieldAlloca))
      PromotableAllocas.push_back(FieldAlloca);
    else
      Worklist.push_back(FieldAlloca);
  }

  for (auto *II : LifetimeIntrinsics)
    II->eraseFromParent();
  SAI.eraseFromParent();
  return true;
}

static bool promoteAllocas(SmallVectorImpl<Instruction *> &PromotableAllocas,
                           LLVMContext &Ctx, DomTreeUpdater &DTU,
                           AssumptionCache &AC) {
  if (PromotableAllocas.empty())
    return false;

  if (getScalarOptions(Ctx).sroa_skip_mem2reg) {
    LLVM_DEBUG(dbgs() << "Not promoting allocas with mem2reg!\n");
  } else {
    LLVM_DEBUG(dbgs() << "Promoting allocas with mem2reg...\n");
    PromoteMemToReg(PromotableAllocas, DTU.getDomTree(), &AC);
  }

  PromotableAllocas.clear();
  return true;
}

static bool runLogicalSROA(Function &F, DomTreeUpdater &DTU,
                           AssumptionCache &AC) {
  SmallVector<StructuredAllocaInst *> Worklist;
  SmallVector<Instruction *> PromotableAllocas;
  BasicBlock &EntryBB = F.getEntryBlock();
  for (Instruction &I : EntryBB) {
    if (StructuredAllocaInst *SAI = dyn_cast<StructuredAllocaInst>(&I)) {
      if (isAllocaPromotable(SAI))
        PromotableAllocas.push_back(SAI);
      else
        Worklist.push_back(SAI);
    }
  }

  bool Changed = false;
  while (!Worklist.empty()) {
    StructuredAllocaInst *SAI = Worklist.pop_back_val();
    Changed |= runOnStructuredAlloca(*SAI, Worklist, PromotableAllocas);
  }
  Changed |= promoteAllocas(PromotableAllocas, F.getContext(), DTU, AC);
  return Changed;
}

PreservedAnalyses LogicalSROAPass::run(Function &F,
                                       FunctionAnalysisManager &AM) {
  AssumptionCache &AC = AM.getResult<AssumptionAnalysis>(F);
  DominatorTree &DT = AM.getResult<DominatorTreeAnalysis>(F);
  DomTreeUpdater DTU(DT, DomTreeUpdater::UpdateStrategy::Lazy);

  if (!runLogicalSROA(F, DTU, AC))
    return PreservedAnalyses::all();

  PreservedAnalyses PA;
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<DominatorTreeAnalysis>();
  return PA;
}

LogicalSROAPass::LogicalSROAPass() {}
