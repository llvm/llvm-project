//===-- NVPTXMarkKernelPtrsGlobal.cpp - Mark kernel pointers as global ----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// For CUDA kernels, pointers loaded from byval parameters are known to be in
// global address space. This pass inserts addrspacecast pairs to make that
// explicit, enabling later address-space inference to propagate the global AS.
// It also handles the pattern where a pointer is loaded as an integer and then
// converted via inttoptr.
//
//===----------------------------------------------------------------------===//

#include "NVPTX.h"
#include "NVVMProperties.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/Pass.h"
#include "llvm/Support/NVPTXAddrSpace.h"

using namespace llvm;
using namespace NVPTXAS;

static void markPointerAsAS(Value *Ptr, unsigned AS) {
  if (Ptr->getType()->getPointerAddressSpace() != ADDRESS_SPACE_GENERIC)
    return;

  BasicBlock::iterator InsertPt;
  if (auto *Arg = dyn_cast<Argument>(Ptr)) {
    InsertPt = Arg->getParent()->getEntryBlock().begin();
  } else {
    InsertPt = ++cast<Instruction>(Ptr)->getIterator();
    assert(InsertPt != InsertPt->getParent()->end() &&
           "We don't call this function with Ptr being a terminator.");
  }

  Instruction *PtrInGlobal = new AddrSpaceCastInst(
      Ptr, PointerType::get(Ptr->getContext(), AS), Ptr->getName(), InsertPt);
  Value *PtrInGeneric = new AddrSpaceCastInst(PtrInGlobal, Ptr->getType(),
                                              Ptr->getName(), InsertPt);
  Ptr->replaceAllUsesWith(PtrInGeneric);
  PtrInGlobal->setOperand(0, Ptr);
}

static void markPointerAsGlobal(Value *Ptr) {
  markPointerAsAS(Ptr, ADDRESS_SPACE_GLOBAL);
}

static void handleIntToPtr(Value &V) {
  if (!all_of(V.users(), [](User *U) { return isa<IntToPtrInst>(U); }))
    return;

  SmallVector<User *, 16> UsersToUpdate(V.users());
  for (User *U : UsersToUpdate)
    markPointerAsGlobal(U);
}

// A pointer loaded from a byval kernel parameter is only known to be global
// while the parameter still holds the value passed at launch. Returns true if
// the parameter memory may be modified in the kernel: it is stored to, is the
// destination of a memory intrinsic, or escapes.
static bool byValParamMayBeWritten(const Argument &Arg) {
  SmallVector<const Use *, 16> Worklist;
  SmallPtrSet<const Value *, 16> Visited;
  auto PushUses = [&](const Value *V) {
    if (Visited.insert(V).second)
      for (const Use &U : V->uses())
        Worklist.push_back(&U);
  };
  PushUses(&Arg);
  while (!Worklist.empty()) {
    const Use *U = Worklist.pop_back_val();
    const auto *I = dyn_cast<Instruction>(U->getUser());
    if (!I)
      return true;
    if (isa<LoadInst>(I) || I->isLifetimeStartOrEnd())
      continue;
    if (isa<GetElementPtrInst, BitCastInst, AddrSpaceCastInst, PHINode,
            SelectInst>(I)) {
      PushUses(I);
      continue;
    }
    if (const auto *MTI = dyn_cast<MemTransferInst>(I)) {
      if (U == &MTI->getRawSourceUse())
        continue;
      return true;
    }
    if (const auto *II = dyn_cast<IntrinsicInst>(I))
      if (II->getIntrinsicID() == Intrinsic::nvvm_internal_addrspace_wrap &&
          II->getType()->getPointerAddressSpace() ==
              ADDRESS_SPACE_ENTRY_PARAM) {
        PushUses(II);
        continue;
      }
    return true;
  }
  return false;
}

// LoadStoreVectorizer may merge a pointer field with its neighbours into a
// single vector load (e.g. {ptr, stride} as <2 x i64>). Mark the pointers
// extracted from such a load as global, like their scalar counterparts.
static void handleVectorLoad(LoadInst &LI) {
  Type *EltTy = cast<VectorType>(LI.getType())->getElementType();
  if (!EltTy->isPointerTy() && !EltTy->isIntegerTy())
    return;
  SmallVector<User *, 8> Users(LI.users());
  for (User *U : Users) {
    auto *EE = dyn_cast<ExtractElementInst>(U);
    if (!EE)
      continue;
    if (EltTy->isPointerTy())
      markPointerAsGlobal(EE);
    else
      handleIntToPtr(*EE);
  }
}

static bool markKernelPtrsGlobal(Function &F) {
  if (!isKernelFunction(F))
    return false;

  DenseMap<const Argument *, bool> HoldsLaunchValue;
  auto IsUnmodifiedByValParam = [&](const Argument &Arg) {
    if (!Arg.hasByValAttr())
      return false;
    auto [It, Inserted] = HoldsLaunchValue.try_emplace(&Arg, false);
    if (Inserted)
      It->second = isParamGridConstant(Arg) || !byValParamMayBeWritten(Arg);
    return It->second;
  };

  // Copying of byval aggregates + SROA may result in pointers being loaded as
  // integers, followed by inttoptr. We mark those as global too, but only if
  // the loaded integer is used exclusively for conversion to a pointer.
  for (auto &I : instructions(F)) {
    auto *LI = dyn_cast<LoadInst>(&I);
    if (!LI)
      continue;

    if (LI->getType()->isPointerTy() || LI->getType()->isIntegerTy()) {
      Value *UO = getUnderlyingObject(LI->getPointerOperand());
      if (auto *Arg = dyn_cast<Argument>(UO)) {
        if (IsUnmodifiedByValParam(*Arg)) {
          if (LI->getType()->isPointerTy())
            markPointerAsGlobal(LI);
          else
            handleIntToPtr(*LI);
        }
      }
    }

    else if (isa<VectorType>(LI->getType())) {
      Value *UO = getUnderlyingObject(LI->getPointerOperand());
      if (auto *Arg = dyn_cast<Argument>(UO))
        if (IsUnmodifiedByValParam(*Arg))
          handleVectorLoad(*LI);
    }
  }

  for (Argument &Arg : F.args())
    if (Arg.getType()->isIntegerTy())
      handleIntToPtr(Arg);

  return true;
}

namespace {

class NVPTXMarkKernelPtrsGlobalLegacyPass : public FunctionPass {
public:
  static char ID;
  NVPTXMarkKernelPtrsGlobalLegacyPass() : FunctionPass(ID) {}
  bool runOnFunction(Function &F) override;
};

} // namespace

INITIALIZE_PASS(NVPTXMarkKernelPtrsGlobalLegacyPass,
                "nvptx-mark-kernel-ptrs-global",
                "NVPTX Mark Kernel Pointers Global", false, false)

bool NVPTXMarkKernelPtrsGlobalLegacyPass::runOnFunction(Function &F) {
  return markKernelPtrsGlobal(F);
}

char NVPTXMarkKernelPtrsGlobalLegacyPass::ID = 0;

FunctionPass *llvm::createNVPTXMarkKernelPtrsGlobalPass() {
  return new NVPTXMarkKernelPtrsGlobalLegacyPass();
}

PreservedAnalyses
NVPTXMarkKernelPtrsGlobalPass::run(Function &F, FunctionAnalysisManager &) {
  if (!markKernelPtrsGlobal(F))
    return PreservedAnalyses::all();
  return PreservedAnalyses::none().preserveSet<CFGAnalyses>();
}
