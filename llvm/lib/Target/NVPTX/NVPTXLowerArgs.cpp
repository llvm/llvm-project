//===-- NVPTXLowerArgs.cpp - Lower arguments ------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Arguments to kernel functions are passed via param space, which imposes
// certain restrictions:
// http://docs.nvidia.com/cuda/parallel-thread-execution/#state-spaces
//
// Kernel parameters are read-only and accessible only via ld.param
// instruction, directly or via a pointer.
//
// Copying a byval struct into local memory in IR allows us to enforce
// the param space restrictions, gives the rest of IR a pointer w/o
// param space restrictions, and gives us an opportunity to eliminate
// the copy.
//
// This pass lowers byval parameters of kernel functions. It rewrites the
// kernel's signature so that each byval argument is declared directly as a
// pointer in the param address space (`ptr addrspace(101)`), then adjusts the
// body to match. The parameter symbols occupy this space when lowered during
// ISel, so making the IR type honest avoids the need for a cast or intrinsic to
// reinterpret a generic pointer as a param-space pointer.
//
// This pass uses 1 of 3 possible strategies to lower byval parameters:
//
// 1. Direct readonly nocapture uses: If we can trace through all the uses and
//    we can convert them all to param AS, then we'll do this. This is useful
//    for pre-SM70 targets where cvta.param is not available.
//
// 2. Grid constant: If the argument is a grid constant (and the target supports
//    cvta.param), its uses are converted to param AS as in (1), except that
//    each use needing a generic pointer gets a cast back to generic address
//    space (cvta.param) right before it.
//
// 3. Local copy: If we can't trace through all the uses and we can't convert
//    them all to param AS, then we'll create a local copy of the argument in
//    local memory. This is useful for arguments that are mutated.
//
//===----------------------------------------------------------------------===//

#include "NVPTX.h"
#include "NVPTXTargetMachine.h"
#include "NVPTXUtilities.h"
#include "NVVMProperties.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Analysis/PtrUseVisitor.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/Attributes.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Type.h"
#include "llvm/InitializePasses.h"
#include "llvm/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/NVPTXAddrSpace.h"

#define DEBUG_TYPE "nvptx-lower-args"

using namespace llvm;
using namespace NVPTXAS;

namespace {
class NVPTXLowerArgsLegacyPass : public ModulePass {
  bool runOnModule(Module &M) override;

public:
  static char ID; // Pass identification, replacement for typeid
  NVPTXLowerArgsLegacyPass() : ModulePass(ID) {}
  StringRef getPassName() const override {
    return "Lower pointer arguments of CUDA kernels";
  }
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.addRequired<TargetPassConfig>();
  }
};
} // namespace

char NVPTXLowerArgsLegacyPass::ID = 0;

INITIALIZE_PASS_BEGIN(NVPTXLowerArgsLegacyPass, "nvptx-lower-args",
                      "Lower arguments (NVPTX)", false, false)
INITIALIZE_PASS_DEPENDENCY(TargetPassConfig)
INITIALIZE_PASS_END(NVPTXLowerArgsLegacyPass, "nvptx-lower-args",
                    "Lower arguments (NVPTX)", false, false)

/// Recursively convert the users of a param to the param address space. A use
/// in \p GenericUses keeps a generic pointer instead: it gets a cast of the
/// converted pointer back to generic address space, placed right before it.
static void convertToParamAS(ArrayRef<Use *> OldUses, Value *Param,
                             const SmallPtrSetImpl<Use *> &GenericUses) {
  struct IP {
    Use *OldUse;
    Value *NewParam;
  };

  // PHIs and selects already rebuilt in param AS, and the casts back to generic
  // AS, keyed by the converted pointer and the instruction the cast precedes.
  DenseMap<Instruction *, Instruction *> ConvertedMerges;
  DenseMap<std::pair<Value *, Instruction *>, Value *> GenericCasts;

  const auto CloneInstInParamAS = [&](const IP &I) -> Value * {
    auto *OldInst = cast<Instruction>(I.OldUse->getUser());
    if (GenericUses.contains(I.OldUse)) {
      // Give the use a pointer of its original type. A PHI needs it at the end
      // of the incoming block. Uses at the same point share a cast, which also
      // keeps a PHI's entries for one incoming block identical.
      Type *OldTy = I.OldUse->get()->getType();
      Value *New = I.NewParam;
      if (New->getType() != OldTy) {
        Instruction *InsertPt = OldInst;
        if (auto *PN = dyn_cast<PHINode>(OldInst))
          InsertPt = PN->getIncomingBlock(*I.OldUse)->getTerminator();
        Value *&Cast = GenericCasts[{New, InsertPt}];
        if (!Cast)
          Cast = new AddrSpaceCastInst(New, OldTy,
                                       I.OldUse->get()->getName() + ".gen",
                                       InsertPt->getIterator());
        New = Cast;
      }
      I.OldUse->set(New);
      return nullptr;
    }
    if (isa<PHINode, SelectInst>(OldInst)) {
      // Rebuild a PHI or select once, with poison for the pointers it merges,
      // and fill each one in as it is converted.
      auto [It, Inserted] = ConvertedMerges.try_emplace(OldInst);
      if (Inserted) {
        Value *Poison = PoisonValue::get(I.NewParam->getType());
        if (auto *PN = dyn_cast<PHINode>(OldInst)) {
          auto *NewPN =
              PHINode::Create(Poison->getType(), PN->getNumIncomingValues(),
                              PN->getName(), PN->getIterator());
          for (BasicBlock *BB : PN->blocks())
            NewPN->addIncoming(Poison, BB);
          It->second = NewPN;
        } else {
          auto *SI = cast<SelectInst>(OldInst);
          It->second = SelectInst::Create(SI->getCondition(), Poison, Poison,
                                          SI->getName(), SI->getIterator(), SI);
        }
      }
      It->second->setOperand(I.OldUse->getOperandNo(), I.NewParam);
      return Inserted ? It->second : nullptr;
    }
    if (auto *LI = dyn_cast<LoadInst>(OldInst)) {
      LI->setOperand(0, I.NewParam);
      return LI;
    }
    if (auto *GEP = dyn_cast<GetElementPtrInst>(OldInst)) {
      SmallVector<Value *, 4> Indices(GEP->indices());
      auto *NewGEP = GetElementPtrInst::Create(
          GEP->getSourceElementType(), I.NewParam, Indices, GEP->getName(),
          GEP->getIterator());
      NewGEP->setNoWrapFlags(GEP->getNoWrapFlags());
      return NewGEP;
    }
    if (auto *BC = dyn_cast<BitCastInst>(OldInst)) {
      auto *NewBCType =
          PointerType::get(BC->getContext(), ADDRESS_SPACE_ENTRY_PARAM);
      return BitCastInst::Create(BC->getOpcode(), I.NewParam, NewBCType,
                                 BC->getName(), BC->getIterator());
    }
    if (auto *ASC = dyn_cast<AddrSpaceCastInst>(OldInst)) {
      assert(ASC->getDestAddressSpace() == ADDRESS_SPACE_ENTRY_PARAM);
      (void)ASC;
      // Just pass through the argument, the old ASC is no longer needed.
      return I.NewParam;
    }
    if (auto *MI = dyn_cast<MemTransferInst>(OldInst)) {
      if (MI->getRawSource() == I.OldUse->get()) {
        // convert to memcpy/memmove from param space.
        IRBuilder<> Builder(OldInst);
        Intrinsic::ID ID = MI->getIntrinsicID();

        CallInst *B = Builder.CreateMemTransferInst(
            ID, MI->getRawDest(), MI->getDestAlign(), I.NewParam,
            MI->getSourceAlign(), MI->getLength(), MI->isVolatile());
        for (unsigned I : {0, 1})
          if (uint64_t Bytes = MI->getParamDereferenceableBytes(I))
            B->addDereferenceableParamAttr(I, Bytes);
        return B;
      }
    }

    llvm_unreachable("Unsupported instruction");
  };

  auto ItemsToConvert =
      map_to_vector(OldUses, [=](Use *U) -> IP { return {U, Param}; });
  SmallVector<Instruction *> InstructionsToDelete;

  while (!ItemsToConvert.empty()) {
    IP I = ItemsToConvert.pop_back_val();
    Value *NewInst = CloneInstInParamAS(I);
    Instruction *OldInst = cast<Instruction>(I.OldUse->getUser());

    if (NewInst && NewInst != OldInst) {
      // We've created a new instruction. Queue users of the old instruction to
      // be converted and the instruction itself to be deleted. We can't delete
      // the old instruction yet, because it's still in use by a load somewhere.
      for (Use &U : OldInst->uses())
        ItemsToConvert.push_back({&U, NewInst});

      // Debug records describing the old instruction describe its replacement.
      if (OldInst->isUsedByMetadata()) {
        SmallVector<DbgVariableRecord *, 4> DbgUsers;
        findDbgUsers(OldInst, DbgUsers);
        for (DbgVariableRecord *DVR : DbgUsers)
          DVR->replaceVariableLocationOp(OldInst, NewInst);
      }
      InstructionsToDelete.push_back(OldInst);
    }
  }

  // A PHI or select is only converted if every pointer it merges is converted
  // too, so each of them has replaced its placeholder by now.
  assert(none_of(ConvertedMerges,
                 [](const auto &Merge) {
                   Instruction *New = Merge.second;
                   return any_of(New->operands(), [&](Value *Op) {
                     return isa<PoisonValue>(Op) &&
                            Op->getType() == New->getType();
                   });
                 }) &&
         "PHI or select converted with an unconverted pointer");

  // Now we know that all argument loads are using addresses in parameter space
  // and we can finally remove the old instructions in generic AS. They are
  // only used by each other now, possibly in a cycle through a loop PHI, so
  // drop all their references before erasing them.
  for (Instruction *I : InstructionsToDelete)
    I->dropAllReferences();
  for (Instruction *I : InstructionsToDelete)
    I->eraseFromParent();
}

namespace {
struct ArgUseChecker : PtrUseVisitor<ArgUseChecker> {
  using Base = PtrUseVisitor<ArgUseChecker>;
  // Set of phi/select instructions using the Arg
  SmallPtrSet<Instruction *, 4> Conditionals;
  // Uses of the Arg, or of an address derived from it, that need a generic
  // pointer: escapes, writes, and merges with a pointer not derived from the
  // Arg. Every other use can be converted to param AS.
  SmallPtrSet<Use *, 8> GenericUses;

  ArgUseChecker(const DataLayout &DL) : PtrUseVisitor(DL) {}

  PtrInfo visitArgPtr(Argument &A) {
    assert(A.getType()->isPointerTy());
    IntegerType *IntIdxTy = cast<IntegerType>(DL.getIndexType(A.getType()));
    IsOffsetKnown = false;
    Offset = APInt(IntIdxTy->getBitWidth(), 0);
    PI.reset();

    LLVM_DEBUG(dbgs() << "Checking Argument " << A << "\n");
    // Enqueue the uses of this pointer.
    enqueueUsers(A);

    // Visit all the uses off the worklist until it is empty.
    // Note that unlike PtrUseVisitor we intentionally do not track offsets.
    // We're only interested in how we use the pointer.
    // Keep going after a use that needs a copy, so that every use is
    // classified for the grid constant case.
    while (!Worklist.empty()) {
      UseToVisit ToVisit = Worklist.pop_back_val();
      U = ToVisit.UseAndIsOffsetKnown.getPointer();
      Instruction *I = cast<Instruction>(U->getUser());
      LLVM_DEBUG(dbgs() << "Processing " << *I << "\n");
      Base::visit(I);
    }
    classifyConditionals(A);
    if (PI.isEscaped())
      LLVM_DEBUG(dbgs() << "Argument pointer escaped: " << *PI.getEscapingInst()
                        << "\n");
    else if (PI.isAborted())
      LLVM_DEBUG(dbgs() << "Pointer use needs a copy: " << *PI.getAbortingInst()
                        << "\n");
    LLVM_DEBUG(dbgs() << "Traversed " << Conditionals.size()
                      << " conditionals\n");
    return PI;
  }

  // Loads are valid terminal uses of a byval pointer.
  void visitLoadInst(LoadInst &) {}

  // Conservatively bail out on pointer uses we don't explicitly handle.
  void visitInstruction(Instruction &I) {
    GenericUses.insert(U);
    PI.setEscapedAndAborted(&I);
  }

  // Intrinsics take the pointer like any other call. PtrUseVisitor would only
  // mark llvm.fake.use as an escape, leaving its use unclassified.
  void visitIntrinsicInst(IntrinsicInst &II) { visitInstruction(II); }

  void visitStoreInst(StoreInst &SI) {
    GenericUses.insert(U);
    // Storing the pointer escapes it.
    if (U->get() == SI.getValueOperand())
      return PI.setEscapedAndAborted(&SI);

    PI.setAborted(&SI);
  }

  void visitAddrSpaceCastInst(AddrSpaceCastInst &ASC) {
    // ASC to param space are no-ops and do not need a copy
    if (ASC.getDestAddressSpace() != ADDRESS_SPACE_ENTRY_PARAM)
      return visitInstruction(ASC);
    Base::visitAddrSpaceCastInst(ASC);
  }

  void visitPtrToIntInst(PtrToIntInst &I) {
    GenericUses.insert(U);
    Base::visitPtrToIntInst(I);
  }

  void visitPHINodeOrSelectInst(Instruction &I) {
    assert(isa<PHINode>(I) || isa<SelectInst>(I));
    enqueueUsers(I);
    Conditionals.insert(&I);
  }
  // PHI and select just pass through the pointers.
  void visitPHINode(PHINode &PN) { visitPHINodeOrSelectInst(PN); }
  void visitSelectInst(SelectInst &SI) { visitPHINodeOrSelectInst(SI); }

  // memcpy/memmove are OK when the pointer is source. We can convert them to
  // AS-specific memcpy.
  void visitMemTransferInst(MemTransferInst &II) {
    if (*U != II.getRawDest())
      return;
    // Writing needs a generic pointer. So does reading from the Arg in the same
    // call, so that the call is never rebuilt with a stale destination.
    GenericUses.insert(&II.getArgOperandUse(0));
    GenericUses.insert(&II.getArgOperandUse(1));
    PI.setAborted(&II);
  }

  void visitMemSetInst(MemSetInst &II) {
    GenericUses.insert(U);
    PI.setAborted(&II);
  }

  // Decides which PHIs and selects (merges) in Conditionals can be converted
  // to param AS. A merge is mixed if a pointer it merges can't be converted,
  // and then keeps its generic type. A merge can take another merge's result,
  // possibly around a loop, so this is solved as a fixpoint of
  //
  //   CanConvert(V) = V is A, or
  //                   V is a GEP, bitcast or cast to param AS of a pointer P
  //                   with CanConvert(P), or
  //                   V is a merge that is not mixed
  //   Mixed(M)      = Mixed(M) or !CanConvert(P) for a pointer P merged by M
  //
  // starting with no merge mixed. Mixed only grows, so this terminates, and the
  // result doesn't depend on the order the merges are visited in. Starting
  // optimistic keeps a loop PHI convertible when it only merges A and its own
  // increment. Each convertible pointer merged by a mixed merge then needs a
  // generic pointer.
  void classifyConditionals(Argument &A) {
    // Those selects/phis that have atleast one operand that is not in param
    // address space
    SmallPtrSet<Instruction *, 4> Mixed;
    // Returns true if \p V can be converted to param AS, i.e. convertToParamAS
    // would rewrite it into a param AS pointer: \p V is \p A, or an address
    // computed from it by GEPs, bitcasts, casts to param AS and PHIs or selects
    // that are not mixed. Each step back must be one the traversal above took
    // from \p A, which also stops the walk at a cycle of GEPs in unreachable
    // code.
    const auto CanConvert = [&](Value *V) {
      while (V != &A) {
        auto *I = dyn_cast<Instruction>(V);
        if (I && Conditionals.contains(I))
          return !Mixed.contains(I);
        auto *ASC = dyn_cast_or_null<AddrSpaceCastInst>(I);
        if (!isa_and_nonnull<GetElementPtrInst, BitCastInst>(I) &&
            !(ASC && ASC->getDestAddressSpace() == ADDRESS_SPACE_ENTRY_PARAM))
          return false;
        if (!VisitedUses.contains(&I->getOperandUse(0)))
          return false;
        V = I->getOperand(0);
      }
      return true;
    };
    const auto MergesOtherPointer = [&](Instruction *I) {
      return any_of(I->operands(), [&](Value *Op) {
        return Op->getType()->isPtrOrPtrVectorTy() && !CanConvert(Op);
      });
    };
    for (bool Changed = true; Changed;) {
      Changed = false;
      for (Instruction *I : Conditionals)
        if (!Mixed.contains(I) && MergesOtherPointer(I))
          Changed |= Mixed.insert(I).second;
    }
    for (Instruction *I : Mixed)
      for (Use &Op : I->operands())
        if (Op->getType()->isPtrOrPtrVectorTy() && CanConvert(Op))
          GenericUses.insert(&Op);
  }
}; // struct ArgUseChecker

// Create a local copy of the byval parameter \p Arg in an alloca, filled by a
// copy from \p ParamPtr (a pointer to the parameter), and replace all uses of
// \p Arg with the alloca. \p ParamPtr is either the natively param-space
// argument (when called from the signature rewrite) or the generic byval
// argument itself (when called early, before the signature has been rewritten).
void copyByValParam(Function &F, Argument &Arg, Value &ParamPtr) {
  LLVM_DEBUG(dbgs() << "Creating a local copy of " << Arg << "\n");
  Type *ByValType = Arg.getParamByValType();
  const DataLayout &DL = F.getDataLayout();
  IRBuilder<> IRB(&F.getEntryBlock().front());
  AllocaInst *AllocA = IRB.CreateAlloca(ByValType, nullptr, Arg.getName());
  // Set the alignment to alignment of the byval parameter. This is because,
  // later load/stores assume that alignment, and we are going to replace
  // the use of the byval parameter with this alloca instruction.
  AllocA->setAlignment(
      Arg.getParamAlign().value_or(DL.getPrefTypeAlign(ByValType)));
  Arg.replaceAllUsesWith(AllocA);

  // If the parameter is never read (writeonly or readnone), there is nothing to
  // copy in; the alloca above already provides the writable local storage the
  // body needs, and reading the param here would contradict the attribute.
  if (Arg.hasAttribute(Attribute::ReadNone) ||
      Arg.hasAttribute(Attribute::WriteOnly))
    return;

  // Be sure to propagate alignment to this copy; LLVM doesn't know that NVPTX
  // addrspacecast preserves alignment.  Since params are constant, this copy
  // is definitely not volatile.
  const auto ArgSize = *AllocA->getAllocationSize(DL);
  IRB.CreateMemCpy(AllocA, AllocA->getAlign(), &ParamPtr, AllocA->getAlign(),
                   ArgSize);
}
} // namespace

// Returns true if F has a byval argument not yet in the param address space.
// Such arguments are lowered exactly once, so one already in param space means
// the kernel has already been processed.
static bool kernelNeedsByValLowering(const Function &F) {
  return any_of(F.args(), [](const Argument &A) {
    return A.hasByValAttr() &&
           A.getType()->getPointerAddressSpace() != ADDRESS_SPACE_ENTRY_PARAM;
  });
}

// Lower the uses of a single kernel byval argument. \p OldArg is the original
// (generic) argument whose uses are being rewritten; \p NewParamArg is its
// replacement, natively in the param address space.
static void lowerKernelByValParam(Argument &OldArg, Argument &NewParamArg,
                                  Function &F, const bool HasCvtaParam) {
  assert(isKernelFunction(F));

  const DataLayout &DL = F.getDataLayout();

  if (OldArg.use_empty())
    return;

  // (1) First check the easy case, if were able to trace through all the uses
  // and we can convert them all to param AS, then we'll do this.
  ArgUseChecker AUC(DL);
  ArgUseChecker::PtrInfo PI = AUC.visitArgPtr(OldArg);
  const bool ArgUseIsReadOnly = !(PI.isEscaped() || PI.isAborted());
  // (2) If the argument is grid constant, its uses are converted the same way,
  // except that each use needing a generic pointer gets a cvta.param right
  // before it. Read-only uses with no PHI or select, as in (1), need none.
  if ((ArgUseIsReadOnly && AUC.Conditionals.empty()) ||
      (HasCvtaParam && (ArgUseIsReadOnly || isParamGridConstant(OldArg)))) {
    assert((HasCvtaParam || AUC.GenericUses.empty()) &&
           "Casting back to generic AS needs cvta.param");
    // Convert all loads and intermediate operations to use parameter AS and
    // skip creation of a local copy of the argument.
    SmallVector<Use *, 16> UsesToUpdate(make_pointer_range(OldArg.uses()));
    // All at once, so that a PHI or select merging several of them is rebuilt
    // only once.
    convertToParamAS(UsesToUpdate, &NewParamArg, AUC.GenericUses);
    // This path does not replaceAllUsesWith the old argument, so any debug-info
    // uses would be left dangling and reset to poison when the old function is
    // erased. Point them at the new param-space argument instead.
    if (OldArg.isUsedByMetadata()) {
      SmallVector<DbgVariableRecord *, 4> DbgUsers;
      findDbgUsers(&OldArg, DbgUsers);
      for (DbgVariableRecord *DVR : DbgUsers)
        DVR->replaceVariableLocationOp(&OldArg, &NewParamArg);
    }
    return;
  }

  // (3) Otherwise we have to create a copy of the argument in local memory.
  copyByValParam(F, OldArg, NewParamArg);
}

// Mark a param-space byval argument as non-writable.
static void markArgNonWritable(Argument &Arg) {
  if (Arg.onlyReadsMemory())
    return;

  if (Arg.hasAttribute(Attribute::WriteOnly)) {
    Arg.removeAttr(Attribute::WriteOnly);
    Arg.addAttr(Attribute::ReadNone);
    return;
  }

  Arg.addAttr(Attribute::ReadOnly);
}

// Rewrite a kernel's signature so that each byval argument is declared directly
// as a pointer in the param address space, then lower the body to match. This
// creates a new function, moves the body across, and erases \p F.
static void rewriteKernelByValSignature(Function &F, const bool HasCvtaParam) {
  LLVMContext &Ctx = F.getContext();
  FunctionType *FTy = F.getFunctionType();

  // Build the new signature: byval pointer arguments move to the param address
  // space; all other arguments are unchanged.
  SmallVector<Type *> Params(FTy->params());
  for (const Argument &Arg : F.args())
    if (Arg.hasByValAttr())
      Params[Arg.getArgNo()] = PointerType::get(Ctx, ADDRESS_SPACE_ENTRY_PARAM);

  Function *NF = Function::Create(
      FunctionType::get(FTy->getReturnType(), Params, FTy->isVarArg()),
      F.getLinkage(), F.getAddressSpace());
  NF->copyAttributesFrom(&F);
  NF->setComdat(F.getComdat());
  F.getParent()->getFunctionList().insert(F.getIterator(), NF);

  // ISel reads the param symbol directly for kernel byval arguments; this is
  // valid because the signature rewrite above puts them in the param address
  // space. Mark them non-writable: any mutation is redirected to a local copy
  // below, so the param itself is never written.
  for (Argument &NewArg : NF->args())
    if (NewArg.hasByValAttr())
      markArgNonWritable(NewArg);

  // Take over F's name and uses (e.g. @llvm.used, nvvm.annotations metadata),
  // then move the body across.
  F.replaceAllUsesWith(NF);
  NF->takeName(&F);
  NF->splice(NF->begin(), &F);

  // Remap arguments. Non-byval arguments keep their type and are replaced
  // directly; byval arguments change address space, so their uses are lowered
  // to operate on the new param-space argument.
  for (auto [OldArg, NewArg] : zip_equal(F.args(), NF->args())) {
    if (OldArg.hasByValAttr())
      lowerKernelByValParam(OldArg, NewArg, *NF, HasCvtaParam);
    else
      OldArg.replaceAllUsesWith(&NewArg);
    NewArg.takeName(&OldArg);
  }

  // Move function-level metadata (debug info, etc.) to the new function.
  NF->copyMetadata(&F, /*Offset=*/0);
  F.clearMetadata();

  F.eraseFromParent();
}

// =============================================================================
// Main function for this pass.
// =============================================================================
static bool processFunction(Function &F, NVPTXTargetMachine &TM) {
  if (!isKernelFunction(F) || F.isDeclaration())
    return false;

  // Skip kernels with no byval arguments, and those already lowered (byval
  // arguments sitting in the param address space).
  if (!kernelNeedsByValLowering(F))
    return false;

  LLVM_DEBUG(dbgs() << "Lowering kernel args of " << F.getName() << "\n");
  const NVPTXSubtarget *ST = TM.getSubtargetImpl(F);
  rewriteKernelByValSignature(F, ST->hasCvtaParam());
  return true;
}

static bool processModule(Module &M, NVPTXTargetMachine &TM) {
  bool Changed = false;
  for (Function &F : make_early_inc_range(M))
    Changed |= processFunction(F, TM);
  return Changed;
}

bool NVPTXLowerArgsLegacyPass::runOnModule(Module &M) {
  auto &TM = getAnalysis<TargetPassConfig>().getTM<NVPTXTargetMachine>();
  return processModule(M, TM);
}

ModulePass *llvm::createNVPTXLowerArgsPass() {
  return new NVPTXLowerArgsLegacyPass();
}

static bool copyFunctionByValArgs(Function &F) {
  LLVM_DEBUG(dbgs() << "Creating a copy of byval args of " << F.getName()
                    << "\n");
  bool Changed = false;
  if (isKernelFunction(F)) {
    for (Argument &Arg : F.args())
      if (Arg.hasByValAttr() && !isParamGridConstant(Arg)) {
        copyByValParam(F, Arg, Arg);
        Changed = true;
      }
  }
  return Changed;
}

PreservedAnalyses NVPTXCopyByValArgsPass::run(Function &F,
                                              FunctionAnalysisManager &AM) {
  return copyFunctionByValArgs(F) ? PreservedAnalyses::none()
                                  : PreservedAnalyses::all();
}

PreservedAnalyses NVPTXLowerArgsPass::run(Module &M,
                                          ModuleAnalysisManager &AM) {
  auto &NTM = static_cast<NVPTXTargetMachine &>(TM);
  bool Changed = processModule(M, NTM);
  return Changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
}
