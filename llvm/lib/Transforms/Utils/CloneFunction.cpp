//===- CloneFunction.cpp - Clone a function into another function ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the CloneFunctionInto interface, which is used as the
// low-level function cloner.  This is used by the CloneFunction and function
// inliner to do the dirty work of copying the body of a function around.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/ConstantFolding.h"
#include "llvm/Analysis/DomTreeUpdater.h"
#include "llvm/Analysis/InstructionSimplify.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/IR/AttributeMask.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MDBuilder.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/ValueMapper.h"
#include <cstdint>
#include <optional>
using namespace llvm;

#define DEBUG_TYPE "clone-function"

STATISTIC(RemappedAtomMax, "Highest global NextAtomGroup (after mapping)");

void llvm::mapAtomInstance(const DebugLoc &DL, ValueToValueMapTy &VMap) {
  uint64_t CurGroup = DL->getAtomGroup();
  if (!CurGroup)
    return;

  // Try inserting a new entry. If there's already a mapping for this atom
  // then there's nothing to do.
  auto [It, Inserted] = VMap.AtomMap.insert({{DL.getInlinedAt(), CurGroup}, 0});
  if (!Inserted)
    return;

  // Map entry to a new atom group.
  uint64_t NewGroup = DL->getContext().incNextDILocationAtomGroup();
  assert(NewGroup > CurGroup && "Next should always be greater than current");
  It->second = NewGroup;

  RemappedAtomMax = std::max<uint64_t>(NewGroup, RemappedAtomMax);
}

static void collectDebugInfoFromInstructions(const Function &F,
                                             DebugInfoFinder &DIFinder) {
  const Module *M = F.getParent();
  if (!M)
    return;
  // Inspect instructions to process e.g. DILexicalBlocks of inlined functions
  for (const Instruction &I : instructions(F))
    DIFinder.processInstruction(*M, I);
}

namespace {

class GlobalChangesIdentityPredicate {
  const DISubprogram *SPClonedWithinModule;

  bool shouldKeepDefinitionSubprogram(const DISubprogram *SP) {
    // Don't clone inlined subprograms.
    return SP != SPClonedWithinModule;
  }

  bool shouldKeepDeclarationSubprogram(const DISubprogram *SP) {
    // Verifier does not prohibit attaching a declaration DISubprogram to a
    // Function. The same checks applied to definitions are applied to
    // declarations.
    if (!shouldKeepDefinitionSubprogram(SP))
      return false;
    // If a declaration is a type member, it may be listed in the type's
    // elements: field. It should be cloned with its parent type, to preserve
    // proper scoping of type's elements.
    if (auto *Type = dyn_cast_or_null<DIType>(SP->getScope()))
      return shouldKeepType(Type);
    return true;
  }

  bool shouldKeepSubprogram(const DISubprogram *SP) {
    return SP->isDefinition() ? shouldKeepDefinitionSubprogram(SP)
                              : shouldKeepDeclarationSubprogram(SP);
  }

  bool shouldKeepLocalScope(const DILocalScope *LScope) {
    // If a subprogram isn't going to be cloned skip its lexical blocks as well.
    return shouldKeepSubprogram(LScope->getSubprogram());
  }

  bool shouldKeepType(const DIType *Type) {
    // No need to clone types if subprograms are not cloned.
    if (SPClonedWithinModule == nullptr)
      return true;

    // Traverse the scope chain. If a type is cloned, clone types within its
    // scope.
    while (Type) {
      DIScope *Scope = Type->getScope();
      if (!Scope) {
        // May need to clone array type if its base type is cloned.
        if (auto *CTy = dyn_cast<DICompositeType>(Type);
            CTy && CTy->getTag() == dwarf::DW_TAG_array_type) {
          Type = CTy->getBaseType();
          continue;
        }

        // Scopeless types may be derived from local types (e.g. pointers to
        // local types). They may need cloning.
        return !isa<DIDerivedType>(Type);
      }

      // Clone types that are local to subprograms being cloned.
      if (auto *LScope = dyn_cast<DILocalScope>(Scope))
        return shouldKeepLocalScope(LScope);
      Type = dyn_cast<DIType>(Scope);
    }

    // Avoid cloning other types.
    return true;
  }

public:
  GlobalChangesIdentityPredicate(const DISubprogram *SPClonedWithinModule)
      : SPClonedWithinModule(SPClonedWithinModule) {}

  bool operator()(const Metadata *MD) {
    // Avoid cloning compile units.
    if (isa<DICompileUnit>(MD))
      return true;

    // Avoid cloning local variables of subprograms that won't be cloned.
    if (auto *DV = dyn_cast<DILocalVariable>(MD))
      return shouldKeepLocalScope(DV->getScope());

    if (auto *LScope = dyn_cast<DILocalScope>(MD))
      return shouldKeepLocalScope(LScope);

    // DIGlobalVariableExpression representing static local variable may be
    // encountered in DISubprogram's retainedNodes list. Do not remap it, and
    // remove it from retainedNodes after mapping.
    if (isa<DIGlobalVariableExpression>(MD))
      return true;

    if (auto *Type = dyn_cast<DIType>(MD))
      return shouldKeepType(Type);
    return false;
  }
};

} // namespace

// Create a predicate that matches the metadata that should be identity mapped
// during function cloning.
static MetadataPredicate
createIdentityMDPredicate(const Function &F, CloneFunctionChangeType Changes) {
  if (Changes >= CloneFunctionChangeType::DifferentModule)
    return [](const Metadata *MD) { return false; };

  return GlobalChangesIdentityPredicate(F.getSubprogram());
}

/// See comments in Cloning.h.
BasicBlock *llvm::CloneBasicBlock(const BasicBlock *BB, ValueToValueMapTy &VMap,
                                  const Twine &NameSuffix, Function *F,
                                  ClonedCodeInfo *CodeInfo, bool MapAtoms) {
  BasicBlock *NewBB = BasicBlock::Create(BB->getContext(), "", F);
  if (BB->hasName())
    NewBB->setName(BB->getName() + NameSuffix);

  bool hasCalls = false, hasDynamicAllocas = false, hasMemProfMetadata = false;

  // Loop over all instructions, and copy them over.
  for (const Instruction &I : *BB) {
    Instruction *NewInst = I.clone();
    if (I.hasName())
      NewInst->setName(I.getName() + NameSuffix);

    NewInst->insertBefore(*NewBB, NewBB->end());
    NewInst->cloneDebugInfoFrom(&I);

    VMap[&I] = NewInst; // Add instruction map to value.

    if (MapAtoms) {
      if (const DebugLoc &DL = NewInst->getDebugLoc())
        mapAtomInstance(DL.get(), VMap);
    }

    if (isa<CallBase>(I)) {
      hasCalls = true;
      hasMemProfMetadata |= I.hasMetadata(LLVMContext::MD_memprof);
      hasMemProfMetadata |= I.hasMetadata(LLVMContext::MD_callsite);
    }
    if (const AllocaInst *AI = dyn_cast<AllocaInst>(&I)) {
      if (!AI->isStaticAlloca()) {
        hasDynamicAllocas = true;
      }
    }
  }

  if (CodeInfo) {
    CodeInfo->ContainsCalls |= hasCalls;
    CodeInfo->ContainsMemProfMetadata |= hasMemProfMetadata;
    CodeInfo->ContainsDynamicAllocas |= hasDynamicAllocas;
  }
  return NewBB;
}

void llvm::CloneFunctionAttributesInto(Function *NewFunc,
                                       const Function *OldFunc,
                                       ValueToValueMapTy &VMap,
                                       bool ModuleLevelChanges,
                                       ValueMapTypeRemapper *TypeMapper,
                                       ValueMaterializer *Materializer) {
  // Copy all attributes other than those stored in Function's AttributeList
  // which holds e.g. parameters and return value attributes.
  AttributeList NewAttrs = NewFunc->getAttributes();
  NewFunc->copyAttributesFrom(OldFunc);
  NewFunc->setAttributes(NewAttrs);

  const RemapFlags FuncGlobalRefFlags =
      ModuleLevelChanges ? RF_None : RF_NoModuleLevelChanges;

  // Fix up the personality function that got copied over.
  if (OldFunc->hasPersonalityFn())
    NewFunc->setPersonalityFn(MapValue(OldFunc->getPersonalityFn(), VMap,
                                       FuncGlobalRefFlags, TypeMapper,
                                       Materializer));

  if (OldFunc->hasPrefixData()) {
    NewFunc->setPrefixData(MapValue(OldFunc->getPrefixData(), VMap,
                                    FuncGlobalRefFlags, TypeMapper,
                                    Materializer));
  }

  if (OldFunc->hasPrologueData()) {
    NewFunc->setPrologueData(MapValue(OldFunc->getPrologueData(), VMap,
                                      FuncGlobalRefFlags, TypeMapper,
                                      Materializer));
  }

  SmallVector<AttributeSet, 4> NewArgAttrs(NewFunc->arg_size());
  AttributeList OldAttrs = OldFunc->getAttributes();

  // Clone any argument attributes that are present in the VMap.
  for (const Argument &OldArg : OldFunc->args()) {
    if (Argument *NewArg = dyn_cast<Argument>(VMap[&OldArg])) {
      // Remap the parameter indices.
      NewArgAttrs[NewArg->getArgNo()] =
          OldAttrs.getParamAttrs(OldArg.getArgNo());
    }
  }

  NewFunc->setAttributes(
      AttributeList::get(NewFunc->getContext(), OldAttrs.getFnAttrs(),
                         OldAttrs.getRetAttrs(), NewArgAttrs));
}

void llvm::CloneFunctionMetadataInto(Function &NewFunc, const Function &OldFunc,
                                     ValueToValueMapTy &VMap,
                                     RemapFlags RemapFlag,
                                     ValueMapTypeRemapper *TypeMapper,
                                     ValueMaterializer *Materializer,
                                     const MetadataPredicate *IdentityMD) {
  SmallVector<std::pair<unsigned, MDNode *>, 1> MDs;
  OldFunc.getAllMetadata(MDs);
  for (const auto &[Kind, MD] : MDs) {
    NewFunc.addMetadata(Kind, *MapMetadata(MD, VMap, RemapFlag, TypeMapper,
                                           Materializer, IdentityMD));
  }
}

void llvm::CloneFunctionBodyInto(Function &NewFunc, const Function &OldFunc,
                                 ValueToValueMapTy &VMap, RemapFlags RemapFlag,
                                 SmallVectorImpl<ReturnInst *> &Returns,
                                 const char *NameSuffix,
                                 ClonedCodeInfo *CodeInfo,
                                 ValueMapTypeRemapper *TypeMapper,
                                 ValueMaterializer *Materializer,
                                 const MetadataPredicate *IdentityMD) {
  if (OldFunc.isDeclaration())
    return;

  // Loop over all of the basic blocks in the function, cloning them as
  // appropriate.  Note that we save BE this way in order to handle cloning of
  // recursive functions into themselves.
  for (const BasicBlock &BB : OldFunc) {
    // Create a new basic block and copy instructions into it!
    BasicBlock *CBB =
        CloneBasicBlock(&BB, VMap, NameSuffix, &NewFunc, CodeInfo);

    // Add basic block mapping.
    VMap[&BB] = CBB;

    // It is only legal to clone a function if a block address within that
    // function is never referenced outside of the function.  Given that, we
    // want to map block addresses from the old function to block addresses in
    // the clone. (This is different from the generic ValueMapper
    // implementation, which generates an invalid blockaddress when
    // cloning a function.)
    if (BB.hasAddressTaken()) {
      Constant *OldBBAddr = BlockAddress::get(const_cast<Function *>(&OldFunc),
                                              const_cast<BasicBlock *>(&BB));
      VMap[OldBBAddr] = BlockAddress::get(&NewFunc, CBB);
    }

    // Note return instructions for the caller.
    if (ReturnInst *RI = dyn_cast<ReturnInst>(CBB->getTerminator()))
      Returns.push_back(RI);
  }

  // Loop over all of the instructions in the new function, fixing up operand
  // references as we go. This uses VMap to do all the hard work.
  ValueMapper Mapper(VMap, RemapFlag, TypeMapper, Materializer, IdentityMD);
  for (Function::iterator
           BB = cast<BasicBlock>(VMap[&OldFunc.front()])->getIterator(),
           BE = NewFunc.end();
       BB != BE; ++BB)
    // Loop over all instructions, fixing each one as we find it, and any
    // attached debug-info records.
    for (Instruction &II : *BB) {
      Mapper.remapInstruction(II);
      Mapper.remapDbgRecordRange(II.getModule(), II.getDbgRecordRange());
    }
}

// Clone OldFunc into NewFunc, transforming the old arguments into references to
// VMap values.
void llvm::CloneFunctionInto(Function *NewFunc, const Function *OldFunc,
                             ValueToValueMapTy &VMap,
                             CloneFunctionChangeType Changes,
                             SmallVectorImpl<ReturnInst *> &Returns,
                             const char *NameSuffix, ClonedCodeInfo *CodeInfo,
                             ValueMapTypeRemapper *TypeMapper,
                             ValueMaterializer *Materializer) {
  assert(NameSuffix && "NameSuffix cannot be null!");

#ifndef NDEBUG
  for (const Argument &I : OldFunc->args())
    assert(VMap.count(&I) && "No mapping from source argument specified!");
#endif

  bool ModuleLevelChanges = Changes > CloneFunctionChangeType::LocalChangesOnly;

  CloneFunctionAttributesInto(NewFunc, OldFunc, VMap, ModuleLevelChanges,
                              TypeMapper, Materializer);

  // Everything else beyond this point deals with function instructions,
  // so if we are dealing with a function declaration, we're done.
  if (OldFunc->isDeclaration())
    return;

  if (Changes < CloneFunctionChangeType::DifferentModule) {
    assert((NewFunc->getParent() == nullptr ||
            NewFunc->getParent() == OldFunc->getParent()) &&
           "Expected NewFunc to have the same parent, or no parent");
  } else {
    assert((NewFunc->getParent() == nullptr ||
            NewFunc->getParent() != OldFunc->getParent()) &&
           "Expected NewFunc to have different parents, or no parent");

    if (Changes == CloneFunctionChangeType::DifferentModule) {
      assert(NewFunc->getParent() &&
             "Need parent of new function to maintain debug info invariants");
    }
  }

  MetadataPredicate IdentityMD = createIdentityMDPredicate(*OldFunc, Changes);

  // Cloning is always a Module level operation, since Metadata needs to be
  // cloned.
  const RemapFlags RemapFlag = RF_None;

  CloneFunctionMetadataInto(*NewFunc, *OldFunc, VMap, RemapFlag, TypeMapper,
                            Materializer, &IdentityMD);

  CloneFunctionBodyInto(*NewFunc, *OldFunc, VMap, RemapFlag, Returns,
                        NameSuffix, CodeInfo, TypeMapper, Materializer,
                        &IdentityMD);

  // DIGlobalVariableExpressions representing static locals stay in the scope of
  // OldSP after function cloning. Remove them from retainedNodes of NewSP.
  if (DISubprogram *NewSP = NewFunc->getSubprogram())
    NewSP->cleanupRetainedNodesIf([NewSP](Metadata *N) {
      auto *GVE = dyn_cast_or_null<DIGlobalVariableExpression>(N);
      return !GVE ||
             DISubprogram::getRetainedNodeScope(GVE)->getSubprogram() == NewSP;
    });

  // Only update !llvm.dbg.cu for DifferentModule (not CloneModule). In the
  // same module, the compile unit will already be listed (or not). When
  // cloning a module, CloneModule() will handle creating the named metadata.
  if (Changes != CloneFunctionChangeType::DifferentModule)
    return;

  // Update !llvm.dbg.cu with compile units added to the new module if this
  // function is being cloned in isolation.
  //
  // FIXME: This is making global / module-level changes, which doesn't seem
  // like the right encapsulation  Consider dropping the requirement to update
  // !llvm.dbg.cu (either obsoleting the node, or restricting it to
  // non-discardable compile units) instead of discovering compile units by
  // visiting the metadata attached to global values, which would allow this
  // code to be deleted. Alternatively, perhaps give responsibility for this
  // update to CloneFunctionInto's callers.
  Module *NewModule = NewFunc->getParent();
  NamedMDNode *NMD = NewModule->getOrInsertNamedMetadata("llvm.dbg.cu");
  // Avoid multiple insertions of the same DICompileUnit to NMD.
  SmallPtrSet<const void *, 8> Visited(llvm::from_range, NMD->operands());

  // Collect and clone all the compile units referenced from the instructions in
  // the function (e.g. as instructions' scope).
  DebugInfoFinder DIFinder;
  collectDebugInfoFromInstructions(*OldFunc, DIFinder);
  for (DICompileUnit *Unit : DIFinder.compile_units()) {
    MDNode *MappedUnit =
        MapMetadata(Unit, VMap, RF_None, TypeMapper, Materializer);
    if (Visited.insert(MappedUnit).second)
      NMD->addOperand(MappedUnit);
  }
}

/// Return a copy of the specified function and add it to that function's
/// module.  Also, any references specified in the VMap are changed to refer to
/// their mapped value instead of the original one.  If any of the arguments to
/// the function are in the VMap, the arguments are deleted from the resultant
/// function.  The VMap is updated to include mappings from all of the
/// instructions and basicblocks in the function from their old to new values.
///
Function *llvm::CloneFunction(Function *F, ValueToValueMapTy &VMap,
                              ClonedCodeInfo *CodeInfo) {
  std::vector<Type *> ArgTypes;

  // The user might be deleting arguments to the function by specifying them in
  // the VMap.  If so, we need to not add the arguments to the arg ty vector
  //
  for (const Argument &I : F->args())
    if (VMap.count(&I) == 0) // Haven't mapped the argument to anything yet?
      ArgTypes.push_back(I.getType());

  // Create a new function type...
  FunctionType *FTy =
      FunctionType::get(F->getFunctionType()->getReturnType(), ArgTypes,
                        F->getFunctionType()->isVarArg());

  // Create the new function...
  Function *NewF = Function::Create(FTy, F->getLinkage(), F->getAddressSpace(),
                                    F->getName(), F->getParent());

  // Loop over the arguments, copying the names of the mapped arguments over...
  Function::arg_iterator DestI = NewF->arg_begin();
  for (const Argument &I : F->args())
    if (VMap.count(&I) == 0) {     // Is this argument preserved?
      DestI->setName(I.getName()); // Copy the name over...
      VMap[&I] = &*DestI++;        // Add mapping to VMap
    }

  SmallVector<ReturnInst *, 8> Returns; // Ignore returns cloned.
  CloneFunctionInto(NewF, F, VMap, CloneFunctionChangeType::LocalChangesOnly,
                    Returns, "", CodeInfo);

  return NewF;
}

/// Record in \p CodeInfo that \p OrigCall is in the new function as
/// \p NewCall. \p WasIndirect is whether it was an indirect call originally.
static void recordInlinedCall(ClonedCodeInfo &CodeInfo,
                              const CallBase &OrigCall, Instruction *NewCall,
                              bool WasIndirect) {
  CodeInfo.ContainsCalls = true;
  if (WasIndirect)
    CodeInfo.OriginallyIndirectCalls.insert(NewCall);
  if (OrigCall.hasOperandBundles())
    CodeInfo.OperandBundleCallSites.push_back(NewCall);
  if (!CodeInfo.ContainsMemProfMetadata) {
    CodeInfo.ContainsMemProfMetadata =
        OrigCall.hasMetadata(LLVMContext::MD_memprof) ||
        OrigCall.hasMetadata(LLVMContext::MD_callsite);
  }
}

namespace {
/// This is a private class used to implement CloneAndPruneFunctionInto.
struct PruningFunctionCloner {
  Function *NewFunc;
  const Function *OldFunc;
  ValueToValueMapTy &VMap;
  ValueMapper &Remapper;
  const char *NameSuffix;
  ClonedCodeInfo &CodeInfo;
  bool HostFuncIsStrictFP;

  Instruction *cloneInstruction(BasicBlock::const_iterator II);

public:
  PruningFunctionCloner(Function *newFunc, const Function *oldFunc,
                        ValueToValueMapTy &valueMap, ValueMapper &remapper,
                        const char *nameSuffix, ClonedCodeInfo &codeInfo)
      : NewFunc(newFunc), OldFunc(oldFunc), VMap(valueMap), Remapper(remapper),
        NameSuffix(nameSuffix), CodeInfo(codeInfo) {
    HostFuncIsStrictFP =
        newFunc->getAttributes().hasFnAttr(Attribute::StrictFP);
  }

  /// The specified block is found to be reachable, clone it and
  /// anything that it can reach.
  void CloneBlock(const BasicBlock *BB, BasicBlock::const_iterator StartingInst,
                  std::vector<const BasicBlock *> &ToClone);
};
} // namespace

Instruction *
PruningFunctionCloner::cloneInstruction(BasicBlock::const_iterator II) {
  if (!HostFuncIsStrictFP)
    return II->clone();

  const Instruction &OldInst = *II;
  Intrinsic::ID CIID = getConstrainedIntrinsicID(OldInst);
  if (CIID == Intrinsic::not_intrinsic)
    return II->clone();

  // Instead of cloning the instruction, a call to constrained intrinsic should
  // be created. Assume the first arguments of constrained intrinsics are the
  // same as the operands of original instruction.

  // Create intrinsic call.
  LLVMContext &Ctx = NewFunc->getContext();
  SmallVector<Value *, 4> Args;
  unsigned NumOperands = OldInst.getNumOperands();
  if (isa<CallInst>(OldInst))
    --NumOperands;
  for (unsigned I = 0; I < NumOperands; ++I)
    Args.push_back(OldInst.getOperand(I));

  if (const auto *CmpI = dyn_cast<FCmpInst>(&OldInst)) {
    FCmpInst::Predicate Pred = CmpI->getPredicate();
    StringRef PredName = FCmpInst::getPredicateName(Pred);
    Args.push_back(MetadataAsValue::get(Ctx, MDString::get(Ctx, PredName)));
  }

  // The last arguments of a constrained intrinsic are metadata that represent
  // rounding mode (absent in some intrinsics) and exception behavior. The
  // inlined function uses default settings.
  if (Intrinsic::hasConstrainedFPRoundingModeOperand(CIID))
    Args.push_back(
        MetadataAsValue::get(Ctx, MDString::get(Ctx, "round.tonearest")));
  Args.push_back(
      MetadataAsValue::get(Ctx, MDString::get(Ctx, "fpexcept.ignore")));

  SmallVector<Type *> ArgTys = llvm::map_to_vector(Args, &Value::getType);
  Function *IFn = Intrinsic::getOrInsertDeclaration(NewFunc->getParent(), CIID,
                                                    OldInst.getType(), ArgTys);
  CallInst *NewCall =
      CallInst::Create(IFn, Args, OldInst.getName() + ".strict");
  if (isa<FPMathOperator>(NewCall))
    NewCall->copyFastMathFlags(&OldInst);
  return NewCall;
}

/// Return the only successor of the conditional branch or switch \p TI if its
/// condition is a constant, either directly or as mapped by \p VMap.
static BasicBlock *
getConstantSuccessor(const Instruction &TI,
                     const ValueToValueMapTy *VMap = nullptr) {
  Value *CondV;
  if (const CondBrInst *BI = dyn_cast<CondBrInst>(&TI))
    CondV = BI->getCondition();
  else if (const SwitchInst *SI = dyn_cast<SwitchInst>(&TI))
    CondV = SI->getCondition();
  else
    return nullptr;

  ConstantInt *Cond = dyn_cast<ConstantInt>(CondV);
  if (!Cond && VMap)
    Cond = dyn_cast_or_null<ConstantInt>(VMap->lookup(CondV));
  if (!Cond)
    return nullptr;

  if (const CondBrInst *BI = dyn_cast<CondBrInst>(&TI))
    return BI->getSuccessor(!Cond->getZExtValue());
  SwitchInst::ConstCaseHandle Case = *cast<SwitchInst>(TI).findCaseValue(Cond);
  return const_cast<BasicBlock *>(Case.getCaseSuccessor());
}

/// Remove the entries of the PHIs in \p BB for edges that no longer exist,
/// keeping as many entries per predecessor as there are edges from it.
static void removePrunedPHIEntries(BasicBlock &BB) {
  unsigned NumIncoming = cast<PHINode>(BB.begin())->getNumIncomingValues();
  unsigned NumPreds = pred_size(&BB);
  if (NumPreds == NumIncoming)
    return;

  assert(NumPreds < NumIncoming);
  // Count how many times each predecessor comes to this block.
  DenseMap<BasicBlock *, unsigned> PredCount;
  for (BasicBlock *Pred : predecessors(&BB))
    ++PredCount[Pred];

  DenseMap<BasicBlock *, unsigned> SeenPredCount;
  SeenPredCount.reserve(PredCount.size());
  for (PHINode &PN : BB.phis()) {
    SeenPredCount.clear();
    PN.removeIncomingValueIf(
        [&](unsigned Idx) {
          BasicBlock *IncomingBlock = PN.getIncomingBlock(Idx);
          DenseMap<BasicBlock *, unsigned>::iterator It =
              PredCount.find(IncomingBlock);
          if (It == PredCount.end())
            return true;
          unsigned &SeenCount = SeenPredCount[IncomingBlock];
          if (SeenCount < It->second) {
            SeenCount++;
            return false;
          }
          return true;
        },
        false);
  }
}

/// Replace the PHIs in \p BB, which have no incoming values left, with poison.
static void replacePHIsWithPoison(BasicBlock &BB) {
  for (PHINode &PN : make_early_inc_range(BB.phis())) {
    PN.replaceAllUsesWith(PoisonValue::get(PN.getType()));
    PN.eraseFromParent();
  }
}

/// Drop all incompatible return attributes that cannot be applied to NewFunc
/// during cloning, so as to allow instruction simplification to reason on the
/// old state of the function. Returns the original attributes to restore later.
static AttributeList dropIncompatibleRetAttrs(Function *NewFunc,
                                              const Function *OldFunc) {
  AttributeList Attrs = NewFunc->getAttributes();
  AttributeMask IncompatibleAttrs = AttributeFuncs::typeIncompatible(
      OldFunc->getReturnType(), Attrs.getRetAttrs());
  NewFunc->removeRetAttrs(IncompatibleAttrs);
  return Attrs;
}

/// The specified block is found to be reachable, clone it and
/// anything that it can reach.
void PruningFunctionCloner::CloneBlock(
    const BasicBlock *BB, BasicBlock::const_iterator StartingInst,
    std::vector<const BasicBlock *> &ToClone) {
  WeakTrackingVH &BBEntry = VMap[BB];

  // Have we already cloned this block?
  if (BBEntry)
    return;

  // Nope, clone it now.
  BasicBlock *NewBB;
  Twine NewName(BB->hasName() ? Twine(BB->getName()) + NameSuffix : "");
  BBEntry = NewBB = BasicBlock::Create(BB->getContext(), NewName, NewFunc);

  // It is only legal to clone a function if a block address within that
  // function is never referenced outside of the function.  Given that, we
  // want to map block addresses from the old function to block addresses in
  // the clone. (This is different from the generic ValueMapper
  // implementation, which generates an invalid blockaddress when
  // cloning a function.)
  //
  // Note that we don't need to fix the mapping for unreachable blocks;
  // the default mapping there is safe.
  if (BB->hasAddressTaken()) {
    Constant *OldBBAddr = BlockAddress::get(const_cast<Function *>(OldFunc),
                                            const_cast<BasicBlock *>(BB));
    VMap[OldBBAddr] = BlockAddress::get(NewFunc, NewBB);
  }

  bool hasDynamicAllocas = false, hasStaticAllocas = false;

  // Keep a cursor pointing at the last place we cloned debug-info records from.
  BasicBlock::const_iterator DbgCursor = StartingInst;
  auto CloneDbgRecordsToHere =
      [&DbgCursor](Instruction *NewInst, BasicBlock::const_iterator II) {
        // Clone debug-info records onto this instruction. Iterate through any
        // source-instructions we've cloned and then subsequently optimised
        // away, so that their debug-info doesn't go missing.
        for (; DbgCursor != II; ++DbgCursor)
          NewInst->cloneDebugInfoFrom(&*DbgCursor, std::nullopt, false);
        NewInst->cloneDebugInfoFrom(&*II);
        DbgCursor = std::next(II);
      };

  // Loop over all instructions, and copy them over, DCE'ing as we go.  This
  // loop doesn't include the terminator.
  for (BasicBlock::const_iterator II = StartingInst, IE = --BB->end(); II != IE;
       ++II) {

    // Don't clone fake_use as it may suppress many optimizations
    // due to inlining, especially SROA.
    if (auto *IntrInst = dyn_cast<IntrinsicInst>(II))
      if (IntrInst->getIntrinsicID() == Intrinsic::fake_use)
        continue;

    Instruction *NewInst = cloneInstruction(II);
    NewInst->insertInto(NewBB, NewBB->end());

    if (HostFuncIsStrictFP) {
      // All function calls in the inlined function must get 'strictfp'
      // attribute to prevent undesirable optimizations.
      if (auto *Call = dyn_cast<CallInst>(NewInst))
        Call->addFnAttr(Attribute::StrictFP);
    }

    // Eagerly remap operands to the newly cloned instruction, except for PHI
    // nodes for which we defer processing until we update the CFG.
    if (!isa<PHINode>(NewInst)) {
      Remapper.remapInstruction(*NewInst);

      // Eagerly constant fold the newly cloned instruction. If successful, add
      // a mapping to the new value. Non-constant operands may be incomplete at
      // this stage, thus instruction simplification is performed after
      // processing phi-nodes.
      if (Value *V = ConstantFoldInstruction(
              NewInst, BB->getDataLayout())) {
        if (isInstructionTriviallyDead(NewInst)) {
          VMap[&*II] = V;
          NewInst->eraseFromParent();
          continue;
        }
      }
    }

    if (II->hasName())
      NewInst->setName(II->getName() + NameSuffix);
    VMap[&*II] = NewInst; // Add instruction map to value.

    CloneDbgRecordsToHere(NewInst, II);

    CodeInfo.OrigVMap[&*II] = NewInst;
    if (auto *CB = dyn_cast<CallBase>(&*II))
      recordInlinedCall(CodeInfo, *CB, NewInst, CB->isIndirectCall());

    if (const AllocaInst *AI = dyn_cast<AllocaInst>(NewInst)) {
      if (isa<Constant>(AI->getArraySize()) && !AI->isUsedWithInAlloca())
        hasStaticAllocas = true;
      else
        hasDynamicAllocas = true;
    }
  }

  // Finally, clone over the terminator.
  const Instruction *OldTI = BB->getTerminator();
  bool TerminatorDone = false;
  if (BasicBlock *Dest = getConstantSuccessor(*OldTI, &VMap)) {
    // Constant fold to uncond branch!
    auto *NewBI = UncondBrInst::Create(Dest, NewBB);
    NewBI->setDebugLoc(OldTI->getDebugLoc());
    VMap[OldTI] = NewBI;
    ToClone.push_back(Dest);
    TerminatorDone = true;
  }

  if (!TerminatorDone) {
    Instruction *NewInst = OldTI->clone();
    if (OldTI->hasName())
      NewInst->setName(OldTI->getName() + NameSuffix);
    NewInst->insertInto(NewBB, NewBB->end());

    CloneDbgRecordsToHere(NewInst, OldTI->getIterator());

    VMap[OldTI] = NewInst; // Add instruction map to value.

    CodeInfo.OrigVMap[OldTI] = NewInst;
    if (auto *CB = dyn_cast<CallBase>(OldTI))
      recordInlinedCall(CodeInfo, *CB, NewInst, CB->isIndirectCall());

    // Recursively clone any reachable successor blocks.
    append_range(ToClone, successors(BB->getTerminator()));
  } else {
    // If we didn't create a new terminator, clone DbgVariableRecords from the
    // old terminator onto the new terminator.
    Instruction *NewInst = NewBB->getTerminator();

    CloneDbgRecordsToHere(NewInst, OldTI->getIterator());
  }

  CodeInfo.ContainsDynamicAllocas |= hasDynamicAllocas;
  CodeInfo.ContainsDynamicAllocas |=
      hasStaticAllocas && BB != &BB->getParent()->front();
}

static void foldPrunedTerminatorsAndMergeBlocks(
    Function *NewFunc, Function::iterator Begin, ClonedCodeInfo &CodeInfo,
    function_ref<void(BasicBlock *, BasicBlock *)> OnBlockMerged = nullptr) {
  // Simplify conditional branches and switches with a constant operand. We try
  // to prune these out when cloning, but if the simplification required
  // looking through PHI nodes, those are only available after forming the full
  // basic block. That may leave some here, and we still want to prune the dead
  // code as early as possible.
  for (BasicBlock &BB : make_range(Begin, NewFunc->end()))
    ConstantFoldTerminator(&BB);

  // Some blocks may have become unreachable as a result. Find and delete them.
  {
    SmallVector<bool> Reachable = computeReachableBlocks(*Begin);

    SmallVector<BasicBlock *, 16> UnreachableBlocks;
    for (BasicBlock &BB : make_range(Begin, NewFunc->end())) {
      if (!Reachable[BB.getNumber()])
        UnreachableBlocks.push_back(&BB);
    }

    if (!CodeInfo.OriginallyIndirectCalls.empty()) {
      for (BasicBlock *BB : UnreachableBlocks) {
        for (Instruction &I : *BB) {
          if (isa<CallBase>(&I))
            CodeInfo.removeOriginallyIndirectCall(&I);
        }
      }
    }

    DeleteDeadBlocks(UnreachableBlocks);
  }

  // Now that the inlined function body has been fully constructed, go through
  // and zap unconditional fall-through branches. This happens all the time when
  // specializing code: code specialization turns conditional branches into
  // uncond branches, and this code folds them.
  Function::iterator I = Begin;
  while (I != NewFunc->end()) {
    UncondBrInst *BI = dyn_cast<UncondBrInst>(I->getTerminator());
    if (!BI) {
      ++I;
      continue;
    }

    BasicBlock *Dest = BI->getSuccessor();
    if (!Dest->getSinglePredecessor() || Dest->hasAddressTaken()) {
      ++I;
      continue;
    }

    // We shouldn't be able to get single-entry PHI nodes here, as instsimplify
    // above should have zapped all of them..
    assert(!isa<PHINode>(Dest->begin()));

    // We know all single-entry PHI nodes in the inlined function have been
    // removed, so we just need to splice the blocks.
    BI->eraseFromParent();

    // Make all PHI nodes that referred to Dest now refer to I as their source.
    Dest->replaceAllUsesWith(&*I);

    // Move all the instructions in the succ to the pred.
    I->splice(I->end(), Dest);

    if (OnBlockMerged)
      OnBlockMerged(Dest, &*I);

    // Remove the dest block.
    Dest->eraseFromParent();

    // Do not increment I, iteratively merge all things this block branches to.
  }
}

/// This works like CloneAndPruneFunctionInto, except that it does not clone the
/// entire function. Instead it starts at an instruction provided by the caller
/// and copies (and prunes) only the code reachable from that instruction.
void llvm::CloneAndPruneIntoFromInst(Function *NewFunc, const Function *OldFunc,
                                     const Instruction *StartingInst,
                                     ValueToValueMapTy &VMap,
                                     bool ModuleLevelChanges,
                                     SmallVectorImpl<ReturnInst *> &Returns,
                                     const char *NameSuffix,
                                     ClonedCodeInfo &CodeInfo) {
  assert(NameSuffix && "NameSuffix cannot be null!");

  ValueMapTypeRemapper *TypeMapper = nullptr;
  ValueMaterializer *Materializer = nullptr;

#ifndef NDEBUG
  // If the cloning starts at the beginning of the function, verify that
  // the function arguments are mapped.
  if (!StartingInst)
    for (const Argument &II : OldFunc->args())
      assert(VMap.count(&II) && "No mapping from source argument specified!");
#endif

  ValueMapper Mapper(VMap,
                     ModuleLevelChanges ? RF_None : RF_NoModuleLevelChanges,
                     TypeMapper, Materializer);
  PruningFunctionCloner PFC(NewFunc, OldFunc, VMap, Mapper, NameSuffix,
                            CodeInfo);
  const BasicBlock *StartingBB;
  if (StartingInst)
    StartingBB = StartingInst->getParent();
  else {
    StartingBB = &OldFunc->getEntryBlock();
    StartingInst = &StartingBB->front();
  }

  // Clone the entry block, and anything recursively reachable from it.
  std::vector<const BasicBlock *> CloneWorklist;
  PFC.CloneBlock(StartingBB, StartingInst->getIterator(), CloneWorklist);
  while (!CloneWorklist.empty()) {
    const BasicBlock *BB = CloneWorklist.back();
    CloneWorklist.pop_back();
    PFC.CloneBlock(BB, BB->begin(), CloneWorklist);
  }

  // Loop over all of the basic blocks in the old function.  If the block was
  // reachable, we have cloned it and the old block is now in the value map:
  // insert it into the new function in the right order.  If not, ignore it.
  //
  // Defer PHI resolution until rest of function is resolved.
  SmallVector<const PHINode *, 16> PHIToResolve;
  for (const BasicBlock &BI : *OldFunc) {
    Value *V = VMap.lookup(&BI);
    BasicBlock *NewBB = cast_or_null<BasicBlock>(V);
    if (!NewBB)
      continue; // Dead block.

    // Move the new block to preserve the order in the original function.
    NewBB->moveBefore(NewFunc->end());

    // Handle PHI nodes specially, as we have to remove references to dead
    // blocks.
    for (const PHINode &PN : BI.phis()) {
      // PHI nodes may have been remapped to non-PHI nodes by the caller or
      // during the cloning process.
      if (isa<PHINode>(VMap[&PN]))
        PHIToResolve.push_back(&PN);
      else
        break;
    }

    // Finally, remap the terminator instructions, as those can't be remapped
    // until all BBs are mapped.
    Mapper.remapInstruction(*NewBB->getTerminator());
  }

  // Defer PHI resolution until rest of function is resolved, PHI resolution
  // requires the CFG to be up-to-date.
  for (unsigned phino = 0, e = PHIToResolve.size(); phino != e;) {
    const PHINode *OPN = PHIToResolve[phino];
    unsigned NumPreds = OPN->getNumIncomingValues();
    const BasicBlock *OldBB = OPN->getParent();
    BasicBlock *NewBB = cast<BasicBlock>(VMap[OldBB]);

    // Map operands for blocks that are live and remove operands for blocks
    // that are dead.
    for (; phino != PHIToResolve.size() &&
           PHIToResolve[phino]->getParent() == OldBB;
         ++phino) {
      OPN = PHIToResolve[phino];
      PHINode *PN = cast<PHINode>(VMap[OPN]);
      for (int64_t pred = NumPreds - 1; pred >= 0; --pred) {
        Value *V = VMap.lookup(PN->getIncomingBlock(pred));
        if (BasicBlock *MappedBlock = cast_or_null<BasicBlock>(V)) {
          Value *InVal = Mapper.mapValue(*PN->getIncomingValue(pred));
          assert(InVal && "Unknown input value?");
          PN->setIncomingValue(pred, InVal);
          PN->setIncomingBlock(pred, MappedBlock);
          continue;
        }
        PN->removeIncomingValue(pred, false);
      }
    }

    // The loop above has removed PHI entries for those blocks that are dead
    // and has updated others.  However, if a block is live (i.e. copied over)
    // but its terminator has been changed to not go to this block, then our
    // phi nodes will have invalid entries.  Update the PHI nodes in this
    // case.
    removePrunedPHIEntries(*NewBB);

    // If the loops above have made these phi nodes have 0 operands, replace
    // them with poison or the input value.  We must do this for correctness,
    // because 0-operand phis are not valid.
    if (cast<PHINode>(NewBB->begin())->getNumIncomingValues() == 0)
      replacePHIsWithPoison(*NewBB);
  }

  AttributeList Attrs = dropIncompatibleRetAttrs(NewFunc, OldFunc);

  // As phi-nodes have been now remapped, allow incremental simplification of
  // newly-cloned instructions.
  const DataLayout &DL = NewFunc->getDataLayout();
  for (const BasicBlock &BB : *OldFunc) {
    for (const Instruction &I : BB) {
      auto *NewI = dyn_cast_or_null<Instruction>(VMap.lookup(&I));
      if (!NewI)
        continue;

      if (Value *V = simplifyInstruction(NewI, DL)) {
        NewI->replaceAllUsesWith(V);

        if (isInstructionTriviallyDead(NewI)) {
          CodeInfo.removeOriginallyIndirectCall(NewI);
          NewI->eraseFromParent();
        } else {
          // Did not erase it? Restore the new instruction into VMap previously
          // dropped by `ValueIsRAUWd`.
          VMap[&I] = NewI;
        }
      }
    }
  }

  // Restore attributes.
  NewFunc->setAttributes(Attrs);

  // Remap debug records operands now that all values have been mapped.
  // Doing this now (late) preserves use-before-defs in debug records. If
  // we didn't do this, ValueAsMetadata(use-before-def) operands would be
  // replaced by empty metadata. This would signal later cleanup passes to
  // remove the debug records, potentially causing incorrect locations.
  Function::iterator Begin = cast<BasicBlock>(VMap[StartingBB])->getIterator();
  for (BasicBlock &BB : make_range(Begin, NewFunc->end())) {
    for (Instruction &I : BB) {
      Mapper.remapDbgRecordRange(I.getModule(), I.getDbgRecordRange());
    }
  }

  foldPrunedTerminatorsAndMergeBlocks(NewFunc, Begin, CodeInfo);

  // Make a final pass over the basic blocks from the old function to gather
  // any return instructions which survived folding. We have to do this here
  // because we can iteratively remove and merge returns above.
  for (Function::iterator I = cast<BasicBlock>(VMap[StartingBB])->getIterator(),
                          E = NewFunc->end();
       I != E; ++I)
    if (ReturnInst *RI = dyn_cast<ReturnInst>(I->getTerminator()))
      Returns.push_back(RI);
}

/// This works exactly like CloneFunctionInto,
/// except that it does some simple constant prop and DCE on the fly.  The
/// effect of this is to copy significantly less code in cases where (for
/// example) a function call with constant arguments is inlined, and those
/// constant arguments cause a significant amount of code in the callee to be
/// dead.  Since this doesn't produce an exact copy of the input, it can't be
/// used for things like CloneFunction or CloneModule.
void llvm::CloneAndPruneFunctionInto(Function *NewFunc, const Function *OldFunc,
                                     ValueToValueMapTy &VMap,
                                     bool ModuleLevelChanges,
                                     SmallVectorImpl<ReturnInst *> &Returns,
                                     const char *NameSuffix,
                                     ClonedCodeInfo &CodeInfo) {
  CloneAndPruneIntoFromInst(NewFunc, OldFunc, &OldFunc->front().front(), VMap,
                            ModuleLevelChanges, Returns, NameSuffix, CodeInfo);
}

/// Compute the blocks reachable from \p Entry, indexed by block number. \p
/// Visit is called on each reachable block before its successors are
/// enumerated, and may change the block's terminator.
static SmallVector<bool>
visitReachableBlocks(BasicBlock &Entry,
                     function_ref<void(BasicBlock &)> Visit) {
  SmallVector<bool> Reachable(Entry.getParent()->getMaxBlockNumber());
  Reachable[Entry.getNumber()] = true;

  SmallVector<BasicBlock *, 16> Worklist = {&Entry};

  while (!Worklist.empty()) {
    BasicBlock *BB = Worklist.pop_back_val();
    Visit(*BB);
    for (BasicBlock *Succ : successors(BB)) {
      if (!Reachable[Succ->getNumber()]) {
        Reachable[Succ->getNumber()] = true;
        Worklist.push_back(Succ);
      }
    }
  }

  return Reachable;
}

static void dropCalleeTypeOfDirectCall(CallBase &Call) {
  if (Call.hasMetadata(LLVMContext::MD_callee_type) && !Call.isIndirectCall())
    Call.setMetadata(LLVMContext::MD_callee_type, nullptr);
}

void llvm::moveAndPruneFunctionInto(
    Function *NewFunc, Function *OldFunc, ArrayRef<Value *> ArgValues,
    SmallVectorImpl<ReturnInst *> &Returns, ClonedCodeInfo &CodeInfo,
    function_ref<void(BasicBlock *, BasicBlock *)> OnBlockMerged) {
  assert(NewFunc != OldFunc && "cannot move a function into itself");
  assert(!NewFunc->hasFnAttribute(Attribute::StrictFP) &&
         "strictfp callers require rewriting the inlined instructions");

  const DataLayout &DL = NewFunc->getDataLayout();
  LLVMContext &Ctx = NewFunc->getContext();
  BasicBlock *OldEntry = &OldFunc->getEntryBlock();

  // The cloner classifies calls by their original callee, so record the calls
  // through a value before it is replaced.
  auto ReplaceUses = [&](Value *Old, Value *New) {
    if (Old->hasValueHandle())
      ValueHandleBase::ValueIsRAUWd(Old, New);
    if (Old->isUsedByMetadata())
      ValueAsMetadata::handleRAUW(Old, New);

    while (!Old->use_empty()) {
      Use &U = *Old->use_begin();
      CallBase *Call = dyn_cast<CallBase>(U.getUser());
      if (Call && Call->isCallee(&U))
        CodeInfo.OriginallyIndirectCalls.insert(Call);
      U.set(New);
    }
  };

  // RAUW drops metadata references to a function-local value when the
  // replacement is local to a different function, so rewrite them directly.
  SmallVector<DbgVariableRecord *, 4> DbgUsers;
  for (Argument &Arg : OldFunc->args()) {
    Value *New = ArgValues[Arg.getArgNo()];
    DbgUsers.clear();
    findDbgUsers(&Arg, DbgUsers);
    for (DbgVariableRecord *DVR : DbgUsers)
      DVR->replaceVariableLocationOp(&Arg, New, /*AllowEmpty=*/true);

    if (LocalAsMetadata *ArgMD = LocalAsMetadata::getIfExists(&Arg)) {
      if (MetadataAsValue *ArgMDV = MetadataAsValue::getIfExists(Ctx, ArgMD)) {
        ArgMDV->replaceAllUsesWith(
            MetadataAsValue::get(Ctx, ValueAsMetadata::get(New)));
      }
    }

    ReplaceUses(&Arg, New);
  }

  auto RecordCall = [&](CallBase &Call) {
    recordInlinedCall(CodeInfo, Call, &Call, Call.isIndirectCall());
    dropCalleeTypeOfDirectCall(Call);
  };

  auto VisitBlock = [&](BasicBlock &BB) {
    Instruction *OldTI = BB.getTerminator();
    for (Instruction &I : make_early_inc_range(
             make_range(BB.getFirstNonPHIIt(), OldTI->getIterator()))) {
      if (AllocaInst *AI = dyn_cast<AllocaInst>(&I)) {
        CodeInfo.ContainsDynamicAllocas |= &BB != OldEntry ||
                                           !isa<Constant>(AI->getArraySize()) ||
                                           AI->isUsedWithInAlloca();
        continue;
      }

      CallInst *Call = dyn_cast<CallInst>(&I);
      if (Call && Call->getIntrinsicID() == Intrinsic::fake_use) {
        I.eraseFromParent();
        continue;
      }

      if (Constant *C = ConstantFoldInstruction(&I, DL)) {
        if (wouldInstructionBeTriviallyDead(&I)) {
          ReplaceUses(&I, C);
          CodeInfo.removeOriginallyIndirectCall(&I);
          I.eraseFromParent();
          continue;
        }
      }

      if (Call)
        RecordCall(*Call);
    }

    if (BasicBlock *Dest = getConstantSuccessor(*OldTI)) {
      UncondBrInst *NewBI = UncondBrInst::Create(Dest, &BB);
      NewBI->setDebugLoc(OldTI->getDebugLoc());
      OldTI->eraseFromParent();
    } else if (CallBase *Call = dyn_cast<CallBase>(OldTI)) {
      RecordCall(*Call);
    }
  };

  SmallVector<bool> Live = visitReachableBlocks(*OldEntry, VisitBlock);

  for (BasicBlock &BB : make_early_inc_range(*OldFunc)) {
    if (Live[BB.getNumber()])
      NewFunc->splice(NewFunc->end(), OldFunc, BB.getIterator());
  }

  // Detach the unreached blocks left behind from the moved blocks. Kill the
  // location of debug records in the moved blocks that refer to their
  // values, like the cloner does for unmapped values.
  for (BasicBlock &BB : *OldFunc) {
    for (Instruction &I : BB) {
      CodeInfo.removeOriginallyIndirectCall(&I);
      if (I.isUsedByMetadata())
        I.replaceAllUsesWith(PoisonValue::get(I.getType()));
    }
  }

  for (BasicBlock &BB : *OldFunc)
    BB.dropAllReferences();

  Function::iterator Begin = OldEntry->getIterator();
  for (BasicBlock &BB : make_range(Begin, NewFunc->end())) {
    PHINode *PN = dyn_cast<PHINode>(BB.begin());
    if (!PN)
      continue;

    removePrunedPHIEntries(BB);
    assert(PN->getNumIncomingValues() != 0 &&
           "moved block with PHIs has no predecessors left");
  }

  for (BasicBlock &BB : make_early_inc_range(*OldFunc))
    BB.eraseFromParent();
  new UnreachableInst(Ctx, BasicBlock::Create(Ctx, "", OldFunc));

  AttributeList Attrs = dropIncompatibleRetAttrs(NewFunc, OldFunc);

  for (BasicBlock &BB : make_range(Begin, NewFunc->end())) {
    for (Instruction &I : make_early_inc_range(BB)) {
      if (Value *V = simplifyInstruction(&I, DL)) {
        I.replaceAllUsesWith(V);
        if (isInstructionTriviallyDead(&I)) {
          CodeInfo.removeOriginallyIndirectCall(&I);
          I.eraseFromParent();
        }
      }
    }
  }

  NewFunc->setAttributes(Attrs);

  foldPrunedTerminatorsAndMergeBlocks(NewFunc, Begin, CodeInfo, OnBlockMerged);

  for (BasicBlock &BB : make_range(Begin, NewFunc->end()))
    if (ReturnInst *RI = dyn_cast<ReturnInst>(BB.getTerminator()))
      Returns.push_back(RI);
}

/// Remaps instructions in \p Blocks using the mapping in \p VMap.
void llvm::remapInstructionsInBlocks(ArrayRef<BasicBlock *> Blocks,
                                     ValueToValueMapTy &VMap,
                                     AssumptionCache *AC) {
  // Rewrite the code to refer to itself.
  ValueMapper Mapper(VMap, RF_NoModuleLevelChanges | RF_IgnoreMissingLocals);
  for (BasicBlock *BB : Blocks) {
    for (Instruction &Inst : *BB) {
      Mapper.remapDbgRecordRange(Inst.getModule(), Inst.getDbgRecordRange());
      Mapper.remapInstruction(Inst);
      // Register after remapping, so that the cache sees the new operands.
      if (AC)
        if (auto *Assume = dyn_cast<AssumeInst>(&Inst))
          AC->registerAssumption(Assume);
    }
  }
}

/// Clones a loop \p OrigLoop.  Returns the loop and the blocks in \p
/// Blocks.
///
/// Updates LoopInfo and DominatorTree assuming the loop is dominated by block
/// \p LoopDomBB.  Insert the new blocks before block specified in \p Before.
/// The client needs to further update the CFG and DominatorTree after calling
/// this function, to ensure the IR remains valid.
Loop *llvm::cloneLoopWithPreheader(BasicBlock *Before, BasicBlock *LoopDomBB,
                                   Loop *OrigLoop, ValueToValueMapTy &VMap,
                                   const Twine &NameSuffix, LoopInfo *LI,
                                   DominatorTree *DT,
                                   SmallVectorImpl<BasicBlock *> &Blocks) {
  Function *F = OrigLoop->getHeader()->getParent();
  Loop *ParentLoop = OrigLoop->getParentLoop();
  DenseMap<Loop *, Loop *> LMap;

  Loop *NewLoop = LI->AllocateLoop();
  LMap[OrigLoop] = NewLoop;
  if (ParentLoop)
    ParentLoop->addChildLoop(NewLoop);
  else
    LI->addTopLevelLoop(NewLoop);

  BasicBlock *OrigPH = OrigLoop->getLoopPreheader();
  assert(OrigPH && "No preheader");
  BasicBlock *NewPH = CloneBasicBlock(OrigPH, VMap, NameSuffix, F);
  // To rename the loop PHIs.
  VMap[OrigPH] = NewPH;
  Blocks.push_back(NewPH);

  // Update LoopInfo.
  if (ParentLoop)
    ParentLoop->addBasicBlockToLoop(NewPH, *LI);

  // Update DominatorTree.
  DT->addNewBlock(NewPH, LoopDomBB);

  for (Loop *CurLoop : OrigLoop->getLoopsInPreorder()) {
    Loop *&NewLoop = LMap[CurLoop];
    if (!NewLoop) {
      NewLoop = LI->AllocateLoop();

      // Establish the parent/child relationship.
      Loop *OrigParent = CurLoop->getParentLoop();
      assert(OrigParent && "Could not find the original parent loop");
      Loop *NewParentLoop = LMap[OrigParent];
      assert(NewParentLoop && "Could not find the new parent loop");

      NewParentLoop->addChildLoop(NewLoop);
    }
  }

  for (BasicBlock *BB : OrigLoop->getBlocks()) {
    Loop *CurLoop = LI->getLoopFor(BB);
    Loop *&NewLoop = LMap[CurLoop];
    assert(NewLoop && "Expecting new loop to be allocated");

    BasicBlock *NewBB = CloneBasicBlock(BB, VMap, NameSuffix, F);
    VMap[BB] = NewBB;

    // Update LoopInfo.
    NewLoop->addBasicBlockToLoop(NewBB, *LI);

    // Add DominatorTree node. After seeing all blocks, update to correct
    // IDom.
    DT->addNewBlock(NewBB, NewPH);

    Blocks.push_back(NewBB);
  }

  for (BasicBlock *BB : OrigLoop->getBlocks()) {
    // Update loop headers.
    Loop *CurLoop = LI->getLoopFor(BB);
    if (BB == CurLoop->getHeader())
      LMap[CurLoop]->moveToHeader(cast<BasicBlock>(VMap[BB]));

    // Update DominatorTree.
    BasicBlock *IDomBB = DT->getNode(BB)->getIDom()->getBlock();
    DT->changeImmediateDominator(cast<BasicBlock>(VMap[BB]),
                                 cast<BasicBlock>(VMap[IDomBB]));
  }

  // Move them physically from the end of the block list.
  F->splice(Before->getIterator(), F, NewPH->getIterator());
  F->splice(Before->getIterator(), F, NewLoop->getHeader()->getIterator(),
            F->end());

  return NewLoop;
}

/// Duplicate non-Phi instructions from the beginning of block up to
/// StopAt instruction into a split block between BB and its predecessor.
BasicBlock *llvm::DuplicateInstructionsInSplitBetween(
    BasicBlock *BB, BasicBlock *PredBB, Instruction *StopAt,
    ValueToValueMapTy &ValueMapping, DomTreeUpdater &DTU) {

  assert(count(successors(PredBB), BB) == 1 &&
         "There must be a single edge between PredBB and BB!");
  // We are going to have to map operands from the original BB block to the new
  // copy of the block 'NewBB'.  If there are PHI nodes in BB, evaluate them to
  // account for entry from PredBB.
  BasicBlock::iterator BI = BB->begin();
  for (; PHINode *PN = dyn_cast<PHINode>(BI); ++BI)
    ValueMapping[PN] = PN->getIncomingValueForBlock(PredBB);

  BasicBlock *NewBB = SplitEdge(PredBB, BB);
  NewBB->setName(PredBB->getName() + ".split");
  Instruction *NewTerm = NewBB->getTerminator();

  // FIXME: SplitEdge does not yet take a DTU, so we include the split edge
  //        in the update set here.
  DTU.applyUpdates({{DominatorTree::Delete, PredBB, BB},
                    {DominatorTree::Insert, PredBB, NewBB},
                    {DominatorTree::Insert, NewBB, BB}});

  // Clone the non-phi instructions of BB into NewBB, keeping track of the
  // mapping and using it to remap operands in the cloned instructions.
  // Stop once we see the terminator too. This covers the case where BB's
  // terminator gets replaced and StopAt == BB's terminator.
  for (; StopAt != &*BI && BB->getTerminator() != &*BI; ++BI) {
    Instruction *New = BI->clone();
    New->setName(BI->getName());
    New->insertBefore(NewTerm->getIterator());
    New->cloneDebugInfoFrom(&*BI);
    ValueMapping[&*BI] = New;

    // Remap operands to patch up intra-block references.
    for (unsigned i = 0, e = New->getNumOperands(); i != e; ++i)
      if (Instruction *Inst = dyn_cast<Instruction>(New->getOperand(i))) {
        auto I = ValueMapping.find(Inst);
        if (I != ValueMapping.end())
          New->setOperand(i, I->second);
      }

    // Remap debug variable operands.
    remapDebugVariable(ValueMapping, New);
  }

  return NewBB;
}

/// Create a clone of the scope \p SNANode in \p Domain, whose name is that of
/// the original scope extended with \p Ext.
static MDNode *createClonedScope(AliasScopeNode SNANode, MDNode *Domain,
                                 StringRef Ext, MDBuilder &MDB) {
  std::string Name;
  auto ScopeName = SNANode.getName();
  if (!ScopeName.empty())
    Name = (Twine(ScopeName) + ":" + Ext).str();
  else
    Name = std::string(Ext);
  return MDB.createAnonymousAliasScope(Domain, Name);
}

void llvm::cloneNoAliasScopes(ArrayRef<MDNode *> NoAliasDeclScopes,
                              DenseMap<MDNode *, MDNode *> &ClonedScopes,
                              DenseMap<const MDNode *, MDNode *> &ClonedDomains,
                              StringRef Ext, LLVMContext &Context) {
  MDBuilder MDB(Context);

  for (MDNode *ScopeList : NoAliasDeclScopes) {
    for (const MDOperand &MDOp : ScopeList->operands()) {
      if (MDNode *MD = dyn_cast<MDNode>(MDOp)) {
        AliasScopeNode SNANode(MD);

        // A cloned scope has to go into a clone of its domain if that domain
        // has disjoint scopes, otherwise the duplicated operations would become
        // implicitly noalias with the original accesses (that are still using
        // the original scope). We take care to duplicate all scopes of the
        // domain in cloned code, see adaptNoAliasScope.
        const MDNode *Domain = SNANode.getDomain();
        MDNode *NewDomain = const_cast<MDNode *>(Domain);
        if (AliasScopeDomainNode(Domain).hasDisjointScopes()) {
          MDNode *&ClonedDomain = ClonedDomains[Domain];
          if (!ClonedDomain)
            ClonedDomain = MDB.createAnonymousAliasScopeDomain(
                AliasScopeDomainNode(Domain).getDescription(),
                /*DisjointScopes=*/true);
          NewDomain = ClonedDomain;
        }

        ClonedScopes.insert(std::make_pair(
            MD, createClonedScope(SNANode, NewDomain, Ext, MDB)));
      }
    }
  }
}

void llvm::adaptNoAliasScopes(
    Instruction *I, DenseMap<MDNode *, MDNode *> &ClonedScopes,
    const DenseMap<const MDNode *, MDNode *> &ClonedDomains, StringRef Ext,
    LLVMContext &Context) {
  MDBuilder MDB(Context);

  auto CloneScopeList = [&](const MDNode *ScopeList) -> MDNode * {
    bool NeedsReplacement = false;
    SmallVector<Metadata *, 8> NewScopeList;
    for (const MDOperand &MDOp : ScopeList->operands()) {
      if (MDNode *MD = dyn_cast<MDNode>(MDOp)) {
        MDNode *NewMD = ClonedScopes.lookup(MD);
        // Scopes must follow their domain if that domain is cloned, even if
        // there isn't an llvm.experimental.noalias.scope.decl for them.
        if (!NewMD && !ClonedDomains.empty()) {
          AliasScopeNode SNANode(MD);
          if (MDNode *NewDomain = ClonedDomains.lookup(SNANode.getDomain())) {
            NewMD = createClonedScope(SNANode, NewDomain, Ext, MDB);
            ClonedScopes[MD] = NewMD;
          }
        }
        if (NewMD) {
          NewScopeList.push_back(NewMD);
          NeedsReplacement = true;
          continue;
        }
        NewScopeList.push_back(MD);
      }
    }
    if (NeedsReplacement)
      return MDNode::get(Context, NewScopeList);
    return nullptr;
  };

  if (auto *Decl = dyn_cast<NoAliasScopeDeclInst>(I))
    if (MDNode *NewScopeList = CloneScopeList(Decl->getScopeList()))
      Decl->setScopeList(NewScopeList);

  auto replaceWhenNeeded = [&](unsigned MD_ID) {
    if (const MDNode *CSNoAlias = I->getMetadata(MD_ID))
      if (MDNode *NewScopeList = CloneScopeList(CSNoAlias))
        I->setMetadata(MD_ID, NewScopeList);
  };
  replaceWhenNeeded(LLVMContext::MD_noalias);
  replaceWhenNeeded(LLVMContext::MD_alias_scope);
}

void llvm::cloneAndAdaptNoAliasScopes(ArrayRef<MDNode *> NoAliasDeclScopes,
                                      ArrayRef<BasicBlock *> NewBlocks,
                                      LLVMContext &Context, StringRef Ext) {
  if (NoAliasDeclScopes.empty())
    return;

  DenseMap<MDNode *, MDNode *> ClonedScopes;
  DenseMap<const MDNode *, MDNode *> ClonedDomains;
  LLVM_DEBUG(dbgs() << "cloneAndAdaptNoAliasScopes: cloning "
                    << NoAliasDeclScopes.size() << " node(s)\n");

  cloneNoAliasScopes(NoAliasDeclScopes, ClonedScopes, ClonedDomains, Ext,
                     Context);
  // Identify instructions using metadata that needs adaptation
  for (BasicBlock *NewBlock : NewBlocks)
    for (Instruction &I : *NewBlock)
      adaptNoAliasScopes(&I, ClonedScopes, ClonedDomains, Ext, Context);
}

void llvm::cloneAndAdaptNoAliasScopes(ArrayRef<MDNode *> NoAliasDeclScopes,
                                      Instruction *IStart, Instruction *IEnd,
                                      LLVMContext &Context, StringRef Ext) {
  if (NoAliasDeclScopes.empty())
    return;

  DenseMap<MDNode *, MDNode *> ClonedScopes;
  DenseMap<const MDNode *, MDNode *> ClonedDomains;
  LLVM_DEBUG(dbgs() << "cloneAndAdaptNoAliasScopes: cloning "
                    << NoAliasDeclScopes.size() << " node(s)\n");

  cloneNoAliasScopes(NoAliasDeclScopes, ClonedScopes, ClonedDomains, Ext,
                     Context);
  // Identify instructions using metadata that needs adaptation
  assert(IStart->getParent() == IEnd->getParent() && "different basic block ?");
  auto ItStart = IStart->getIterator();
  auto ItEnd = IEnd->getIterator();
  ++ItEnd; // IEnd is included, increment ItEnd to get the end of the range
  for (auto &I : llvm::make_range(ItStart, ItEnd))
    adaptNoAliasScopes(&I, ClonedScopes, ClonedDomains, Ext, Context);
}

void llvm::identifyNoAliasScopesToClone(
    ArrayRef<BasicBlock *> BBs, SmallVectorImpl<MDNode *> &NoAliasDeclScopes) {
  for (BasicBlock *BB : BBs)
    for (Instruction &I : *BB)
      if (auto *Decl = dyn_cast<NoAliasScopeDeclInst>(&I))
        NoAliasDeclScopes.push_back(Decl->getScopeList());
}

void llvm::identifyNoAliasScopesToClone(
    BasicBlock::iterator Start, BasicBlock::iterator End,
    SmallVectorImpl<MDNode *> &NoAliasDeclScopes) {
  for (Instruction &I : make_range(Start, End))
    if (auto *Decl = dyn_cast<NoAliasScopeDeclInst>(&I))
      NoAliasDeclScopes.push_back(Decl->getScopeList());
}
