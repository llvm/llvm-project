//===-- AMDGPUMemoryUtils.cpp - -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUMemoryUtils.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/MemorySSA.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsAMDGPU.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/MemoryModelRelaxationAnnotations.h"
#include "llvm/IR/ReplaceConstant.h"
#include "llvm/Support/AMDGPUAddrSpace.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/KnownBits.h"

#define DEBUG_TYPE "amdgpu-memory-utils"

using namespace llvm;

namespace llvm::AMDGPU {

Align getAlign(const DataLayout &DL, const GlobalVariable *GV) {
  return DL.getValueOrABITypeAlignment(GV->getPointerAlignment(DL),
                                       GV->getValueType());
}

unsigned getSyntheticApertureNumber(unsigned AS) {
  switch (AS) {
  case AMDGPUAS::BARRIER:
    return SyntheticAperture::BARRIER;
  case AMDGPUAS::VGPR:
    return SyntheticAperture::VGPR;
  default:
    return SyntheticAperture::None;
  }
}

void copyMetadataForWidenedLoad(LoadInst &Dest, const LoadInst &Source) {
  SmallVector<std::pair<unsigned, MDNode *>, 8> MD;
  Source.getAllMetadata(MD);
  for (const auto &[ID, N] : MD) {
    switch (ID) {
    case LLVMContext::MD_dbg:
    case LLVMContext::MD_invariant_load:
    case LLVMContext::MD_nontemporal:
      Dest.setMetadata(ID, N);
      break;
    default:
      break;
    }
  }
}

MachineMemOperand *getVGPRDwordMemOperand(MachineFunction &MF,
                                          MachineMemOperand::Flags Flags) {
  return MF.getMachineMemOperand(MachinePointerInfo(AMDGPUAS::VGPR), Flags,
                                 LLT::scalar(32), Align(4));
}

VGPRAccessKind getVGPRAccessKind(uint64_t Bits, Align Alignment) {
  if ((Bits == 8 || Bits == 16) && Alignment >= Align(Bits / 8))
    return VGPRAccessKind::SubDword;
  if (Bits % 8 != 0)
    return VGPRAccessKind::NotWholeBytes;
  if (Bits % 32 == 0 && Alignment >= Align(4))
    return VGPRAccessKind::WholeDwords;
  return VGPRAccessKind::Split;
}

unsigned getVGPRSplitPartSize(unsigned Bits, Align Alignment) {
  if (Alignment >= Align(4) && Bits > 32)
    return alignDown(Bits - 1, 32);
  if (Alignment >= Align(2) && Bits > 16)
    return 16;
  return 8;
}

std::optional<unsigned> getVGPRDwordByteOffset(const MachineMemOperand &MMO,
                                               KnownBits LowAddressBits) {
  if (MMO.getBaseAlign() >= Align(4))
    return MMO.getOffset() & 3;
  const unsigned AlignBits = std::min(Log2(MMO.getAlign()), 2u);
  LowAddressBits.Zero.setLowBits(AlignBits);
  LowAddressBits.One.clearLowBits(AlignBits);
  if (!LowAddressBits.isConstant())
    return std::nullopt;
  return LowAddressBits.getConstant().getZExtValue();
}

// Returns the target extension type of a global variable,
// which can only be a TargetExtType, an array or single-element struct of it,
// or their nesting combination.
// TODO: allow struct of multiple TargetExtType elements of the same type.
// TODO: Disallow other uses of target("amdgcn.named.barrier") including:
// - Structs containing barriers in different scope/rank
// - Structs containing a mixture of barriers and other data.
// - Globals in other address spaces.
// - Allocas.
static TargetExtType *getTargetExtType(const GlobalVariable &GV) {
  Type *Ty = GV.getValueType();
  while (true) {
    if (auto *TTy = dyn_cast<TargetExtType>(Ty))
      return TTy;
    if (auto *STy = dyn_cast<StructType>(Ty)) {
      if (STy->getNumElements() != 1)
        return nullptr;
      Ty = STy->getElementType(0);
      continue;
    }
    if (auto *ATy = dyn_cast<ArrayType>(Ty)) {
      Ty = ATy->getElementType();
      continue;
    }
    return nullptr;
  }
}

TargetExtType *isNamedBarrier(const GlobalVariable &GV) {
  if (GV.getAddressSpace() != AMDGPUAS::BARRIER)
    return nullptr;
  if (TargetExtType *Ty = getTargetExtType(GV))
    return Ty->getName() == "amdgcn.named.barrier" ? Ty : nullptr;
  return nullptr;
}

unsigned getNumNamedBarriersDeclared(const DataLayout &DL,
                                     const GlobalVariable &GV) {
  assert(isNamedBarrier(GV));
  unsigned GVSize = GV.getGlobalSize(DL);
  assert(GVSize && (GVSize % NamedBarrierTypeSizeInBytes == 0));
  return GVSize / NamedBarrierTypeSizeInBytes;
}

bool isDynamicLDS(const GlobalVariable &GV) {
  // external zero size addrspace(3) without initializer is dynlds.
  const Module *M = GV.getParent();
  const DataLayout &DL = M->getDataLayout();
  if (GV.getType()->getPointerAddressSpace() != AMDGPUAS::LOCAL_ADDRESS)
    return false;
  return GV.getGlobalSize(DL) == 0;
}

bool isLDSVariableToLower(const GlobalVariable &GV) {
  if (GV.getType()->getPointerAddressSpace() != AMDGPUAS::LOCAL_ADDRESS) {
    return false;
  }
  if (isDynamicLDS(GV)) {
    return true;
  }
  if (GV.isConstant()) {
    // A constant undef variable can't be written to, and any load is
    // undef, so it should be eliminated by the optimizer. It could be
    // dropped by the back end if not. This pass skips over it.
    return false;
  }
  if (GV.hasInitializer() && !isa<UndefValue>(GV.getInitializer())) {
    // Initializers are unimplemented for LDS address space.
    // Leave such variables in place for consistent error reporting.
    return false;
  }
  return true;
}

bool eliminateGVConstantExprUsesFromAllInstructions(
    Module &M, function_ref<bool(const GlobalVariable &)> Filter) {
  SmallVector<Constant *> Worklist;
  for (auto &GV : M.globals())
    if (Filter(GV))
      Worklist.push_back(&GV);
  return convertUsersOfConstantsToInstructions(Worklist);
}

void getUsesOfGVByFunction(const CallGraph &CG, Module &M,
                           function_ref<bool(const GlobalVariable &)> Filter,
                           FunctionVariableMap &Kernels,
                           FunctionVariableMap &Functions) {
  // Get uses from the current function, excluding uses by called Functions
  // Two output variables to avoid walking the globals list twice
  for (auto &GV : M.globals()) {
    if (!Filter(GV))
      continue;
    for (User *V : GV.users()) {
      if (auto *I = dyn_cast<Instruction>(V)) {
        Function *F = I->getFunction();
        if (isKernel(*F))
          Kernels[F].insert(&GV);
        else
          Functions[F].insert(&GV);
      }
    }
  }
}

GVUsesInfoTy
getTransitiveUsesOfGV(const CallGraph &CG, Module &M,
                      function_ref<bool(const GlobalVariable &)> Filter) {

  FunctionVariableMap DirectMapKernel;
  FunctionVariableMap DirectMapFunction;
  getUsesOfGVByFunction(CG, M, Filter, DirectMapKernel, DirectMapFunction);

  // Collect functions whose address has escaped
  DenseSet<Function *> AddressTakenFuncs;
  for (Function &F : M.functions()) {
    if (!isKernel(F))
      if (F.hasAddressTaken(nullptr,
                            /* IgnoreCallbackUses */ false,
                            /* IgnoreAssumeLikeCalls */ false,
                            /* IgnoreLLVMUsed */ true,
                            /* IgnoreArcAttachedCall */ false)) {
        AddressTakenFuncs.insert(&F);
      }
  }

  // Collect variables that are used by functions whose address has escaped
  DenseSet<GlobalVariable *> VariablesReachableThroughFunctionPointer;
  for (Function *F : AddressTakenFuncs) {
    set_union(VariablesReachableThroughFunctionPointer, DirectMapFunction[F]);
  }

  auto FunctionMakesUnknownCall = [&](const Function *F) -> bool {
    assert(!F->isDeclaration());
    for (const CallGraphNode::CallRecord &R : *CG[F]) {
      if (!R.second->getFunction())
        return true;
    }
    return false;
  };

  // Work out which variables are reachable through function calls
  FunctionVariableMap TransitiveMapFunction = DirectMapFunction;

  // If the function makes any unknown call, assume the worst case that it can
  // access all variables accessed by functions whose address escaped
  for (Function &F : M.functions()) {
    if (!F.isDeclaration() && FunctionMakesUnknownCall(&F)) {
      if (!isKernel(F)) {
        set_union(TransitiveMapFunction[&F],
                  VariablesReachableThroughFunctionPointer);
      }
    }
  }

  // Direct implementation of collecting all variables reachable from each
  // function
  for (Function &Func : M.functions()) {
    if (Func.isDeclaration() || isKernel(Func))
      continue;

    DenseSet<Function *> seen; // catches cycles
    SmallVector<Function *, 4> wip = {&Func};

    while (!wip.empty()) {
      Function *F = wip.pop_back_val();

      // Can accelerate this by referring to transitive map for functions that
      // have already been computed, with more care than this
      set_union(TransitiveMapFunction[&Func], DirectMapFunction[F]);

      for (const CallGraphNode::CallRecord &R : *CG[F]) {
        Function *Ith = R.second->getFunction();
        if (Ith) {
          if (!seen.contains(Ith)) {
            seen.insert(Ith);
            wip.push_back(Ith);
          }
        }
      }
    }
  }

  // Collect variables that are transitively used by functions whose address has
  // escaped
  for (Function *F : AddressTakenFuncs) {
    set_union(VariablesReachableThroughFunctionPointer,
              TransitiveMapFunction[F]);
  }

  // DirectMapKernel lists which variables are used by the kernel
  // find the variables which are used through a function call
  FunctionVariableMap IndirectMapKernel;

  for (Function &Func : M.functions()) {
    if (Func.isDeclaration() || !isKernel(Func))
      continue;

    for (const CallGraphNode::CallRecord &R : *CG[&Func]) {
      Function *Ith = R.second->getFunction();
      if (Ith) {
        set_union(IndirectMapKernel[&Func], TransitiveMapFunction[Ith]);
      }
    }

    // Check if the kernel encounters unknows calls, wheher directly or
    // indirectly.
    bool SeesUnknownCalls = [&]() {
      SmallVector<Function *> WorkList = {CG[&Func]->getFunction()};
      SmallPtrSet<Function *, 8> Visited;

      while (!WorkList.empty()) {
        Function *F = WorkList.pop_back_val();

        for (const CallGraphNode::CallRecord &CallRecord : *CG[F]) {
          if (!CallRecord.second)
            continue;

          Function *Callee = CallRecord.second->getFunction();
          if (!Callee)
            return true;

          if (Visited.insert(Callee).second)
            WorkList.push_back(Callee);
        }
      }
      return false;
    }();

    if (SeesUnknownCalls) {
      set_union(IndirectMapKernel[&Func],
                VariablesReachableThroughFunctionPointer);
    }
  }

  return {std::move(DirectMapKernel), std::move(IndirectMapKernel)};
}

GVUsesInfoTy getTransitiveUsesOfLDSForLowering(const CallGraph &CG, Module &M) {
  GVUsesInfoTy UsesInfo = getTransitiveUsesOfGV(CG, M, isLDSVariableToLower);
  // Verify that we fall into one of 2 cases:
  //    - All variables are either absolute
  //      or direct mapped dynamic LDS that is not lowered.
  //    - No variables are absolute.
  // Named-barriers which are absolute symbols are removed
  // from the maps.
  std::optional<bool> HasAbsoluteGVs;
  for (auto &Map : {UsesInfo.DirectAccess, UsesInfo.IndirectAccess}) {
    for (auto &[Fn, GVs] : Map) {
      for (auto *GV : GVs) {
        bool IsAbsolute = GV->isAbsoluteSymbolRef();
        bool IsDirectMapDynLDSGV =
            AMDGPU::isDynamicLDS(*GV) && UsesInfo.DirectAccess.contains(Fn);
        if (IsDirectMapDynLDSGV)
          continue;

        if (HasAbsoluteGVs.has_value()) {
          if (*HasAbsoluteGVs != IsAbsolute) {
            reportFatalUsageError(
                "module cannot mix absolute and non-absolute LDS GVs");
          }
        } else
          HasAbsoluteGVs = IsAbsolute;
      }
    }
  }

  // If we only had absolute GVs, we have nothing to do, return an empty
  // result.
  if (HasAbsoluteGVs && *HasAbsoluteGVs)
    return GVUsesInfoTy();

  return UsesInfo;
}

void removeFnAttrFromReachable(CallGraph &CG, Function *KernelRoot,
                               ArrayRef<StringRef> FnAttrs) {
  for (StringRef Attr : FnAttrs)
    KernelRoot->removeFnAttr(Attr);

  SmallVector<Function *> WorkList = {CG[KernelRoot]->getFunction()};
  SmallPtrSet<Function *, 8> Visited;
  bool SeenUnknownCall = false;

  while (!WorkList.empty()) {
    Function *F = WorkList.pop_back_val();

    for (auto &CallRecord : *CG[F]) {
      if (!CallRecord.second)
        continue;

      Function *Callee = CallRecord.second->getFunction();
      if (!Callee) {
        if (!SeenUnknownCall) {
          SeenUnknownCall = true;

          // If we see any indirect calls, assume nothing about potential
          // targets.
          // TODO: This could be refined to possible LDS global users.
          for (auto &ExternalCallRecord : *CG.getExternalCallingNode()) {
            Function *PotentialCallee =
                ExternalCallRecord.second->getFunction();
            assert(PotentialCallee);
            if (!isKernel(*PotentialCallee)) {
              for (StringRef Attr : FnAttrs)
                PotentialCallee->removeFnAttr(Attr);
              if (Visited.insert(PotentialCallee).second)
                WorkList.push_back(PotentialCallee);
            }
          }
        }
      } else {
        for (StringRef Attr : FnAttrs)
          Callee->removeFnAttr(Attr);
        if (Visited.insert(Callee).second)
          WorkList.push_back(Callee);
      }
    }
  }
}

bool isReallyAClobber(const Value *Ptr, MemoryDef *Def, AAResults *AA) {
  Instruction *DefInst = Def->getMemoryInst();

  if (const IntrinsicInst *II = dyn_cast<IntrinsicInst>(DefInst)) {
    switch (II->getIntrinsicID()) {
    case Intrinsic::amdgcn_s_barrier:
    case Intrinsic::amdgcn_s_cluster_barrier:
    case Intrinsic::amdgcn_s_barrier_signal:
    case Intrinsic::amdgcn_s_barrier_signal_var:
    case Intrinsic::amdgcn_s_barrier_signal_isfirst:
    case Intrinsic::amdgcn_s_barrier_init:
    case Intrinsic::amdgcn_s_barrier_join:
    case Intrinsic::amdgcn_s_barrier_wait:
    case Intrinsic::amdgcn_s_barrier_leave:
    case Intrinsic::amdgcn_s_get_barrier_state:
    case Intrinsic::amdgcn_s_wakeup_barrier:
    case Intrinsic::amdgcn_wave_barrier:
    case Intrinsic::amdgcn_sched_barrier:
    case Intrinsic::amdgcn_sched_group_barrier:
    case Intrinsic::amdgcn_iglp_opt:
      return false;
    case Intrinsic::amdgcn_tensor_load_to_lds:
      // Reads global memory through its descriptor and writes only LDS.
      if (AMDGPU::isExtendedGlobalAddrSpace(
              Ptr->getType()->getPointerAddressSpace()))
        return false;
      break;
    case Intrinsic::amdgcn_tensor_store_from_lds:
      // Reads LDS and writes only global memory through its descriptor.
      if (Ptr->getType()->getPointerAddressSpace() == AMDGPUAS::LOCAL_ADDRESS)
        return false;
      break;
    default:
      break;
    }
  }

  // Ignore non-acquire fences/atomics not aliasing with the original load; MSSA
  // counts any atomic or fence as a universal MemoryDef.
  // Acquire (or stronger) fences/atomics act as clobbers because they can bring
  // in effects from other threads.
  const auto MayAlias = [AA, Ptr](auto I) -> bool {
    return !AA->isNoAlias(I->getPointerOperand(), Ptr);
  };

  // TODO Not respecting acquire operations is unsound and leads to
  // miscompilations. This needs to be removed once sufficient performance
  // optimizations are in place to recover the cost of respecting them.
  bool RespectAcquireClobbers = false;

  if (const auto *F = dyn_cast<FenceInst>(DefInst)) {
    if (!RespectAcquireClobbers || !isAcquireOrStronger(F->getOrdering()))
      return false;
    SIAtomicAddrSpace AccessedAS =
        toSIAtomicAddrSpace(Ptr->getType()->getPointerAddressSpace());
    return (AccessedAS & getSynchronizeAddrSpace(*F)) !=
           SIAtomicAddrSpace::NONE;
  }

  if (const auto *I = dyn_cast<AtomicRMWInst>(DefInst))
    return (RespectAcquireClobbers && isAcquireOrStronger(I->getOrdering())) ||
           MayAlias(I);

  if (const auto *I = dyn_cast<AtomicCmpXchgInst>(DefInst))
    return (RespectAcquireClobbers &&
            isAcquireOrStronger(I->getMergedOrdering())) ||
           MayAlias(I);

  // TODO This is pessimistic for one-as load-acquires from a different AS.
  if (const auto *I = dyn_cast<LoadInst>(DefInst))
    return isAcquireOrStronger(I->getOrdering());

  // (Atomic) stores that don't alias do not clobber.
  if (const auto *I = dyn_cast<StoreInst>(DefInst))
    return MayAlias(I);

  return true;
}

bool isClobberedInFunction(const LoadInst *Load, MemorySSA *MSSA,
                           AAResults *AA) {
  MemorySSAWalker *Walker = MSSA->getWalker();
  MemoryLocation Loc(MemoryLocation::get(Load));
  MemoryUseOrDef *Use = MSSA->getMemoryAccess(Load);
  SmallVector<MemoryAccess *> WorkList{
      Walker->getClobberingMemoryAccess(Use->getDefiningAccess(), Loc)};
  SmallPtrSet<MemoryAccess *, 8> Visited;

  LLVM_DEBUG(dbgs() << "Checking clobbering of: " << *Load << '\n');

  // Start with a nearest dominating clobbering access, it will be either
  // live on entry (nothing to do, load is not clobbered), MemoryDef, or
  // MemoryPhi if several MemoryDefs can define this memory state. In that
  // case add all Defs to WorkList and continue going up and checking all
  // the definitions of this memory location until the root. When all the
  // defs are exhausted and came to the entry state we have no clobber.
  // Along the scan ignore barriers which are considered clobbers by the
  // MemorySSA, but not really writing anything into the memory.
  while (!WorkList.empty()) {
    MemoryAccess *MA = WorkList.pop_back_val();
    if (!Visited.insert(MA).second)
      continue;

    if (MSSA->isLiveOnEntryDef(MA))
      continue;

    if (MemoryDef *Def = dyn_cast<MemoryDef>(MA)) {
      LLVM_DEBUG(dbgs() << "  Def: " << *Def->getMemoryInst() << '\n');

      if (isReallyAClobber(Load->getPointerOperand(), Def, AA)) {
        LLVM_DEBUG(dbgs() << "      -> load is clobbered\n");
        return true;
      }

      WorkList.push_back(
          Walker->getClobberingMemoryAccess(Def->getDefiningAccess(), Loc));
      continue;
    }

    const MemoryPhi *Phi = cast<MemoryPhi>(MA);
    for (const auto &Use : Phi->incoming_values())
      WorkList.push_back(
          Walker->getClobberingMemoryAccess(cast<MemoryAccess>(&Use), Loc));
  }

  LLVM_DEBUG(dbgs() << "      -> no clobber\n");
  return false;
}

static constexpr SIAtomicAddrSpace LLVMToSIAtomicAddrSpaceMapping[] = {
    SIAtomicAddrSpace::FLAT,    //< AMDGPUAS::FLAT_ADDRESS
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::GLOBAL_ADDRESS
    SIAtomicAddrSpace::GDS,     //< AMDGPUAS::REGION_ADDRESS
    SIAtomicAddrSpace::LDS,     //< AMDGPUAS::LOCAL_ADDRESS
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::CONSTANT_ADDRESS
    SIAtomicAddrSpace::SCRATCH, //< AMDGPUAS::PRIVATE_ADDRESS
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::CONSTANT_ADDRESS_32BIT
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::BUFFER_FAT_POINTER
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::BUFFER_RESOURCE
    SIAtomicAddrSpace::GLOBAL,  //< AMDGPUAS::BUFFER_STRIDED_POINTER
};

SIAtomicAddrSpace toSIAtomicAddrSpace(unsigned LLVMAddrSpace) {
  constexpr unsigned SizeOfLLVMToSIAtomicAddrSpaceMapping =
      sizeof(LLVMToSIAtomicAddrSpaceMapping) /
      sizeof(LLVMToSIAtomicAddrSpaceMapping[0]);
  if (LLVMAddrSpace > AMDGPUAS::MAX_AMDGPU_ADDRESS)
    return SIAtomicAddrSpace::GLOBAL;
  if (LLVMAddrSpace < SizeOfLLVMToSIAtomicAddrSpaceMapping)
    return LLVMToSIAtomicAddrSpaceMapping[LLVMAddrSpace];
  return SIAtomicAddrSpace::OTHER;
}

static const StringMap<SIAtomicAddrSpace> ASNames = {{
    {"global", SIAtomicAddrSpace::GLOBAL},
    {"local", SIAtomicAddrSpace::LDS},
}};

SIAtomicAddrSpace getSynchronizeAddrSpace(const MMRAMetadata &MMRA,
                                          const Function *DiagFn,
                                          const DebugLoc &DL) {
  static constexpr StringLiteral FenceASPrefix = "amdgpu-synchronize-as";

  if (!MMRA)
    return SIAtomicAddrSpace::ATOMIC;

  SIAtomicAddrSpace Result{};
  for (const auto &[Prefix, Suffix] : MMRA) {
    if (Prefix != FenceASPrefix)
      continue;

    if (auto It = ASNames.find(Suffix); It != ASNames.end()) {
      Result |= It->second;
    } else if (DiagFn) {
      SmallString<128> Str;
      raw_svector_ostream OS(Str);
      OS << "unknown address space '" << Suffix << "'; expected one of ";
      ListSeparator LS;
      for (const auto &[Name, Val] : ASNames)
        OS << LS << '\'' << Name << '\'';
      DiagFn->getContext().diagnose(
          DiagnosticInfoUnsupported(*DiagFn, Str, DL, DS_Warning));
    }
  }

  if (Result == SIAtomicAddrSpace::NONE)
    return SIAtomicAddrSpace::ATOMIC;

  return Result;
}

SIAtomicAddrSpace getSynchronizeAddrSpace(const Instruction &I) {
  return getSynchronizeAddrSpace(MMRAMetadata(I));
}

} // end namespace llvm::AMDGPU
