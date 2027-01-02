//===-- AMDGPUMemoryUtils.cpp - -------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AMDGPUMemoryUtils.h"
#include "GCNSubtarget.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/CallGraph.h"
#include "llvm/Analysis/MemorySSA.h"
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
#include "llvm/TargetParser/AtomicScope.h"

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

/// Calls \p Fn on each function that the call graph edge \p R can call, and
/// returns true. Returns false, without calling \p Fn, if these functions are
/// unknown. An edge to the external node has known callees only if its call
/// has !callees metadata, because calling a function that is not listed there
/// is undefined behavior.
static bool forEachCallee(const CallGraphNode::CallRecord &R,
                          function_ref<void(Function *)> Fn) {
  if (!R.second)
    return true;
  if (Function *Callee = R.second->getFunction()) {
    Fn(Callee);
    return true;
  }
  SmallVector<Function *, 4> Callees;
  auto *Call = R.first ? dyn_cast_or_null<CallBase>(*R.first) : nullptr;
  if (!Call || !Call->getCalleesMetadata(Callees))
    return false;
  for (Function *Callee : Callees)
    Fn(Callee);
  return true;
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
      if (!forEachCallee(R, [](Function *) {}))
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
        forEachCallee(R, [&](Function *Ith) {
          if (!seen.contains(Ith)) {
            seen.insert(Ith);
            wip.push_back(Ith);
          }
        });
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
      forEachCallee(R, [&](Function *Ith) {
        set_union(IndirectMapKernel[&Func], TransitiveMapFunction[Ith]);
      });
    }

    // Check if the kernel encounters unknows calls, wheher directly or
    // indirectly.
    bool SeesUnknownCalls = [&]() {
      SmallVector<Function *> WorkList = {CG[&Func]->getFunction()};
      SmallPtrSet<Function *, 8> Visited;

      while (!WorkList.empty()) {
        Function *F = WorkList.pop_back_val();

        for (const CallGraphNode::CallRecord &CallRecord : *CG[F]) {
          bool KnownCallees = forEachCallee(CallRecord, [&](Function *Callee) {
            if (Visited.insert(Callee).second)
              WorkList.push_back(Callee);
          });
          if (!KnownCallees)
            return true;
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
      bool KnownCallees = forEachCallee(CallRecord, [&](Function *Callee) {
        for (StringRef Attr : FnAttrs)
          Callee->removeFnAttr(Attr);
        if (Visited.insert(Callee).second)
          WorkList.push_back(Callee);
      });
      if (!KnownCallees) {
        if (!SeenUnknownCall) {
          SeenUnknownCall = true;

          // If we see any calls with unknown callees, assume nothing about
          // potential targets.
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

std::optional<std::tuple<SIAtomicScope, bool>>
getSIAtomicScope(const LLVMContext &Ctx, SyncScope::ID SSID) {
  if (SSID == SyncScope::System)
    return std::tuple(SIAtomicScope::SYSTEM, true);
  if (SSID == SyncScope::SingleThread)
    return std::tuple(SIAtomicScope::SINGLETHREAD, true);
  std::optional<StringRef> Name = Ctx.getSyncScopeName(SSID);
  if (!Name)
    return std::nullopt;
  auto Parsed = parseAMDGPUAtomicScopeIRString(*Name);
  if (!Parsed)
    return std::nullopt;
  SIAtomicScope Scope;
  switch (Parsed->first) {
  case AtomicScope::Single:
    Scope = SIAtomicScope::SINGLETHREAD;
    break;
  case AtomicScope::Wavefront:
    Scope = SIAtomicScope::WAVEFRONT;
    break;
  case AtomicScope::Workgroup:
    Scope = SIAtomicScope::WORKGROUP;
    break;
  case AtomicScope::Cluster:
    Scope = SIAtomicScope::CLUSTER;
    break;
  case AtomicScope::Device:
    Scope = SIAtomicScope::AGENT;
    break;
  case AtomicScope::System:
    Scope = SIAtomicScope::SYSTEM;
    break;
  }
  return std::tuple(Scope, !Parsed->second);
}

SIAtomicScope normalizeAtomicScope(const GCNSubtarget &ST, SIAtomicScope Scope,
                                   SIAtomicAddrSpace InstrAddrSpace,
                                   bool CanDemoteWorkgroupToWavefront) {
  // Limit the scope to the maximum supported by the instruction's address
  // spaces.
  if (!(InstrAddrSpace & ~SIAtomicAddrSpace::SCRATCH)) {
    Scope = std::min(Scope, SIAtomicScope::SINGLETHREAD);
  } else if (!(InstrAddrSpace &
               ~(SIAtomicAddrSpace::SCRATCH | SIAtomicAddrSpace::LDS))) {
    Scope = std::min(Scope, SIAtomicScope::WORKGROUP);
  } else if (!(InstrAddrSpace &
               ~(SIAtomicAddrSpace::SCRATCH | SIAtomicAddrSpace::LDS |
                 SIAtomicAddrSpace::GDS))) {
    Scope = std::min(Scope, SIAtomicScope::AGENT);
  }

  // On targets that have no concept of a workgroup cluster, use
  // AGENT scope as a conservatively correct alternative.
  if (Scope == SIAtomicScope::CLUSTER && !ST.hasClusters())
    Scope = SIAtomicScope::AGENT;

  if (CanDemoteWorkgroupToWavefront && Scope == SIAtomicScope::WORKGROUP)
    Scope = SIAtomicScope::WAVEFRONT;

  return Scope;
}

bool mayNeedAtomicCachePolicy(const GCNSubtarget &ST, SIAtomicMemOp Op) {
  if (Op == SIAtomicMemOp::LOAD)
    return true;
  // Stores and RMWs need bits only on GFX940 and GFX12+: elsewhere stores
  // are write-through, RMWs bypass the L1, and GLC marks a returning RMW.
  return ST.getGeneration() >= GCNSubtarget::GFX12 ||
         (ST.getGeneration() < GCNSubtarget::GFX10 && ST.hasGFX940Insts());
}

unsigned applyAtomicCachePolicy(unsigned CPol, const GCNSubtarget &ST,
                                bool TgSplitEnabled, SIAtomicMemOp Op,
                                SIAtomicScope Scope,
                                SIAtomicAddrSpace OrderingAddrSpace) {
  // Only global memory has caches to bypass, and GFX12 and later don't have
  // threadgroup split.
  if (!mayNeedAtomicCachePolicy(ST, Op) ||
      !(OrderingAddrSpace & SIAtomicAddrSpace::GLOBAL))
    return CPol;
  if (ST.getGeneration() >= GCNSubtarget::GFX12) {
    unsigned ScopeBits;
    switch (Scope) {
    case SIAtomicScope::SYSTEM:
      ScopeBits = CPol::SCOPE_SYS;
      break;
    case SIAtomicScope::AGENT:
      ScopeBits = CPol::SCOPE_DEV;
      break;
    case SIAtomicScope::CLUSTER:
      ScopeBits = CPol::SCOPE_SE;
      break;
    case SIAtomicScope::WORKGROUP:
      // In workgroup mode, SCOPE_SE is needed as waves can execute on
      // different CUs that access different L0s.
      if (ST.isCuModeEnabled())
        return CPol;
      ScopeBits = CPol::SCOPE_SE;
      break;
    case SIAtomicScope::WAVEFRONT:
    case SIAtomicScope::SINGLETHREAD:
      // No cache to bypass.
      return CPol;
    default:
      llvm_unreachable("Unsupported synchronization scope");
    }
    return (CPol & ~CPol::SCOPE) | ScopeBits;
  }

  if (ST.getGeneration() >= GCNSubtarget::GFX10) {
    switch (Scope) {
    case SIAtomicScope::SYSTEM:
    case SIAtomicScope::AGENT:
      // Set the L0 and L1 cache policies to MISS_EVICT.
      // Note: there is no L2 cache coherent bypass control at the ISA level.
      // For GFX10, set GLC+DLC, for GFX11, only set GLC.
      return CPol | CPol::GLC | (AMDGPU::isGFX10(ST) ? CPol::DLC : 0);
    case SIAtomicScope::WORKGROUP:
      // In WGP mode the waves of a work-group can be executing on either CU
      // of the WGP. Therefore need to bypass the L0 which is per CU.
      // Otherwise in CU mode all waves of a work-group are on the same CU,
      // and so the L0 does not need to be bypassed.
      return ST.isCuModeEnabled() ? CPol : CPol | CPol::GLC;
    case SIAtomicScope::WAVEFRONT:
    case SIAtomicScope::SINGLETHREAD:
      return CPol;
    default:
      llvm_unreachable("Unsupported synchronization scope");
    }
  }

  if (ST.hasGFX940Insts()) {
    if (Op == SIAtomicMemOp::RMW) {
      // RMW atomic operations implicitly bypass the L1 cache and only use
      // SC1 to indicate system or agent scope. The SC0 bit is used to
      // indicate if they are return or no-return, so leaving SC1 unset
      // already means agent scope.
      switch (Scope) {
      case SIAtomicScope::SYSTEM:
        return CPol | CPol::SC1;
      case SIAtomicScope::AGENT:
      case SIAtomicScope::WORKGROUP:
      case SIAtomicScope::WAVEFRONT:
      case SIAtomicScope::SINGLETHREAD:
        return CPol;
      default:
        llvm_unreachable("Unsupported synchronization scope");
      }
    }
    // Setting SC bits to indicate the scope bypasses the right caches,
    // including the per-CU L1 when threadgroup split puts workgroup waves
    // on different CUs.
    switch (Scope) {
    case SIAtomicScope::SYSTEM:
      return CPol | CPol::SC0 | CPol::SC1;
    case SIAtomicScope::AGENT:
      return CPol | CPol::SC1;
    case SIAtomicScope::WORKGROUP:
      return CPol | CPol::SC0;
    case SIAtomicScope::WAVEFRONT:
    case SIAtomicScope::SINGLETHREAD:
      // Leave SC bits unset to indicate wavefront scope.
      return CPol;
    default:
      llvm_unreachable("Unsupported synchronization scope");
    }
  }

  switch (Scope) {
  case SIAtomicScope::SYSTEM:
  case SIAtomicScope::AGENT:
    // Set L1 cache policy to MISS_EVICT. Note: there is no L2 cache bypass
    // policy at the ISA level.
    return CPol | CPol::GLC;
  case SIAtomicScope::WORKGROUP:
    // In threadgroup split mode the waves of a work-group can be executing
    // on different CUs. Therefore need to bypass the L1 which is per CU.
    // Otherwise in non-threadgroup split mode all waves of a work-group are
    // on the same CU, and so the L1 does not need to be bypassed.
    return ST.hasGFX90AInsts() && TgSplitEnabled ? CPol | CPol::GLC : CPol;
  case SIAtomicScope::WAVEFRONT:
  case SIAtomicScope::SINGLETHREAD:
    return CPol;
  default:
    llvm_unreachable("Unsupported synchronization scope");
  }
}

} // end namespace llvm::AMDGPU
