//===- PointerFacts.cpp - Launch-derived pointer facts on kernel params ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Derives facts about device-kernel pointer parameters from the host launches
// in an offload container and stamps them as parameter attributes.
//
// Host side: each pointer argument of a launch is traced to its root, the
// cir.offload.alloc whose result reaches the launch. A root freed before the
// launch does not count.
// Device side: every pointer in the kernel and its callees must come from a
// known source, so a buffer is reached only through its parameter.
//
// llvm.noalias is stamped when every visible launch passes pointers with
// distinct roots and the device side holds.
//
// llvm.align is stamped on each pointer parameter of an NVIDIA kernel that gets
// a cudaMalloc result at every launch. It only depends on the passed value, so
// it needs neither the device side nor distinct roots.
//
//===----------------------------------------------------------------------===//

#include "mlir/IR/Remarks.h"
#include "clang/CIR/Dialect/Analysis/CIRBasicAliasAnalysis.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/Passes.h"
#include "clang/CIR/Dialect/Transforms/OffloadOpt/OffloadLaunch.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Dominance.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/DebugLog.h"
#include "llvm/TargetParser/Triple.h"

#define DEBUG_TYPE "cir-offload-pointer-facts"

#define GEN_PASS_DEF_OFFLOADPOINTERFACTS
#include "clang/CIR/Dialect/Passes.h.inc"

using namespace mlir;
using namespace cir;

namespace {

static constexpr llvm::StringLiteral kRemarkName = "OffloadPointerFacts";
static constexpr llvm::StringLiteral kRemarkCategory = "cir-offload-noalias";

static void remarkSkipped(cir::FuncOp anchor, llvm::StringRef kernelName,
                          llvm::StringRef reason, size_t numLaunchSites) {
  if (!anchor)
    return;
  remark::missed(anchor.getLoc(), remark::RemarkOpts::name(kRemarkName)
                                      .category(kRemarkCategory)
                                      .function(kernelName))
      << remark::add("no launch-derived noalias")
      << remark::reason("{0}", reason)
      << remark::metric("launchSites", numLaunchSites);
}

static void remarkStamped(cir::FuncOp kernel, llvm::StringRef kernelName,
                          size_t numParams, size_t numLaunchSites) {
  remark::passed(kernel.getLoc(), remark::RemarkOpts::name(kRemarkName)
                                      .category(kRemarkCategory)
                                      .function(kernelName))
      << remark::add("stamped llvm.noalias on kernel pointer parameter(s)")
      << remark::metric("pointerParams", numParams)
      << remark::metric("launchSites", numLaunchSites);
}

// The allocation a launch argument derives from, and the host variable it was
// stored to, if any.
struct SlotRoot {
  Value slot;
  cir::OffloadAllocOp alloc;
};

static bool resolveValueToRoot(Value v, SlotRoot &out, DominanceInfo &dom,
                               unsigned depth);
static bool isCleanSlot(Value slot);
static void collectSlotFamily(Value slot, llvm::SmallPtrSetImpl<Value> &family);

// The pointer values stored into the local slot behind `addr`, through the
// slot or any cast that still points at it. False if `addr` is not a slot.
static bool collectSlotStores(Value addr,
                              llvm::SmallVectorImpl<Value> &values) {
  cir::AllocaOp alloca = cir::getUnderlyingAlloca(addr);
  if (!alloca)
    return false;
  llvm::SmallPtrSet<Value, 8> family;
  collectSlotFamily(alloca, family);
  for (Value member : family)
    for (Operation *user : member.getUsers())
      if (auto store = mlir::dyn_cast<cir::StoreOp>(user))
        if (store.getAddr() == member &&
            mlir::isa<cir::PointerType>(store.getValue().getType()))
          values.push_back(store.getValue());
  return true;
}

// Whether `v` transitively derives from a pointer parameter of `kernel`. Only
// pointer-typed operands are followed, so comparing a pointer against null and
// using the boolean result does not count as a derivation.
static bool derivesFromPointerParam(Value v, cir::FuncOp kernel) {
  if (!mlir::isa<cir::PointerType>(v.getType()))
    return false;

  llvm::SmallPtrSet<Value, 16> visited;
  llvm::SmallVector<Value, 8> work{v};
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    if (auto arg = mlir::dyn_cast<BlockArgument>(cur)) {
      if (arg.getOwner()->getParentOp() == kernel.getOperation())
        return true;
      // Region arguments are not followed to their parent operands: fine today
      // (CIR loops carry no value region args), but derivations through them
      // would be missed if that changes.
      continue;
    }
    Operation *def = cur.getDefiningOp();
    if (!def)
      continue;
    // Pointer values round-trip through local stack slots: CIRGen materializes
    // kernel parameters (and other address-taken values) into allocas. Follow
    // the stores into such a slot so a reloaded pointer still counts as
    // derived.
    if (auto load = mlir::dyn_cast<cir::LoadOp>(def))
      if (collectSlotStores(load.getAddr(), work))
        continue;
    for (Value operand : def->getOperands())
      if (mlir::isa<cir::PointerType>(operand.getType()))
        work.push_back(operand);
  }
  return false;
}

// A local slot holding a pointer derived from a kernel parameter carries that
// pointer on the stack; forwarding the slot itself to a callee can leak it.
static bool slotHoldsDerivedPointer(Value slot, cir::FuncOp kernel) {
  llvm::SmallVector<Value, 4> values;
  if (!collectSlotStores(slot, values))
    return false;
  return llvm::any_of(
      values, [&](Value v) { return derivesFromPointerParam(v, kernel); });
}

// A callee without a body whose memory behavior is known: libdevice math
// (`__nv_*`, a name reserved to the implementation) or a declaration that
// touches no memory besides its arguments. Only consulted for declarations, so
// a user-defined body under one of these names is still walked.
static bool isKnownSafeDeclaration(cir::FuncOp fn, cir::CallOp call) {
  if (fn.getSymName().starts_with("__nv_"))
    return true;
  auto touchesNoOtherMemory = [](std::optional<cir::MemoryEffectsAttr> me) {
    return me && me->getOther() == cir::ModRefInfo::NoModRef;
  };
  return touchesNoOtherMemory(fn.getMemoryEffects()) ||
         touchesNoOtherMemory(call.getMemoryEffects());
}

// Thread-geometry reads and CTA barriers; neither accesses memory through a
// pointer.
static bool isAllowedIntrinsic(llvm::StringRef name) {
  // TODO: Handle AMD intrinsics
  return name.starts_with("nvvm.read.ptx.sreg.") ||
         name.starts_with("nvvm.barrier.cta.");
}

// Where a pointer value in device code may come from: the address of a local or
// a global, null, an offset or cast of another pointer, or a reload from a
// clean local slot. Any other op could bring in an address read from memory,
// which may be a kernel buffer's. A global's storage is never a launch buffer;
// a pointer loaded out of one is not a reload from a local slot.
static bool isAllowedPointerSource(Operation *op) {
  if (mlir::isa<cir::AllocaOp, cir::GetGlobalOp, cir::PtrStrideOp,
                cir::GetMemberOp, cir::GetElementOp, cir::SelectOp>(op))
    return true;
  if (auto constant = mlir::dyn_cast<cir::ConstantOp>(op))
    return constant.isNullPtr();
  if (auto cast = mlir::dyn_cast<cir::CastOp>(op))
    return cast.isAllocaPreservingCast() ||
           cast.getKind() == cir::CastKind::array_to_ptrdecay;
  if (auto load = mlir::dyn_cast<cir::LoadOp>(op))
    return isCleanSlot(load.getAddr());
  return false;
}

// Checks one function reachable from the kernel and collects the callees whose
// bodies must be checked next. `fn`'s own parameters anchor the derivation
// checks: in a callee they can only carry pointers the caller was allowed to
// pass.
static bool functionAllowsNoalias(cir::FuncOp fn,
                                  llvm::SmallVectorImpl<cir::FuncOp> &callees) {
  bool ok = true;
  fn.walk([&](Operation *op) {
    if (!ok)
      return;

    // Inline asm can capture its operands and touch any memory.
    if (mlir::isa<cir::InlineAsmOp>(op)) {
      ok = false;
      return;
    }

    if (llvm::any_of(op->getResultTypes(), [](Type type) {
          return mlir::isa<cir::PointerType>(type);
        }) && !isAllowedPointerSource(op)) {
      ok = false;
      return;
    }

    if (auto call = mlir::dyn_cast<cir::CallOp>(op)) {
      std::optional<llvm::StringRef> callee = call.getCallee();
      for (Value operand : call.getArgOperands())
        if (derivesFromPointerParam(operand, fn) ||
            slotHoldsDerivedPointer(operand, fn)) {
          ok = false;
          return;
        }
      // The callee runs during the kernel, so its body is part of the proof.
      // Indirect calls and unknown declarations cannot be checked.
      cir::FuncOp target;
      if (callee)
        target = SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(
            call, call.getCalleeAttr());
      if (!target) {
        ok = false;
        return;
      }
      if (!target.isDeclaration())
        callees.push_back(target);
      else if (!isKnownSafeDeclaration(target, call))
        ok = false;
      return;
    }

    if (auto intrinsic = mlir::dyn_cast<cir::LLVMIntrinsicCallOp>(op)) {
      if (!isAllowedIntrinsic(intrinsic.getIntrinsicName()))
        ok = false;
      return;
    }

    if (mlir::isa<CallOpInterface>(op)) {
      ok = false;
      return;
    }

    if (auto store = mlir::dyn_cast<cir::StoreOp>(op)) {
      // Storing into a local stack slot keeps the value on the stack; escapes
      // through memory or callees are caught by the other obligations (and by
      // slotHoldsDerivedPointer at call sites).
      if (derivesFromPointerParam(store.getValue(), fn) &&
          !cir::getUnderlyingAlloca(store.getAddr())) {
        ok = false;
        return;
      }
    }

    if (auto cast = mlir::dyn_cast<cir::CastOp>(op)) {
      if (cast.getKind() == cir::CastKind::ptr_to_int &&
          derivesFromPointerParam(cast.getSrc(), fn)) {
        ok = false;
        return;
      }
    }
  });
  return ok;
}

// The kernel and every function it can call must pass functionAllowsNoalias.
static bool bodyAllowsNoalias(cir::FuncOp kernel) {
  if (kernel.isDeclaration() || kernel.getBody().empty())
    return false;

  llvm::SmallPtrSet<Operation *, 8> visited;
  llvm::SmallVector<cir::FuncOp, 8> worklist{kernel};
  while (!worklist.empty()) {
    cir::FuncOp fn = worklist.pop_back_val();
    if (!visited.insert(fn.getOperation()).second)
      continue;
    if (!functionAllowsNoalias(fn, worklist))
      return false;
  }
  return true;
}

// Sorts every use of a host variable holding a device pointer (`float *A`), and
// of the casts that still point at it.
//   Ignored:   a load of the variable (it only reads the device address out:
//              the launch, cudaMemcpy, `C = A`), a cast that still points at
//              the variable, and lifetime markers (they only bound when A is
//              alive; reading A outside that range is undefined).
//   Collected: a store into A (`A = ...`, including the store of a
//              cir.offload.alloc result); it changes which device address A
//              holds.
//   Rejected:  anything else, such as passing &A to another callee or storing
//              &A somewhere; whoever holds &A could rewrite A unseen.
// Returns false on the first rejected use.
static bool
classifyDevPtrWriters(const llvm::SmallPtrSetImpl<Value> &family,
                      llvm::SmallVectorImpl<Operation *> &devPtrWriters) {
  for (Value cur : family) {
    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      if (auto cast = mlir::dyn_cast<cir::CastOp>(user)) {
        if (cast.getSrc() == cur && cast.isAllocaPreservingCast())
          continue;
        return false; // Opaque cast: laundering or escape.
      }
      if (auto load = mlir::dyn_cast<cir::LoadOp>(user)) {
        if (load.getAddr() == cur)
          continue;
        return false;
      }
      if (mlir::isa<cir::CallOp>(user))
        return false; // Slot address handed to a callee: escape.
      if (auto store = mlir::dyn_cast<cir::StoreOp>(user)) {
        if (store.getAddr() == cur) {
          devPtrWriters.push_back(store);
          continue;
        }
        return false; // Slot value stored elsewhere: escape.
      }
      if (mlir::isa<cir::LifetimeStartOp, cir::LifetimeEndOp>(user))
        continue;
      return false; // Any other use: escape.
    }
  }
  return true;
}

// The slot and every cast of it that still points at the slot (such as the
// `ptr<ptr<T>> -> ptr<ptr<void>>` cast cudaMalloc took).
static void collectSlotFamily(Value slot,
                              llvm::SmallPtrSetImpl<Value> &family) {
  llvm::SmallVector<Value, 8> work{slot};
  family.insert(slot);
  while (!work.empty()) {
    Value cur = work.pop_back_val();
    for (OpOperand &use : cur.getUses()) {
      auto cast = mlir::dyn_cast<cir::CastOp>(use.getOwner());
      if (cast && cast.getSrc() == cur && cast.isAllocaPreservingCast())
        if (family.insert(cast.getResult()).second)
          work.push_back(cast.getResult());
    }
  }
}

// A device-side local slot is clean when plain pointer stores are its only
// writers, so a pointer reloaded from it is one the function already held.
// memcpy into the slot, an atomic on it, or handing it to a callee makes it
// dirty. The slot may be reached through casts that keep pointing at it, such
// as the address-space cast of an AMDGPU private alloca.
static bool isCleanSlot(Value slot) {
  cir::AllocaOp alloca = cir::getUnderlyingAlloca(slot);
  if (!alloca)
    return false;
  llvm::SmallPtrSet<Value, 8> family;
  collectSlotFamily(alloca, family);
  llvm::SmallVector<Operation *, 4> writers;
  if (!classifyDevPtrWriters(family, writers))
    return false;
  return llvm::all_of(writers, [](Operation *writer) {
    auto store = mlir::dyn_cast<cir::StoreOp>(writer);
    return store && mlir::isa<cir::PointerType>(store.getValue().getType());
  });
}

// The writer whose device address `devPtrLoad` reads: it dominates
// `devPtrLoad` and every other writer dominates it, so no other write lands in
// between.
static Operation *reachingWriter(llvm::ArrayRef<Operation *> devPtrWriters,
                                 Operation *devPtrLoad, DominanceInfo &dom) {
  for (Operation *w : devPtrWriters)
    if (dom.properlyDominates(w, devPtrLoad) &&
        llvm::all_of(devPtrWriters, [&](Operation *o) {
          return o == w || dom.properlyDominates(o, w);
        }))
      return w;
  return nullptr;
}

// Resolve the variable `devPtrLoad` reads from to its allocation root. The
// variable must be an alloca whose address never escapes; the writer reaching
// `devPtrLoad` is a store whose value is resolved in turn. `devPtrLoad` starts
// as the launch argument's load and, when following `C = A`, becomes the load
// of A feeding that store.
static bool resolveAddressToRoot(Value addr, Operation *devPtrLoad,
                                 SlotRoot &out, DominanceInfo &dom,
                                 unsigned depth) {
  if (depth > 8)
    return false;
  addr = cir::getUnderlyingObject(addr);
  if (!addr.getDefiningOp<cir::AllocaOp>())
    return false;

  llvm::SmallPtrSet<Value, 8> family;
  collectSlotFamily(addr, family);

  llvm::SmallVector<Operation *, 4> devPtrWriters;
  if (!classifyDevPtrWriters(family, devPtrWriters))
    return false;

  auto writer = mlir::dyn_cast_or_null<cir::StoreOp>(
      reachingWriter(devPtrWriters, devPtrLoad, dom));
  if (!writer || !resolveValueToRoot(writer.getValue(), out, dom, depth + 1))
    return false;
  if (!out.slot)
    out.slot = addr;
  return true;
}

static bool resolveValueToRoot(Value v, SlotRoot &out, DominanceInfo &dom,
                               unsigned depth) {
  if (!v || depth > 8)
    return false;
  v = cir::getUnderlyingObject(v);
  if (auto alloc = v.getDefiningOp<cir::OffloadAllocOp>()) {
    out = {Value(), alloc};
    return true;
  }
  if (auto load = v.getDefiningOp<cir::LoadOp>())
    return resolveAddressToRoot(load.getAddr(), load, out, dom, depth + 1);
  return false;
}

// Whether `v` is an allocation result, null, or read from a variable that only
// ever holds those. Every write counts, not just the reaching one: a failed
// allocation leaves the earlier value in place.
static bool holdsAllocatedPtr(Value v, unsigned depth) {
  if (!v || depth > 8)
    return false;
  v = cir::getUnderlyingObject(v);
  if (v.getDefiningOp<cir::OffloadAllocOp>())
    return true;
  if (auto constant = v.getDefiningOp<cir::ConstantOp>())
    return constant.isNullPtr();
  auto load = v.getDefiningOp<cir::LoadOp>();
  if (!load)
    return false;
  Value addr = cir::getUnderlyingObject(load.getAddr());
  if (!addr.getDefiningOp<cir::AllocaOp>())
    return false;

  llvm::SmallPtrSet<Value, 8> family;
  collectSlotFamily(addr, family);
  llvm::SmallVector<Operation *, 4> devPtrWriters;
  if (!classifyDevPtrWriters(family, devPtrWriters) || devPtrWriters.empty())
    return false;
  return llvm::all_of(devPtrWriters, [&](Operation *w) {
    return holdsAllocatedPtr(mlir::cast<cir::StoreOp>(w).getValue(), depth + 1);
  });
}

// Whether `a` runs after `b`: compares their ancestors in the closest block
// that holds both. Ops in different regions of the same op are unordered.
static bool isAfterInProgramOrder(Operation *a, Operation *b) {
  for (Block *blk = a->getBlock(); blk;
       blk = blk->getParentOp() ? blk->getParentOp()->getBlock() : nullptr) {
    Operation *aa = blk->findAncestorOpInBlock(*a);
    Operation *bb = blk->findAncestorOpInBlock(*b);
    if (aa && bb)
      return aa != bb && bb->isBeforeInBlock(aa);
  }
  return false;
}

// Whether a free can run between the root malloc and the launch. A free that
// always runs before the malloc is replaced by it; one after the launch only
// matters if a loop brings control back to the launch without the malloc.
static bool freeCanReachLaunch(Operation *free, Operation *malloc,
                               Operation *launch, DominanceInfo &dom) {
  if (dom.properlyDominates(free, malloc))
    return false;
  if (!isAfterInProgramOrder(free, launch))
    return true;
  for (auto loop = free->getParentOfType<cir::LoopOpInterface>(); loop;
       loop = loop->getParentOfType<cir::LoopOpInterface>())
    if (loop->isAncestor(launch) && !loop->isAncestor(malloc))
      return true;
  return false;
}

// Whether the launched allocation is freed between its allocation and the
// launch: the pointer would then be dangling and the fact unsound. A free after
// the launch is the normal cleanup and does not invalidate the fact. Any call
// with `free` in its name counts, as well as cir.offload.free.
static bool allocationFreed(SlotRoot root, Operation *launch,
                            DominanceInfo &dom) {
  auto hostFn = root.alloc->getParentOfType<cir::FuncOp>();
  if (!hostFn)
    return false;

  auto freesRoot = [&](Value arg) {
    arg = cir::stripPointerCasts(arg);
    if (arg == root.alloc.getPtr())
      return true;
    auto load = arg.getDefiningOp<cir::LoadOp>();
    return root.slot && load &&
           cir::stripPointerCasts(load.getAddr()) == root.slot;
  };

  bool freed = false;
  hostFn.walk([&](Operation *op) {
    if (freed)
      return;
    OperandRange args = op->getOperands();
    if (auto call = mlir::dyn_cast<cir::CallOp>(op)) {
      std::optional<llvm::StringRef> callee = call.getCallee();
      if (!callee || !callee->contains_insensitive("free"))
        return;
      args = call.getArgOperands();
    } else if (!mlir::isa<cir::OffloadFreeOp>(op)) {
      return;
    }
    if (!freeCanReachLaunch(op, root.alloc, launch, dom))
      return;
    freed = llvm::any_of(args, freesRoot);
  });
  return freed;
}

// The alignment the CUDA runtime guarantees for its allocations.
static constexpr int64_t kCudaMallocAlign = 256;

// Stamps llvm.align on each pointer parameter of `kernel` that gets an
// allocation at every launch. Returns the number stamped.
static unsigned stampAlignment(cir::FuncOp kernel,
                               llvm::ArrayRef<cir::OffloadLaunchOp> launches) {
  // TODO: AMD kernels, once the alignment of hipMalloc is known.
  if (kernel.getCallingConv() != cir::CallingConv::PTXKernel)
    return 0;
  llvm::StringRef alignName = mlir::LLVM::LLVMDialect::getAlignAttrName();
  unsigned stamped = 0;
  for (unsigned i = 0; i != kernel.getNumArguments(); ++i) {
    if (!mlir::isa<cir::PointerType>(kernel.getArgument(i).getType()) ||
        !llvm::all_of(launches, [&](cir::OffloadLaunchOp launch) {
          return holdsAllocatedPtr(launch.getArgs()[i], 0);
        }))
      continue;
    auto existing = kernel.getArgAttrOfType<mlir::IntegerAttr>(i, alignName);
    if (existing && existing.getInt() >= kCudaMallocAlign)
      continue;
    kernel.setArgAttr(
        i, alignName,
        mlir::IntegerAttr::get(mlir::IntegerType::get(kernel.getContext(), 64),
                               kCudaMallocAlign));
    ++stamped;
  }
  return stamped;
}

struct OffloadPointerFactsPass
    : public impl::OffloadPointerFactsBase<OffloadPointerFactsPass> {
  void runOnOperation() override;
};

void OffloadPointerFactsPass::runOnOperation() {
  mlir::ModuleOp container = getOperation();
  // Launches are only visible as cir.offload.launch in a linked container.
  if (!cir::isLinkedOffloadContainer(container))
    return;

  // Allocation matching assumes the Itanium ABI. MSVC hosts are not handled
  // yet.
  if (auto triple = container->getAttrOfType<mlir::StringAttr>(
          cir::CIRDialect::getTripleAttrName());
      triple && llvm::Triple(triple.getValue()).isWindowsMSVCEnvironment()) {
    LDBG() << "skipped: MSVC host";
    return;
  }

  DominanceInfo &dom = getAnalysis<DominanceInfo>();
  bool changed = false;

  auto launchesByKernel = cir::collectLaunches(container);
  LDBG() << "container has " << launchesByKernel.size()
         << " launched kernel(s)";

  for (const auto &entry : launchesByKernel) {
    llvm::ArrayRef<cir::OffloadLaunchOp> launches = entry.second;
    llvm::SmallVector<cir::FuncOp> kernels =
        cir::getLaunchedKernels(launches.front());
    if (kernels.empty())
      continue;
    cir::FuncOp anchor = kernels.front();
    llvm::StringRef kernelName = anchor.getSymName();

    LDBG() << "kernel '" << kernelName << "': " << launches.size()
           << " launch site(s), " << kernels.size() << " device kernel(s)";

    if (!llvm::all_of(kernels, cir::isClosedKernel)) {
      LDBG() << "  skipped: launch sites not all visible";
      remarkSkipped(anchor, kernelName, "launch sites not all visible",
                    launches.size());
      ++numKernelsSkipped;
      continue;
    }

    for (cir::FuncOp kernel : kernels)
      if (unsigned stamped = stampAlignment(kernel, launches)) {
        LDBG() << "  '" << kernel.getSymName() << "': aligned " << stamped
               << " pointer parameter(s)";
        numParamsAligned += stamped;
        changed = true;
      }

    std::string reason;
    bool kernelOk = llvm::all_of(kernels, bodyAllowsNoalias);
    if (!kernelOk) {
      LDBG() << "  skipped: kernel body has a drop-table violation";
      remarkSkipped(anchor, kernelName,
                    "kernel body has a drop-table violation", launches.size());
      ++numKernelsSkipped;
      continue;
    }

    llvm::ArrayRef<mlir::Type> params = anchor.getFunctionType().getInputs();
    unsigned numArgs = params.size();
    llvm::SmallVector<bool> isPointer(numArgs, false);
    for (unsigned i = 0; i != numArgs; ++i)
      isPointer[i] = mlir::isa<cir::PointerType>(params[i]);

    // Meet across every launch: all pointer arguments must be provable and
    // pairwise distinct at every site, or the kernel gets no annotations.
    for (cir::OffloadLaunchOp launch : launches) {
      llvm::SmallVector<SlotRoot> roots(numArgs);
      for (unsigned i = 0; i != numArgs && kernelOk; ++i) {
        if (!isPointer[i])
          continue;
        SlotRoot root;
        if (!resolveValueToRoot(launch.getArgs()[i], root, dom, 0)) {
          kernelOk = false;
          reason = "no allocation root for pointer argument " + std::to_string(i);
          break;
        }
        if (allocationFreed(root, launch.getOperation(), dom)) {
          kernelOk = false;
          reason = "allocation freed before the launch for pointer argument " +
                   std::to_string(i);
          break;
        }
        roots[i] = root;
      }
      if (!kernelOk)
        break;

      for (unsigned i = 0; i != numArgs && kernelOk; ++i) {
        if (!isPointer[i])
          continue;
        for (unsigned j = i + 1; j != numArgs; ++j) {
          if (!isPointer[j])
            continue;
          if (roots[i].alloc == roots[j].alloc) {
            kernelOk = false;
            reason = "repeated allocation root across pointer arguments";
            break;
          }
        }
      }
    }
    if (!kernelOk) {
      LDBG() << "  skipped: " << reason;
      remarkSkipped(anchor, kernelName, reason, launches.size());
      ++numKernelsSkipped;
      continue;
    }

    // In-place attachment on the existing kernel parameters; no clones.
    for (cir::FuncOp kernel : kernels) {
      unsigned stamped = 0;
      for (unsigned i = 0; i != numArgs && i < kernel.getNumArguments(); ++i) {
        if (!isPointer[i] ||
            !mlir::isa<cir::PointerType>(kernel.getArgument(i).getType()))
          continue;
        kernel.setArgAttr(i, mlir::LLVM::LLVMDialect::getNoAliasAttrName(),
                          mlir::UnitAttr::get(&getContext()));
        ++stamped;
        changed = true;
      }
      if (stamped) {
        LDBG() << "  '" << kernel.getSymName() << "': stamped " << stamped
               << " pointer parameter(s)";
        remarkStamped(kernel, kernelName, stamped, launches.size());
        ++numKernelsNoalias;
        numParamsNoalias += stamped;
      }
    }
  }

  // Kernels no launch refers to.
  llvm::SmallPtrSet<mlir::Operation *, 8> launched;
  for (const auto &entry : launchesByKernel)
    for (cir::FuncOp kernel : cir::getLaunchedKernels(entry.second.front()))
      launched.insert(kernel);
  for (mlir::ModuleOp device : cir::getOffloadContainerDeviceModules(container))
    for (auto kernel : device.getOps<cir::FuncOp>()) {
      cir::CallingConv cc = kernel.getCallingConv();
      if ((cc != cir::CallingConv::PTXKernel &&
           cc != cir::CallingConv::AMDGPUKernel) ||
          launched.contains(kernel))
        continue;
      remarkSkipped(kernel, kernel.getSymName(),
                    "no launch site in this translation unit", 0);
      ++numKernelsSkipped;
    }

  if (!changed)
    markAllAnalysesPreserved();
}

} // namespace

std::unique_ptr<Pass> mlir::createOffloadPointerFactsPass() {
  return std::make_unique<OffloadPointerFactsPass>();
}
