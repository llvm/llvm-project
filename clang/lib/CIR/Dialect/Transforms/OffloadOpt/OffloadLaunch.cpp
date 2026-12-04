//===- OffloadLaunch.cpp - Raise and lower kernel launches ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// cir-offload-raise turns a flat offload container into linked form:
//
//   * host symbols move to the container top level, so a launch can refer to
//     a kernel with a downward reference @cir.device.N::@kernel;
//   * each launch site CIRGen emitted becomes a cir.offload.launch, each
//     device allocation and free a cir.offload.alloc or cir.offload.free;
//   * a kernel whose launches are all raised gets `nested` visibility;
//   * the stubs, kernel handles and runtime declarations these ops stand for
//     move to `module @cir.runtime`, with what lowering needs.
//
// Stock sccp and symbol-dce then do kernel argument propagation and dead kernel
// elimination. cir-offload-lower restores the flat container.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Transforms/OffloadOpt/OffloadLaunch.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/DebugLog.h"

#define DEBUG_TYPE "cir-offload-launch"

#define GEN_PASS_DECL_OFFLOADRAISE
#define GEN_PASS_DEF_OFFLOADRAISE
#define GEN_PASS_DEF_OFFLOADLOWER
#define GEN_PASS_DEF_OFFLOADSCCP
#include "clang/CIR/Dialect/Passes.h.inc"

using namespace mlir;

static constexpr llvm::StringLiteral kRuntimeModuleName = "cir.runtime";
static constexpr llvm::StringLiteral kSavedAttr = "cir.offload.saved";
// The calls a raised op stands for, when `calls` cannot give them back.
static constexpr llvm::StringLiteral kConfigCallAttr =
    "cir.offload.config_call";
static constexpr llvm::StringLiteral kStubCallAttr = "cir.offload.stub_call";
static constexpr llvm::StringLiteral kRuntimeCallAttr =
    "cir.offload.runtime_call";

//===----------------------------------------------------------------------===//
// Queries
//===----------------------------------------------------------------------===//

// Whether `call` runs a constructor of `recordType`.
static bool constructsRecord(cir::CallOp call, Type recordType) {
  FlatSymbolRefAttr callee = call.getCalleeAttr();
  if (!callee)
    return false;
  auto fn = SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(call, callee);
  if (!fn)
    return false;
  auto ctor = dyn_cast_if_present<cir::CXXCtorAttr>(fn.getFuncInfoAttr());
  return ctor && ctor.getType() == recordType;
}

// A dim3 written field by field, the shape left once its constructor is
// inlined. One store per field, before the load in its block.
static cir::Dim3 traceInlinedDim3(Value slot, cir::LoadOp load) {
  auto slotType = dyn_cast<cir::PointerType>(slot.getType());
  auto record = slotType ? dyn_cast<cir::RecordType>(slotType.getPointee())
                         : cir::RecordType{};
  if (!record || record.getName().getValue() != "dim3")
    return {};

  Value fields[3];
  for (Operation *user : slot.getUsers()) {
    auto member = dyn_cast<cir::GetMemberOp>(user);
    if (!member || member.getAddr() != slot || member.getIndex() > 2)
      continue;
    cir::StoreOp store;
    for (Operation *memberUser : member.getResult().getUsers()) {
      auto candidate = dyn_cast<cir::StoreOp>(memberUser);
      if (!candidate || candidate.getAddr() != member.getResult())
        continue;
      if (store)
        return {};
      store = candidate;
    }
    if (!store || store->getBlock() != load->getBlock() ||
        !store->isBeforeInBlock(load) || fields[member.getIndex()])
      return {};
    fields[member.getIndex()] = store.getValue();
  }
  if (!fields[0] || !fields[1] || !fields[2])
    return {};
  return {fields[0], fields[1], fields[2]};
}

cir::Dim3 cir::traceDim3(Value dim) {
  auto load = dim ? dim.getDefiningOp<cir::LoadOp>() : cir::LoadOp{};
  if (!load)
    return {};
  Value slot = load.getAddr();
  auto slotType = dyn_cast<cir::PointerType>(slot.getType());
  if (!slotType)
    return {};

  cir::CallOp ctor;
  for (Operation *user : slot.getUsers()) {
    auto call = dyn_cast<cir::CallOp>(user);
    if (!call || !constructsRecord(call, slotType.getPointee()))
      continue;
    if (ctor)
      return {};
    ctor = call;
  }
  if (!ctor)
    return traceInlinedDim3(slot, load);
  if (ctor->getBlock() != load->getBlock() || !ctor->isBeforeInBlock(load))
    return {};
  OperandRange args = ctor.getArgOperands();
  if (args.size() != 4 || args[0] != slot)
    return {};
  return {args[1], args[2], args[3]};
}

llvm::SmallVector<cir::FuncOp>
cir::getLaunchedKernels(cir::OffloadLaunchOp launch) {
  llvm::SmallVector<cir::FuncOp> kernels;
  for (Attribute attr : launch.getKernels()) {
    auto kernel = SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(
        launch, cast<SymbolRefAttr>(attr));
    if (!kernel)
      return {};
    kernels.push_back(kernel);
  }
  return kernels;
}

static StringAttr getKernelName(cir::OffloadLaunchOp launch) {
  return cast<SymbolRefAttr>(launch.getKernels()[0]).getLeafReference();
}

llvm::MapVector<StringAttr, llvm::SmallVector<cir::OffloadLaunchOp>>
cir::collectLaunches(ModuleOp container) {
  llvm::MapVector<StringAttr, llvm::SmallVector<cir::OffloadLaunchOp>> launches;
  container.walk([&](cir::OffloadLaunchOp launch) {
    launches[getKernelName(launch)].push_back(launch);
  });
  return launches;
}

//===----------------------------------------------------------------------===//
// Runtime calls
//===----------------------------------------------------------------------===//
//
// A launch stands for the push configuration call and the stub call, an alloc
// or free for the runtime call. The runtime module keeps `calls`: per callee,
// the attributes of its first call. Lowering calls the one function in `calls`
// that fits the op.

using LookupFn = llvm::function_ref<cir::FuncOp(StringAttr)>;

// cudaMalloc/hipMalloc, or an instantiation of the C++ template shim
// `cudaMalloc<T>(T **, size_t)` that calls it. Itanium mangling only.
static bool isDeviceMalloc(llvm::StringRef callee) {
  if (callee == "cudaMalloc" || callee == "hipMalloc")
    return true;
  if (!callee.starts_with("_Z"))
    return false;
  std::string demangled = llvm::demangle(callee.str());
  return llvm::StringRef(demangled).contains("cudaMalloc<") ||
         llvm::StringRef(demangled).contains("hipMalloc<");
}

static bool isDeviceFree(llvm::StringRef callee) {
  return callee == "cudaFree" || callee == "hipFree";
}

static bool isPushCallConfiguration(llvm::StringRef callee) {
  return callee == "__cudaPushCallConfiguration" ||
         callee == "__hipPushCallConfiguration";
}

static llvm::StringRef getStubKernelName(cir::FuncOp fn) {
  auto attr = fn->getAttrOfType<cir::CUDAKernelNameAttr>(
      cir::CUDAKernelNameAttr::getMnemonic());
  return attr ? attr.getKernelName() : llvm::StringRef();
}

// Whether `fn` can be the callee of the `callAttr` call `op` stands for.
static bool fitsCall(Operation *op, llvm::StringRef callAttr, cir::FuncOp fn) {
  llvm::StringRef name = fn.getSymName();
  if (auto launch = dyn_cast<cir::OffloadLaunchOp>(op))
    return callAttr == kConfigCallAttr
               ? isPushCallConfiguration(name)
               : getStubKernelName(fn) == getKernelName(launch).getValue();
  if (auto alloc = dyn_cast<cir::OffloadAllocOp>(op)) {
    cir::FuncType type = fn.getFunctionType();
    return isDeviceMalloc(name) && type.getNumInputs() == 2 &&
           type.getInput(0) == cir::PointerType::get(alloc.getPtr().getType());
  }
  return isDeviceFree(name);
}

// The one function in `calls` that fits, or null.
static StringAttr findCallee(Operation *op, llvm::StringRef callAttr,
                             DictionaryAttr calls, LookupFn lookup) {
  StringAttr found;
  for (NamedAttribute entry : calls) {
    cir::FuncOp fn = lookup(entry.getName());
    if (!fn || !fitsCall(op, callAttr, fn))
      continue;
    if (found)
      return {};
    found = entry.getName();
  }
  return found;
}

static std::pair<StringAttr, DictionaryAttr> splitCallee(DictionaryAttr call) {
  NamedAttrList attrs(call);
  auto callee = cast<FlatSymbolRefAttr>(attrs.erase("callee"));
  return {callee.getAttr(), attrs.getDictionary(call.getContext())};
}

// Raising keeps the attributes of each call it replaces in `callAttr` on the
// op. Moves them to the returned `calls`; an op keeps only what differs.
static DictionaryAttr
factorCalls(llvm::ArrayRef<std::pair<Operation *, llvm::StringRef>> sites,
            LookupFn lookup, MLIRContext *ctx) {
  NamedAttrList calls;
  for (auto [op, callAttr] : sites) {
    auto [callee, attrs] =
        splitCallee(op->getAttrOfType<DictionaryAttr>(callAttr));
    if (!calls.get(callee))
      calls.append(callee, attrs);
  }
  DictionaryAttr result = calls.getDictionary(ctx);
  for (auto [op, callAttr] : sites) {
    auto [callee, attrs] =
        splitCallee(op->getAttrOfType<DictionaryAttr>(callAttr));
    StringAttr found = findCallee(op, callAttr, result, lookup);
    if (found == callee && result.get(callee) == attrs) {
      op->removeAttr(callAttr);
      continue;
    }
    NamedAttrList own(attrs);
    if (found != callee)
      own.set("callee", callee);
    op->setAttr(callAttr, own.getDictionary(ctx));
  }
  return result;
}

namespace {
struct RuntimeCall {
  FlatSymbolRefAttr callee;
  DictionaryAttr attrs;
  cir::FuncOp fn;
};
} // namespace

static FailureOr<RuntimeCall> getRuntimeCall(Operation *op,
                                             llvm::StringRef callAttr,
                                             DictionaryAttr calls,
                                             LookupFn lookup) {
  auto own = op->getAttrOfType<DictionaryAttr>(callAttr);
  StringAttr callee = own ? own.getAs<StringAttr>("callee") : nullptr;
  if (!callee)
    callee = findCallee(op, callAttr, calls, lookup);
  cir::FuncOp fn = callee ? lookup(callee) : nullptr;
  if (!fn)
    return op->emitOpError() << "has no runtime function to lower to";
  NamedAttrList attrs;
  if (DictionaryAttr known = own ? own : calls.getAs<DictionaryAttr>(callee))
    attrs.assign(known.getValue());
  attrs.erase("callee");
  return RuntimeCall{FlatSymbolRefAttr::get(callee),
                     attrs.getDictionary(op->getContext()), fn};
}

static cir::CallOp createCall(OpBuilder &builder, Location loc,
                              const RuntimeCall &call, Type resultTy,
                              ValueRange args) {
  auto op = cir::CallOp::create(builder, loc, call.callee, resultTy, args);
  if (!call.attrs.empty())
    op->setAttrs(call.attrs);
  op.setCalleeAttr(call.callee);
  return op;
}

//===----------------------------------------------------------------------===//
// cir-offload-raise
//===----------------------------------------------------------------------===//

static cir::FuncOp getStub(cir::CallOp call) {
  if (!call.getCallee())
    return {};
  auto callee = SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(
      call, call.getCalleeAttr());
  if (!callee || getStubKernelName(callee).empty())
    return {};
  return callee;
}

static bool isPushCallConfiguration(cir::CallOp call) {
  std::optional<llvm::StringRef> callee = call.getCallee();
  return callee && isPushCallConfiguration(*callee) &&
         call.getArgOperands().size() == 4 && call->getNumResults() == 1;
}

// Raise the launch CIRGen emits:
//
//   %c = cir.call @__cudaPushCallConfiguration(%grid, %block, %shmem, %stream)
//   %b = cir.cast int_to_bool %c
//   cir.if %b { } else { <loads, pure ops>; cir.call @stub(%args) }
//
// The argument computations move before the launch. Only loads and ops
// without memory effects are moved, so evaluation stays the same: the push
// call does not write user memory.
static bool raiseLaunch(cir::CallOp stubCall, cir::FuncOp stub,
                        llvm::ArrayRef<ModuleOp> devices) {
  auto ifOp = dyn_cast<cir::IfOp>(stubCall->getParentOp());
  if (!ifOp || stubCall->getParentRegion() != &ifOp.getElseRegion() ||
      !ifOp.getElseRegion().hasOneBlock())
    return false;
  Region &thenRegion = ifOp.getThenRegion();
  if (!thenRegion.hasOneBlock() ||
      !llvm::all_of(thenRegion.front(),
                    [](Operation &op) { return isa<cir::YieldOp>(op); }))
    return false;

  auto cast = ifOp.getCondition().getDefiningOp<cir::CastOp>();
  if (!cast || cast.getKind() != cir::CastKind::int_to_bool ||
      !cast->hasOneUse())
    return false;
  auto push = cast.getSrc().getDefiningOp<cir::CallOp>();
  if (!push || !isPushCallConfiguration(push) || !push->hasOneUse())
    return false;

  Block &elseBlock = ifOp.getElseRegion().front();
  for (Operation &op : elseBlock) {
    if (&op == stubCall.getOperation())
      continue;
    if (auto yield = dyn_cast<cir::YieldOp>(op)) {
      if (yield->getNumOperands())
        return false;
      continue;
    }
    if (auto load = dyn_cast<cir::LoadOp>(op)) {
      if (load.getIsVolatile())
        return false;
      continue;
    }
    if (op.getNumRegions() || !isMemoryEffectFree(&op))
      return false;
  }

  MLIRContext *ctx = stubCall.getContext();
  llvm::StringRef kernelName = getStubKernelName(stub);
  llvm::SmallVector<Attribute> kernels;
  for (ModuleOp device : devices) {
    auto kernel = device.lookupSymbol<cir::FuncOp>(kernelName);
    if (!kernel || kernel.getFunctionType().getInputs() !=
                       stub.getFunctionType().getInputs())
      return false;
    kernels.push_back(
        SymbolRefAttr::get(device.getSymNameAttr(),
                           {FlatSymbolRefAttr::get(kernel.getSymNameAttr())}));
  }

  for (Operation &op : llvm::make_early_inc_range(elseBlock))
    if (&op != stubCall.getOperation() && !isa<cir::YieldOp>(op))
      op.moveBefore(ifOp);

  OpBuilder builder(ifOp);
  OperandRange config = push.getArgOperands();
  auto launch = cir::OffloadLaunchOp::create(
      builder, stubCall.getLoc(), ArrayAttr::get(ctx, kernels), config[0],
      config[1], config[2], config[3], stubCall.getArgOperands());
  launch->setAttr(kConfigCallAttr, push->getAttrDictionary());
  launch->setAttr(kStubCallAttr, stubCall->getAttrDictionary());

  ifOp.erase();
  cast.erase();
  push.erase();
  return true;
}

// `status = malloc(slot, size)` becomes `ptr, status = alloc(size)` and a
// store of `ptr` to `slot`.
static bool raiseAlloc(cir::CallOp call) {
  std::optional<llvm::StringRef> callee = call.getCallee();
  if (!callee || !isDeviceMalloc(*callee) ||
      call.getArgOperands().size() != 2 || call.getNumResults() != 1 ||
      !isa<cir::IntType>(call.getResult().getType()))
    return false;
  Value slot = call.getArgOperands()[0];
  Value size = call.getArgOperands()[1];
  auto slotTy = dyn_cast<cir::PointerType>(slot.getType());
  auto ptrTy =
      slotTy ? dyn_cast<cir::PointerType>(slotTy.getPointee()) : nullptr;
  if (!ptrTy || !isa<cir::IntType>(size.getType()))
    return false;

  OpBuilder builder(call);
  auto alloc = cir::OffloadAllocOp::create(builder, call.getLoc(), ptrTy,
                                           call.getResult().getType(), size);
  alloc->setAttr(kRuntimeCallAttr, call->getAttrDictionary());
  cir::StoreOp::create(builder, call.getLoc(), alloc.getPtr(), slot);
  call.getResult().replaceAllUsesWith(alloc.getStatus());
  call.erase();
  return true;
}

static bool raiseFree(cir::CallOp call) {
  std::optional<llvm::StringRef> callee = call.getCallee();
  if (!callee || !isDeviceFree(*callee) || call.getArgOperands().size() != 1 ||
      call.getNumResults() != 1 ||
      !isa<cir::PointerType>(call.getArgOperands()[0].getType()) ||
      !isa<cir::IntType>(call.getResult().getType()))
    return false;
  OpBuilder builder(call);
  auto free = cir::OffloadFreeOp::create(builder, call.getLoc(),
                                         call.getResult().getType(),
                                         call.getArgOperands()[0]);
  free->setAttr(kRuntimeCallAttr, call->getAttrDictionary());
  call.getResult().replaceAllUsesWith(free.getStatus());
  call.erase();
  return true;
}

// A use of a stub that cannot launch the kernel from outside the container.
static bool isClosedStubUse(const SymbolTable::SymbolUse &use, cir::FuncOp stub,
                            ModuleOp container) {
  Operation *user = use.getUser();
  if (stub->isProperAncestor(user))
    return true;
  // HIP: the kernel handle is a global holding the stub address. It is closed
  // when only the stub itself reads it.
  if (auto handle = dyn_cast<cir::GlobalOp>(user)) {
    if (!cir::isLocalLinkage(handle.getLinkage()))
      return false;
    auto uses = SymbolTable::getSymbolUses(handle, container);
    return uses && llvm::all_of(*uses, [&](const SymbolTable::SymbolUse &u) {
             return stub->isProperAncestor(u.getUser());
           });
  }
  return false;
}

static bool hasClosedLaunches(cir::FuncOp stub, ModuleOp container,
                              llvm::ArrayRef<cir::FuncOp> kernels) {
  if (!cir::isLocalLinkage(stub.getLinkage()))
    return false;
  auto uses = SymbolTable::getSymbolUses(stub, container);
  if (!uses || !llvm::all_of(*uses, [&](const SymbolTable::SymbolUse &use) {
        return isClosedStubUse(use, stub, container);
      }))
    return false;
  // A reference from device code is a launch or an address we cannot follow.
  return llvm::all_of(kernels, [](cir::FuncOp kernel) {
    auto uses =
        SymbolTable::getSymbolUses(kernel, kernel->getParentOfType<ModuleOp>());
    return uses && uses->empty();
  });
}

static bool isKernel(cir::FuncOp fn) {
  cir::CallingConv cc = fn.getCallingConv();
  return cc == cir::CallingConv::PTXKernel ||
         cc == cir::CallingConv::AMDGPUKernel;
}

// Moves `roots`, and what only they reference, to the runtime module at the end
// of `container`. A symbol stays when something that stays uses it or when it
// references a definition that stays. A declaration that stays and is
// referenced from the runtime module is copied into it.
static void buildRuntimeModule(ModuleOp container,
                               llvm::ArrayRef<Operation *> roots,
                               llvm::ArrayRef<NamedAttribute> hostAttrs,
                               NamedAttrList saved) {
  MLIRContext *ctx = container.getContext();
  Block *body = container.getBody();
  SymbolTable table(container);
  llvm::DenseMap<Operation *, llvm::SmallVector<Operation *>> refs, users;
  for (Operation &op : *body) {
    if (isa<ModuleOp>(op))
      continue;
    std::optional<SymbolTable::UseRange> uses = SymbolTable::getSymbolUses(&op);
    if (!uses)
      continue;
    for (const SymbolTable::SymbolUse &use : *uses) {
      Operation *symbol = table.lookup(use.getSymbolRef().getRootReference());
      if (!symbol || symbol == &op || isa<ModuleOp>(symbol))
        continue;
      refs[&op].push_back(symbol);
      users[symbol].push_back(&op);
    }
  }

  llvm::SetVector<Operation *> moved;
  moved.insert(roots.begin(), roots.end());
  for (size_t i = 0; i != moved.size(); ++i)
    for (Operation *ref : refs.lookup(moved[i]))
      moved.insert(ref);
  auto isDeclaration = [](Operation *op) {
    auto symbol = dyn_cast<SymbolOpInterface>(op);
    return symbol && symbol.isDeclaration();
  };
  auto mustStay = [&](Operation *op) {
    return llvm::any_of(
               users.lookup(op),
               [&](Operation *user) { return !moved.contains(user); }) ||
           llvm::any_of(refs.lookup(op), [&](Operation *ref) {
             return !moved.contains(ref) && !isDeclaration(ref);
           });
  };
  for (bool changed = true; changed;) {
    llvm::SmallVector<Operation *> stay(
        llvm::make_filter_range(moved, mustStay));
    changed = !stay.empty();
    for (Operation *op : stay)
      moved.remove(op);
  }
  llvm::SmallPtrSet<Operation *, 8> copied;
  for (Operation *op : moved)
    for (Operation *ref : refs.lookup(op))
      if (!moved.contains(ref))
        copied.insert(ref);

  // Lowering puts a moved symbol back after the last of the symbols that
  // preceded it and are still there.
  NamedAttrList after;
  llvm::SmallVector<Attribute> between;
  for (Operation &op : *body) {
    auto symbol = dyn_cast<SymbolOpInterface>(op);
    if (!symbol || isa<ModuleOp>(op))
      continue;
    if (!moved.contains(&op)) {
      between.push_back(symbol.getNameAttr());
      continue;
    }
    if (!between.empty())
      after.append(symbol.getNameAttr(), ArrayAttr::get(ctx, between));
    between.clear();
  }
  if (!after.empty())
    saved.append("after", after.getDictionary(ctx));

  OpBuilder builder = OpBuilder::atBlockEnd(body);
  auto runtime = ModuleOp::create(builder, container.getLoc());
  Block *runtimeBody = runtime.getBody();
  for (Operation &op : llvm::make_early_inc_range(*body)) {
    if (copied.contains(&op))
      runtimeBody->push_back(op.clone());
    else if (moved.contains(&op))
      op.moveBefore(runtimeBody, runtimeBody->end());
  }
  runtime->setAttrs(hostAttrs);
  runtime.setSymName(kRuntimeModuleName);
  runtime->setAttr(kSavedAttr, saved.getDictionary(ctx));
  LDBG() << "moved " << moved.size() << " symbol(s) to the runtime module, "
         << copied.size() << " copied";
}

namespace {
struct OffloadRaisePass : public impl::OffloadRaiseBase<OffloadRaisePass> {
  using OffloadRaiseBase::OffloadRaiseBase;
  void runOnOperation() override;
};
} // namespace

void OffloadRaisePass::runOnOperation() {
  ModuleOp container = getOperation();
  if (!cir::isOffloadContainer(container) ||
      cir::isLinkedOffloadContainer(container))
    return;
  MLIRContext *ctx = &getContext();
  ModuleOp host = cir::getOffloadContainerHostModule(container);
  llvm::SmallVector<ModuleOp> devices =
      cir::getOffloadContainerDeviceModules(container);

  // What lowering needs to rebuild the flat container.
  NamedAttrList saved;
  saved.append("container", container->getAttrDictionary());
  if (StringAttr name = host.getSymNameAttr())
    saved.append("host", name);
  llvm::SmallVector<Attribute> deviceNames;
  for (ModuleOp device : devices)
    deviceNames.push_back(device.getSymNameAttr()
                              ? Attribute(device.getSymNameAttr())
                              : Attribute(UnitAttr::get(ctx)));
  saved.append("devices", ArrayAttr::get(ctx, deviceNames));
  llvm::SmallVector<NamedAttribute> hostAttrs;
  for (NamedAttribute attr : host->getAttrs())
    if (attr.getName() != SymbolTable::getSymbolAttrName())
      hostAttrs.push_back(attr);

  // Host symbols and device module names share one table once linked; a name
  // that is not a C identifier cannot collide.
  for (auto [i, device] : llvm::enumerate(devices))
    device.setSymName(("cir.device." + llvm::Twine(i)).str());

  // The data layout stays behind: DLTI would require every device layout to
  // combine with it.
  for (NamedAttribute attr : hostAttrs) {
    if (attr.getName() == cir::CIRDialect::getOffloadKindAttrName() ||
        attr.getName() == DLTIDialect::kDataLayoutAttrName)
      continue;
    container->setAttr(attr.getName(), attr.getValue());
  }
  container->setAttr(cir::CIRDialect::getOffloadLinkedAttrName(),
                     UnitAttr::get(ctx));
  Block *body = container.getBody();
  body->getOperations().splice(Block::iterator(host),
                               host.getBody()->getOperations());
  host.erase();

  llvm::SmallVector<std::pair<cir::CallOp, cir::FuncOp>> launchSites;
  for (auto fn : body->getOps<cir::FuncOp>())
    fn.walk([&](cir::CallOp call) {
      if (cir::FuncOp stub = getStub(call))
        launchSites.push_back({call, stub});
    });
  unsigned numRaised = 0;
  for (auto [call, stub] : launchSites)
    numRaised += raiseLaunch(call, stub, devices);
  LDBG() << "raised " << numRaised << " of " << launchSites.size()
         << " launch(es)";

  llvm::SmallVector<cir::CallOp> runtimeCalls;
  for (auto fn : body->getOps<cir::FuncOp>())
    fn.walk([&](cir::CallOp call) { runtimeCalls.push_back(call); });
  for (cir::CallOp call : runtimeCalls)
    if (!raiseAlloc(call))
      raiseFree(call);

  llvm::SmallVector<std::pair<Operation *, llvm::StringRef>> sites;
  container.walk([&](Operation *op) {
    for (llvm::StringRef callAttr :
         {kConfigCallAttr, kStubCallAttr, kRuntimeCallAttr})
      if (op->hasAttr(callAttr))
        sites.push_back({op, callAttr});
  });
  auto lookup = [&](StringAttr name) {
    return container.lookupSymbol<cir::FuncOp>(name);
  };
  DictionaryAttr calls = factorCalls(sites, lookup, ctx);
  if (!calls.empty())
    saved.append("calls", calls);

  llvm::SmallVector<Operation *> roots;
  llvm::SmallPtrSet<Operation *, 16> withStub;
  for (auto stub : body->getOps<cir::FuncOp>()) {
    llvm::StringRef kernelName = getStubKernelName(stub);
    if (kernelName.empty())
      continue;
    roots.push_back(stub);
    llvm::SmallVector<cir::FuncOp> kernels;
    for (ModuleOp device : devices)
      if (auto kernel = device.lookupSymbol<cir::FuncOp>(kernelName)) {
        kernels.push_back(kernel);
        withStub.insert(kernel);
      }
    bool closed = closedWorld && kernels.size() == devices.size() &&
                  hasClosedLaunches(stub, container, kernels);
    LDBG() << "kernel '" << kernelName << "': " << (closed ? "closed" : "open");
    if (closed)
      for (cir::FuncOp kernel : kernels)
        if (kernel.isPublic())
          kernel.setVisibility(SymbolTable::Visibility::Nested);
  }

  for (NamedAttribute entry : calls)
    if (cir::FuncOp fn = lookup(entry.getName()))
      roots.push_back(fn);
  buildRuntimeModule(container, roots, hostAttrs, saved);

  // A kernel without a host stub cannot be launched from the host. CIRGen
  // emits no stub for an internal kernel this TU never launches.
  if (!closedWorld)
    return;
  for (ModuleOp device : devices)
    for (auto kernel : device.getOps<cir::FuncOp>()) {
      if (!isKernel(kernel) || !kernel.isPublic() || withStub.contains(kernel))
        continue;
      auto uses = SymbolTable::getSymbolUses(kernel, device);
      if (uses && uses->empty())
        kernel.setVisibility(SymbolTable::Visibility::Nested);
    }
}

//===----------------------------------------------------------------------===//
// cir-offload-lower
//===----------------------------------------------------------------------===//

// The computations of `launch`'s arguments that sit right before it and feed
// nothing else: raising hoisted them out of the launch's `else` region.
static llvm::SmallVector<Operation *>
collectArgComputations(cir::OffloadLaunchOp launch) {
  llvm::SmallPtrSet<Operation *, 8> sunk;
  llvm::SmallVector<Operation *> ops;
  unsigned firstArg = launch->getNumOperands() - launch.getArgs().size();
  for (Operation *op = launch->getPrevNode(); op; op = op->getPrevNode()) {
    if (!isa<cir::LoadOp>(op) &&
        (op->getNumRegions() || !isMemoryEffectFree(op)))
      break;
    if (op->use_empty())
      break;
    bool onlyFeedsArgs = llvm::all_of(op->getUses(), [&](OpOperand &use) {
      if (use.getOwner() == launch.getOperation())
        return use.getOperandNumber() >= firstArg;
      return sunk.contains(use.getOwner());
    });
    if (!onlyFeedsArgs)
      break;
    sunk.insert(op);
    ops.push_back(op);
  }
  return ops;
}

static LogicalResult lowerLaunch(cir::OffloadLaunchOp launch,
                                 DictionaryAttr calls, LookupFn lookup) {
  FailureOr<RuntimeCall> config =
      getRuntimeCall(launch, kConfigCallAttr, calls, lookup);
  FailureOr<RuntimeCall> stub =
      getRuntimeCall(launch, kStubCallAttr, calls, lookup);
  if (failed(config) || failed(stub))
    return failure();
  MLIRContext *ctx = launch.getContext();
  Location loc = launch.getLoc();
  llvm::SmallVector<Operation *> argOps = collectArgComputations(launch);

  OpBuilder builder(launch);
  cir::CallOp push = createCall(
      builder, loc, *config, config->fn.getFunctionType().getReturnType(),
      ValueRange{launch.getGrid(), launch.getBlock(), launch.getSharedMem(),
                 launch.getStream()});
  auto cond = cir::CastOp::create(builder, loc, cir::BoolType::get(ctx),
                                  cir::CastKind::int_to_bool, push.getResult());
  cir::CallOp stubCall;
  cir::IfOp::create(
      builder, loc, cond, /*withElseRegion=*/true,
      [&](OpBuilder &b, Location l) { cir::YieldOp::create(b, l); },
      [&](OpBuilder &b, Location l) {
        stubCall = createCall(b, loc, *stub, cir::VoidType::get(ctx),
                              launch.getArgs());
        cir::YieldOp::create(b, l);
      });
  for (Operation *op : llvm::reverse(argOps))
    op->moveBefore(stubCall);
  launch.erase();
  return success();
}

static LogicalResult lowerAlloc(cir::OffloadAllocOp alloc, DictionaryAttr calls,
                                LookupFn lookup) {
  FailureOr<RuntimeCall> runtimeCall =
      getRuntimeCall(alloc, kRuntimeCallAttr, calls, lookup);
  if (failed(runtimeCall))
    return failure();
  Location loc = alloc.getLoc();
  OpBuilder builder(alloc);
  // Raising stored the pointer right after the allocation. Without that store
  // (the slot was promoted), go through a new slot.
  auto store = dyn_cast_or_null<cir::StoreOp>(alloc->getNextNode());
  bool fromRaise = store && store.getValue() == alloc.getPtr() &&
                   alloc.getPtr().hasOneUse() && !store.getIsVolatile();
  Value slot;
  if (fromRaise) {
    slot = store.getAddr();
  } else {
    cir::PointerType ptrTy = alloc.getPtr().getType();
    auto fn = alloc->getParentOfType<cir::FuncOp>();
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(&fn.getBody().front());
    slot = cir::AllocaOp::create(
        builder, loc, cir::PointerType::get(ptrTy), "offload.alloc.slot",
        builder.getI64IntegerAttr(
            DataLayout::closest(alloc).getTypeABIAlignment(ptrTy)));
  }
  cir::CallOp call =
      createCall(builder, loc, *runtimeCall, alloc.getStatus().getType(),
                 ValueRange{slot, alloc.getSize()});
  alloc.getStatus().replaceAllUsesWith(call.getResult());
  if (fromRaise) {
    store.erase();
  } else {
    auto load = cir::LoadOp::create(builder, loc, slot);
    alloc.getPtr().replaceAllUsesWith(load);
  }
  alloc.erase();
  return success();
}

static LogicalResult lowerFree(cir::OffloadFreeOp free, DictionaryAttr calls,
                               LookupFn lookup) {
  FailureOr<RuntimeCall> runtimeCall =
      getRuntimeCall(free, kRuntimeCallAttr, calls, lookup);
  if (failed(runtimeCall))
    return failure();
  OpBuilder builder(free);
  cir::CallOp call =
      createCall(builder, free.getLoc(), *runtimeCall,
                 free.getStatus().getType(), ValueRange{free.getPtr()});
  free.getStatus().replaceAllUsesWith(call.getResult());
  free.erase();
  return success();
}

// Puts the runtime module's symbols back into `host`, each after the last of
// the symbols that preceded it and are still there. A copy of a symbol `host`
// still has is dropped. Returns the symbols put back.
static llvm::SmallVector<Operation *>
restoreRuntimeSymbols(ModuleOp runtime, ModuleOp host, DictionaryAttr after) {
  Block *hostBody = host.getBody();
  llvm::StringMap<Operation *> placed;
  for (Operation &op : *hostBody)
    if (auto symbol = dyn_cast<SymbolOpInterface>(op))
      placed[symbol.getName()] = &op;

  llvm::SmallVector<Operation *> restored;
  Operation *prev = nullptr;
  for (Operation &op : llvm::make_early_inc_range(*runtime.getBody())) {
    auto symbol = dyn_cast<SymbolOpInterface>(op);
    if (symbol && placed.contains(symbol.getName())) {
      op.erase();
      continue;
    }
    Operation *anchor = prev;
    if (auto names = symbol && after ? after.getAs<ArrayAttr>(symbol.getName())
                                     : ArrayAttr())
      for (Attribute name : llvm::reverse(names))
        if (Operation *found =
                placed.lookup(cast<StringAttr>(name).getValue())) {
          anchor = found;
          break;
        }
    if (anchor)
      op.moveAfter(anchor);
    else
      op.moveBefore(hostBody, hostBody->begin());
    if (symbol)
      placed[symbol.getName()] = &op;
    restored.push_back(&op);
    prev = &op;
  }
  return restored;
}

// Symbol-dce did not see the launches that use a stub. Erase what it would
// have: restored symbols that are not stubs of `launched` kernels, are
// discardable and that nothing live uses.
static void eraseDeadRuntimeSymbols(ModuleOp host,
                                    llvm::ArrayRef<Operation *> restored,
                                    const llvm::StringSet<> &launched) {
  llvm::SmallPtrSet<Operation *, 16> candidates(llvm::from_range, restored);
  SymbolTable table(host);
  llvm::SmallPtrSet<Operation *, 16> live;
  llvm::SmallVector<Operation *> worklist;
  auto markUses = [&](Operation *user) {
    std::optional<SymbolTable::UseRange> uses =
        SymbolTable::getSymbolUses(user);
    if (!uses)
      return;
    for (const SymbolTable::SymbolUse &use : *uses) {
      Operation *symbol = table.lookup(use.getSymbolRef().getRootReference());
      if (symbol && candidates.contains(symbol) && live.insert(symbol).second)
        worklist.push_back(symbol);
    }
  };
  for (Operation &op : *host.getBody())
    if (!candidates.contains(&op))
      markUses(&op);
  for (Operation *op : restored) {
    auto fn = dyn_cast<cir::FuncOp>(op);
    bool launchedStub = fn && launched.contains(getStubKernelName(fn));
    if ((launchedStub || !cast<SymbolOpInterface>(op).canDiscardOnUseEmpty()) &&
        live.insert(op).second)
      worklist.push_back(op);
  }
  while (!worklist.empty())
    markUses(worklist.pop_back_val());
  for (Operation *op : restored)
    if (!live.contains(op)) {
      LDBG() << "erasing unused " << cast<SymbolOpInterface>(op).getName();
      op->erase();
    }
}

namespace {
struct OffloadLowerPass : public impl::OffloadLowerBase<OffloadLowerPass> {
  void runOnOperation() override;
};
} // namespace

void OffloadLowerPass::runOnOperation() {
  ModuleOp container = getOperation();
  if (!cir::isLinkedOffloadContainer(container))
    return;
  MLIRContext *ctx = &getContext();
  ModuleOp runtime = cir::getOffloadRuntimeModule(container);
  auto saved =
      runtime ? runtime->getAttrOfType<DictionaryAttr>(kSavedAttr) : nullptr;
  if (!saved) {
    container.emitOpError("linked container without a runtime module");
    return signalPassFailure();
  }
  auto calls = saved.getAs<DictionaryAttr>("calls");
  if (!calls)
    calls = DictionaryAttr::get(ctx);
  auto lookup = [&](StringAttr name) -> cir::FuncOp {
    if (auto fn = runtime.lookupSymbol<cir::FuncOp>(name))
      return fn;
    return container.lookupSymbol<cir::FuncOp>(name);
  };

  llvm::SmallVector<Operation *> raised;
  container.walk([&](Operation *op) {
    if (isa<cir::OffloadLaunchOp, cir::OffloadAllocOp, cir::OffloadFreeOp>(op))
      raised.push_back(op);
  });
  llvm::StringSet<> launched;
  for (Operation *op : raised) {
    LogicalResult result = success();
    if (auto launch = dyn_cast<cir::OffloadLaunchOp>(op)) {
      launched.insert(getKernelName(launch).getValue());
      result = lowerLaunch(launch, calls, lookup);
    } else if (auto alloc = dyn_cast<cir::OffloadAllocOp>(op)) {
      result = lowerAlloc(alloc, calls, lookup);
    } else {
      result = lowerFree(cast<cir::OffloadFreeOp>(op), calls, lookup);
    }
    if (failed(result))
      return signalPassFailure();
  }

  auto names = saved.getAs<ArrayAttr>("devices");
  for (auto [i, device] :
       llvm::enumerate(cir::getOffloadContainerDeviceModules(container))) {
    for (auto kernel : device.getOps<cir::FuncOp>())
      if (isKernel(kernel) && kernel.isNested())
        kernel.setVisibility(SymbolTable::Visibility::Public);
    if (names && i < names.size())
      if (auto name = dyn_cast<StringAttr>(names[i]))
        device.setSymName(name.getValue());
  }

  Block *body = container.getBody();
  OpBuilder builder = OpBuilder::atBlockBegin(body);
  auto host = ModuleOp::create(builder, container.getLoc());
  for (Operation &op : llvm::make_early_inc_range(*body))
    if (!isa<ModuleOp>(op))
      op.moveBefore(host.getBody(), host.getBody()->end());
  llvm::SmallVector<Operation *> restored = restoreRuntimeSymbols(
      runtime, host, saved.getAs<DictionaryAttr>("after"));

  NamedAttrList hostAttrs(runtime->getAttrDictionary());
  hostAttrs.erase(kSavedAttr);
  hostAttrs.erase(SymbolTable::getSymbolAttrName());
  if (auto name = saved.getAs<StringAttr>("host"))
    hostAttrs.set(SymbolTable::getSymbolAttrName(), name);
  host->setAttrs(hostAttrs.getDictionary(ctx));
  runtime.erase();
  auto containerAttrs = saved.getAs<DictionaryAttr>("container");
  container->setAttrs(
      containerAttrs
          ? containerAttrs
          : DictionaryAttr::get(
                ctx,
                {NamedAttribute(cir::CIRDialect::getOffloadContainerAttrName(),
                                UnitAttr::get(ctx))}));
  eraseDeadRuntimeSymbols(host, restored, launched);
}

//===----------------------------------------------------------------------===//
// cir-offload-sccp
//===----------------------------------------------------------------------===//

namespace {
struct OffloadSCCPPass : public impl::OffloadSCCPBase<OffloadSCCPPass> {
  void runOnOperation() override;
};
} // namespace

// Swap kernels[0] and kernels[i], making the copy in device module `i` the
// callee.
static void swapCallee(cir::OffloadLaunchOp launch, size_t i) {
  if (i == 0 || i >= launch.getKernels().size())
    return;
  llvm::SmallVector<Attribute> kernels(launch.getKernels().getValue());
  std::swap(kernels[0], kernels[i]);
  launch.setKernelsAttr(ArrayAttr::get(launch.getContext(), kernels));
}

void OffloadSCCPPass::runOnOperation() {
  ModuleOp container = getOperation();
  OpPassManager pm(ModuleOp::getOperationName());
  pm.addPass(createSCCPPass());
  size_t numDevices =
      cir::isLinkedOffloadContainer(container)
          ? cir::getOffloadContainerDeviceModules(container).size()
          : 1;
  // CallOpInterface names one callee: run once per device module.
  for (size_t i = 0; i != numDevices; ++i) {
    container.walk([&](cir::OffloadLaunchOp l) { swapCallee(l, i); });
    if (failed(runPipeline(pm, container)))
      return signalPassFailure();
    container.walk([&](cir::OffloadLaunchOp l) { swapCallee(l, i); });
  }
}

std::unique_ptr<Pass> mlir::createOffloadRaisePass() {
  return std::make_unique<OffloadRaisePass>();
}

std::unique_ptr<Pass> mlir::createOffloadRaisePass(bool closedWorld) {
  OffloadRaiseOptions options;
  options.closedWorld = closedWorld;
  return std::make_unique<OffloadRaisePass>(options);
}

std::unique_ptr<Pass> mlir::createOffloadLowerPass() {
  return std::make_unique<OffloadLowerPass>();
}

std::unique_ptr<Pass> mlir::createOffloadSCCPPass() {
  return std::make_unique<OffloadSCCPPass>();
}
