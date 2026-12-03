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
//     a kernel with a downward reference @"cir.device.N"::@kernel;
//   * each launch site CIRGen emitted becomes a cir.offload.launch;
//   * a kernel whose launches are all raised gets `nested` visibility.
//
// Stock sccp and symbol-dce then do kernel argument propagation and dead kernel
// elimination. cir-offload-lower restores the flat container.
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Transforms/OffloadOpt/OffloadLaunch.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/Passes.h"
#include "llvm/Support/DebugLog.h"

#define DEBUG_TYPE "cir-offload-launch"

namespace mlir {
#define GEN_PASS_DECL_OFFLOADRAISE
#define GEN_PASS_DEF_OFFLOADRAISE
#define GEN_PASS_DEF_OFFLOADLOWER
#define GEN_PASS_DEF_OFFLOADSCCP
#include "clang/CIR/Dialect/Passes.h.inc"
} // namespace mlir

using namespace mlir;

static constexpr llvm::StringLiteral kConfigCallAttr = "cir.offload.config_call";
static constexpr llvm::StringLiteral kStubCallAttr = "cir.offload.stub_call";
static constexpr llvm::StringLiteral kVisibilityAttr = "cir.offload.visibility";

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

llvm::MapVector<StringAttr, llvm::SmallVector<cir::OffloadLaunchOp>>
cir::collectLaunches(ModuleOp container) {
  llvm::MapVector<StringAttr, llvm::SmallVector<cir::OffloadLaunchOp>> launches;
  container.walk([&](cir::OffloadLaunchOp launch) {
    launches[launch.getStubAttr().getAttr()].push_back(launch);
  });
  return launches;
}

//===----------------------------------------------------------------------===//
// cir-offload-raise
//===----------------------------------------------------------------------===//

static cir::FuncOp getStub(cir::CallOp call) {
  if (!call.getCallee())
    return {};
  auto callee =
      SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(call, call.getCalleeAttr());
  if (!callee || !callee->hasAttr(cir::CUDAKernelNameAttr::getMnemonic()))
    return {};
  return callee;
}

static llvm::StringRef getKernelName(cir::FuncOp stub) {
  return stub
      ->getAttrOfType<cir::CUDAKernelNameAttr>(
          cir::CUDAKernelNameAttr::getMnemonic())
      .getKernelName();
}

static bool isPushCallConfiguration(cir::CallOp call) {
  std::optional<llvm::StringRef> callee = call.getCallee();
  return callee &&
         (*callee == "__cudaPushCallConfiguration" ||
          *callee == "__hipPushCallConfiguration") &&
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
  llvm::StringRef kernelName = getKernelName(stub);
  llvm::SmallVector<Attribute> kernels;
  for (ModuleOp device : devices) {
    auto kernel = device.lookupSymbol<cir::FuncOp>(kernelName);
    if (!kernel || kernel.getFunctionType().getInputs() !=
                       stub.getFunctionType().getInputs())
      return false;
    kernels.push_back(SymbolRefAttr::get(
        device.getSymNameAttr(),
        {FlatSymbolRefAttr::get(kernel.getSymNameAttr())}));
  }

  for (Operation &op : llvm::make_early_inc_range(elseBlock))
    if (&op != stubCall.getOperation() && !isa<cir::YieldOp>(op))
      op.moveBefore(ifOp);

  OpBuilder builder(ifOp);
  OperandRange config = push.getArgOperands();
  auto launch = cir::OffloadLaunchOp::create(
      builder, stubCall.getLoc(), ArrayAttr::get(ctx, kernels),
      FlatSymbolRefAttr::get(stub.getSymNameAttr()), config[0], config[1],
      config[2], config[3], stubCall.getArgOperands());
  // Kept so that lowering gives back the exact calls.
  launch->setAttr(kConfigCallAttr, push->getAttrDictionary());
  launch->setAttr(kStubCallAttr, stubCall->getAttrDictionary());

  ifOp.erase();
  cast.erase();
  push.erase();
  return true;
}

// A use of a stub that cannot launch the kernel from outside the container.
static bool isClosedStubUse(const SymbolTable::SymbolUse &use, cir::FuncOp stub,
                            ModuleOp container) {
  Operation *user = use.getUser();
  if (stub->isProperAncestor(user))
    return true;
  if (auto launch = dyn_cast<cir::OffloadLaunchOp>(user))
    return launch.getStub() == stub.getSymName();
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
    auto uses = SymbolTable::getSymbolUses(
        kernel, kernel->getParentOfType<ModuleOp>());
    return uses && uses->empty();
  });
}

static void setVisibility(cir::FuncOp kernel,
                          SymbolTable::Visibility visibility) {
  SymbolTable::Visibility old = kernel.getVisibility();
  if (old == visibility)
    return;
  if (!kernel->hasAttr(kVisibilityAttr))
    kernel->setAttr(kVisibilityAttr,
                    StringAttr::get(kernel.getContext(),
                                    old == SymbolTable::Visibility::Public
                                        ? "public"
                                        : old == SymbolTable::Visibility::Nested
                                              ? "nested"
                                              : "private"));
  kernel.setVisibility(visibility);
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
  llvm::SmallVector<Attribute> deviceNames;
  for (ModuleOp device : devices)
    deviceNames.push_back(device.getSymNameAttr()
                              ? Attribute(device.getSymNameAttr())
                              : Attribute(UnitAttr::get(ctx)));
  NamedAttrList saved;
  saved.append("container", container->getAttrDictionary());
  saved.append("host", host->getAttrDictionary());
  saved.append("devices", ArrayAttr::get(ctx, deviceNames));

  // Host symbols and device module names share one table once linked; a name
  // that is not a C identifier cannot collide.
  for (auto [i, device] : llvm::enumerate(devices))
    device.setSymName(("cir.device." + llvm::Twine(i)).str());

  // The data layout stays behind: DLTI would require every device layout to
  // combine with it.
  for (NamedAttribute attr : host->getAttrs()) {
    if (attr.getName() == SymbolTable::getSymbolAttrName() ||
        attr.getName() == cir::CIRDialect::getOffloadKindAttrName() ||
        attr.getName() == DLTIDialect::kDataLayoutAttrName)
      continue;
    container->setAttr(attr.getName(), attr.getValue());
  }
  container->setAttr(cir::CIRDialect::getOffloadLinkedAttrName(),
                     saved.getDictionary(ctx));
  Block *body = container.getBody();
  body->getOperations().splice(Block::iterator(host),
                               host.getBody()->getOperations());
  host.erase();

  llvm::SmallVector<std::pair<cir::CallOp, cir::FuncOp>> sites;
  for (auto fn : body->getOps<cir::FuncOp>())
    fn.walk([&](cir::CallOp call) {
      if (cir::FuncOp stub = getStub(call))
        sites.push_back({call, stub});
    });
  unsigned numRaised = 0;
  for (auto [call, stub] : sites)
    numRaised += raiseLaunch(call, stub, devices);
  LDBG() << "raised " << numRaised << " of " << sites.size() << " launch(es)";

  llvm::SmallPtrSet<Operation *, 16> withStub;
  for (auto stub : body->getOps<cir::FuncOp>()) {
    if (!stub->hasAttr(cir::CUDAKernelNameAttr::getMnemonic()))
      continue;
    llvm::SmallVector<cir::FuncOp> kernels;
    for (ModuleOp device : devices)
      if (auto kernel = device.lookupSymbol<cir::FuncOp>(getKernelName(stub))) {
        kernels.push_back(kernel);
        withStub.insert(kernel);
      }
    bool closed = closedWorld && kernels.size() == devices.size() &&
                  hasClosedLaunches(stub, container, kernels);
    LDBG() << "kernel '" << getKernelName(stub) << "': "
           << (closed ? "closed" : "open");
    // A private symbol cannot be referenced from outside its module.
    for (cir::FuncOp kernel : kernels)
      setVisibility(kernel, closed ? SymbolTable::Visibility::Nested
                                   : SymbolTable::Visibility::Public);
  }

  // A kernel without a host stub cannot be launched from the host. CIRGen
  // emits no stub for an internal kernel this TU never launches.
  if (!closedWorld)
    return;
  for (ModuleOp device : devices)
    for (auto kernel : device.getOps<cir::FuncOp>()) {
      cir::CallingConv cc = kernel.getCallingConv();
      if ((cc != cir::CallingConv::PTXKernel &&
           cc != cir::CallingConv::AMDGPUKernel) ||
          withStub.contains(kernel))
        continue;
      auto uses = SymbolTable::getSymbolUses(kernel, device);
      if (uses && uses->empty())
        setVisibility(kernel, SymbolTable::Visibility::Nested);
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
    if (!isa<cir::LoadOp>(op) && (op->getNumRegions() || !isMemoryEffectFree(op)))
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

static void lowerLaunch(cir::OffloadLaunchOp launch) {
  MLIRContext *ctx = launch.getContext();
  Location loc = launch.getLoc();
  auto configAttrs = launch->getAttrOfType<DictionaryAttr>(kConfigCallAttr);
  auto stubAttrs = launch->getAttrOfType<DictionaryAttr>(kStubCallAttr);
  auto configCallee =
      configAttrs ? configAttrs.getAs<FlatSymbolRefAttr>("callee") : nullptr;
  // A hand-written launch: use whichever runtime is declared.
  if (!configCallee) {
    llvm::StringRef hip = "__hipPushCallConfiguration";
    configCallee = FlatSymbolRefAttr::get(
        ctx, SymbolTable::lookupNearestSymbolFrom(launch,
                                                  StringAttr::get(ctx, hip))
                 ? hip
                 : "__cudaPushCallConfiguration");
  }
  auto configFn =
      SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(launch, configCallee);
  assert(configFn && "launch configuration function not found");

  llvm::SmallVector<Operation *> argOps = collectArgComputations(launch);

  OpBuilder builder(launch);
  auto push = cir::CallOp::create(
      builder, loc, configCallee, configFn.getFunctionType().getReturnType(),
      ValueRange{launch.getGrid(), launch.getBlock(), launch.getSharedMem(),
                 launch.getStream()});
  if (configAttrs)
    push->setAttrs(configAttrs);
  auto cond = cir::CastOp::create(builder, loc, cir::BoolType::get(ctx),
                                  cir::CastKind::int_to_bool, push.getResult());
  cir::CallOp stubCall;
  cir::IfOp::create(
      builder, loc, cond, /*withElseRegion=*/true,
      [&](OpBuilder &b, Location l) { cir::YieldOp::create(b, l); },
      [&](OpBuilder &b, Location l) {
        stubCall = cir::CallOp::create(b, loc, launch.getStubAttr(),
                                       cir::VoidType::get(ctx),
                                       launch.getArgs());
        if (stubAttrs)
          stubCall->setAttrs(stubAttrs);
        stubCall.setCalleeAttr(launch.getStubAttr());
        cir::YieldOp::create(b, l);
      });
  for (Operation *op : llvm::reverse(argOps))
    op->moveBefore(stubCall);
  launch.erase();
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
  auto saved = container->getAttrOfType<DictionaryAttr>(
      cir::CIRDialect::getOffloadLinkedAttrName());
  if (!saved) {
    container.emitOpError("linked container without saved layout");
    return signalPassFailure();
  }

  llvm::SmallVector<cir::OffloadLaunchOp> launches;
  container.walk([&](cir::OffloadLaunchOp launch) { launches.push_back(launch); });
  for (cir::OffloadLaunchOp launch : launches)
    lowerLaunch(launch);

  llvm::SmallVector<ModuleOp> devices =
      cir::getOffloadContainerDeviceModules(container);
  auto names = saved.getAs<ArrayAttr>("devices");
  for (auto [i, device] : llvm::enumerate(devices)) {
    device.walk([](cir::FuncOp fn) {
      auto old = fn->getAttrOfType<StringAttr>(kVisibilityAttr);
      if (!old)
        return;
      fn.setVisibility(old.getValue() == "public"
                           ? SymbolTable::Visibility::Public
                       : old.getValue() == "nested"
                           ? SymbolTable::Visibility::Nested
                           : SymbolTable::Visibility::Private);
      fn->removeAttr(kVisibilityAttr);
    });
    if (names && i < names.size())
      if (auto name = dyn_cast<StringAttr>(names[i]))
        device.setSymName(name.getValue());
  }

  Block *body = container.getBody();
  OpBuilder builder(container.getContext());
  builder.setInsertionPointToStart(body);
  auto host = ModuleOp::create(builder, container.getLoc());
  for (Operation &op : llvm::make_early_inc_range(*body)) {
    if (&op == host.getOperation())
      continue;
    auto module = dyn_cast<ModuleOp>(op);
    if (module && module->hasAttr(cir::CIRDialect::getOffloadKindAttrName()))
      continue;
    op.moveBefore(host.getBody(), host.getBody()->end());
  }
  if (auto hostAttrs = saved.getAs<DictionaryAttr>("host"))
    host->setAttrs(hostAttrs);
  if (auto containerAttrs = saved.getAs<DictionaryAttr>("container"))
    container->setAttrs(containerAttrs);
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
  size_t numDevices = cir::isLinkedOffloadContainer(container)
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
