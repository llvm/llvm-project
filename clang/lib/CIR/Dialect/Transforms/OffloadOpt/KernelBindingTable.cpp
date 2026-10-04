//===- KernelBindingTable.cpp - Host<->device kernel bindings -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CIR/Dialect/Transforms/OffloadOpt/KernelBindingTable.h"
#include "mlir/IR/SymbolTable.h"
#include "clang/CIR/Dialect/IR/CIRAttrs.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"
#include "clang/CIR/Dialect/IR/CIROpsEnums.h"
#include "clang/CIR/Dialect/IR/CIRTypes.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/raw_ostream.h"

using namespace cir;

// The constant `v` holds, or null if it is not a constant.
static mlir::TypedAttr asConst(mlir::Value v) {
  if (!v)
    return {};
  auto cst = v.getDefiningOp<cir::ConstantOp>();
  return cst ? cst.getValue() : mlir::TypedAttr{};
}

// Sema picks the launch configuration function from the language mode, in
// SemaCUDA::getConfigureFuncName. Of the five it can pick, CIRGen emits a stub
// body only for the two below: `-foffload-via-llvm` reports NYI when the CUDA
// runtime is constructed, and the legacy `cudaConfigureCall` /
// `hipConfigureCall` reach errorNYI("Emit Stub Body Legacy").
//
// The name and supported operand count identify the call. Before ABI lowering
// it has four logical operands; x86_64 SysV lowering flattens both dim3 values
// into two fields, producing six operands.
static bool isPushCallConfiguration(cir::CallOp call) {
  std::optional<llvm::StringRef> callee = call.getCallee();
  if (!callee)
    return false;
  assert(*callee != "__llvmPushCallConfiguration" &&
         *callee != "cudaConfigureCall" && *callee != "hipConfigureCall" &&
         "NYI: launch configuration form CIRGen does not emit");
  if (*callee != "__cudaPushCallConfiguration" &&
      *callee != "__hipPushCallConfiguration")
    return false;
  unsigned n = call.getArgOperands().size();
  return n == 4 || n == 6;
}

// CIRGen guards a launch with the result of the push-call-configuration call:
//
//   %c = cir.call @__cudaPushCallConfiguration(...)
//   %b = cir.cast int_to_bool %c
//   cir.if %b { } else { cir.call @stub(...) }
//
// Walk that back from the stub call. Returns null for any other shape,
// including a launch whose CFG has already been flattened.
static cir::CallOp tracePushConfiguration(cir::CallOp stubCall) {
  auto ifOp = stubCall->getParentOfType<cir::IfOp>();
  if (!ifOp)
    return {};
  auto cast = ifOp.getCondition().getDefiningOp<cir::CastOp>();
  if (!cast)
    return {};
  auto call = cast.getSrc().getDefiningOp<cir::CallOp>();
  if (!call || !isPushCallConfiguration(call))
    return {};
  return call;
}

// Whether `call` runs a constructor of `recordType`. CIR marks a constructor
// with a cxx_ctor attribute naming the record it builds, so the call is
// identified by that rather than by a mangled name: dim3 has more than one
// constructor symbol, and a name check would also accept an unrelated function
// with a matching signature.
static bool constructsRecord(cir::CallOp call, mlir::Type recordType) {
  mlir::FlatSymbolRefAttr callee = call.getCalleeAttr();
  if (!callee)
    return false;
  auto fn =
      mlir::SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(call, callee);
  if (!fn)
    return false;
  auto ctor = mlir::dyn_cast_if_present<cir::CXXCtorAttr>(fn.getFuncInfoAttr());
  return ctor && ctor.getType() == recordType;
}

// Recover the dim3 written to `slot` field by field, the shape a dim3 leaves
// behind once its constructor has been inlined:
//
//   %fx = cir.get_member %t[0] {name = "x"} : !cir.ptr<!rec_dim3> -> !cir.ptr<!u32i>
//   cir.store align(4) %x, %fx
//   … indices 1 ("y") and 2 ("z")
//   %d = cir.load %t
//
// Same discipline as the constructor path: one store per field, in the load's
// block and before it. A repeated write leaves the value undecided, so report
// no geometry rather than a guess.
static cir::LaunchSite::Dim3 traceInlinedDim3(mlir::Value slot,
                                              cir::LoadOp load) {
  auto slotType = mlir::dyn_cast<cir::PointerType>(slot.getType());
  auto record =
      slotType ? mlir::dyn_cast<cir::RecordType>(slotType.getPointee())
               : cir::RecordType{};
  if (!record || record.getName().getValue() != "dim3")
    return {};

  mlir::Value fields[3];
  for (mlir::Operation *user : slot.getUsers()) {
    auto member = mlir::dyn_cast<cir::GetMemberOp>(user);
    if (!member || member.getAddr() != slot || member.getIndex() > 2)
      continue;

    cir::StoreOp store;
    for (mlir::Operation *memberUser : member.getResult().getUsers()) {
      auto candidate = mlir::dyn_cast<cir::StoreOp>(memberUser);
      if (!candidate || candidate.getAddr() != member.getResult())
        continue;
      // Users are unordered: a second store means the value is undecided.
      if (store)
        return {};
      store = candidate;
    }
    if (!store || store->getBlock() != load->getBlock() ||
        !store->isBeforeInBlock(load))
      return {};
    // Two members carrying the same index leave the field undecided as well.
    if (fields[member.getIndex()])
      return {};
    fields[member.getIndex()] = store.getValue();
  }

  if (!fields[0] || !fields[1] || !fields[2])
    return {};
  return {fields[0], fields[1], fields[2]};
}

// Recover a dim3's components by walking its loaded value back to the stack
// slot filled by its constructor:
//
//   %t = cir.alloca "agg.tmp0" : !cir.ptr<!rec_dim3>
//   cir.call @_ZN4dim3C1Ejjj(%t, %x, %y, %z)
//   %d = cir.load %t
//
// Looking through the slot ties the constructor operands to the exact dim3
// value used by this launch. Once the constructor is inlined away the slot is
// written field by field instead, which traceInlinedDim3 recovers.
static cir::LaunchSite::Dim3 traceDim3(mlir::Value dim) {
  if (!dim)
    return {};
  auto load = dim.getDefiningOp<cir::LoadOp>();
  if (!load)
    return {};
  mlir::Value slot = load.getAddr();
  auto slotType = mlir::dyn_cast<cir::PointerType>(slot.getType());
  if (!slotType)
    return {};

  cir::CallOp ctor;
  for (mlir::Operation *user : slot.getUsers()) {
    auto call = mlir::dyn_cast<cir::CallOp>(user);
    if (!call || !constructsRecord(call, slotType.getPointee()))
      continue;
    // Users are unordered, so a second construction of the same slot leaves
    // the one reaching the load undecided; report no geometry instead.
    if (ctor)
      return {};
    ctor = call;
  }
  if (!ctor)
    return traceInlinedDim3(slot, load);
  if (ctor->getBlock() != load->getBlock() || !ctor->isBeforeInBlock(load))
    return {};

  mlir::OperandRange args = ctor.getArgOperands();
  if (args.size() != 4 || args[0] != slot)
    return {};
  return {args[1], args[2], args[3]};
}

// Recover the record stored into the common coerce slot from which the two
// flattened fields were loaded. This is the inverse of the x86_64 SysV
// CallConvLowering pattern for dim3; it deliberately handles no other layout.
static mlir::Value recordFromCoercedFields(mlir::Value first,
                                           mlir::Value second) {
  auto firstLoad = first.getDefiningOp<cir::LoadOp>();
  auto secondLoad = second.getDefiningOp<cir::LoadOp>();
  auto firstField = firstLoad
                        ? firstLoad.getAddr().getDefiningOp<cir::GetMemberOp>()
                        : nullptr;
  auto secondField =
      secondLoad ? secondLoad.getAddr().getDefiningOp<cir::GetMemberOp>()
                 : nullptr;
  if (!firstField || !secondField || firstField.getIndex() != 0 ||
      secondField.getIndex() != 1 ||
      firstField.getAddr() != secondField.getAddr())
    return {};

  cir::StoreOp rec;
  for (mlir::Operation *user : firstField.getAddr().getUsers()) {
    auto cast = mlir::dyn_cast<cir::CastOp>(user);
    if (!cast || cast.getKind() != cir::CastKind::bitcast)
      continue;
    for (mlir::Operation *castUser : cast.getResult().getUsers()) {
      auto store = mlir::dyn_cast<cir::StoreOp>(castUser);
      // This detour only recovers dim3; any other record stored through the
      // same coerce shape is not launch geometry.
      auto record = store
                        ? mlir::dyn_cast<cir::RecordType>(
                              store.getValue().getType())
                        : cir::RecordType{};
      if (!store || store.getAddr() != cast.getResult() ||
          !record || record.getName().getValue() != "dim3")
        continue;
      // Users are unordered, so a second store leaves the one reaching the
      // load undecided; report no record instead.
      if (rec)
        return {};
      rec = store;
    }
  }
  if (!rec || rec->getBlock() != firstLoad->getBlock() ||
      rec->getBlock() != secondLoad->getBlock() ||
      !rec->isBeforeInBlock(firstLoad) || !rec->isBeforeInBlock(secondLoad))
    return {};
  return rec.getValue();
}

// Recover grid (0) or block (1) from the push call. Before ABI lowering the
// operand is the dim3 record load and traceDim3 can follow it directly. After
// x86_64 SysV lowering the record has been stored into a {i64, i32} coerce
// slot and the call receives loads of its two fields. Walk those fields back
// to their common slot, recover the stored record, then let traceDim3 continue
// back to the constructor and its x, y and z operands.
//
// This ABI-specific detour is temporary. Once the merge pipeline consumes CIR
// before CallConvLowering, launch geometry should be captured there and this
// six-operand path can be removed.
static cir::LaunchSite::Dim3 tracePushDim(cir::CallOp call,
                                          unsigned logicalDimIndex) {
  assert(logicalDimIndex < 2 &&
         "push configuration has only grid and block dims");
  mlir::OperandRange ops = call.getArgOperands();
  if (ops.size() == 4)
    return traceDim3(ops[logicalDimIndex]);
  if (ops.size() != 6)
    return {};
  unsigned firstField = logicalDimIndex * 2;
  return traceDim3(
      recordFromCoercedFields(ops[firstField], ops[firstField + 1]));
}

// Shared memory (0) and stream (1) are the two trailing operands in both
// supported call shapes and are never subject to dim3 recovery.
static mlir::Value pushConfigScalar(cir::CallOp call, unsigned scalarIndex) {
  assert(scalarIndex < 2 &&
         "push configuration has only shared-memory and stream scalars");
  mlir::OperandRange ops = call.getArgOperands();
  if (ops.size() != 4 && ops.size() != 6)
    return {};
  return ops[ops.size() - 2 + scalarIndex];
}

llvm::StringRef cir::LaunchSite::getKernelName() const {
  cir::CallOp call = stubCall;
  return cir::getLaunchedKernel(call).getKernelName();
}

unsigned cir::LaunchSite::getNumArgs() const {
  return cir::CallOp(stubCall).getArgOperands().size();
}

mlir::Value cir::LaunchSite::getArg(unsigned i) const {
  mlir::OperandRange args = cir::CallOp(stubCall).getArgOperands();
  return i < args.size() ? args[i] : mlir::Value{};
}

mlir::TypedAttr cir::LaunchSite::getConstArg(unsigned i) const {
  return asConst(getArg(i));
}

mlir::TypedAttr cir::LaunchSite::Dim3::constX() const { return asConst(x); }
mlir::TypedAttr cir::LaunchSite::Dim3::constY() const { return asConst(y); }
mlir::TypedAttr cir::LaunchSite::Dim3::constZ() const { return asConst(z); }

bool cir::LaunchSite::Dim3::isTraced() const { return x && y && z; }

bool cir::LaunchSite::Dim3::isFullyConstant() const {
  return constX() && constY() && constZ();
}

// Logical push-config operands: grid, block, shared memory, stream.
cir::LaunchSite::Dim3 cir::LaunchSite::getGridDim() const {
  if (!hasGeometry())
    return {};
  return tracePushDim(cir::CallOp(pushConfigCall), 0);
}

cir::LaunchSite::Dim3 cir::LaunchSite::getBlockDim() const {
  if (!hasGeometry())
    return {};
  return tracePushDim(cir::CallOp(pushConfigCall), 1);
}

mlir::Value cir::LaunchSite::getSharedMemBytes() const {
  if (!hasGeometry())
    return {};
  return pushConfigScalar(cir::CallOp(pushConfigCall), 0);
}

mlir::TypedAttr cir::LaunchSite::getConstSharedMem() const {
  return asConst(getSharedMemBytes());
}

mlir::Value cir::LaunchSite::getStream() const {
  if (!hasGeometry())
    return {};
  return pushConfigScalar(cir::CallOp(pushConfigCall), 1);
}

bool cir::LaunchSite::isDefaultStream() const {
  auto ptr = mlir::dyn_cast_if_present<cir::ConstPtrAttr>(asConst(getStream()));
  return ptr && ptr.isNullValue();
}

// CIRGen puts cu.kernel_name on the stub definition only, so a launch is a
// direct call to a function carrying it.
cir::CUDAKernelNameAttr cir::getLaunchedKernel(mlir::Operation *op) {
  auto call = mlir::dyn_cast<cir::CallOp>(op);
  if (!call || !call.getCallee())
    return {};
  auto callee = mlir::SymbolTable::lookupNearestSymbolFrom<cir::FuncOp>(
      call, call.getCalleeAttr());
  if (!callee)
    return {};
  return callee->getAttrOfType<cir::CUDAKernelNameAttr>(
      cir::CUDAKernelNameAttr::getMnemonic());
}

bool cir::hasUseOutsideSelf(cir::FuncOp fn, mlir::Operation *scope) {
  auto uses = mlir::SymbolTable::getSymbolUses(fn, scope);
  if (!uses)
    return true; // Uses could not be enumerated: conservatively assume one.
  return llvm::any_of(*uses, [&](const mlir::SymbolTable::SymbolUse &use) {
    return !fn->isProperAncestor(use.getUser());
  });
}

// The launch sites recorded for a stub are all of them when no other TU can
// call it and every reference to it is one the table recorded. A reference that
// is not a launch site of this kernel -- an escaping address, or a call the
// table did not collect -- may reach the kernel in a way this table cannot
// describe. Uses inside the stub's own body are its self-reference.
bool KernelBindingTable::allLaunchSitesVisible(
    llvm::StringRef kernelName) const {
  const KernelBinding *binding = lookup(kernelName);
  if (!binding)
    return false;
  cir::FuncOp stub = binding->hostStub;
  if (!cir::isLocalLinkage(stub.getLinkage()))
    return false;
  auto uses = mlir::SymbolTable::getSymbolUses(stub, hostModule);
  if (!uses)
    return false;
  return llvm::all_of(*uses, [&](const mlir::SymbolTable::SymbolUse &use) {
    if (stub->isProperAncestor(use.getUser()))
      return true;
    cir::CUDAKernelNameAttr launched = cir::getLaunchedKernel(use.getUser());
    return launched && launched.getKernelName() == kernelName;
  });
}

KernelBindingTable::KernelBindingTable(mlir::ModuleOp container) {
  // `container` must be an offload container; the helpers assert the unit attr
  // and recover the nested host and device modules.
  mlir::ModuleOp hostModule = cir::getOffloadContainerHostModule(container);
  this->hostModule = hostModule;

  hostModule.walk([&](cir::FuncOp hostFn) {
    auto kernelNameAttr = hostFn->getAttrOfType<cir::CUDAKernelNameAttr>(
        cir::CUDAKernelNameAttr::getMnemonic());
    if (kernelNameAttr) {
      assert(!lookup(kernelNameAttr.getKernelName()) &&
             "Duplicate stub found for Host TU");
      bindings[kernelNameAttr.getKernelName()].hostStub = hostFn;
    }
  });

  // Walked after the stubs, so every binding already has its host stub. A
  // launch site naming a kernel with no stub here launches nothing this table
  // describes, and recording it would leave a binding without a stub.
  hostModule.walk([&](mlir::Operation *op) {
    cir::CUDAKernelNameAttr kernel = cir::getLaunchedKernel(op);
    if (!kernel)
      return;
    auto it = bindings.find(kernel.getKernelName());
    if (it == bindings.end())
      return;
    cir::CallOp stubCall = mlir::cast<cir::CallOp>(op);
    it->second.launchSites.push_back(
        LaunchSite{stubCall, tracePushConfiguration(stubCall)});
  });

  for (mlir::ModuleOp deviceMod : cir::getOffloadContainerDeviceModules(container)) {
    for (auto &binding : bindings) {
      if (cir::FuncOp kernel = llvm::dyn_cast_if_present<cir::FuncOp>(
              deviceMod.lookupSymbol(binding.first))) {
        binding.second.deviceKernels.push_back(kernel);
      }
    }
  }
}

const KernelBinding *KernelBindingTable::lookup(llvm::StringRef kernelName) const {
  auto it = bindings.find(kernelName);
  return it == bindings.end() ? nullptr : &it->second;
}

llvm::ArrayRef<cir::FuncOp>
KernelBindingTable::getDeviceFuncs(cir::FuncOp hostFn) const {
  auto kernelNameAttr = hostFn->getAttrOfType<cir::CUDAKernelNameAttr>(
      cir::CUDAKernelNameAttr::getMnemonic());
  if (!kernelNameAttr)
    return {};
  const KernelBinding *binding = lookup(kernelNameAttr.getKernelName());
  return binding ? binding->deviceKernels : llvm::ArrayRef<cir::FuncOp>{};
}

llvm::ArrayRef<cir::LaunchSite>
KernelBindingTable::getLaunchSites(llvm::StringRef kernelName) const {
  const KernelBinding *binding = lookup(kernelName);
  return binding ? binding->launchSites : llvm::ArrayRef<cir::LaunchSite>{};
}

void KernelBindingTable::print(llvm::raw_ostream &os) const {
  os << "// ---- KernelBindingTable ----\n";
  os << "// size " << size() << " empty " << (empty() ? "true" : "false")
     << "\n";
  for (const auto &binding : bindings) {
    cir::FuncOp stub = binding.second.hostStub;
    os << "// - kernel " << binding.first << "\n";
    os << "//   host-stub @" << stub.getName() << "\n";
    if (binding.second.deviceKernels.empty())
      os << "//   <no device kernel>\n";
    for (cir::FuncOp kernel : binding.second.deviceKernels) {
      auto mod = kernel->getParentOfType<mlir::ModuleOp>();
      os << "//   device @" << mod.getSymName().value_or("<unnamed>") << " : @"
         << kernel.getName() << "\n";
    }
    if (binding.second.launchSites.empty())
      os << "//   <no launch site>\n";
    for (const cir::LaunchSite &launch : binding.second.launchSites) {
      cir::CallOp stubCall = launch.stubCall;
      auto caller = stubCall->getParentOfType<cir::FuncOp>();
      os << "//   launch in @" << caller.getName() << " : "
         << launch.getNumArgs() << " args";
      if (!launch.hasGeometry()) {
        os << ", <no geometry>\n";
        continue;
      }
      // "untraced" means the dimension was not recovered; "dynamic" means it
      // was, and holds a runtime value.
      auto label = [](const cir::LaunchSite::Dim3 &dim) -> llvm::StringRef {
        if (!dim.isTraced())
          return "untraced";
        return dim.isFullyConstant() ? "const" : "dynamic";
      };
      os << ", grid " << label(launch.getGridDim()) << ", block "
         << label(launch.getBlockDim()) << ", stream "
         << (launch.isDefaultStream() ? "default" : "explicit") << "\n";
    }
    os << "//\n";
  }
  os << "// ----------------------------\n";
}