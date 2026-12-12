//===- TargetAndABI.cpp - SPIR-V target and ABI utilities -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/SPIRV/IR/TargetAndABI.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVEnums.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/TypeSwitch.h"
#include <optional>

using namespace mlir;

//===----------------------------------------------------------------------===//
// TargetEnv
//===----------------------------------------------------------------------===//

spirv::TargetEnv::TargetEnv(spirv::TargetEnvAttr targetAttr)
    : targetAttr(targetAttr) {
  givenExtensions.insert_range(targetAttr.getExtensions());

  // Add extensions implied by the current version.
  givenExtensions.insert_range(
      spirv::getImpliedExtensions(targetAttr.getVersion()));

  for (spirv::Capability cap : targetAttr.getCapabilities()) {
    givenCapabilities.insert(cap);

    // Add capabilities implied by the current capability.
    givenCapabilities.insert_range(spirv::getRecursiveImpliedCapabilities(cap));
  }
}

spirv::Version spirv::TargetEnv::getVersion() const {
  return targetAttr.getVersion();
}

bool spirv::TargetEnv::allows(spirv::Capability capability) const {
  return givenCapabilities.count(capability);
}

std::optional<spirv::Capability>
spirv::TargetEnv::allows(ArrayRef<spirv::Capability> caps) const {
  const auto *chosen = llvm::find_if(caps, [this](spirv::Capability cap) {
    return givenCapabilities.count(cap);
  });
  if (chosen != caps.end())
    return *chosen;
  return std::nullopt;
}

bool spirv::TargetEnv::allows(spirv::Extension extension) const {
  return givenExtensions.count(extension);
}

std::optional<spirv::Extension>
spirv::TargetEnv::allows(ArrayRef<spirv::Extension> exts) const {
  const auto *chosen = llvm::find_if(exts, [this](spirv::Extension ext) {
    return givenExtensions.count(ext);
  });
  if (chosen != exts.end())
    return *chosen;
  return std::nullopt;
}

spirv::Vendor spirv::TargetEnv::getVendorID() const {
  return targetAttr.getVendorID();
}

spirv::DeviceType spirv::TargetEnv::getDeviceType() const {
  return targetAttr.getDeviceType();
}

uint32_t spirv::TargetEnv::getDeviceID() const {
  return targetAttr.getDeviceID();
}

spirv::ResourceLimitsAttr spirv::TargetEnv::getResourceLimits() const {
  return targetAttr.getResourceLimits();
}

MLIRContext *spirv::TargetEnv::getContext() const {
  return targetAttr.getContext();
}

//===----------------------------------------------------------------------===//
// Utility functions
//===----------------------------------------------------------------------===//

StringRef spirv::getFuncParamAlignmentAttrName() { return "spirv.alignment"; }

StringRef spirv::getFuncParamAttrName() { return "spirv.func_param_attr"; }

StringRef spirv::getInterfaceVarABIAttrName() {
  return "spirv.interface_var_abi";
}

spirv::InterfaceVarABIAttr
spirv::getInterfaceVarABIAttr(unsigned descriptorSet, unsigned binding,
                              std::optional<spirv::StorageClass> storageClass,
                              MLIRContext *context) {
  return spirv::InterfaceVarABIAttr::get(descriptorSet, binding, storageClass,
                                         context);
}

bool spirv::needsInterfaceVarABIAttrs(spirv::TargetEnvAttr targetAttr) {
  for (spirv::Capability cap : targetAttr.getCapabilities()) {
    if (cap == spirv::Capability::Kernel)
      return false;
    if (cap == spirv::Capability::Shader)
      return true;
  }
  return false;
}

StringRef spirv::getEntryPointABIAttrName() { return "spirv.entry_point_abi"; }

spirv::EntryPointABIAttr spirv::getEntryPointABIAttr(
    MLIRContext *context, ArrayRef<int32_t> workgroupSize,
    std::optional<int> subgroupSize, std::optional<int> targetWidth) {
  DenseI32ArrayAttr workgroupSizeAttr;
  if (!workgroupSize.empty()) {
    assert(workgroupSize.size() == 3);
    workgroupSizeAttr = DenseI32ArrayAttr::get(context, workgroupSize);
  }
  return spirv::EntryPointABIAttr::get(context, workgroupSizeAttr, subgroupSize,
                                       targetWidth);
}

spirv::EntryPointABIAttr spirv::lookupEntryPointABI(Operation *op) {
  while (op && !isa<FunctionOpInterface>(op))
    op = op->getParentOp();
  if (!op)
    return {};

  if (auto attr = op->getDiscardableAttrOfType<spirv::EntryPointABIAttr>(
          spirv::getEntryPointABIAttrName()))
    return attr;

  return {};
}

DenseI32ArrayAttr spirv::lookupLocalWorkGroupSize(Operation *op) {
  if (auto entryPoint = spirv::lookupEntryPointABI(op))
    return entryPoint.getWorkgroupSize();

  return {};
}

spirv::ResourceLimitsAttr
spirv::getDefaultResourceLimits(MLIRContext *context) {
  // All the fields have default values. Here we just provide a nicer way to
  // construct a default resource limit attribute.
  Builder b(context);
  return spirv::ResourceLimitsAttr::get(
      context,
      /*max_compute_shared_memory_size=*/16384,
      /*max_compute_workgroup_invocations=*/128,
      /*max_compute_workgroup_size=*/b.getI32ArrayAttr({128, 128, 64}),
      /*subgroup_size=*/32,
      /*min_subgroup_size=*/std::nullopt,
      /*max_subgroup_size=*/std::nullopt,
      /*cooperative_matrix_properties_khr=*/ArrayAttr{},
      /*cooperative_matrix_properties_nv=*/ArrayAttr{});
}

StringRef spirv::getLoopControlAttrName() { return "spirv.loop_control"; }

StringRef spirv::getSelectionControlAttrName() {
  return "spirv.selection_control";
}

StringRef spirv::getTargetEnvAttrName() { return "spirv.target_env"; }

spirv::TargetEnvAttr spirv::getDefaultTargetEnv(MLIRContext *context) {
  auto triple = spirv::VerCapExtAttr::get(spirv::Version::V_1_0,
                                          {spirv::Capability::Shader},
                                          ArrayRef<Extension>(), context);
  return spirv::TargetEnvAttr::get(
      triple, spirv::getDefaultResourceLimits(context),
      spirv::ClientAPI::Unknown, spirv::Vendor::Unknown,
      spirv::DeviceType::Unknown, spirv::TargetEnvAttr::kUnknownDeviceID);
}

spirv::TargetEnvAttr spirv::lookupTargetEnv(Operation *op) {
  while (op) {
    op = SymbolTable::getNearestSymbolTable(op);
    if (!op)
      break;

    if (auto attr = op->getDiscardableAttrOfType<spirv::TargetEnvAttr>(
            spirv::getTargetEnvAttrName()))
      return attr;

    op = op->getParentOp();
  }

  return {};
}

spirv::TargetEnvAttr spirv::lookupTargetEnvOrDefault(Operation *op) {
  if (spirv::TargetEnvAttr attr = spirv::lookupTargetEnv(op))
    return attr;

  return getDefaultTargetEnv(op->getContext());
}

spirv::AddressingModel
spirv::getAddressingModel(spirv::TargetEnvAttr targetAttr,
                          bool use64bitAddress) {
  for (spirv::Capability cap : targetAttr.getCapabilities()) {
    if (cap == Capability::Kernel)
      return use64bitAddress ? spirv::AddressingModel::Physical64
                             : spirv::AddressingModel::Physical32;
    // TODO PhysicalStorageBuffer64 is hard-coded here, but some information
    // should come from TargetEnvAttr to select between PhysicalStorageBuffer64
    // and PhysicalStorageBuffer64EXT
    if (cap == Capability::PhysicalStorageBufferAddresses)
      return spirv::AddressingModel::PhysicalStorageBuffer64;
  }
  // Logical addressing doesn't need any capabilities so return it as default.
  return spirv::AddressingModel::Logical;
}

FailureOr<spirv::ExecutionModel>
spirv::getExecutionModel(spirv::TargetEnvAttr targetAttr) {
  for (spirv::Capability cap : targetAttr.getCapabilities()) {
    if (cap == spirv::Capability::Kernel)
      return spirv::ExecutionModel::Kernel;
    if (cap == spirv::Capability::Shader)
      return spirv::ExecutionModel::GLCompute;
  }
  return failure();
}

FailureOr<spirv::MemoryModel>
spirv::getMemoryModel(spirv::TargetEnvAttr targetAttr) {
  for (spirv::Capability cap : targetAttr.getCapabilities()) {
    if (cap == spirv::Capability::Kernel)
      return spirv::MemoryModel::OpenCL;
    if (cap == spirv::Capability::Shader)
      return spirv::MemoryModel::GLSL450;
  }
  return failure();
}

static std::optional<spirv::StorageClass> getPointerStorageClass(Type type) {
  return TypeSwitch<Type, std::optional<spirv::StorageClass>>(type)
      .Case<spirv::PointerType, spirv::UntypedPointerType>(
          [](auto ptrType) { return ptrType.getStorageClass(); })
      .Default(std::nullopt);
}

/// Returns the element type of an array or runtime array, or null.
static Type getArrayElementType(Type type) {
  return TypeSwitch<Type, Type>(type)
      .Case<spirv::ArrayType, spirv::RuntimeArrayType>(
          [](auto arrayType) { return arrayType.getElementType(); })
      .Default(Type());
}

/// Collects the pointer types that `type` is or contains.
static void getContainedPointerTypes(Type type,
                                     SmallVectorImpl<Type> &ptrTypes) {
  if (isa<spirv::PointerType, spirv::UntypedPointerType>(type))
    ptrTypes.push_back(type);
  else if (Type elementType = getArrayElementType(type))
    getContainedPointerTypes(elementType, ptrTypes);
  else if (auto structType = dyn_cast<spirv::StructType>(type))
    for (Type elementType : structType.getElementTypes())
      getContainedPointerTypes(elementType, ptrTypes);
}

static bool isMemoryObjectDeclaration(Value ptr) {
  if (auto arg = dyn_cast<BlockArgument>(ptr))
    return arg.getOwner()->isEntryBlock() &&
           isa<FunctionOpInterface>(arg.getOwner()->getParentOp());
  return isa_and_present<spirv::VariableOp, spirv::AddressOfOp>(
      ptr.getDefiningOp());
}

/// Returns true if `ptr` declares an array of blocks, each a separate object.
static bool isDescriptorArray(Value ptr) {
  while (auto copyOp = ptr.getDefiningOp<spirv::CopyObjectOp>())
    ptr = copyOp.getOperand();
  auto ptrType = dyn_cast<spirv::PointerType>(ptr.getType());
  if (!ptrType || !isMemoryObjectDeclaration(ptr))
    return false;
  return isa_and_present<spirv::StructType>(
      getArrayElementType(ptrType.getPointeeType()));
}

static Value stripAccessChains(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (auto copyOp = dyn_cast<spirv::CopyObjectOp>(def)) {
      ptr = copyOp.getOperand();
      continue;
    }
    if (!isa<spirv::AccessChainOp, spirv::InBoundsAccessChainOp,
             spirv::PtrAccessChainOp>(def))
      break;
    Value base = def->getOperand(0);
    if (isDescriptorArray(base))
      break;
    // Stepping from a struct may move to another block of a descriptor array.
    if (isa<spirv::PtrAccessChainOp>(def)) {
      auto basePtrType = dyn_cast<spirv::PointerType>(base.getType());
      if (!basePtrType || isa<spirv::StructType>(basePtrType.getPointeeType()))
        break;
    }
    ptr = base;
  }
  return ptr;
}

static bool isNullPointer(Value ptr) {
  auto constOp = ptr.getDefiningOp<spirv::ConstantOp>();
  return constOp && isa<spirv::NullAttr>(constOp.getValue());
}

/// Returns true if all `ptrs` provably point into the same object or are null.
static bool pointIntoSameObject(ArrayRef<Value> ptrs) {
  if (llvm::is_contained(ptrs, Value()))
    return false;
  SmallVector<Value> nonNullPtrs = llvm::filter_to_vector(
      ptrs, [](Value ptr) { return !isNullPointer(ptr); });
  if (nonNullPtrs.empty())
    return true;
  Value first = stripAccessChains(nonNullPtrs.front());
  auto firstAddr = first.getDefiningOp<spirv::AddressOfOp>();
  return llvm::all_of(ArrayRef(nonNullPtrs).drop_front(), [&](Value ptr) {
    Value base = stripAccessChains(ptr);
    if (base == first)
      return true;
    auto addr = base.getDefiningOp<spirv::AddressOfOp>();
    return firstAddr && addr && addr.getVariable() == firstAddr.getVariable();
  });
}

/// Returns the values flowing into `arg` from each predecessor, looking through
/// other block arguments, or null where unknown.
static SmallVector<Value> getIncomingValues(BlockArgument arg) {
  SmallVector<Value> values;
  SmallVector<BlockArgument> worklist = {arg};
  DenseSet<Value> visited = {arg};
  while (!worklist.empty()) {
    BlockArgument current = worklist.pop_back_val();
    Block *block = current.getOwner();
    for (auto it = block->pred_begin(), e = block->pred_end(); it != e; ++it) {
      auto branchOp = dyn_cast<BranchOpInterface>((*it)->getTerminator());
      if (!branchOp) {
        values.push_back(nullptr);
        continue;
      }
      Value value = branchOp.getSuccessorOperands(
          it.getSuccessorIndex())[current.getArgNumber()];
      auto base = dyn_cast_if_present<BlockArgument>(
          value ? stripAccessChains(value) : Value());
      if (base && !base.getOwner()->hasNoPredecessors()) {
        if (visited.insert(base).second)
          worklist.push_back(base);
        continue;
      }
      values.push_back(value);
    }
  }
  return values;
}

std::optional<spirv::Capability>
spirv::getVariablePointersCapability(Operation *op,
                                     AddressingModel addressingModel) {
  if (addressingModel == AddressingModel::Physical32 ||
      addressingModel == AddressingModel::Physical64)
    return std::nullopt;
  std::optional<Capability> result;
  auto requireStorageBuffer = [&] {
    if (!result)
      result = Capability::VariablePointersStorageBuffer;
  };
  // Variable pointers into StorageBuffer need VariablePointersStorageBuffer,
  // which also requires merged pointers to point into the same object.
  // Variable pointers into Workgroup need VariablePointers.
  auto require = [&](Type type, ArrayRef<Value> mergedPtrs = {}) {
    std::optional<StorageClass> storageClass = getPointerStorageClass(type);
    if (storageClass == StorageClass::StorageBuffer &&
        pointIntoSameObject(mergedPtrs))
      requireStorageBuffer();
    else if (storageClass == StorageClass::StorageBuffer ||
             storageClass == StorageClass::Workgroup)
      result = Capability::VariablePointers;
  };
  // Storing or returning any logical pointer needs one of the capabilities.
  auto requireContained = [&](Type type) {
    SmallVector<Type> ptrTypes;
    getContainedPointerTypes(type, ptrTypes);
    for (Type ptrType : ptrTypes) {
      std::optional<StorageClass> storageClass =
          getPointerStorageClass(ptrType);
      if (storageClass == StorageClass::Workgroup)
        result = Capability::VariablePointers;
      else if (storageClass != StorageClass::PhysicalStorageBuffer)
        requireStorageBuffer();
    }
  };

  if (auto selectOp = dyn_cast<SelectOp>(op))
    require(selectOp.getType(),
            {selectOp.getTrueValue(), selectOp.getFalseValue()});

  // Block arguments become OpPhi.
  if (auto branchOp = dyn_cast<BranchOpInterface>(op)) {
    for (auto [index, successor] : llvm::enumerate(op->getSuccessors())) {
      OperandRange operands =
          branchOp.getSuccessorOperands(index).getForwardedOperands();
      for (auto [arg, operand] :
           llvm::zip(successor->getArguments(), operands)) {
        if (getPointerStorageClass(operand.getType()) ==
            StorageClass::StorageBuffer)
          require(operand.getType(), getIncomingValues(arg));
        else
          require(operand.getType());
      }
    }
  }

  std::optional<Type> storedType;
  if (auto varOp = dyn_cast<VariableOp>(op))
    storedType = varOp.getPointeeType();
  else if (auto globalVarOp = dyn_cast<GlobalVariableOp>(op)) {
    storedType = globalVarOp.getDataType();
    if (auto ptrType = dyn_cast<PointerType>(globalVarOp.getType()))
      storedType = ptrType.getPointeeType();
  }
  if (storedType)
    requireContained(*storedType);

  if (auto funcOp = dyn_cast<FuncOp>(op))
    for (Type type : funcOp.getResultTypes())
      requireContained(type);

  if (auto callOp = dyn_cast<FunctionCallOp>(op)) {
    for (Type type : callOp->getResultTypes())
      requireContained(type);
    // Passing a Workgroup pointer that is not a memory object declaration needs
    // VariablePointers.
    for (Value arg : callOp.getArguments())
      if (getPointerStorageClass(arg.getType()) != StorageClass::Workgroup ||
          !isMemoryObjectDeclaration(arg))
        require(arg.getType());
  }

  if (isa<PtrEqualOp, PtrNotEqualOp>(op))
    require(op->getOperand(0).getType());

  if (isa<PtrAccessChainOp, LoadOp>(op) ||
      (op->getNumResults() == 1 && isNullPointer(op->getResult(0))))
    require(op->getResult(0).getType());

  return result;
}
