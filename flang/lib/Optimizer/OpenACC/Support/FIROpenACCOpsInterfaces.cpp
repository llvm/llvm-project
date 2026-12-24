//===-- FIROpenACCOpsInterfaces.cpp ---------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of external operation interfaces for FIR.
//
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/OpenACC/Support/FIROpenACCOpsInterfaces.h"

#include "flang/Optimizer/Analysis/AliasAnalysis.h"
#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FortranVariableInterface.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Optimizer/Support/InternalNames.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/TypeSwitch.h"

namespace fir::acc {

// F2023 15.5.2.5 paragraph 11: a procedure must not use the address of an
// actual after returning when that actual is a variable that is neither
// TARGET nor POINTER, is not accessible from an internal procedure, and
// cannot be accessed by pending asynchronous input/output or by means
// outside the program.
static bool isAddressNotCapturedByCalls(mlir::Value v) {
  auto varIface = v.getDefiningOp<fir::FortranVariableOpInterface>();
  if (!varIface)
    return false;

  fir::AliasAnalysis aliasAnalysis;
  fir::AliasAnalysis::Source source = aliasAnalysis.getSource(
      v, /*getLastInstantiationPoint=*/true, /*collectScopedOrigins=*/false);

  constexpr fir::FortranVariableFlagsEnum externalAccessFlags =
      fir::FortranVariableFlagsEnum::asynchronous |
      fir::FortranVariableFlagsEnum::fortran_volatile;
  auto hasExternalAccess = [&](fir::FortranVariableOpInterface iface) {
    std::optional<fir::FortranVariableFlagsEnum> attrs =
        iface.getFortranAttrs();
    return attrs && bitEnumContainsAny(*attrs, externalAccessFlags);
  };
  if (hasExternalAccess(varIface))
    return false;
  // A designator such as hlfir.designate usually does not carry the
  // attributes of the variable it designates, so also read them from the
  // declaration that the alias analysis reached.
  if (auto declIface = mlir::dyn_cast_or_null<fir::FortranVariableOpInterface>(
          source.origin.instantiationPoint))
    if (hasExternalAccess(declIface))
      return false;

  return source.isFortranUserVariable() && !source.isTargetOrPointer() &&
         source.kind != fir::AliasAnalysis::SourceKind::HostAssoc &&
         !source.isCapturedInInternalProcedure;
}

// A fir.call of a Fortran source procedure: bind(c), a procedure symbol, or a
// callee whose fir.internal_name is a procedure. An indirect call is not.
static bool
isCallToFortranUserProcedure(fir::CallOp call,
                             mlir::SymbolTableCollection *symbolTable) {
  if (fir::hasBindcAttr(call))
    return true;
  std::optional<mlir::SymbolRefAttr> callee = call.getCallee();
  if (!callee)
    return false;
  mlir::StringAttr calleeName = callee->getLeafReference();
  if (fir::NameUniquer::deconstruct(calleeName.getValue()).first ==
      fir::NameUniquer::NameKind::PROCEDURE)
    return true;
  auto funcOp =
      symbolTable
          ? symbolTable->lookupNearestSymbolFrom<mlir::FunctionOpInterface>(
                call, calleeName)
          : mlir::SymbolTable::lookupNearestSymbolFrom<
                mlir::FunctionOpInterface>(call, calleeName);
  if (!funcOp)
    return false;
  auto internalName = funcOp->getAttrOfType<mlir::StringAttr>(
      fir::getInternalFuncNameAttrName());
  return internalName &&
         fir::NameUniquer::deconstruct(internalName.getValue()).first ==
             fir::NameUniquer::NameKind::PROCEDURE;
}

bool CallModel::isAddressNotCaptured(
    mlir::Operation *op, mlir::Value tracked, mlir::Value address,
    mlir::SymbolTableCollection *symbolTable) const {
  auto call = mlir::cast<fir::CallOp>(op);
  if (!llvm::is_contained(call.getArgOperands(), address))
    return false;
  if (!isCallToFortranUserProcedure(call, symbolTable))
    return false;
  return isAddressNotCapturedByCalls(tracked);
}

bool DispatchCallModel::isAddressNotCaptured(
    mlir::Operation *op, mlir::Value tracked, mlir::Value address,
    mlir::SymbolTableCollection *) const {
  auto dispatch = mlir::cast<fir::DispatchOp>(op);
  // The object is the passed-object dummy. It is a real argument and is not
  // included in getArgOperands(). A fir.dispatch names a type-bound procedure.
  if (dispatch.getObject() != address &&
      !llvm::is_contained(dispatch.getArgOperands(), address))
    return false;
  return isAddressNotCapturedByCalls(tracked);
}

namespace detail {

void verifyFortranObjectViewResult(mlir::Operation *op,
                                   mlir::OpResult resultView) {
  assert(resultView.getOwner() == op && "result value must be the op's result");
  assert(op->getNumResults() == 1 && "only expected single-result");
}

} // namespace detail

template <>
mlir::Value
AccFortranObjectViewModel<mlir::acc::ReductionInitOp>::getViewSource(
    mlir::Operation *op, mlir::OpResult resultView) const {
  detail::verifyFortranObjectViewResult(op, resultView);
  auto iface = mlir::cast<mlir::RegionBranchOpInterface>(op);
  llvm::SmallVector<mlir::Value, 1> resultValues;
  iface.getPredecessorValues(mlir::RegionSuccessor(op), /*index=*/0,
                             resultValues);
  assert(!resultValues.empty() &&
         "acc.reduction_init's result must have at least one possible value");
  mlir::Value passThroughValue;
  for (mlir::Value v : resultValues) {
    if (!passThroughValue) {
      passThroughValue = v;
      continue;
    }
    assert(passThroughValue == v &&
           "acc.reduction_init must return the same allocation");
  }
  return passThroughValue;
}

template <>
mlir::Value
AccFortranObjectViewModel<mlir::acc::UnwrapPrivateOp>::getViewSource(
    mlir::Operation *op, mlir::OpResult resultView) const {
  detail::verifyFortranObjectViewResult(op, resultView);
  return mlir::cast<mlir::acc::UnwrapPrivateOp>(op).getViewSource();
}

static fir::StoredSource valueOf(mlir::OpOperand &operand) {
  return {fir::StoredSourceKind::Operand, &operand, {}};
}

static fir::StoredSource contentsOf(mlir::OpOperand &operand) {
  return {fir::StoredSourceKind::Operand | fir::StoredSourceKind::Contents,
          &operand,
          {}};
}

// The data of the variable at operand, which is one dereference of an address,
// e.g. a memref, or of a descriptor. The data of a descriptor in memory is two
// dereferences of its address.
static fir::StoredSource dataOf(mlir::OpOperand &operand) {
  if (fir::isBoxAddress(operand.get().getType()))
    return {};
  return contentsOf(operand);
}

void ReductionCombineStoreModel::getStoredValues(
    mlir::Operation *op,
    llvm::SmallVectorImpl<fir::StoredValue> &stored) const {
  auto combine = mlir::cast<mlir::acc::ReductionCombineOp>(op);
  mlir::OpOperand &dest = combine.getDestMemrefMutable();
  for (mlir::OpOperand *operand : {&combine.getSrcMemrefMutable(), &dest})
    stored.push_back({dataOf(*operand), {fir::StoreLocation{&dest}}});
}

// A construct performs the mappings that the acc.map_info operations among its
// operands describe: the device copy may receive the data of the variable, and
// the variable may receive the data of the device copy. As for a data entry
// operation, a mapping stores no address, even at an attach point. The
// operations in its region do the other stores.
static void
getMappingStoredValues(mlir::Operation *construct,
                       llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  for (mlir::OpOperand &operand : construct->getOpOperands()) {
    if (!operand.get().getDefiningOp<mlir::acc::MapInfoOp>())
      continue;
    stored.push_back({dataOf(operand), {fir::StoreLocation{}}});
    stored.push_back({{}, {fir::StoreLocation{&operand}}});
  }
}

void detail::getAccStoredValues(
    mlir::Operation *op, llvm::SmallVectorImpl<fir::StoredValue> &stored) {
  llvm::TypeSwitch<mlir::Operation *>(op)
      .Case<ACC_DATA_ENTRY_OPS>([&](auto entry) {
        // The device or private copy that the operation returns, which no
        // operand names, may receive the data of the variable, the device
        // address of the target of a pointer, or an initial value. The
        // runtime also keeps the host address of the variable, but only to
        // find the device copy: the program can get the address back only
        // from a call to acc_hostptr. So the operation does not store it. It
        // does not store it at an attach point either: the device copy of the
        // pointer there receives the device address of the variable, and the
        // program reaches that copy only through the pointer on the host,
        // which already holds the host address. acc.cache declares no memory
        // effect, so it stores nothing.
        mlir::OpOperand &var = entry.getVarMutable();
        if (mlir::isa<mlir::acc::CopyinOp, mlir::acc::FirstprivateOp,
                      mlir::acc::FirstprivateMapInitialOp,
                      mlir::acc::UpdateDeviceOp>(op))
          stored.push_back({dataOf(var), {fir::StoreLocation{}}});
        else if (mlir::isa<mlir::acc::AttachOp>(op))
          stored.push_back({contentsOf(var), {fir::StoreLocation{}}});
        else if (mlir::isa<mlir::acc::CreateOp, mlir::acc::PrivateOp,
                           mlir::acc::ReductionOp,
                           mlir::acc::DeclareDeviceResidentOp>(op))
          stored.push_back({{}, {fir::StoreLocation{}}});
      })
      .Case<mlir::acc::CopyoutOp, mlir::acc::UpdateHostOp>([&](auto exit) {
        stored.push_back({dataOf(exit.getAccVarMutable()),
                          {fir::StoreLocation{&exit.getVarMutable()}}});
      })
      .Case([&](mlir::acc::DetachOp) {
        // The runtime sets the device copy of the pointer to the value of the
        // pointer on the host. The memory effects of the operation attribute
        // that store to the state of the runtime, not to accVar.
        stored.push_back({{}, {fir::StoreLocation{}}});
      })
      .Case<ACC_COMPUTE_AND_DATA_CONSTRUCT_OPS, mlir::acc::KernelEnvironmentOp>(
          [&](mlir::Operation *construct) {
            getMappingStoredValues(construct, stored);
          })
      .Case<mlir::acc::DeleteOp, mlir::acc::LoopOp, mlir::acc::ComputeRegionOp,
            mlir::acc::MapInfoOp>([](auto) {})
      .Case([&](mlir::acc::AtomicReadOp read) {
        stored.push_back({contentsOf(read.getXMutable()),
                          {fir::StoreLocation{&read.getVMutable()}}});
      })
      .Case([&](mlir::acc::AtomicWriteOp write) {
        stored.push_back({valueOf(write.getExprMutable()),
                          {fir::StoreLocation{&write.getXMutable()}}});
      })
      .Case([&](mlir::acc::AtomicUpdateOp update) {
        // The region computes the new value from the old one.
        stored.push_back({{}, {fir::StoreLocation{&update.getXMutable()}}});
      })
      .Case([&](mlir::acc::ReductionAccumulateOp accumulate) {
        mlir::OpOperand &memref = accumulate.getMemrefMutable();
        stored.push_back({valueOf(accumulate.getValueMutable()),
                          {fir::StoreLocation{&memref}}});
        stored.push_back({dataOf(memref), {fir::StoreLocation{&memref}}});
      })
      .Case([&](mlir::acc::ReductionAccumulateArrayOp accumulate) {
        mlir::OpOperand &memref = accumulate.getMemrefMutable();
        stored.push_back({dataOf(memref), {fir::StoreLocation{&memref}}});
      })
      .Default([](mlir::Operation *) {
        llvm_unreachable("OpenACC operation without a store model");
      });
}

template <>
mlir::Value PartialEntityAccessModel<fir::ArrayCoorOp>::getBaseEntity(
    mlir::Operation *op) const {
  return mlir::cast<fir::ArrayCoorOp>(op).getMemref();
}

template <>
mlir::Value PartialEntityAccessModel<fir::CoordinateOp>::getBaseEntity(
    mlir::Operation *op) const {
  return mlir::cast<fir::CoordinateOp>(op).getRef();
}

template <>
mlir::Value PartialEntityAccessModel<hlfir::DesignateOp>::getBaseEntity(
    mlir::Operation *op) const {
  return mlir::cast<hlfir::DesignateOp>(op).getMemref();
}

mlir::Value PartialEntityAccessModel<fir::DeclareOp>::getBaseEntity(
    mlir::Operation *op) const {
  auto declareOp = mlir::cast<fir::DeclareOp>(op);
  // If storage is present, return it (partial view case)
  if (mlir::Value storage = declareOp.getStorage())
    return storage;
  // Otherwise return the memref (complete view case)
  return declareOp.getMemref();
}

bool PartialEntityAccessModel<fir::DeclareOp>::isCompleteView(
    mlir::Operation *op) const {
  // Complete view if storage is absent
  return !mlir::cast<fir::DeclareOp>(op).getStorage();
}

mlir::Value PartialEntityAccessModel<hlfir::DeclareOp>::getBaseEntity(
    mlir::Operation *op) const {
  auto declareOp = mlir::cast<hlfir::DeclareOp>(op);
  // If storage is present, return it (partial view case)
  if (mlir::Value storage = declareOp.getStorage())
    return storage;
  // Otherwise return the memref (complete view case)
  return declareOp.getMemref();
}

bool PartialEntityAccessModel<hlfir::DeclareOp>::isCompleteView(
    mlir::Operation *op) const {
  // Complete view if storage is absent
  return !mlir::cast<hlfir::DeclareOp>(op).getStorage();
}

mlir::SymbolRefAttr AddressOfGlobalModel::getSymbol(mlir::Operation *op) const {
  return mlir::cast<fir::AddrOfOp>(op).getSymbolAttr();
}

bool GlobalVariableModel::isConstant(mlir::Operation *op) const {
  auto globalOp = mlir::cast<fir::GlobalOp>(op);
  return globalOp.getConstant().has_value();
}

bool GlobalVariableModel::hasInitializer(mlir::Operation *op) const {
  auto globalOp = mlir::cast<fir::GlobalOp>(op);
  return globalOp.getInitVal().has_value() || globalOp.hasInitializationBody();
}

mlir::Region *GlobalVariableModel::getInitRegion(mlir::Operation *op) const {
  auto globalOp = mlir::cast<fir::GlobalOp>(op);
  return globalOp.hasInitializationBody() ? &globalOp.getRegion() : nullptr;
}

bool GlobalVariableModel::isDeviceAccessible(mlir::Operation *op) const {
  if (auto dataAttr = cuf::getDataAttr(op))
    return cuf::isDeviceDataAttribute(dataAttr.getValue());
  return false;
}

bool GlobalVariableModel::isInDeviceMemory(mlir::Operation *op) const {
  // A global is in device memory when it carries a device-data attribute that
  // denotes physically device-resident storage. Storage that is device-
  // accessible but physically shared with the host (and so may migrate on
  // demand) is accessible but not guaranteed to be in device memory.
  if (auto dataAttr = cuf::getDataAttr(op))
    return cuf::isDeviceDataAttribute(dataAttr.getValue()) &&
           !cuf::isManagedOrUnifiedDataAttribute(dataAttr.getValue());
  return false;
}

bool GlobalVariableModel::isCompilerGenerated(mlir::Operation *op) const {
  auto globalOp = mlir::cast<fir::GlobalOp>(op);
  return fir::NameUniquer::isCompilerGenerated(globalOp.getSymName());
}

bool GlobalVariableModel::hasLocalLinkage(mlir::Operation *op) const {
  auto globalOp = mlir::cast<fir::GlobalOp>(op);
  // FIR linkage has internal and no private. Internal is its local linkage.
  auto linkage = globalOp.getLinkage();
  return linkage.has_value() && linkage.value() == fir::LinkageEnum::Internal;
}

bool OutlineRematerializationModel<
    fir::ConvertOp>::isRematerializationCandidate(mlir::Operation *op) const {
  auto convertOp = mlir::cast<fir::ConvertOp>(op);
  mlir::Type inTy = convertOp.getValue().getType();
  mlir::Type outTy = convertOp.getType();
  // Only pointer-to-integer-like converts are rematerialization candidates so
  // that addresses stay live-in instead of the scalar values.
  return fir::ConvertOp::isPointerCompatible(inTy) &&
         fir::ConvertOp::isIntegerCompatible(outTy);
}

template <>
void OutlineIdentityOperandDeclareModel<
    fir::DeclareOp>::dropOutlinedIdentityOperands(mlir::Operation *op) const {
  auto declareOp = mlir::cast<fir::DeclareOp>(op);
  if (declareOp.getDummyScope()) {
    declareOp.getDummyScopeMutable().clear();
    declareOp->removeAttr(declareOp.getDummyArgNoAttrName());
  }
  if (declareOp.getScope())
    declareOp.getScopeMutable().clear();
}

template <>
void OutlineIdentityOperandDeclareModel<
    hlfir::DeclareOp>::dropOutlinedIdentityOperands(mlir::Operation *op) const {
  auto declareOp = mlir::cast<hlfir::DeclareOp>(op);
  if (declareOp.getDummyScope()) {
    declareOp.getDummyScopeMutable().clear();
    declareOp->removeAttr(declareOp.getDummyArgNoAttrName());
  }
  if (declareOp.getScope())
    declareOp.getScopeMutable().clear();
}

// Helper to recursively process address-of operations in derived type
// descriptors and collect all needed fir.globals.
static void processAddrOfOpInDerivedTypeDescriptor(
    fir::AddrOfOp addrOfOp, mlir::SymbolTable &symTab,
    llvm::SmallSet<mlir::Operation *, 16> &globalsSet,
    llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols) {
  if (auto globalOp = symTab.lookup<fir::GlobalOp>(
          addrOfOp.getSymbol().getLeafReference().getValue())) {
    if (globalsSet.contains(globalOp))
      return;
    globalsSet.insert(globalOp);
    symbols.push_back(addrOfOp.getSymbolAttr());
    globalOp.walk([&](fir::AddrOfOp op) {
      processAddrOfOpInDerivedTypeDescriptor(op, symTab, globalsSet, symbols);
    });
  }
}

// Utility to collect referenced symbols for type descriptors of derived types.
// This is the common logic for operations that may require type descriptor
// globals.
static void collectReferencedSymbolsForType(
    mlir::Type ty, mlir::Operation *op,
    llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) {
  ty = fir::getDerivedType(fir::unwrapRefType(ty));

  // Look for type descriptor globals only if it's a derived (record) type
  if (auto recTy = mlir::dyn_cast_if_present<fir::RecordType>(ty)) {
    // If no symbol table provided, simply add the type descriptor name
    if (!symbolTable) {
      symbols.push_back(mlir::SymbolRefAttr::get(
          op->getContext(),
          fir::NameUniquer::getTypeDescriptorName(recTy.getName())));
      return;
    }

    // Otherwise, do full lookup and recursive processing
    llvm::SmallSet<mlir::Operation *, 16> globalsSet;

    fir::GlobalOp globalOp = symbolTable->lookup<fir::GlobalOp>(
        fir::NameUniquer::getTypeDescriptorName(recTy.getName()));
    if (!globalOp)
      globalOp = symbolTable->lookup<fir::GlobalOp>(
          fir::NameUniquer::getTypeDescriptorAssemblyName(recTy.getName()));

    if (globalOp) {
      globalsSet.insert(globalOp);
      symbols.push_back(
          mlir::SymbolRefAttr::get(op->getContext(), globalOp.getSymName()));
      globalOp.walk([&](fir::AddrOfOp addrOp) {
        processAddrOfOpInDerivedTypeDescriptor(addrOp, *symbolTable, globalsSet,
                                               symbols);
      });
    }
  }
}

template <>
void IndirectGlobalAccessModel<fir::AllocaOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto allocaOp = mlir::cast<fir::AllocaOp>(op);
  collectReferencedSymbolsForType(allocaOp.getType(), op, symbols, symbolTable);
}

template <>
void IndirectGlobalAccessModel<fir::EmboxOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto emboxOp = mlir::cast<fir::EmboxOp>(op);
  collectReferencedSymbolsForType(emboxOp.getMemref().getType(), op, symbols,
                                  symbolTable);
}

template <>
void IndirectGlobalAccessModel<fir::CreateBoxOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto createBoxOp = mlir::cast<fir::CreateBoxOp>(op);
  collectReferencedSymbolsForType(createBoxOp.getMemref().getType(), op,
                                  symbols, symbolTable);
}

template <>
void IndirectGlobalAccessModel<fir::ReboxOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto reboxOp = mlir::cast<fir::ReboxOp>(op);
  collectReferencedSymbolsForType(reboxOp.getBox().getType(), op, symbols,
                                  symbolTable);
}

template <>
void IndirectGlobalAccessModel<fir::TypeDescOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto typeDescOp = mlir::cast<fir::TypeDescOp>(op);
  collectReferencedSymbolsForType(typeDescOp.getInType(), op, symbols,
                                  symbolTable);
}

template <>
void IndirectGlobalAccessModel<fir::UseStmtOp>::getReferencedSymbols(
    mlir::Operation *op, llvm::SmallVectorImpl<mlir::SymbolRefAttr> &symbols,
    mlir::SymbolTable *symbolTable) const {
  auto useStmtOp = mlir::cast<fir::UseStmtOp>(op);
  if (auto onlySymbols = useStmtOp.getOnlySymbols()) {
    for (auto attr : *onlySymbols)
      if (auto symRef = mlir::dyn_cast<mlir::SymbolRefAttr>(attr))
        symbols.push_back(symRef);
  }
  if (auto renames = useStmtOp.getRenames()) {
    for (auto attr : *renames)
      if (auto renameAttr = mlir::dyn_cast<fir::UseRenameAttr>(attr))
        symbols.push_back(renameAttr.getSymbol());
  }
  if (auto commonBlockMembers = useStmtOp.getCommonBlockMembers()) {
    for (auto attr : *commonBlockMembers)
      if (auto member = mlir::dyn_cast<fir::UseCommonBlockMemberAttr>(attr)) {
        symbols.push_back(member.getCommonBlock());
        collectReferencedSymbolsForType(member.getFortranType(), op, symbols,
                                        symbolTable);
      }
  }
}

template <>
bool OperationMoveModel<mlir::acc::LoopOp>::canMoveFromDescendant(
    mlir::Operation *op, mlir::Operation *descendant,
    mlir::Operation *candidate) const {
  // It should be always allowed to move operations from descendants
  // of acc.loop into the acc.loop.
  return true;
}

template <>
bool OperationMoveModel<mlir::acc::LoopOp>::canMoveOutOf(
    mlir::Operation *op, mlir::Operation *candidate) const {
  // Disallow moving operations, which have operands that are referenced
  // in the data operands (e.g. in [first]private() etc.) of the acc.loop.
  // For example:
  //   %17 = acc.private var(%16 : !fir.box<!fir.array<?xf32>>)
  //   acc.loop private(%17 : !fir.box<!fir.array<?xf32>>) ... {
  //     %19 = fir.box_addr %17
  //   }
  // We cannot hoist %19 without violating assumptions that OpenACC
  // transformations rely on.

  // In general, some movement out of acc.loop is allowed,
  // so return true if candidate is nullptr.
  if (!candidate)
    return true;

  auto loopOp = mlir::cast<mlir::acc::LoopOp>(op);
  unsigned numDataOperands = loopOp.getNumDataOperands();
  for (unsigned i = 0; i < numDataOperands; ++i) {
    mlir::Value dataOperand = loopOp.getDataOperand(i);
    if (llvm::any_of(candidate->getOperands(),
                     [&](mlir::Value candidateOperand) {
                       return dataOperand == candidateOperand;
                     }))
      return false;
  }
  return true;
}

// Return true iff 'candidate' can be hoisted out of 'op',
// which is an OpenACC compute operation (e.g. kernels, parallel, etc.).
template <typename Op>
bool OperationMoveModel<Op>::canMoveOutOf(mlir::Operation *op,
                                          mlir::Operation *candidate) const {
  // In general, some movement out of the compute operations is allowed,
  // so return true if candidate is nullptr.
  if (!candidate)
    return true;

  // Hoist operations with trivial type operands and results.
  return llvm::all_of(candidate->getOperands(),
                      [](mlir::Value operand) {
                        return fir::isa_trivial(operand.getType());
                      }) &&
         llvm::all_of(candidate->getResults(), [](mlir::Value result) {
           return fir::isa_trivial(result.getType());
         });
}

template <>
bool OperationMoveModel<mlir::acc::KernelsOp>::canMoveFromDescendant(
    mlir::Operation *op, mlir::Operation *descendant,
    mlir::Operation *candidate) const {
  return true;
}

template bool OperationMoveModel<mlir::acc::KernelsOp>::canMoveOutOf(
    mlir::Operation *op, mlir::Operation *candidate) const;

template <>
bool OperationMoveModel<mlir::acc::ParallelOp>::canMoveFromDescendant(
    mlir::Operation *op, mlir::Operation *descendant,
    mlir::Operation *candidate) const {
  return true;
}

template bool OperationMoveModel<mlir::acc::ParallelOp>::canMoveOutOf(
    mlir::Operation *op, mlir::Operation *candidate) const;

template <>
bool OperationMoveModel<mlir::acc::SerialOp>::canMoveFromDescendant(
    mlir::Operation *op, mlir::Operation *descendant,
    mlir::Operation *candidate) const {
  return true;
}

template bool OperationMoveModel<mlir::acc::SerialOp>::canMoveOutOf(
    mlir::Operation *op, mlir::Operation *candidate) const;

} // namespace fir::acc
