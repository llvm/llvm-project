//===-- ConvertCall.cpp ---------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Coding style: https://mlir.llvm.org/getting_started/DeveloperGuide/
//
//===----------------------------------------------------------------------===//

#include "flang/Lower/ConvertCall.h"
#include "flang/Evaluate/tools.h"
#include "flang/Lower/Allocatable.h"
#include "flang/Lower/CUDA.h"
#include "flang/Lower/ConvertExprToHLFIR.h"
#include "flang/Lower/ConvertProcedureDesignator.h"
#include "flang/Lower/ConvertType.h"
#include "flang/Lower/ConvertVariable.h"
#include "flang/Lower/CustomIntrinsicCall.h"
#include "flang/Lower/HlfirIntrinsics.h"
#include "flang/Lower/OpenACC.h"
#include "flang/Lower/OpenMP.h"
#include "flang/Lower/PFTBuilder.h"
#include "flang/Lower/StatementContext.h"
#include "flang/Lower/SymbolMap.h"
#include "flang/Optimizer/Builder/BoxValue.h"
#include "flang/Optimizer/Builder/CUDAIntrinsicCall.h"
#include "flang/Optimizer/Builder/CUFCommon.h"
#include "flang/Optimizer/Builder/Character.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Builder/HLFIRTools.h"
#include "flang/Optimizer/Builder/IntrinsicCall.h"
#include "flang/Optimizer/Builder/LowLevelIntrinsics.h"
#include "flang/Optimizer/Builder/MutableBox.h"
#include "flang/Optimizer/Builder/Runtime/Allocatable.h"
#include "flang/Optimizer/Builder/Runtime/CUDA/Descriptor.h"
#include "flang/Optimizer/Builder/Runtime/Derived.h"
#include "flang/Optimizer/Builder/Runtime/Stop.h"
#include "flang/Optimizer/Builder/Todo.h"
#include "flang/Optimizer/Dialect/CUF/CUFOps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "flang/Semantics/tools.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include <optional>

#define DEBUG_TYPE "flang-lower-expr"

static llvm::cl::opt<bool> useHlfirIntrinsicOps(
    "use-hlfir-intrinsic-ops", llvm::cl::init(true),
    llvm::cl::desc("Lower via HLFIR transformational intrinsic operations such "
                   "as hlfir.sum"));

static constexpr char tempResultName[] = ".tmp.func_result";

/// Helper to package a Value and its properties into an ExtendedValue.
static fir::ExtendedValue toExtendedValue(mlir::Location loc, mlir::Value base,
                                          llvm::ArrayRef<mlir::Value> extents,
                                          llvm::ArrayRef<mlir::Value> lengths) {
  mlir::Type type = base.getType();
  if (mlir::isa<fir::BaseBoxType>(type))
    return fir::BoxValue(base, /*lbounds=*/{}, lengths, extents);
  type = fir::unwrapRefType(type);
  if (mlir::isa<fir::BaseBoxType>(type))
    return fir::MutableBoxValue(base, lengths, /*mutableProperties*/ {});
  if (auto seqTy = mlir::dyn_cast<fir::SequenceType>(type)) {
    if (seqTy.getDimension() != extents.size())
      fir::emitFatalError(loc, "incorrect number of extents for array");
    if (mlir::isa<fir::CharacterType>(seqTy.getEleTy())) {
      if (lengths.empty())
        fir::emitFatalError(loc, "missing length for character");
      assert(lengths.size() == 1);
      return fir::CharArrayBoxValue(base, lengths[0], extents);
    }
    return fir::ArrayBoxValue(base, extents);
  }
  if (mlir::isa<fir::CharacterType>(type)) {
    if (lengths.empty())
      fir::emitFatalError(loc, "missing length for character");
    assert(lengths.size() == 1);
    return fir::CharBoxValue(base, lengths[0]);
  }
  return base;
}

/// Lower a type(C_PTR/C_FUNPTR/C_DEVPTR) argument with VALUE attribute into a
/// reference. A C pointer can correspond to a Fortran dummy argument of type
/// C_PTR with the VALUE attribute. (see 18.3.6 note 3).
static mlir::Value genRecordCPtrValueArg(fir::FirOpBuilder &builder,
                                         mlir::Location loc, mlir::Value rec,
                                         mlir::Type) {
  mlir::Value cVal = fir::factory::genCPtrOrCFunptrValue(builder, loc, rec);
  return builder.createConvert(loc, fir::ReferenceType::get(cVal.getType()),
                               cVal);
}

// Find the argument that corresponds to the host associations.
// Verify some assumptions about how the signature was built here.
[[maybe_unused]] static unsigned findHostAssocTuplePos(mlir::func::FuncOp fn) {
  // Scan the argument list from last to first as the host associations are
  // appended for now.
  for (unsigned i = fn.getNumArguments(); i > 0; --i)
    if (fn.getArgAttr(i - 1, fir::getHostAssocAttrName())) {
      // Host assoc tuple must be last argument (for now).
      assert(i == fn.getNumArguments() && "tuple must be last");
      return i - 1;
    }
  llvm_unreachable("anyFuncArgsHaveAttr failed");
}

mlir::Value
Fortran::lower::argumentHostAssocs(Fortran::lower::AbstractConverter &converter,
                                   mlir::Value arg) {
  if (auto addr = mlir::dyn_cast_or_null<fir::AddrOfOp>(arg.getDefiningOp())) {
    auto &builder = converter.getFirOpBuilder();
    if (auto funcOp = builder.getNamedFunction(addr.getSymbol()))
      if (fir::anyFuncArgsHaveAttr(funcOp, fir::getHostAssocAttrName()))
        return converter.hostAssocTupleValue();
  }
  return {};
}

static bool mustCastFuncOpToCopeWithImplicitInterfaceMismatch(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    mlir::FunctionType callSiteType, mlir::FunctionType funcOpType) {
  // Deal with argument number mismatch by making a function pointer so
  // that function type cast can be inserted. Do not emit a warning here
  // because this can happen in legal program if the function is not
  // defined here and it was first passed as an argument without any more
  // information.
  if (callSiteType.getNumResults() != funcOpType.getNumResults() ||
      callSiteType.getNumInputs() != funcOpType.getNumInputs())
    return true;

  // Implicit interface result type mismatch are not standard Fortran, but
  // some compilers are not complaining about it.  The front end is not
  // protecting lowering from this currently. Support this with a
  // discouraging warning.
  // Cast the actual function to the current caller implicit type because
  // that is the behavior we would get if we could not see the definition.
  if (callSiteType.getResults() != funcOpType.getResults()) {
    LLVM_DEBUG(mlir::emitWarning(
        loc, "a return type mismatch is not standard compliant and may "
             "lead to undefined behavior."));
    return true;
  }

  // In HLFIR, there is little attempt to cope with implicit interface
  // mismatch on the arguments. The argument are always prepared according
  // to the implicit interface. Cast the actual function if any of the
  // argument mismatch cannot be dealt with a simple fir.convert.
  for (auto [actualType, dummyType] :
       llvm::zip(callSiteType.getInputs(), funcOpType.getInputs()))
    if (actualType != dummyType &&
        !fir::ConvertOp::canBeConverted(actualType, dummyType))
      return true;
  return false;
}

namespace {
/// Type used to call a known function from arguments prepared for the call
/// site, and how the call must be emitted.
struct DirectCallSignature {
  mlir::FunctionType type;
  /// Call through the function address cast to `type`.
  bool mustCast = false;
  /// Append the host association tuple to the arguments.
  bool addHostAssociations = false;
};
} // namespace

static DirectCallSignature getDirectCallSignature(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    mlir::FunctionType callSiteType, mlir::func::FuncOp func) {
  DirectCallSignature signature;
  mlir::FunctionType funcOpType = func.getFunctionType();
  if (callSiteType.getNumResults() == funcOpType.getNumResults() &&
      callSiteType.getNumInputs() + 1 == funcOpType.getNumInputs() &&
      fir::anyFuncArgsHaveAttr(func, fir::getHostAssocAttrName())) {
    // The number of arguments is off by one, and we're lowering a function
    // with host associations. Modify call to include host associations
    // argument by appending the value at the end of the operands.
    assert(funcOpType.getInput(findHostAssocTuplePos(func)) ==
           converter.hostAssocTupleValue().getType());
    signature.addHostAssociations = true;
  }
  // When this is not a call to an internal procedure (where there is a
  // mismatch due to the extra argument, but the interface is otherwise
  // explicit and safe), handle interface mismatch due to F77 implicit
  // interface "abuse" with a function address cast if needed.
  signature.mustCast = !signature.addHostAssociations &&
                       mustCastFuncOpToCopeWithImplicitInterfaceMismatch(
                           loc, converter, callSiteType, funcOpType);
  signature.type = signature.mustCast ? callSiteType : funcOpType;
  return signature;
}

/// Convert the actual arguments prepared in \p caller to the inputs of
/// \p funcType and append them to \p operands.
static void genCallArguments(mlir::Location loc,
                             Fortran::lower::AbstractConverter &converter,
                             Fortran::lower::CallerInterface &caller,
                             mlir::FunctionType funcType,
                             llvm::SmallVectorImpl<mlir::Value> &operands) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  // Deal with potential mismatches in arguments types. Passing an array to a
  // scalar argument should for instance be tolerated here.
  for (auto [fst, snd] : llvm::zip(caller.getInputs(), funcType.getInputs())) {
    // When passing arguments to a procedure that can be called by implicit
    // interface, allow any character actual arguments to be passed to dummy
    // arguments of any type and vice versa.
    mlir::Value cast;
    auto *context = builder.getContext();

    if (mlir::isa<fir::BoxProcType>(snd) &&
        mlir::isa<mlir::FunctionType>(fst.getType())) {
      mlir::FunctionType funcTy = mlir::FunctionType::get(context, {}, {});
      fir::BoxProcType boxProcTy = builder.getBoxProcType(funcTy);
      if (mlir::Value host = argumentHostAssocs(converter, fst)) {
        cast = fir::EmboxProcOp::create(builder, loc, boxProcTy,
                                        llvm::ArrayRef<mlir::Value>{fst, host});
      } else {
        cast = fir::EmboxProcOp::create(builder, loc, boxProcTy, fst);
      }
    } else {
      mlir::Type fromTy = fir::unwrapRefType(fst.getType());
      if (fir::isa_builtin_cptr_type(fromTy) &&
          Fortran::lower::isCPtrArgByValueType(snd)) {
        cast = genRecordCPtrValueArg(builder, loc, fst, fromTy);
      } else if (fir::isa_derived(snd) && !fir::isa_derived(fst.getType())) {
        // TODO: remove this TODO once the old lowering is gone.
        TODO(loc, "derived type argument passed by value");
      } else {
        // With the lowering to HLFIR, box arguments have already been built
        // according to the attributes, rank, bounds, and type they should have.
        // Do not attempt any reboxing here that could break this.
        // When dealing with a dummy character argument (fir.boxchar), the
        // effective argument might be a non-character raw pointer. This may
        // happen when calling an implicit interface that was previously called
        // with a character argument, or when calling an explicit interface with
        // an IgnoreTKR dummy character arguments. Allow creating a fir.boxchar
        // from the raw pointer, which requires a non-trivial type conversion.
        const bool allowCharacterConversions = true;
        bool isVolatile = fir::isa_volatile_type(snd);
        cast = builder.createVolatileCast(loc, isVolatile, fst);
        cast = builder.convertWithSemantics(loc, snd, cast,
                                            allowCharacterConversions,
                                            /*allowRebox=*/false);
      }
    }
    operands.push_back(cast);
  }
}

static mlir::Value readDim3Value(fir::FirOpBuilder &builder, mlir::Location loc,
                                 mlir::Value dim3Addr, llvm::StringRef comp) {
  mlir::Type i32Ty = builder.getI32Type();
  mlir::Type refI32Ty = fir::ReferenceType::get(i32Ty);
  llvm::SmallVector<mlir::Value> lenParams;

  mlir::Value designate = hlfir::DesignateOp::create(
      builder, loc, refI32Ty, dim3Addr, /*component=*/comp,
      /*componentShape=*/mlir::Value{}, hlfir::DesignateOp::Subscripts{},
      /*substring=*/mlir::ValueRange{}, /*complexPartAttr=*/std::nullopt,
      mlir::Value{}, lenParams);

  return hlfir::loadTrivialScalar(loc, builder, hlfir::Entity{designate});
}

static mlir::Value remapActualToDummyDescriptor(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    Fortran::lower::SymMap &symMap,
    const Fortran::lower::CallerInterface::PassedEntity &arg,
    Fortran::lower::CallerInterface &caller, bool isBindcCall) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  mlir::IndexType idxTy = builder.getIndexType();
  mlir::Value zero = builder.createIntegerConstant(loc, idxTy, 0);
  Fortran::lower::StatementContext localStmtCtx;
  auto lowerSpecExpr = [&](const auto &expr,
                           bool isAssumedSizeExtent) -> mlir::Value {
    mlir::Value convertExpr = builder.createConvert(
        loc, idxTy, fir::getBase(converter.genExprValue(expr, localStmtCtx)));
    if (isAssumedSizeExtent)
      return convertExpr;
    return fir::factory::genMaxWithZero(builder, loc, convertExpr);
  };
  bool mapSymbols = caller.mustMapInterfaceSymbolsForDummyArgument(arg);
  if (mapSymbols) {
    symMap.pushScope();
    const Fortran::semantics::Symbol *sym = caller.getDummySymbol(arg);
    assert(sym && "call must have explicit interface to map interface symbols");
    Fortran::lower::mapCallInterfaceSymbolsForDummyArgument(converter, caller,
                                                            symMap, *sym);
  }
  llvm::SmallVector<mlir::Value> extents;
  llvm::SmallVector<mlir::Value> lengths;
  mlir::Type dummyBoxType = caller.getDummyArgumentType(arg);
  mlir::Type dummyBaseType = fir::unwrapPassByRefType(dummyBoxType);
  if (mlir::isa<fir::SequenceType>(dummyBaseType)) {
    // Rank-1 bound elements share one base; evaluate it once for all
    // dimensions instead of re-evaluating a call-valued base per extent.
    if (const Fortran::semantics::Symbol *dummySym = caller.getDummySymbol(arg))
      extents = Fortran::lower::lowerExplicitMappedExtents(
          converter, loc, *dummySym, symMap, localStmtCtx);
    if (extents.empty())
      caller.walkDummyArgumentExtents(
          arg,
          [&](const Fortran::lower::SomeExpr &e, bool isAssumedSizeExtent) {
            extents.emplace_back(lowerSpecExpr(e, isAssumedSizeExtent));
          });
  }
  mlir::Value shape;
  if (!extents.empty()) {
    if (isBindcCall) {
      // Preserve zero lower bounds (see F'2023 18.5.3).
      llvm::SmallVector<mlir::Value> lowerBounds(extents.size(), zero);
      shape = builder.genShape(loc, lowerBounds, extents);
    } else {
      shape = builder.genShape(loc, extents);
    }
  }

  hlfir::Entity explicitArgument = hlfir::Entity{caller.getInput(arg)};
  mlir::Type dummyElementType = fir::unwrapSequenceType(dummyBaseType);
  if (auto recType = llvm::dyn_cast<fir::RecordType>(dummyElementType))
    if (recType.getNumLenParams() > 0)
      TODO(loc, "sequence association of length parameterized derived type "
                "dummy arguments");
  if (fir::isa_char(dummyElementType))
    lengths.emplace_back(hlfir::genCharLength(loc, builder, explicitArgument));
  mlir::Value baseAddr =
      hlfir::genVariableRawAddress(loc, builder, explicitArgument);
  baseAddr = builder.createConvert(loc, fir::ReferenceType::get(dummyBaseType),
                                   baseAddr);
  mlir::Value mold;
  if (fir::isPolymorphicType(dummyBoxType))
    mold = explicitArgument;
  mlir::Value remapped =
      fir::EmboxOp::create(builder, loc, dummyBoxType, baseAddr, shape,
                           /*slice=*/mlir::Value{}, lengths, mold);
  if (mapSymbols)
    symMap.popScope();
  return remapped;
}

/// Create a descriptor for sequenced associated descriptor that are passed
/// by descriptor. Sequence association (F'2023 15.5.2.12) implies that the
/// dummy shape and rank need to not be the same as the actual argument. This
/// helper creates a descriptor based on the dummy shape and rank (sequence
/// association can only happen with explicit and assumed-size array) so that it
/// is safe to assume the rank of the incoming descriptor inside the callee.
/// This helper must be called once all the actual arguments have been lowered
/// and placed inside "caller". Copy-in/copy-out must already have been
/// generated if needed using the actual argument shape (the dummy shape may be
/// assumed-size).
static void remapActualToDummyDescriptors(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    Fortran::lower::SymMap &symMap,
    const Fortran::lower::PreparedActualArguments &loweredActuals,
    Fortran::lower::CallerInterface &caller, bool isBindcCall) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  for (auto [preparedActual, arg] :
       llvm::zip(loweredActuals, caller.getPassedArguments())) {
    if (arg.isSequenceAssociatedDescriptor()) {
      if (!preparedActual.value().handleDynamicOptional()) {
        mlir::Value remapped = remapActualToDummyDescriptor(
            loc, converter, symMap, arg, caller, isBindcCall);
        caller.placeInput(arg, remapped);
      } else {
        // Absent optional actual argument descriptor cannot be read and
        // remapped unconditionally.
        mlir::Type dummyType = caller.getDummyArgumentType(arg);
        mlir::Value isPresent = preparedActual.value().getIsPresent();
        auto &argLambdaCapture = arg;
        mlir::Value remapped =
            builder
                .genIfOp(loc, {dummyType}, isPresent,
                         /*withElseRegion=*/true)
                .genThen([&]() {
                  mlir::Value newBox = remapActualToDummyDescriptor(
                      loc, converter, symMap, argLambdaCapture, caller,
                      isBindcCall);
                  fir::ResultOp::create(builder, loc, newBox);
                })
                .genElse([&]() {
                  mlir::Value absent =
                      fir::AbsentOp::create(builder, loc, dummyType);
                  fir::ResultOp::create(builder, loc, absent);
                })
                .getResults()[0];
        caller.placeInput(arg, remapped);
      }
    }
  }
}

static void
getResultLengthFromElementalOp(fir::FirOpBuilder &builder,
                               llvm::SmallVectorImpl<mlir::Value> &lengths) {
  auto elemental = llvm::dyn_cast_or_null<hlfir::ElementalOp>(
      builder.getInsertionBlock()->getParentOp());
  if (elemental)
    for (mlir::Value len : elemental.getTypeparams())
      lengths.push_back(len);
}

// Go through the args. Any descriptor args that have ignore_tkr(c) cause
// function type modification to avoid changing the descriptor args.
static std::optional<mlir::FunctionType>
getTypeWithIgnoreTkrC(mlir::FunctionType funcType,
                      Fortran::lower::CallerInterface &caller,
                      mlir::MLIRContext *context) {
  llvm::SmallVector<mlir::Type> newInputs =
      llvm::to_vector(funcType.getInputs());
  bool typeChanged = false;
  for (const auto &arg : caller.getPassedArguments()) {
    if (arg.firArgument >= 0 &&
        arg.firArgument < static_cast<int>(newInputs.size())) {

      // Only need to change the arg type for ignore_tkr(c)
      if (!arg.testTKR(Fortran::common::IgnoreTKR::Contiguous))
        continue;

      mlir::Type expectedType = newInputs[arg.firArgument];
      // Cast is only needed for descriptors
      if (!fir::isa_box_type(expectedType))
        continue;

      // Handle ignore_tkr(c) for descriptors
      mlir::Value actual = caller.getInput(arg);
      if (!actual)
        continue;

      mlir::Type actualType = actual.getType();
      if (fir::isBoxAddress(actualType)) {
        newInputs[arg.firArgument] = actualType;
        typeChanged = true;
      }
    }
  }

  if (typeChanged) {
    // At least one of the arguments had its type changed, so need to
    // create a new function type to be used in a cast.
    return mlir::FunctionType::get(context, newInputs, funcType.getResults());
  }

  return std::nullopt;
}

static bool mustDestroyOrFinalizeFunctionResult(
    mlir::FunctionType callSiteType,
    std::optional<Fortran::evaluate::DynamicType> retTy) {
  if (callSiteType.getNumResults() == 0 || !retTy.has_value())
    return false;
  if (fir::isPointerType(callSiteType.getResult(0)))
    return false;
  if (retTy->IsPolymorphic() || retTy->IsUnlimitedPolymorphic())
    return true;
  if (retTy->category() != Fortran::common::TypeCategory::Derived)
    return false;
  return Fortran::semantics::MayRequireFinalization(
             retTy->GetDerivedTypeSpec()) ||
         hlfir::mayHaveAllocatableComponent(callSiteType.getResult(0));
}

/// Return the result symbol of the procedure being called, if it is known.
static const Fortran::semantics::Symbol *
getResultSymbol(Fortran::lower::CallerInterface &caller) {
  return caller.getInterfaceDetails() ? &caller.getResultSymbol() : nullptr;
}

/// Return true if the storage of an allocatable function result may have been
/// obtained from an allocator other than the default one, so that the caller
/// cannot release it with an inlined free. A result with a CUDA data attribute
/// is allocated with the matching CUDA allocator. Under -gpu=unified, a plain
/// allocatable result is given the unified allocator (see
/// Fortran::lower::getAllocatorIdxForUnified).
static bool
resultMayUseNonDefaultAllocator(Fortran::lower::AbstractConverter &converter,
                                const Fortran::semantics::Symbol *resultSym) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  if (resultSym && Fortran::lower::translateSymbolCUFDataAttribute(
                       builder.getContext(), *resultSym))
    return true;
  return converter.getFoldingContext().languageFeatures().IsEnabled(
             Fortran::common::LanguageFeature::CudaUnified) &&
         !cuf::isCUDADeviceContext(builder.getRegion());
}

/// Deallocate the allocatable function result \p box, if allocated, through
/// the runtime, which releases its storage with the allocator recorded in its
/// descriptor. The result is not finalized: this is the caller's job.
static void genResultDeallocationNoFinal(fir::FirOpBuilder &builder,
                                         mlir::Location loc,
                                         const fir::MutableBoxValue &box) {
  mlir::Value isAllocated =
      fir::factory::genIsAllocatedOrAssociatedTest(builder, loc, box);
  builder.genIfThen(loc, isAllocated)
      .genThen([&]() {
        mlir::Value desc = fir::factory::getMutableIRBox(builder, loc, box);
        fir::runtime::genAllocatableDeallocateNoFinal(builder, loc, desc);
      })
      .end();
}

/// Return the CUDA data attribute of each descriptor in \p args as call
/// argument attributes, or null if none has one. Codegen reads them to place
/// descriptors passed to BIND(C) device dummies in device-accessible memory,
/// since foreign code may launch a kernel on them.
static mlir::ArrayAttr
genCUDADataArgAttrs(fir::FirOpBuilder &builder,
                    const Fortran::lower::CallerInterface &caller,
                    mlir::ValueRange args) {
  llvm::SmallVector<mlir::Attribute> argAttrs(args.size(),
                                              builder.getDictionaryAttr({}));
  bool hasDataAttr = false;
  for (unsigned i = 0, e = std::min<std::size_t>(args.size(),
                                                 caller.getNumFIRArguments());
       i < e; ++i) {
    if (!mlir::isa<fir::BaseBoxType>(args[i].getType()))
      continue;
    for (const mlir::NamedAttribute &attr : caller.getFIRArgumentAttributes(i))
      if (attr.getName() == cuf::getDataAttrName()) {
        argAttrs[i] = builder.getDictionaryAttr(attr);
        hasDataAttr = true;
      }
  }
  return hasDataAttr ? builder.getArrayAttr(argAttrs) : mlir::ArrayAttr{};
}

std::tuple<Fortran::lower::LoweredResult, bool, mlir::Operation *>
Fortran::lower::genCallOpAndResult(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    Fortran::lower::SymMap &symMap, Fortran::lower::StatementContext &stmtCtx,
    Fortran::lower::CallerInterface &caller, mlir::FunctionType callSiteType,
    std::optional<mlir::Type> resultType, bool isElemental) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  using PassBy = Fortran::lower::CallerInterface::PassEntityBy;
  bool mustPopSymMap = false;
  mlir::Operation *callOp = nullptr;

  llvm::SmallVector<mlir::Value> resultLengths;
  if (isElemental)
    getResultLengthFromElementalOp(builder, resultLengths);
  if (caller.mustMapInterfaceSymbolsForResult() && resultLengths.empty()) {
    // Do not map the dummy symbols again inside the loop to compute elemental
    // function result whose length was already computed outside of the loop.
    symMap.pushScope();
    mustPopSymMap = true;
    Fortran::lower::mapCallInterfaceSymbolsForResult(converter, caller, symMap);
  }
  // If this is an indirect call, retrieve the function address. Also retrieve
  // the result length if this is a character function (note that this length
  // will be used only if there is no explicit length in the local interface).
  mlir::Value funcPointer;
  mlir::Value charFuncPointerLength;
  if (const Fortran::evaluate::ProcedureDesignator *procDesignator =
          caller.getIfIndirectCall()) {
    if (mlir::Value passedArg = caller.getIfPassedArg()) {
      // Procedure pointer component call with PASS argument. To avoid
      // "double" lowering of the ComponentRef, semantics only place the
      // ComponentRef in the ActualArguments, not in the ProcedureDesignator (
      // that is only the component symbol).
      // Fetch the passed argument and addresses of its procedure pointer
      // component.
      funcPointer = Fortran::lower::derefPassProcPointerComponent(
          loc, converter, *procDesignator, passedArg, symMap, stmtCtx);
    } else {
      Fortran::lower::SomeExpr expr{*procDesignator};
      fir::ExtendedValue loweredProc =
          converter.genExprAddr(loc, expr, stmtCtx);
      funcPointer = fir::getBase(loweredProc);
      // Dummy procedure may have assumed length, in which case the result
      // length was passed along the dummy procedure.
      // This is not possible with procedure pointer components.
      if (const fir::CharBoxValue *charBox = loweredProc.getCharBox())
        charFuncPointerLength = charBox->getLen();
    }
  }
  const bool isExprCall =
      callSiteType.getNumResults() == 1 &&
      llvm::isa<fir::SequenceType>(callSiteType.getResult(0));

  mlir::IndexType idxTy = builder.getIndexType();
  auto lowerSpecExpr = [&](const auto &expr) -> mlir::Value {
    mlir::Value convertExpr = builder.createConvert(
        loc, idxTy, fir::getBase(converter.genExprValue(expr, stmtCtx)));
    return fir::factory::genMaxWithZero(builder, loc, convertExpr);
  };
  mlir::Value arrayResultShape;
  hlfir::EvaluateInMemoryOp evaluateInMemory;
  auto allocatedResult = [&]() -> std::optional<fir::ExtendedValue> {
    llvm::SmallVector<mlir::Value> extents;
    llvm::SmallVector<mlir::Value> lengths;
    if (!caller.callerAllocateResult())
      return {};
    mlir::Type type = caller.getResultStorageType();
    if (mlir::isa<fir::SequenceType>(type)) {
      // Rank-1 bound elements share one base; evaluate it once for all
      // dimensions instead of re-evaluating a call-valued base per extent.
      if (const Fortran::semantics::SubprogramDetails *ifaceDetails =
              caller.getInterfaceDetails())
        extents = Fortran::lower::lowerExplicitMappedExtents(
            converter, loc, ifaceDetails->result(), symMap, stmtCtx);
      if (extents.empty())
        caller.walkResultExtents(
            [&](const Fortran::lower::SomeExpr &e, bool isAssumedSizeExtent) {
              assert(!isAssumedSizeExtent && "result cannot be assumed-size");
              extents.emplace_back(lowerSpecExpr(e));
            });
    }
    if (resultLengths.empty()) {
      caller.walkResultLengths(
          [&](const Fortran::lower::SomeExpr &e, bool isAssumedSizeExtent) {
            assert(!isAssumedSizeExtent && "result cannot be assumed-size");
            lengths.emplace_back(lowerSpecExpr(e));
          });
    } else {
      // Use lengths precomputed before elemental loops.
      lengths = resultLengths;
    }

    // Result length parameters should not be provided to box storage
    // allocation and save_results, but they are still useful information to
    // keep in the ExtendedValue if non-deferred.
    if (!mlir::isa<fir::BoxType>(type)) {
      if (fir::isa_char(fir::unwrapSequenceType(type)) && lengths.empty()) {
        // Calling an assumed length function. This is only possible if this
        // is a call to a character dummy procedure.
        if (!charFuncPointerLength)
          fir::emitFatalError(loc, "failed to retrieve character function "
                                   "length while calling it");
        lengths.push_back(charFuncPointerLength);
      }
      resultLengths = lengths;
    }

    if (!extents.empty())
      arrayResultShape = builder.genShape(loc, extents);

    if (isExprCall) {
      mlir::Type exprType = hlfir::getExprType(type);
      evaluateInMemory = hlfir::EvaluateInMemoryOp::create(
          builder, loc, exprType, arrayResultShape, resultLengths);
      builder.setInsertionPointToStart(&evaluateInMemory.getBody().front());
      return toExtendedValue(loc, evaluateInMemory.getMemory(), extents,
                             lengths);
    }

    if ((!extents.empty() || !lengths.empty()) && !isElemental) {
      // Note: in the elemental context, the alloca ownership inside the
      // elemental region is implicit, and later pass in lowering (stack
      // reclaim) fir.do_loop will be in charge of emitting any stack
      // save/restore if needed.
      auto *bldr = &converter.getFirOpBuilder();
      mlir::Value sp = bldr->genStackSave(loc);
      stmtCtx.attachCleanup(
          [bldr, loc, sp]() { bldr->genStackRestore(loc, sp); });
    }
    mlir::Value temp =
        builder.createTemporary(loc, type, ".result", extents, resultLengths);
    return toExtendedValue(loc, temp, extents, lengths);
  }();

  if (mustPopSymMap)
    symMap.popScope();

  // Place allocated result
  if (allocatedResult) {
    if (std::optional<Fortran::lower::CallInterface<
            Fortran::lower::CallerInterface>::PassedEntity>
            resultArg = caller.getPassedResult()) {
      if (resultArg->passBy == PassBy::AddressAndLength)
        caller.placeAddressAndLengthInput(*resultArg,
                                          fir::getBase(*allocatedResult),
                                          fir::getLen(*allocatedResult));
      else if (resultArg->passBy == PassBy::BaseAddress)
        caller.placeInput(*resultArg, fir::getBase(*allocatedResult));
      else
        fir::emitFatalError(
            loc, "only expect character scalar result to be passed by ref");
    }
  }

  // In older Fortran, procedure argument types are inferred. This may lead
  // different view of what the function signature is in different locations.
  // Casts are inserted as needed below to accommodate this.

  // The mlir::func::FuncOp type prevails, unless it has a different number of
  // arguments which can happen in legal program if it was passed as a dummy
  // procedure argument earlier with no further type information.
  mlir::SymbolRefAttr funcSymbolAttr;
  mlir::FunctionType funcType = callSiteType;
  bool mustCastFunc = false;
  bool addHostAssociations = false;
  if (!funcPointer) {
    mlir::SymbolRefAttr symbolAttr =
        builder.getSymbolRefAttr(caller.getMangledName());
    DirectCallSignature signature = getDirectCallSignature(
        loc, converter, callSiteType, caller.getFuncOp());
    funcType = signature.type;
    mustCastFunc = signature.mustCast;
    addHostAssociations = signature.addHostAssociations;
    funcSymbolAttr = symbolAttr;

    // Issue a warning if the procedure name conflicts with
    // a runtime function name a call to which has been already
    // lowered (implying that the FuncOp has been created).
    // The behavior is undefined in this case.
    if (caller.getFuncOp()->hasAttrOfType<mlir::UnitAttr>(
            fir::FIROpsDialect::getFirRuntimeAttrName()))
      LLVM_DEBUG(mlir::emitWarning(
          loc,
          llvm::Twine("function name '") +
              llvm::Twine(symbolAttr.getLeafReference()) +
              llvm::Twine("' conflicts with a runtime function name used by "
                          "Flang - this may lead to undefined behavior")));
  }

  // If we have any ignore_tkr(c) dummy args, adjust the function type to
  // have these args match the caller.
  if (auto modifiedFuncType =
          getTypeWithIgnoreTkrC(funcType, caller, builder.getContext())) {
    funcType = *modifiedFuncType;
    mustCastFunc = true;
  }

  // OpenMP dispatch `novariants`/`nocontext`: the callee is chosen at runtime.
  // Collect each condition with the procedure it selects, in priority order;
  // the procedure selected for the enclosing context is the fallback. Each
  // procedure is called directly with its own signature, including any host
  // association argument, using the actual arguments lowered once above.
  llvm::SmallVector<std::pair<mlir::Value, mlir::func::FuncOp>, 2>
      dispatchCallees;
  if (funcSymbolAttr && Fortran::lower::omp::isDispatchTargetCall(
                            caller.getCallDescription(), converter)) {
    mlir::Value novariantsCond =
        Fortran::lower::omp::getEnclosingDispatchNovariants(builder);
    mlir::Value nocontextCond =
        Fortran::lower::omp::getEnclosingDispatchNocontext(builder);
    const Fortran::semantics::Symbol *baseSym =
        caller.getCallDescription().proc().GetSymbol();
    const Fortran::semantics::Symbol *selectedSym = caller.getProcedureSymbol();
    // A runtime choice is only needed when a variant was actually selected for
    // the enclosing dispatch context (otherwise the base is already the call
    // target and dropping the dispatch construct cannot introduce a variant).
    if ((novariantsCond || nocontextCond) && baseSym && selectedSym &&
        &baseSym->GetUltimate() != &selectedSym->GetUltimate()) {
      const Fortran::semantics::Symbol &baseUlt = baseSym->GetUltimate();
      const Fortran::semantics::Symbol &selectedUlt =
          selectedSym->GetUltimate();
      auto getFunc = [&](const Fortran::semantics::Symbol &sym) {
        return Fortran::lower::getOrDeclareFunction(
            Fortran::evaluate::ProcedureDesignator{sym}, converter);
      };

      // `novariants(true)` takes precedence: always call the base.
      if (novariantsCond)
        dispatchCallees.emplace_back(novariantsCond, getFunc(baseUlt));

      // `nocontext(true)`: re-select the variant with the dispatch construct
      // removed from the OpenMP context. That may resolve to a different
      // variant (e.g. one matching `device={kind(host)}`) or to the base
      // procedure.
      if (nocontextCond) {
        const Fortran::semantics::Symbol *nocontextSym =
            Fortran::lower::omp::resolveDeclareVariantCallee(
                baseUlt, converter, /*excludeDispatchContext=*/true);
        const Fortran::semantics::Symbol &nocontextUlt =
            nocontextSym ? nocontextSym->GetUltimate() : baseUlt;
        if (&nocontextUlt != &selectedUlt)
          dispatchCallees.emplace_back(nocontextCond, getFunc(nocontextUlt));
      }
    }
  }

  if (!funcPointer && mustCastFunc)
    funcPointer = fir::AddrOfOp::create(
        builder, loc, caller.getFuncOp().getFunctionType(), funcSymbolAttr);
  if (funcPointer)
    funcSymbolAttr = {};

  llvm::SmallVector<mlir::Value> operands;
  // First operand of indirect call is the function pointer. Cast it to
  // required function type for the call to handle procedures that have a
  // compatible interface in Fortran, but that have different signatures in
  // FIR.
  if (funcPointer) {
    operands.push_back(
        mlir::isa<fir::BoxProcType>(funcPointer.getType())
            ? fir::BoxAddrOp::create(builder, loc, funcType, funcPointer)
            : builder.createConvert(loc, funcType, funcPointer));
  }

  genCallArguments(loc, converter, caller, funcType, operands);

  // Add host associations as necessary.
  if (addHostAssociations)
    operands.push_back(converter.hostAssocTupleValue());

  mlir::Value callResult;
  unsigned callNumResults;
  fir::FortranProcedureFlagsEnumAttr procAttrs =
      caller.getProcedureAttrs(builder.getContext());

  if (converter.getLoweringOptions().getCUDARuntimeCheck()) {
    if (caller.getCallDescription().chevrons().empty() &&
        !cuf::isCUDADeviceContext(builder.getRegion())) {
      for (auto [oper, arg] :
           llvm::zip(operands, caller.getPassedArguments())) {
        if (arg.testTKR(Fortran::common::IgnoreTKR::Contiguous))
          continue;
        if (auto boxTy = mlir::dyn_cast<fir::BaseBoxType>(oper.getType())) {
          const Fortran::semantics::Symbol *sym = caller.getDummySymbol(arg);
          if (sym && Fortran::evaluate::IsCUDADeviceSymbol(*sym))
            fir::runtime::cuda::genDescriptorCheckSection(builder, loc, oper);
        }
      }
    }
  }

  if (!caller.getCallDescription().chevrons().empty()) {
    // A call to a CUDA kernel with the chevron syntax.

    mlir::Type i32Ty = builder.getI32Type();
    mlir::Value one = builder.createIntegerConstant(loc, i32Ty, 1);

    mlir::Value grid_x, grid_y, grid_z;
    if (caller.getCallDescription().chevrons()[0].GetType()->category() ==
        Fortran::common::TypeCategory::Integer) {
      // If grid is an integer, it is converted to dim3(grid,1,1). Since z is
      // not used for the number of thread blocks, it is omitted in the op.
      grid_x = builder.createConvert(
          loc, i32Ty,
          fir::getBase(converter.genExprValue(
              caller.getCallDescription().chevrons()[0], stmtCtx)));
      grid_y = one;
      grid_z = one;
    } else {
      auto dim3Addr = converter.genExprAddr(
          caller.getCallDescription().chevrons()[0], stmtCtx);
      grid_x = readDim3Value(builder, loc, fir::getBase(dim3Addr), "x");
      grid_y = readDim3Value(builder, loc, fir::getBase(dim3Addr), "y");
      grid_z = readDim3Value(builder, loc, fir::getBase(dim3Addr), "z");
    }

    mlir::Value block_x, block_y, block_z;
    if (caller.getCallDescription().chevrons()[1].GetType()->category() ==
        Fortran::common::TypeCategory::Integer) {
      // If block is an integer, it is converted to dim3(block,1,1).
      block_x = builder.createConvert(
          loc, i32Ty,
          fir::getBase(converter.genExprValue(
              caller.getCallDescription().chevrons()[1], stmtCtx)));
      block_y = one;
      block_z = one;
    } else {
      auto dim3Addr = converter.genExprAddr(
          caller.getCallDescription().chevrons()[1], stmtCtx);
      block_x = readDim3Value(builder, loc, fir::getBase(dim3Addr), "x");
      block_y = readDim3Value(builder, loc, fir::getBase(dim3Addr), "y");
      block_z = readDim3Value(builder, loc, fir::getBase(dim3Addr), "z");
    }

    mlir::Value bytes; // bytes is optional.
    if (caller.getCallDescription().chevrons().size() > 2)
      bytes = builder.createConvert(
          loc, i32Ty,
          fir::getBase(converter.genExprValue(
              caller.getCallDescription().chevrons()[2], stmtCtx)));

    mlir::Value stream; // stream is optional.
    if (caller.getCallDescription().chevrons().size() > 3) {
      stream = fir::getBase(converter.genExprAddr(
          caller.getCallDescription().chevrons()[3], stmtCtx));
      if (!fir::unwrapRefType(stream.getType()).isInteger(64)) {
        auto i64Ty = mlir::IntegerType::get(builder.getContext(), 64);
        mlir::Value newStream = builder.createTemporary(loc, i64Ty);
        mlir::Value load = fir::LoadOp::create(builder, loc, stream);
        mlir::Value conv = fir::ConvertOp::create(builder, loc, i64Ty, load);
        fir::StoreOp::create(builder, loc, conv, newStream);
        stream = newStream;
      }
    }

    callOp = cuf::KernelLaunchOp::create(
        builder, loc, funcType.getResults(), funcSymbolAttr, grid_x, grid_y,
        grid_z, block_x, block_y, block_z, bytes, stream, operands,
        /*arg_attrs=*/nullptr, /*res_attrs=*/nullptr);
    callNumResults = 0;
  } else if (caller.requireDispatchCall()) {
    // Procedure call requiring a dynamic dispatch. Call is created with
    // fir.dispatch.

    // Get the raw procedure name. The procedure name is not mangled in the
    // binding table, but there can be a suffix to distinguish bindings of
    // the same name (which happens only when PRIVATE bindings exist in
    // ancestor types in other modules).
    const auto &ultimateSymbol =
        caller.getCallDescription().proc().GetSymbol()->GetUltimate();
    std::string procName = ultimateSymbol.name().ToString();
    if (const auto &binding{
            ultimateSymbol.get<Fortran::semantics::ProcBindingDetails>()};
        binding.numPrivatesNotOverridden() > 0)
      procName += "."s + std::to_string(binding.numPrivatesNotOverridden());
    fir::DispatchOp dispatch;
    if (std::optional<unsigned> passArg = caller.getPassArgIndex()) {
      // PASS, PASS(arg-name)
      // Note that caller.getInputs is used instead of operands to get the
      // passed object because interface mismatch issues may have inserted a
      // cast to the operand with a different declared type, which would break
      // later type bound call resolution in the FIR to FIR pass.
      mlir::Value passActual = caller.getInputs()[*passArg];
      if (std::optional<mlir::Value> original = caller.getOriginalPassArg())
        passActual = *original;
      dispatch = fir::DispatchOp::create(
          builder, loc, funcType.getResults(), builder.getStringAttr(procName),
          passActual, operands, builder.getI32IntegerAttr(*passArg),
          /*arg_attrs=*/nullptr,
          /*res_attrs=*/nullptr, procAttrs);
      callOp = dispatch;
    } else {
      // NOPASS
      const Fortran::evaluate::Component *component =
          caller.getCallDescription().proc().GetComponent();
      assert(component && "expect component for type-bound procedure call.");

      fir::ExtendedValue dataRefValue = Fortran::lower::convertDataRefToValue(
          loc, converter, component->base(), symMap, stmtCtx);
      mlir::Value passObject = fir::getBase(dataRefValue);

      if (fir::isa_ref_type(passObject.getType()))
        passObject = fir::LoadOp::create(builder, loc, passObject);
      dispatch = fir::DispatchOp::create(
          builder, loc, funcType.getResults(), builder.getStringAttr(procName),
          passObject, operands, nullptr, /*arg_attrs=*/nullptr,
          /*res_attrs=*/nullptr, procAttrs);
      callOp = dispatch;
    }
    callNumResults = dispatch.getNumResults();
    if (callNumResults != 0)
      callResult = dispatch.getResult(0);
  } else {
    // Standard procedure call with fir.call.
    fir::FortranInlineEnumAttr inlineAttr;

    if (caller.getCallDescription().hasNoInline())
      inlineAttr = fir::FortranInlineEnumAttr::get(
          builder.getContext(), fir::FortranInlineEnum::no_inline);
    else if (caller.getCallDescription().hasInlineHint())
      inlineAttr = fir::FortranInlineEnumAttr::get(
          builder.getContext(), fir::FortranInlineEnum::inline_hint);
    else if (caller.getCallDescription().hasAlwaysInline())
      inlineAttr = fir::FortranInlineEnumAttr::get(
          builder.getContext(), fir::FortranInlineEnum::always_inline);
    auto genCall = [&](mlir::FunctionType type, mlir::SymbolRefAttr callee,
                       mlir::ValueRange args) {
      mlir::ArrayAttr argAttrs;
      if (procAttrs &&
          fir::bitEnumContainsAny(procAttrs.getValue(),
                                  fir::FortranProcedureFlagsEnum::bind_c))
        argAttrs = genCUDADataArgAttrs(builder, caller,
                                       args.drop_front(callee ? 0 : 1));
      return fir::CallOp::create(builder, loc, type.getResults(), callee, args,
                                 argAttrs, /*res_attrs=*/nullptr, procAttrs,
                                 inlineAttr,
                                 /*accessGroups=*/mlir::ArrayAttr{});
    };
    if (dispatchCallees.empty()) {
      auto call = genCall(funcType, funcSymbolAttr, operands);
      callOp = call;

      callNumResults = call.getNumResults();
      if (callNumResults != 0)
        callResult = call.getResult(0);
    } else {
      // Emit `if (c0) call f0 else if (c1) call f1 ... else call selected`.
      // The abstract result conversion requires a fir.save_result right after
      // each call, so a result in memory is saved in every branch.
      llvm::SmallVector<mlir::Type> resultTypes;
      if (!caller.mustSaveResult())
        resultTypes.append(funcType.getResults().begin(),
                           funcType.getResults().end());
      auto finishBranch = [&](fir::CallOp call) {
        if (caller.mustSaveResult()) {
          assert(allocatedResult.has_value());
          fir::SaveResultOp::create(builder, loc, call.getResult(0),
                                    fir::getBase(*allocatedResult),
                                    arrayResultShape, resultLengths);
        } else if (!resultTypes.empty()) {
          fir::ResultOp::create(
              builder, loc,
              builder.createConvert(loc, resultTypes[0], call.getResult(0)));
        }
      };
      fir::IfOp outerIf;
      for (auto [condition, callee] : dispatchCallees) {
        auto ifOp = fir::IfOp::create(builder, loc, resultTypes, condition,
                                      /*withElseRegion=*/true);
        if (!outerIf)
          outerIf = ifOp;
        else if (!resultTypes.empty())
          fir::ResultOp::create(builder, loc, ifOp.getResults());
        builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
        DirectCallSignature signature =
            getDirectCallSignature(loc, converter, callSiteType, callee);
        if (auto modifiedFuncType = getTypeWithIgnoreTkrC(
                signature.type, caller, builder.getContext())) {
          signature.type = *modifiedFuncType;
          signature.mustCast = true;
        }
        mlir::SymbolRefAttr calleeAttr =
            builder.getSymbolRefAttr(callee.getSymName());
        llvm::SmallVector<mlir::Value> args;
        if (signature.mustCast) {
          mlir::Value address = fir::AddrOfOp::create(
              builder, loc, callee.getFunctionType(), calleeAttr);
          args.push_back(builder.createConvert(loc, signature.type, address));
          calleeAttr = {};
        }
        genCallArguments(loc, converter, caller, signature.type, args);
        if (signature.addHostAssociations)
          args.push_back(converter.hostAssocTupleValue());
        finishBranch(genCall(signature.type, calleeAttr, args));
        builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
      }
      finishBranch(genCall(funcType, funcSymbolAttr, operands));
      builder.setInsertionPointAfter(outerIf);
      callOp = outerIf;
      callNumResults = outerIf.getNumResults();
      if (callNumResults != 0)
        callResult = outerIf.getResult(0);
    }
  }

  // A POINTER or ALLOCATABLE dummy that is not INTENT(IN) may associate,
  // allocate, or deallocate the actual argument. When the actual argument
  // names a CUDA global whose descriptor has a device copy, that copy must be
  // synchronized with the host descriptor the callee may have updated.
  if (!mlir::isa<cuf::KernelLaunchOp>(callOp) &&
      !cuf::isCUDADeviceContext(builder.getRegion()))
    for (const auto &arg : caller.getPassedArguments())
      if (arg.passBy == PassBy::MutableBox && arg.mayBeModifiedByCall())
        cuf::genPointerSync(loc, caller.getInput(arg), builder);

  std::optional<Fortran::evaluate::DynamicType> retTy =
      caller.getCallDescription().proc().GetType();
  // With HLFIR lowering, isElemental must be set to true
  // if we are producing an elemental call. In this case,
  // the elemental results must not be destroyed, instead,
  // the resulting array result will be finalized/destroyed
  // as needed by hlfir.destroy.
  const bool mustFinalizeResult =
      !isElemental && mustDestroyOrFinalizeFunctionResult(callSiteType, retTy);

  if (caller.mustSaveResult() && dispatchCallees.empty()) {
    assert(allocatedResult.has_value());
    fir::SaveResultOp::create(builder, loc, callResult,
                              fir::getBase(*allocatedResult), arrayResultShape,
                              resultLengths);
  }

  if (evaluateInMemory) {
    builder.setInsertionPointAfter(evaluateInMemory);
    mlir::Value expr = evaluateInMemory.getResult();
    fir::FirOpBuilder *bldr = &converter.getFirOpBuilder();
    if (!isElemental)
      stmtCtx.attachCleanup([bldr, loc, expr, mustFinalizeResult]() {
        hlfir::DestroyOp::create(*bldr, loc, expr,
                                 /*finalize=*/mustFinalizeResult);
      });
    return {LoweredResult{hlfir::EntityWithAttributes{expr}},
            mustFinalizeResult, callOp};
  }

  // Insert clean-up for the result.
  // In HLFIR, this is skipped when the result does not need to be finalized
  // because the result is moved to an expression that will deal with the
  // finalization.
  if (allocatedResult && mustFinalizeResult) {
    // The result must be optionally destroyed (if it is of a derived type
    // that may need finalization or deallocation of the components).
    // For an allocatable result we have to free the memory allocated
    // for the top-level entity. Note that the Destroy calls below
    // do not deallocate the top-level entity. The two clean-ups
    // must be pushed in reverse order, so that the final order is:
    //   Destroy(desc)
    //   deallocate desc (an inlined free, or a runtime call if the storage
    //   may come from another allocator)
    allocatedResult->match(
        [&](const fir::MutableBoxValue &box) {
          if (box.isAllocatable()) {
            // 9.7.3.2 point 4. Deallocate allocatable results. Note that
            // finalization was done independently by calling
            // genDerivedTypeDestroy above and is not triggered by this
            // deallocation. When the storage may come from a non-default
            // allocator, it is released through the runtime, which uses the
            // allocator recorded in the descriptor. cuf.deallocate is not
            // used here: it would finalize the result a second time.
            fir::FirOpBuilder *bldr = &converter.getFirOpBuilder();
            const bool useRuntime = resultMayUseNonDefaultAllocator(
                converter, getResultSymbol(caller));
            stmtCtx.attachCleanup([bldr, loc, box, useRuntime]() {
              if (useRuntime)
                genResultDeallocationNoFinal(*bldr, loc, box);
              else
                fir::factory::genFreememIfAllocated(*bldr, loc, box);
            });
          }
        },
        [](const auto &) {});

    // 7.5.6.3 point 5. Derived-type finalization for nonpointer function.
    // Note that this is also done for derived type with no final routines
    // that have allocatable components to ensure the allocatable
    // components are deallocated.
    if (mustFinalizeResult) {
      auto *bldr = &converter.getFirOpBuilder();
      stmtCtx.attachCleanup([bldr, loc, allocatedResult]() {
        mlir::Value box = bldr->createBox(loc, *allocatedResult);
        fir::runtime::genDerivedTypeDestroy(*bldr, loc, box);
      });
    }
    return {LoweredResult{*allocatedResult}, mustFinalizeResult, callOp};
  }

  if (allocatedResult)
    return {LoweredResult{*allocatedResult}, /*resultIsFinalized=*/false,
            callOp};

  // subroutine call
  if (!resultType)
    return {LoweredResult{fir::ExtendedValue{mlir::Value{}}},
            /*resultIsFinalized=*/false, callOp};

  // For now, Fortran return values are implemented with a single MLIR
  // function return value.
  assert(callNumResults == 1 && "Expected exactly one result in FUNCTION call");
  (void)callNumResults;

  // Call a BIND(C) function that return a char.
  if (caller.characterize().IsBindC() &&
      mlir::isa<fir::CharacterType>(funcType.getResults()[0])) {
    fir::CharacterType charTy =
        mlir::dyn_cast<fir::CharacterType>(funcType.getResults()[0]);
    mlir::Value len = builder.createIntegerConstant(
        loc, builder.getCharacterLengthType(), charTy.getLen());
    return {
        LoweredResult{fir::ExtendedValue{fir::CharBoxValue{callResult, len}}},
        /*resultIsFinalized=*/false, callOp};
  }

  return {LoweredResult{fir::ExtendedValue{callResult}},
          /*resultIsFinalized=*/false, callOp};
}

static hlfir::EntityWithAttributes genStmtFunctionRef(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    Fortran::lower::SymMap &symMap, Fortran::lower::StatementContext &stmtCtx,
    const Fortran::evaluate::ProcedureRef &procRef) {
  const Fortran::semantics::Symbol *symbol = procRef.proc().GetSymbol();
  assert(symbol && "expected symbol in ProcedureRef of statement functions");
  const auto &details = symbol->get<Fortran::semantics::SubprogramDetails>();
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();

  // Statement functions have their own scope, we just need to associate
  // the dummy symbols to argument expressions. There are no
  // optional/alternate return arguments. Statement functions cannot be
  // recursive (directly or indirectly) so it is safe to add dummy symbols to
  // the local map here.
  symMap.pushScope();
  llvm::SmallVector<hlfir::AssociateOp> exprAssociations;
  for (auto [arg, bind] : llvm::zip(details.dummyArgs(), procRef.arguments())) {
    assert(arg && "alternate return in statement function");
    assert(bind && "optional argument in statement function");
    if (bind->isConditionalArg())
      TODO(loc, "conditional argument in a statement function reference");
    const auto *expr = bind->UnwrapExpr();
    // TODO: assumed type in statement function, that surprisingly seems
    // allowed, probably because nobody thought of restricting this usage.
    // gfortran/ifort compiles this.
    assert(expr && "assumed type used as statement function argument");
    // As per Fortran 2018 C1580, statement function arguments can only be
    // scalars.
    // The only care is to use the dummy character explicit length if any
    // instead of the actual argument length (that can be bigger).
    hlfir::EntityWithAttributes loweredArg = Fortran::lower::convertExprToHLFIR(
        loc, converter, *expr, symMap, stmtCtx);
    fir::FortranVariableOpInterface variableIface = loweredArg.getIfVariable();
    if (!variableIface) {
      // So far only FortranVariableOpInterface can be mapped to symbols.
      // Create an hlfir.associate to create a variable from a potential
      // value argument.
      mlir::Type argType = converter.genType(*arg);
      auto associate = hlfir::genAssociateExpr(
          loc, builder, loweredArg, argType, toStringRef(arg->name()));
      exprAssociations.push_back(associate);
      variableIface = associate;
    }
    const Fortran::semantics::DeclTypeSpec *type = arg->GetType();
    if (type &&
        type->category() == Fortran::semantics::DeclTypeSpec::Character) {
      // Instantiate character as if it was a normal dummy argument so that the
      // statement function dummy character length is applied and dealt with
      // correctly.
      symMap.addSymbol(*arg, variableIface.getBase());
      Fortran::lower::mapSymbolAttributes(converter, *arg, symMap, stmtCtx);
    } else {
      // No need to create an extra hlfir.declare otherwise for
      // numerical and logical scalar dummies.
      symMap.addVariableDefinition(*arg, variableIface);
    }
  }

  // Explicitly map statement function host associated symbols to their
  // parent scope lowered symbol box.
  for (const Fortran::semantics::SymbolRef &sym :
       Fortran::evaluate::CollectSymbols(*details.stmtFunction()))
    if (const auto *details =
            sym->detailsIf<Fortran::semantics::HostAssocDetails>())
      converter.copySymbolBinding(details->symbol(), sym);

  hlfir::Entity result = Fortran::lower::convertExprToHLFIR(
      loc, converter, details.stmtFunction().value(), symMap, stmtCtx);
  symMap.popScope();
  // The result must not be a variable.
  result = hlfir::loadTrivialScalar(loc, builder, result);
  if (result.isVariable()) {
    result = hlfir::Entity{hlfir::AsExprOp::create(builder, loc, result)};
    fir::FirOpBuilder *bldr = &builder;
    stmtCtx.attachCleanup(
        [=]() { hlfir::DestroyOp::create(*bldr, loc, result); });
  }
  for (auto associate : exprAssociations)
    hlfir::EndAssociateOp::create(builder, loc, associate);
  return hlfir::EntityWithAttributes{result};
}

namespace {
// Structure to hold the information about the call and the lowering context.
// This structure is intended to help threading the information
// through the various lowering calls without having to pass every
// required structure one by one.
struct CallContext {
  CallContext(const Fortran::evaluate::ProcedureRef &procRef,
              std::optional<mlir::Type> resultType, mlir::Location loc,
              Fortran::lower::AbstractConverter &converter,
              Fortran::lower::SymMap &symMap,
              Fortran::lower::StatementContext &stmtCtx, bool doCopyIn = true)
      : procRef{procRef}, converter{converter}, symMap{symMap},
        stmtCtx{stmtCtx}, resultType{resultType}, loc{loc}, doCopyIn{doCopyIn} {
  }

  fir::FirOpBuilder &getBuilder() { return converter.getFirOpBuilder(); }

  std::string getProcedureName() const {
    if (const Fortran::semantics::Symbol *sym = procRef.proc().GetSymbol())
      return sym->GetUltimate().name().ToString();
    return procRef.proc().GetName();
  }

  /// Is this a call to an elemental procedure with at least one array argument?
  bool isElementalProcWithArrayArgs() const {
    if (procRef.IsElemental())
      for (const std::optional<Fortran::evaluate::ActualArgument> &arg :
           procRef.arguments())
        if (arg && arg->Rank() != 0)
          return true;
    return false;
  }

  /// Is this a statement function reference?
  bool isStatementFunctionCall() const {
    if (const Fortran::semantics::Symbol *symbol = procRef.proc().GetSymbol())
      if (const auto *details =
              symbol->detailsIf<Fortran::semantics::SubprogramDetails>())
        return details->stmtFunction().has_value();
    return false;
  }

  /// Is this a call to a BIND(C) procedure?
  bool isBindcCall() const {
    if (const Fortran::semantics::Symbol *symbol = procRef.proc().GetSymbol())
      return Fortran::semantics::IsBindCProcedure(*symbol);
    return false;
  }

  const Fortran::evaluate::ProcedureRef &procRef;
  Fortran::lower::AbstractConverter &converter;
  Fortran::lower::SymMap &symMap;
  Fortran::lower::StatementContext &stmtCtx;
  std::optional<mlir::Type> resultType;
  mlir::Location loc;
  bool doCopyIn;
};

using ExvAndCleanup =
    std::pair<fir::ExtendedValue, std::optional<hlfir::CleanupFunction>>;
} // namespace

// Helper to transform a fir::ExtendedValue to an hlfir::EntityWithAttributes.
static hlfir::EntityWithAttributes
extendedValueToHlfirEntity(mlir::Location loc, fir::FirOpBuilder &builder,
                           const fir::ExtendedValue &exv, llvm::StringRef name,
                           mlir::Operation *insertBefore = nullptr) {
  mlir::Value firBase = fir::getBase(exv);
  mlir::Type firBaseTy = firBase.getType();
  if (fir::isa_trivial(firBaseTy))
    return hlfir::EntityWithAttributes{firBase};
  if (auto charTy = mlir::dyn_cast<fir::CharacterType>(firBase.getType())) {
    // CHAR() intrinsic and BIND(C) procedures returning CHARACTER(1)
    // are lowered to a fir.char<kind,1> that is not in memory.
    // This tends to cause a lot of bugs because the rest of the
    // infrastructure is mostly tested with characters that are
    // in memory.
    // To avoid having to deal with this special case here and there,
    // place it in memory here. If this turns out to be suboptimal,
    // this could be fixed, but for now llvm opt -O1 is able to get
    // rid of the memory indirection in a = char(b), so there is
    // little incentive to increase the compiler complexity.
    hlfir::Entity storage{builder.createTemporary(loc, charTy)};
    fir::StoreOp::create(builder, loc, firBase, storage);
    auto asExpr = hlfir::AsExprOp::create(
        builder, loc, storage, /*mustFree=*/builder.createBool(loc, false));
    return hlfir::EntityWithAttributes{asExpr.getResult()};
  }
  // TODO: better scoping model in FIR.
  // The declare for result storage allocated on the callee side must
  // currently be emitted before the call so that MLIR level inlining does not
  // break aliasing by introducing a fir.dummy_scope between the alloca and
  // fir.declare that leads the alias analysis to think that the result
  // allocation is a local inside the callee scope that cannot alias with the
  // usage of that temporary inside the callee because they are made through a
  // declare with the TARGET attribute.
  mlir::OpBuilder::InsertionGuard guard(builder);
  if (insertBefore)
    builder.setInsertionPoint(insertBefore);
  hlfir::EntityWithAttributes declare = hlfir::genDeclare(
      loc, builder, exv, name, fir::FortranVariableFlagsAttr{});
  // Replace the fir.save_result "to" by the declare results instead of
  // directly using the alloca.
  if (insertBefore && insertBefore->getNumResults() == 1)
    for (auto resUser : insertBefore->getResult(0).getUsers())
      if (auto save_result = llvm::dyn_cast<fir::SaveResultOp>(resUser))
        save_result.getMemrefMutable().assign(declare.getFirBase());
  // A call with a callee chosen at runtime saves the result in each branch.
  if (insertBefore && insertBefore->getNumRegions() != 0)
    insertBefore->walk([&](fir::SaveResultOp saveResult) {
      if (saveResult.getMemref() == firBase)
        saveResult.getMemrefMutable().assign(declare.getFirBase());
    });
  return declare;
}
namespace {
/// Structure to hold the clean-up related to a dummy argument preparation
/// that may have to be done after a call (copy-out or temporary deallocation).
struct CallCleanUp {
  struct CopyIn {
    void genCleanUp(mlir::Location loc, fir::FirOpBuilder &builder) {
      hlfir::CopyOutOp::create(builder, loc, tempBox, wasCopied, mustFree,
                               copyBackVar);
    }
    // Address of the descriptor holding the temp if a temp was created.
    mlir::Value tempBox;
    // Boolean indicating if a copy was made or not.
    mlir::Value wasCopied;
    // Boolean indicating if the temporary storage must be freed.
    mlir::Value mustFree;
    // copyBackVar may be null if copy back is not needed.
    mlir::Value copyBackVar;
  };
  struct ExprAssociate {
    void genCleanUp(mlir::Location loc, fir::FirOpBuilder &builder) {
      hlfir::EndAssociateOp::create(builder, loc, tempVar, mustFree);
    }
    mlir::Value tempVar;
    mlir::Value mustFree;
  };

  /// Generate clean-up code.
  /// If \p postponeAssociates is true, the ExprAssociate clean-up
  /// is not generated, and instead the corresponding CallCleanUp
  /// object is returned as the result.
  std::optional<CallCleanUp> genCleanUp(mlir::Location loc,
                                        fir::FirOpBuilder &builder,
                                        bool postponeAssociates) {
    std::optional<CallCleanUp> postponed;
    Fortran::common::visit(Fortran::common::visitors{
                               [&](CopyIn &c) { c.genCleanUp(loc, builder); },
                               [&](ExprAssociate &c) {
                                 if (postponeAssociates)
                                   postponed = CallCleanUp{c};
                                 else
                                   c.genCleanUp(loc, builder);
                               },
                           },
                           cleanUp);
    return postponed;
  }
  std::variant<CopyIn, ExprAssociate> cleanUp;
};

/// Structure representing a prepared dummy argument.
/// It holds the value to be passed in the call and any related
/// clean-ups to be done after the call.
struct PreparedDummyArgument {
  void pushCopyInCleanUp(mlir::Value tempBox, mlir::Value wasCopied,
                         mlir::Value mustFree, mlir::Value copyBackVar) {
    cleanups.emplace_back(CallCleanUp{
        CallCleanUp::CopyIn{tempBox, wasCopied, mustFree, copyBackVar}});
  }
  void pushExprAssociateCleanUp(mlir::Value tempVar, mlir::Value wasCopied) {
    cleanups.emplace_back(
        CallCleanUp{CallCleanUp::ExprAssociate{tempVar, wasCopied}});
  }
  void pushExprAssociateCleanUp(hlfir::AssociateOp associate) {
    mlir::Value hlfirBase = associate.getBase();
    mlir::Value firBase = associate.getFirBase();
    cleanups.emplace_back(CallCleanUp{CallCleanUp::ExprAssociate{
        hlfir::mayHaveAllocatableComponent(hlfirBase.getType()) ? hlfirBase
                                                                : firBase,
        associate.getMustFreeStrorageFlag()}});
  }

  mlir::Value dummy;
  // NOTE: the clean-ups are executed in reverse order.
  llvm::SmallVector<CallCleanUp, 2> cleanups;
};

/// Structure to help conditionally preparing a dummy argument based
/// on the actual argument presence.
/// It helps "wrapping" the dummy and the clean-up information in
/// an if (present) {...}:
///
///  %conditionallyPrepared = fir.if (%present) {
///    fir.result %preparedDummy
///  } else {
///    fir.result %absent
///  }
///
struct ConditionallyPreparedDummy {
  /// Create ConditionallyPreparedDummy from a preparedDummy that must
  /// be wrapped in a fir.if.
  ConditionallyPreparedDummy(PreparedDummyArgument &preparedDummy) {
    thenResultValues.push_back(preparedDummy.dummy);
    for (const CallCleanUp &c : preparedDummy.cleanups) {
      if (const auto *copyInCleanUp =
              std::get_if<CallCleanUp::CopyIn>(&c.cleanUp)) {
        thenResultValues.push_back(copyInCleanUp->wasCopied);
        thenResultValues.push_back(copyInCleanUp->mustFree);
        if (copyInCleanUp->copyBackVar)
          thenResultValues.push_back(copyInCleanUp->copyBackVar);
      } else {
        const auto &exprAssociate =
            std::get<CallCleanUp::ExprAssociate>(c.cleanUp);
        thenResultValues.push_back(exprAssociate.tempVar);
        thenResultValues.push_back(exprAssociate.mustFree);
      }
    }
  }

  /// Get the result types of the wrapping fir.if that must be created.
  llvm::SmallVector<mlir::Type> getIfResulTypes() const {
    llvm::SmallVector<mlir::Type> types;
    for (mlir::Value res : thenResultValues)
      types.push_back(res.getType());
    return types;
  }

  /// Generate the "fir.result %preparedDummy" in the then branch of the
  /// wrapping fir.if.
  void genThenResult(mlir::Location loc, fir::FirOpBuilder &builder) const {
    fir::ResultOp::create(builder, loc, thenResultValues);
  }

  /// Generate the "fir.result %absent" in the else branch of the
  /// wrapping fir.if.
  void genElseResult(mlir::Location loc, fir::FirOpBuilder &builder) const {
    llvm::SmallVector<mlir::Value> elseResultValues;
    mlir::Type i1Type = builder.getI1Type();
    for (mlir::Value res : thenResultValues) {
      mlir::Type type = res.getType();
      if (type == i1Type)
        elseResultValues.push_back(builder.createBool(loc, false));
      else
        elseResultValues.push_back(builder.genAbsentOp(loc, type));
    }
    fir::ResultOp::create(builder, loc, elseResultValues);
  }

  /// Once the fir.if has been created, get the resulting %conditionallyPrepared
  /// dummy argument.
  PreparedDummyArgument
  getPreparedDummy(fir::IfOp ifOp,
                   const PreparedDummyArgument &unconditionalDummy) {
    PreparedDummyArgument preparedDummy;
    preparedDummy.dummy = ifOp.getResults()[0];
    for (const CallCleanUp &c : unconditionalDummy.cleanups) {
      if (const auto *copyInCleanUp =
              std::get_if<CallCleanUp::CopyIn>(&c.cleanUp)) {
        mlir::Value copyBackVar;
        if (copyInCleanUp->copyBackVar)
          copyBackVar = ifOp.getResults().back();
        // tempBox is an hlfir.copy_in argument created outside of the
        // fir.if region. It needs not to be threaded as a fir.if result.
        preparedDummy.pushCopyInCleanUp(copyInCleanUp->tempBox,
                                        ifOp.getResults()[1],
                                        ifOp.getResults()[2], copyBackVar);
      } else {
        preparedDummy.pushExprAssociateCleanUp(ifOp.getResults()[1],
                                               ifOp.getResults()[2]);
      }
    }
    return preparedDummy;
  }

  llvm::SmallVector<mlir::Value> thenResultValues;
};
} // namespace

/// Fix-up the fact that it is supported to pass a character procedure
/// designator to a non character procedure dummy procedure and vice-versa, even
/// in case of explicit interface. Uglier cases where an object is passed as
/// procedure designator or vice versa are handled only for implicit interfaces
/// (refused by semantics with explicit interface), and handled with a funcOp
/// cast like other implicit interface mismatches.
static hlfir::Entity fixProcedureDummyMismatch(mlir::Location loc,
                                               fir::FirOpBuilder &builder,
                                               hlfir::Entity actual,
                                               mlir::Type dummyType) {
  if (mlir::isa<fir::BoxProcType>(actual.getType()) &&
      fir::isCharacterProcedureTuple(dummyType)) {
    mlir::Value length =
        fir::UndefOp::create(builder, loc, builder.getCharacterLengthType());
    mlir::Value tuple = fir::factory::createCharacterProcedureTuple(
        builder, loc, dummyType, actual, length);
    return hlfir::Entity{tuple};
  }
  assert(fir::isCharacterProcedureTuple(actual.getType()) &&
         mlir::isa<fir::BoxProcType>(dummyType) &&
         "unsupported dummy procedure mismatch with the actual argument");
  mlir::Value boxProc = fir::factory::extractCharacterProcedureTuple(
                            builder, loc, actual, /*openBoxProc=*/false)
                            .first;
  return hlfir::Entity{boxProc};
}

mlir::Value static getZeroLowerBounds(mlir::Location loc,
                                      fir::FirOpBuilder &builder,
                                      hlfir::Entity entity) {
  assert(!entity.isAssumedRank() &&
         "assumed-rank must use fir.rebox_assumed_rank");
  if (entity.getRank() < 1)
    return {};
  mlir::Value zero =
      builder.createIntegerConstant(loc, builder.getIndexType(), 0);
  llvm::SmallVector<mlir::Value> lowerBounds(entity.getRank(), zero);
  return builder.genShift(loc, lowerBounds);
}

static bool isParameterObjectOrSubObject(hlfir::Entity entity) {
  mlir::Value base = entity;
  bool foundParameter = false;
  while (mlir::Operation *op = base ? base.getDefiningOp() : nullptr) {
    base =
        llvm::TypeSwitch<mlir::Operation *, mlir::Value>(op)
            .Case<hlfir::DeclareOp>([&](auto declare) -> mlir::Value {
              foundParameter |= hlfir::Entity{declare}.isParameter();
              return foundParameter ? mlir::Value{} : declare.getMemref();
            })
            .Case<hlfir::DesignateOp, hlfir::ParentComponentOp, fir::EmboxOp>(
                [&](auto op) -> mlir::Value { return op.getMemref(); })
            .Case<fir::ReboxOp>(
                [&](auto rebox) -> mlir::Value { return rebox.getBox(); })
            .Case<fir::ConvertOp>(
                [&](auto convert) -> mlir::Value { return convert.getValue(); })
            .Default([](mlir::Operation *) -> mlir::Value { return nullptr; });
  }
  return foundParameter;
}

/// When dummy is not ALLOCATABLE, POINTER and is not passed in register,
/// prepare the actual argument according to the interface. Do as needed:
/// - address element if this is an array argument in an elemental call.
/// - set dynamic type to the dummy type if the dummy is not polymorphic.
/// - copy-in into contiguous variable if the dummy must be contiguous
/// - copy into a temporary if the dummy has the VALUE attribute.
/// - package the prepared dummy as required (fir.box, fir.class,
///   fir.box_char...).
/// This function should only be called with an actual that is present.
/// The optional aspects must be handled by this function user.
///
/// Note: while Fortran::lower::CallerInterface::PassedEntity (the type of arg)
/// is technically a template type, in the prepare*ActualArgument() calls
/// it resolves to Fortran::evaluate::ActualArgument *
static PreparedDummyArgument preparePresentUserCallActualArgument(
    mlir::Location loc, fir::FirOpBuilder &builder,
    const Fortran::lower::PreparedActualArgument &preparedActual,
    mlir::Type dummyType,
    const Fortran::lower::CallerInterface::PassedEntity &arg,
    CallContext &callContext) {

  // Step 1: get the actual argument, which includes addressing the
  // element if this is an array in an elemental call.
  hlfir::Entity actual = preparedActual.getActual(loc, builder);

  if (arg.testTKR(Fortran::common::IgnoreTKR::Contiguous) &&
      actual.isBoxAddress() && fir::isBoxAddressOrValue(dummyType)) {
    // With ignore_tkr(c), pointer to a descriptor should be passed as is
    return PreparedDummyArgument{actual, /*cleanups=*/{}};
  }

  // Handle procedure arguments (procedure pointers should go through
  // prepareProcedurePointerActualArgument).
  if (hlfir::isFortranProcedureValue(dummyType)) {
    // Procedure pointer or function returns procedure pointer actual to
    // procedure dummy.
    if (actual.isProcedurePointer()) {
      actual = hlfir::derefPointersAndAllocatables(loc, builder, actual);
      return PreparedDummyArgument{actual, /*cleanups=*/{}};
    }
    // Procedure actual to procedure dummy.
    assert(actual.isProcedure());
    // Do nothing if this is a procedure argument. It is already a
    // fir.boxproc/fir.tuple<fir.boxproc, len> as it should.
    if (!mlir::isa<fir::BoxProcType>(actual.getType()) &&
        actual.getType() != dummyType)
      // The actual argument may be a procedure that returns character (a
      // fir.tuple<fir.boxproc, len>) while the dummy is not. Extract the tuple
      // in that case.
      actual = fixProcedureDummyMismatch(loc, builder, actual, dummyType);
    return PreparedDummyArgument{actual, /*cleanups=*/{}};
  }

  const bool ignoreTKRtype = arg.testTKR(Fortran::common::IgnoreTKR::Type);
  const bool passingPolymorphicToNonPolymorphic =
      actual.isPolymorphic() && !fir::isPolymorphicType(dummyType) &&
      !ignoreTKRtype;

  // When passing a CLASS(T) to TYPE(T), only the "T" part must be
  // passed. Unless the entity is a scalar passed by raw address, a
  // new descriptor must be made using the dummy argument type as
  // dynamic type. This must be done before any copy/copy-in because the
  // dynamic type matters to determine the contiguity.
  const bool mustSetDynamicTypeToDummyType =
      passingPolymorphicToNonPolymorphic &&
      (actual.isArray() || mlir::isa<fir::BaseBoxType>(dummyType));

  // The copy analysis only needs the actual argument and the dummy
  // characteristics, so it also drives the parameter-object temporary below
  // in contexts that do not use the copy-in/copy-out machinery.
  Fortran::evaluate::FoldingContext &foldingContext{
      callContext.converter.getFoldingContext()};
  const bool suggestCopyIn{Fortran::evaluate::ActualArgNeedsCopy(
                               arg.entity, arg.characteristics, foldingContext,
                               /*forCopyOut=*/false)
                               .value_or(true)};
  const bool suggestCopyOut{Fortran::evaluate::ActualArgNeedsCopy(
                                arg.entity, arg.characteristics, foldingContext,
                                /*forCopyOut=*/true)
                                .value_or(true)};
  bool mustDoCopyIn{false};
  bool mustDoCopyOut{false};
  if (callContext.doCopyIn) {
    mustDoCopyIn = actual.isArray() && suggestCopyIn;
    mustDoCopyOut = actual.isArray() && suggestCopyOut;
  }

  const bool actualIsAssumedRank = actual.isAssumedRank();
  // Create dummy type with actual argument rank when the dummy is an assumed
  // rank. That way, all the operation to create dummy descriptors are ranked if
  // the actual argument is ranked, which allows simple code generation.
  // Also do the same when the dummy is a sequence associated descriptor
  // because the actual shape/rank may mismatch with the dummy, and the dummy
  // may be an assumed-size array, so any descriptor manipulation should use the
  // actual argument shape information. A descriptor with the dummy shape
  // information will be created later when all actual arguments are ready.
  mlir::Type dummyTypeWithActualRank = dummyType;
  if (auto baseBoxDummy = mlir::dyn_cast<fir::BaseBoxType>(dummyType)) {
    if (baseBoxDummy.isAssumedRank() ||
        arg.testTKR(Fortran::common::IgnoreTKR::Rank) ||
        arg.isSequenceAssociatedDescriptor()) {
      mlir::Type actualTy =
          hlfir::getFortranElementOrSequenceType(actual.getType());
      dummyTypeWithActualRank = baseBoxDummy.getBoxTypeWithNewShape(actualTy);
    }
  }
  // Preserve the actual type in the argument preparation in case IgnoreTKR(t)
  // is set (descriptors must be created with the actual type in this case, and
  // copy-in/copy-out should be driven by the contiguity with regard to the
  // actual type).
  if (ignoreTKRtype) {
    if (auto boxCharType =
            mlir::dyn_cast<fir::BoxCharType>(dummyTypeWithActualRank)) {
      auto maybeActualCharType =
          mlir::dyn_cast<fir::CharacterType>(actual.getFortranElementType());
      if (!maybeActualCharType ||
          maybeActualCharType.getFKind() != boxCharType.getKind()) {
        // When passing to a fir.boxchar with ignore(tk), prepare the argument
        // as if only the raw address must be passed.
        dummyTypeWithActualRank =
            fir::ReferenceType::get(actual.getElementOrSequenceType());
      }
      // Otherwise, the actual is already a character with the same kind as the
      // dummy and can be passed normally.
    } else {
      dummyTypeWithActualRank = fir::changeElementType(
          dummyTypeWithActualRank, actual.getFortranElementType(),
          actual.isPolymorphic());
    }
  }

  PreparedDummyArgument preparedDummy;

  // Helpers to generate hlfir.copy_in operation and register the related
  // hlfir.copy_out creation.
  auto genCopyIn = [&](hlfir::Entity var, bool doCopyOut) -> hlfir::Entity {
    assert(mlir::dyn_cast<fir::BaseBoxType>(var.getType()) &&
           "expect non simply contiguous variables to be boxes");
    mlir::Value tempBox = builder.createTemporary(loc, var.getType());
    auto copyIn = hlfir::CopyInOp::create(builder, loc, var, tempBox,
                                          /*var_is_present=*/mlir::Value{});
    // Register the copy-out after the call.
    preparedDummy.pushCopyInCleanUp(
        copyIn.getTempBox(), copyIn.getWasCopied(), copyIn.getMustFree(),
        doCopyOut ? copyIn.getVar() : mlir::Value{});
    return hlfir::Entity{copyIn.getCopiedIn()};
  };

  auto genSetDynamicTypeToDummyType = [&](hlfir::Entity var) -> hlfir::Entity {
    fir::BaseBoxType boxType = fir::BoxType::get(
        hlfir::getFortranElementOrSequenceType(dummyTypeWithActualRank));
    if (actualIsAssumedRank)
      return hlfir::Entity{fir::ReboxAssumedRankOp::create(
          builder, loc, boxType, var,
          fir::LowerBoundModifierAttribute::SetToOnes)};
    // Use actual shape when creating descriptor with dummy type, the dummy
    // shape may be unknown in case of sequence association.
    mlir::Type actualTy =
        hlfir::getFortranElementOrSequenceType(actual.getType());
    boxType = boxType.getBoxTypeWithNewShape(actualTy);
    return hlfir::Entity{fir::ReboxOp::create(builder, loc, boxType, var,
                                              /*shape=*/mlir::Value{},
                                              /*slice=*/mlir::Value{})};
  };

  // Step 2: prepare the storage for the dummy arguments, ensuring that it
  // matches the dummy requirements (e.g., must be contiguous or must be
  // a temporary).
  hlfir::Entity entity =
      hlfir::derefPointersAndAllocatables(loc, builder, actual);
  if (entity.isVariable()) {
    // Set dynamic type if needed before any copy-in or copy so that the dummy
    // is contiguous according to the dummy type.
    if (mustSetDynamicTypeToDummyType)
      entity = genSetDynamicTypeToDummyType(entity);
    if (arg.hasValueAttribute() ||
        // Named constants and constant expressions might be lowered as
        // variables with the 'parameter' attribute.  Whether a copy is
        // needed for argument association is decided by the copy-in/copy-out
        // analysis like for any other object; but when a copy is needed, it
        // must be made via a temporary rather than via the runtime copy-in
        // machinery below, both because the entity may be a raw address
        // (genCopyIn requires a descriptor) and because compiler-generated
        // copy-out must never target the read-only storage of a
        // non-definable actual argument.
        (isParameterObjectOrSubObject(entity) &&
         (suggestCopyIn || suggestCopyOut))) {
      // Make a copy in a temporary.
      auto copy = hlfir::AsExprOp::create(builder, loc, entity);
      mlir::Type storageType = entity.getType();
      mlir::NamedAttribute byRefAttr = fir::getAdaptToByRefAttr(builder);
      hlfir::AssociateOp associate = hlfir::genAssociateExpr(
          loc, builder, hlfir::Entity{copy}, storageType, "", byRefAttr);
      entity = hlfir::Entity{associate.getBase()};
      // Register the temporary destruction after the call.
      preparedDummy.pushExprAssociateCleanUp(associate);
    } else if (mustDoCopyIn || mustDoCopyOut) {
      // Copy-in non contiguous variables.
      //
      // TODO: copy-in and copy-out are now determined separately, in order
      // to allow more fine grained copying. While currently both copy-in
      // and copy-out are must be done together, these copy operations could
      // be separated in the future. (This is related to TODO comment below.)
      //
      // TODO: for non-finalizable monomorphic derived type actual
      // arguments associated with INTENT(OUT) dummy arguments
      // we may avoid doing the copy and only allocate the temporary.
      // The codegen would do a "mold" allocation instead of "sourced"
      // allocation for the temp in this case. We can communicate
      // this to the codegen via some CopyInOp flag.
      // This is a performance concern.
      entity = genCopyIn(entity, mustDoCopyOut);
    }
  } else {
    const Fortran::lower::SomeExpr *expr = arg.entity->UnwrapExpr();
    assert(expr && "expression actual argument cannot be an assumed type");
    // The actual is an expression value, place it into a temporary
    // and register the temporary destruction after the call.
    mlir::Type storageType = callContext.converter.genType(*expr);
    mlir::NamedAttribute byRefAttr = fir::getAdaptToByRefAttr(builder);
    hlfir::AssociateOp associate = hlfir::genAssociateExpr(
        loc, builder, entity, storageType, "", byRefAttr);
    entity = hlfir::Entity{associate.getBase()};
    preparedDummy.pushExprAssociateCleanUp(associate);
    // Rebox the actual argument to the dummy argument's type, and make sure
    // that we pass a contiguous entity (i.e. make copy-in, if needed).
    //
    // TODO: this can probably be optimized by associating the expression with
    // properly typed temporary, but this needs either a new operation or
    // making the hlfir.associate more complex.
    if (mustSetDynamicTypeToDummyType) {
      entity = genSetDynamicTypeToDummyType(entity);
      entity = genCopyIn(entity, /*doCopyOut=*/false);
    }
  }

  // Step 3: now that the dummy argument storage has been prepared, package
  // it according to the interface.
  mlir::Value addr;
  if (mlir::isa<fir::BoxCharType>(dummyTypeWithActualRank)) {
    // Cast the argument to match the volatility of the dummy argument.
    auto nonVolatileEntity = hlfir::Entity{builder.createVolatileCast(
        loc, fir::isa_volatile_type(dummyType), entity)};
    addr = hlfir::genVariableBoxChar(loc, builder, nonVolatileEntity);
  } else if (mlir::isa<fir::BaseBoxType>(dummyTypeWithActualRank)) {
    entity = hlfir::genVariableBox(loc, builder, entity);
    // Ensures the box has the right attributes and that it holds an
    // addendum if needed.
    fir::BaseBoxType actualBoxType =
        mlir::cast<fir::BaseBoxType>(entity.getType());
    mlir::Type boxEleType = actualBoxType.getEleTy();
    // For now, assume it is not OK to pass the allocatable/pointer
    // descriptor to a non pointer/allocatable dummy. That is a strict
    // interpretation of 18.3.6 point 4 that stipulates the descriptor
    // has the dummy attributes in BIND(C) contexts.
    const bool actualBoxHasAllocatableOrPointerFlag =
        fir::isa_ref_type(boxEleType);
    // Fortran 2018 18.5.3, pp3: BIND(C) non pointer allocatable descriptors
    // must have zero lower bounds.
    bool needsZeroLowerBounds = callContext.isBindcCall() && entity.isArray();
    // On the callee side, the current code generated for unlimited
    // polymorphic might unconditionally read the addendum. Intrinsic type
    // descriptors may not have an addendum, the rebox below will create a
    // descriptor with an addendum in such case.
    const bool actualBoxHasAddendum = fir::boxHasAddendum(actualBoxType);
    const bool needToAddAddendum =
        fir::isUnlimitedPolymorphicType(dummyTypeWithActualRank) &&
        !actualBoxHasAddendum;
    if (needToAddAddendum || actualBoxHasAllocatableOrPointerFlag ||
        needsZeroLowerBounds) {
      if (actualIsAssumedRank) {
        auto lbModifier = needsZeroLowerBounds
                              ? fir::LowerBoundModifierAttribute::SetToZeroes
                              : fir::LowerBoundModifierAttribute::SetToOnes;
        entity = hlfir::Entity{fir::ReboxAssumedRankOp::create(
            builder, loc, dummyTypeWithActualRank, entity, lbModifier)};
      } else {
        mlir::Value shift{};
        if (needsZeroLowerBounds)
          shift = getZeroLowerBounds(loc, builder, entity);
        entity = hlfir::Entity{fir::ReboxOp::create(
            builder, loc, dummyTypeWithActualRank, entity, /*shape=*/shift,
            /*slice=*/mlir::Value{})};
      }
    }
    addr = entity;
  } else {
    addr = hlfir::genVariableRawAddress(loc, builder, entity);
  }

  // If the volatility of the input type does not match the dummy type,
  // we need to cast the argument.
  const bool isToTypeVolatile = fir::isa_volatile_type(dummyTypeWithActualRank);
  addr = builder.createVolatileCast(loc, isToTypeVolatile, addr);

  // For ranked actual passed to assumed-rank dummy, the cast to assumed-rank
  // box is inserted when building the fir.call op. Inserting it here would
  // cause the fir.if results to be assumed-rank in case of OPTIONAL dummy,
  // causing extra runtime costs due to the unknown runtime size of assumed-rank
  // descriptors.
  // For TKR dummy characters, the boxchar creation also happens later when
  // creating the fir.call .
  preparedDummy.dummy =
      builder.createConvert(loc, dummyTypeWithActualRank, addr);
  return preparedDummy;
}

/// When dummy is not ALLOCATABLE, POINTER and is not passed in register,
/// prepare the actual argument according to the interface, taking care
/// of any optional aspect.
static PreparedDummyArgument prepareUserCallActualArgument(
    mlir::Location loc, fir::FirOpBuilder &builder,
    const Fortran::lower::PreparedActualArgument &preparedActual,
    mlir::Type dummyType,
    const Fortran::lower::CallerInterface::PassedEntity &arg,
    CallContext &callContext) {
  if (!preparedActual.handleDynamicOptional())
    return preparePresentUserCallActualArgument(loc, builder, preparedActual,
                                                dummyType, arg, callContext);

  // Conditional dummy argument preparation. The actual may be absent
  // at runtime, causing any addressing, copy, and packaging to have
  // undefined behavior.
  // To simplify the handling of this case, the "normal" dummy preparation
  // helper is used, except its generated code is wrapped inside a
  // fir.if(present).
  mlir::Value isPresent = preparedActual.getIsPresent();
  mlir::OpBuilder::InsertPoint insertPt = builder.saveInsertionPoint();

  // Code generated in a preparation block that will become the
  // "then" block in "if (present) then {} else {}". The reason
  // for this unusual if/then/else generation is that the number
  // and types of the if results will depend on how the argument
  // is prepared, and forecasting that here would be brittle.
  auto badIfOp = fir::IfOp::create(builder, loc, dummyType, isPresent,
                                   /*withElseRegion=*/false);
  mlir::Block *preparationBlock = &badIfOp.getThenRegion().front();
  builder.setInsertionPointToStart(preparationBlock);
  PreparedDummyArgument unconditionalDummy =
      preparePresentUserCallActualArgument(loc, builder, preparedActual,
                                           dummyType, arg, callContext);
  builder.restoreInsertionPoint(insertPt);

  // TODO: when forwarding an optional to an optional of the same kind
  // (i.e, unconditionalDummy.dummy was not created in preparationBlock),
  // the if/then/else generation could be skipped to improve the generated
  // code.

  // Now that the result types of the ifOp can be deduced, generate
  // the "real" ifOp (operation result types cannot be changed, so
  // badIfOp cannot be modified and used here).
  llvm::SmallVector<mlir::Type> ifOpResultTypes;
  ConditionallyPreparedDummy conditionalDummy(unconditionalDummy);
  auto ifOp = fir::IfOp::create(builder, loc,
                                conditionalDummy.getIfResulTypes(), isPresent,
                                /*withElseRegion=*/true);
  // Move "preparationBlock" into the "then" of the new
  // fir.if operation and create fir.result propagating
  // unconditionalDummy.
  preparationBlock->moveBefore(&ifOp.getThenRegion().back());
  ifOp.getThenRegion().back().erase();
  builder.setInsertionPointToEnd(&ifOp.getThenRegion().front());
  conditionalDummy.genThenResult(loc, builder);

  // Generate "else" branch with returning absent values.
  builder.setInsertionPointToStart(&ifOp.getElseRegion().front());
  conditionalDummy.genElseResult(loc, builder);

  // Build dummy from IfOpResults.
  builder.setInsertionPointAfter(ifOp);
  PreparedDummyArgument result =
      conditionalDummy.getPreparedDummy(ifOp, unconditionalDummy);
  badIfOp->erase();
  return result;
}

/// Prepare actual argument for a procedure pointer dummy.
static PreparedDummyArgument prepareProcedurePointerActualArgument(
    mlir::Location loc, fir::FirOpBuilder &builder,
    const Fortran::lower::PreparedActualArgument &preparedActual,
    mlir::Type dummyType,
    const Fortran::lower::CallerInterface::PassedEntity &arg,
    CallContext &callContext) {

  // NULL() actual to procedure pointer dummy
  if (Fortran::evaluate::UnwrapExpr<Fortran::evaluate::NullPointer>(
          *arg.entity) &&
      fir::isBoxProcAddressType(dummyType)) {
    auto boxTy{Fortran::lower::getUntypedBoxProcType(builder.getContext())};
    auto tempBoxProc{builder.createTemporary(loc, boxTy)};
    hlfir::Entity nullBoxProc(
        fir::factory::createNullBoxProc(builder, loc, boxTy));
    fir::StoreOp::create(builder, loc, nullBoxProc, tempBoxProc);
    return PreparedDummyArgument{tempBoxProc, /*cleanups=*/{}};
  }
  hlfir::Entity actual = preparedActual.getActual(loc, builder);
  if (actual.isProcedurePointer())
    return PreparedDummyArgument{actual, /*cleanups=*/{}};
  assert(actual.isProcedure());
  // Procedure actual to procedure pointer dummy.
  auto tempBoxProc{builder.createTemporary(loc, actual.getType())};
  fir::StoreOp::create(builder, loc, actual, tempBoxProc);
  return PreparedDummyArgument{tempBoxProc, /*cleanups=*/{}};
}

/// Prepare arguments of calls to user procedures with actual arguments that
/// have been pre-lowered but not yet prepared according to the interface.
void prepareUserCallArguments(
    Fortran::lower::PreparedActualArguments &loweredActuals,
    Fortran::lower::CallerInterface &caller, mlir::FunctionType callSiteType,
    CallContext &callContext, llvm::SmallVector<CallCleanUp> &callCleanUps) {
  using PassBy = Fortran::lower::CallerInterface::PassEntityBy;
  mlir::Location loc = callContext.loc;
  bool mustRemapActualToDummyDescriptors = false;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  std::optional<unsigned> passArg = caller.getPassArgIndex();
  int argIndex = -1;
  for (auto [preparedActual, arg] :
       llvm::zip(loweredActuals, caller.getPassedArguments())) {
    ++argIndex;
    bool thisIsPassArg = passArg && argIndex == static_cast<int>(*passArg);
    mlir::Type argTy = callSiteType.getInput(arg.firArgument);
    if (!preparedActual) {
      // Optional dummy argument for which there is no actual argument.
      caller.placeInput(arg, builder.genAbsentOp(loc, argTy));
      continue;
    }
    switch (arg.passBy) {
    case PassBy::Value: {
      // True pass-by-value semantics.
      assert(!preparedActual->handleDynamicOptional() && "cannot be optional");
      hlfir::Entity actual = preparedActual->getActual(loc, builder);
      hlfir::Entity value = hlfir::loadTrivialScalar(loc, builder, actual);

      mlir::Type eleTy = value.getFortranElementType();
      if (fir::isa_builtin_cptr_type(eleTy)) {
        // Pass-by-value argument of type(C_PTR/C_FUNPTR/C_DEVPTR).
        // Load the __address component and pass it by value.
        if (value.isValue()) {
          auto associate = hlfir::genAssociateExpr(loc, builder, value, eleTy,
                                                   "adapt.cptrbyval");
          value = hlfir::Entity{genRecordCPtrValueArg(
              builder, loc, associate.getFirBase(), eleTy)};
          hlfir::EndAssociateOp::create(builder, loc, associate);
        } else {
          value =
              hlfir::Entity{genRecordCPtrValueArg(builder, loc, value, eleTy)};
        }
      } else if (fir::isa_derived(value.getFortranElementType()) ||
                 value.isCharacter()) {
        // BIND(C), VALUE derived type or character. The value must really
        // be loaded here.
        auto [exv, cleanup] = hlfir::convertToValue(loc, builder, value);
        mlir::Value loadedValue = fir::getBase(exv);
        // Character actual arguments may have unknown length or a length longer
        // than one. Cast the memory ref to the dummy type so that the load is
        // valid and only loads what is needed.
        if (mlir::Type baseTy = fir::dyn_cast_ptrEleTy(loadedValue.getType()))
          if (fir::isa_char(baseTy))
            loadedValue = builder.createConvert(
                loc, fir::ReferenceType::get(argTy), loadedValue);
        if (fir::isa_ref_type(loadedValue.getType()))
          loadedValue = fir::LoadOp::create(builder, loc, loadedValue);
        caller.placeInput(arg, loadedValue);
        if (cleanup)
          (*cleanup)();
        break;
      }
      // For %VAL arguments, we should pass the value directly without
      // conversion to reference types.
      caller.placeInput(arg, builder.createConvert(loc, argTy, value));

    } break;
    case PassBy::BaseAddressValueAttribute:
    case PassBy::CharBoxValueAttribute:
    case PassBy::Box:
    case PassBy::BaseAddress:
    case PassBy::BoxChar: {
      PreparedDummyArgument preparedDummy = prepareUserCallActualArgument(
          loc, builder, *preparedActual, argTy, arg, callContext);
      callCleanUps.append(preparedDummy.cleanups.rbegin(),
                          preparedDummy.cleanups.rend());
      caller.placeInput(arg, preparedDummy.dummy);
      if (arg.passBy == PassBy::Box)
        mustRemapActualToDummyDescriptors |=
            arg.isSequenceAssociatedDescriptor();
    } break;
    case PassBy::BoxProcRef: {
      PreparedDummyArgument preparedDummy =
          prepareProcedurePointerActualArgument(loc, builder, *preparedActual,
                                                argTy, arg, callContext);
      callCleanUps.append(preparedDummy.cleanups.rbegin(),
                          preparedDummy.cleanups.rend());
      caller.placeInput(arg, preparedDummy.dummy);
    } break;
    case PassBy::AddressAndLength:
      // PassBy::AddressAndLength is only used for character results. Results
      // are not handled here.
      fir::emitFatalError(
          loc, "unexpected PassBy::AddressAndLength for actual arguments");
      break;
    case PassBy::CharProcTuple: {
      hlfir::Entity actual = preparedActual->getActual(loc, builder);
      if (actual.isProcedurePointer())
        actual = hlfir::derefPointersAndAllocatables(loc, builder, actual);
      if (!fir::isCharacterProcedureTuple(actual.getType()))
        actual = fixProcedureDummyMismatch(loc, builder, actual, argTy);
      caller.placeInput(arg, actual);
    } break;
    case PassBy::MutableBox: {
      if (arg.entity->isConditionalArg())
        TODO(loc, "conditional argument associated with a POINTER or "
                  "ALLOCATABLE dummy argument");
      const Fortran::lower::SomeExpr *expr = arg.entity->UnwrapExpr();
      // C709 and C710.
      assert(expr && "cannot pass TYPE(*) to POINTER or ALLOCATABLE");
      hlfir::Entity actual = preparedActual->getActual(loc, builder);
      if (Fortran::evaluate::UnwrapExpr<Fortran::evaluate::NullPointer>(
              *expr)) {
        // If expr is NULL(), the mutableBox created must be a deallocated
        // pointer with the dummy argument characteristics (see table 16.5
        // in Fortran 2018 standard).
        // No length parameters are set for the created box because any non
        // deferred type parameters of the dummy will be evaluated on the
        // callee side, and it is illegal to use NULL without a MOLD if any
        // dummy length parameters are assumed.
        mlir::Type boxTy = fir::dyn_cast_ptrEleTy(argTy);
        assert(boxTy && mlir::isa<fir::BaseBoxType>(boxTy) &&
               "must be a fir.box type");
        mlir::Value boxStorage =
            fir::factory::genNullBoxStorage(builder, loc, boxTy);
        caller.placeInput(arg, boxStorage);
        continue;
      }
      if (arg.testTKR(Fortran::common::IgnoreTKR::Contiguous) &&
          actual.isBoxAddress()) {
        // With ignore_tkr(c), pointer to a descriptor should be passed as is
        caller.placeInput(arg, actual);
        continue;
      }
      if (fir::isPointerType(argTy) &&
          (!Fortran::evaluate::IsObjectPointer(*expr) || thisIsPassArg)) {
        // Passing a non POINTER actual argument to a POINTER dummy argument.
        // Create a pointer of the dummy argument type and assign the actual
        // argument to it.
        auto dataTy = llvm::cast<fir::BaseBoxType>(fir::unwrapRefType(argTy));
        fir::ExtendedValue actualExv = Fortran::lower::convertToAddress(
            loc, callContext.converter, actual, callContext.stmtCtx,
            hlfir::getFortranElementType(dataTy));
        if (thisIsPassArg)
          caller.setOriginalPassArg(fir::getBase(actualExv));
        // If the dummy is an assumed-rank pointer, allocate a pointer
        // descriptor with the actual argument rank (if it is not assumed-rank
        // itself).
        if (dataTy.isAssumedRank()) {
          dataTy =
              dataTy.getBoxTypeWithNewShape(fir::getBase(actualExv).getType());
        }
        mlir::Value irBox = builder.createTemporary(loc, dataTy);
        fir::MutableBoxValue ptrBox(irBox,
                                    /*nonDeferredParams=*/mlir::ValueRange{},
                                    /*mutableProperties=*/{});
        fir::factory::associateMutableBox(builder, loc, ptrBox, actualExv,
                                          /*lbounds=*/{});
        caller.placeInput(arg, irBox);
        continue;
      }
      // Passing a POINTER to a POINTER, or an ALLOCATABLE to an ALLOCATABLE.
      assert(actual.isMutableBox() && "actual must be a mutable box");
      if (fir::isAllocatableType(argTy) && arg.isIntentOut() &&
          callContext.isBindcCall()) {
        // INTENT(OUT) allocatables are deallocated on the callee side,
        // but BIND(C) procedures may be implemented in C, so deallocation is
        // also done on the caller side (if the procedure is implemented in
        // Fortran, the deallocation attempt in the callee will be a no-op).
        auto [exv, cleanup] =
            hlfir::translateToExtendedValue(loc, builder, actual);
        const auto *mutableBox = exv.getBoxOf<fir::MutableBoxValue>();
        assert(mutableBox && !cleanup && "expect allocatable");
        Fortran::lower::genDeallocateIfAllocated(callContext.converter,
                                                 *mutableBox, loc);
      }
      caller.placeInput(arg, actual);
    } break;
    }
  }

  // Handle cases where caller must allocate the result or a fir.box for it.
  if (mustRemapActualToDummyDescriptors)
    remapActualToDummyDescriptors(loc, callContext.converter,
                                  callContext.symMap, loweredActuals, caller,
                                  callContext.isBindcCall());
}

/// Lower calls to user procedures with actual arguments that have been
/// pre-lowered but not yet prepared according to the interface.
/// This can be called for elemental procedures, but only with scalar
/// arguments: if there are array arguments, it must be provided with
/// the array argument elements value and will return the corresponding
/// scalar result value.
static std::optional<hlfir::EntityWithAttributes>
genUserCall(Fortran::lower::PreparedActualArguments &loweredActuals,
            Fortran::lower::CallerInterface &caller,
            mlir::FunctionType callSiteType, CallContext &callContext) {
  mlir::Location loc = callContext.loc;
  llvm::SmallVector<CallCleanUp> callCleanUps;
  fir::FirOpBuilder &builder = callContext.getBuilder();

  prepareUserCallArguments(loweredActuals, caller, callSiteType, callContext,
                           callCleanUps);

  const bool isElemental = callContext.isElementalProcWithArrayArgs();
  // Prepare lowered arguments according to the interface
  // and map the lowered values to the dummy
  // arguments.
  auto [loweredResult, resultIsFinalized, callOp] =
      Fortran::lower::genCallOpAndResult(
          loc, callContext.converter, callContext.symMap, callContext.stmtCtx,
          caller, callSiteType, callContext.resultType, isElemental);

  // Clean-up associations and copy-in.
  // The association clean-ups are postponed to the end of the statement
  // lowering. The copy-in clean-ups may be delayed as well,
  // but they are done immediately after the call currently.
  llvm::SmallVector<CallCleanUp> associateCleanups;
  for (auto cleanUp : callCleanUps) {
    auto postponed =
        cleanUp.genCleanUp(loc, builder, /*postponeAssociates=*/true);
    if (postponed)
      associateCleanups.push_back(*postponed);
  }

  fir::FirOpBuilder *bldr = &builder;
  callContext.stmtCtx.attachCleanup([=]() {
    for (auto cleanUp : associateCleanups)
      (void)cleanUp.genCleanUp(loc, *bldr, /*postponeAssociates=*/false);
  });
  if (auto *entity = std::get_if<hlfir::EntityWithAttributes>(&loweredResult))
    return *entity;

  auto &result = std::get<fir::ExtendedValue>(loweredResult);

  // For procedure pointer function result, just return the call.
  if (callContext.resultType &&
      mlir::isa<fir::BoxProcType>(*callContext.resultType))
    return hlfir::EntityWithAttributes(fir::getBase(result));

  if (!fir::getBase(result))
    return std::nullopt; // subroutine call.

  if (fir::isPointerType(fir::getBase(result).getType()))
    return extendedValueToHlfirEntity(loc, builder, result, tempResultName);

  if (!resultIsFinalized) {
    hlfir::Entity resultEntity = extendedValueToHlfirEntity(
        loc, builder, result, tempResultName, /*insertBefore=*/callOp);
    // Allocatable result must be freed, other results are stack allocated.
    const auto *allocatable = result.getBoxOf<fir::MutableBoxValue>();
    const bool mustFree = allocatable != nullptr;
    // An allocatable result whose storage may come from a CUDA allocator
    // (device/managed/unified memory) cannot be moved into an hlfir.expr whose
    // buffer would be released with the host deallocator. Keep it as a
    // variable and release it with the allocator-aware deallocation.
    const Fortran::semantics::Symbol *resultSym =
        mustFree ? getResultSymbol(caller) : nullptr;
    if (mustFree &&
        resultMayUseNonDefaultAllocator(callContext.converter, resultSym)) {
      callContext.stmtCtx.attachCleanup([&converter = callContext.converter,
                                         loc, box = *allocatable, resultSym]() {
        Fortran::lower::genDeallocateIfAllocated(converter, box, loc,
                                                 resultSym);
      });
      // As for a finalized result below, drop the lower bounds: this is not a
      // variable from the Fortran point of view, so the lower bounds are ones
      // when inquired on the caller side.
      fir::ExtendedValue loadedResult = fir::factory::genMutableBoxRead(
          builder, loc, *allocatable, /*mayBePolymorphic=*/true,
          /*preserveLowerBounds=*/false);
      return extendedValueToHlfirEntity(loc, builder, loadedResult,
                                        tempResultName);
    }
    resultEntity = loadTrivialScalar(loc, builder, resultEntity);
    if (resultEntity.isVariable()) {
      // If the result has no finalization, it can be moved into an expression.
      mlir::Value asExpr = hlfir::AsExprOp::create(
          builder, loc, resultEntity, builder.createBool(loc, mustFree));
      if (!isElemental) {
        // Insert clean-up for the expression, except for elemental call where
        // the cleaned-up is inserted at the array level.
        callContext.stmtCtx.attachCleanup([bldr = &builder, loc, asExpr]() {
          hlfir::DestroyOp::create(*bldr, loc, asExpr, /*finalize=*/false);
        });
      }
      return hlfir::EntityWithAttributes{asExpr};
    }
    if (allocatable)
      callContext.stmtCtx.attachCleanup(
          [bldr = &builder, loc, box = *allocatable]() {
            fir::factory::genFreememIfAllocated(*bldr, loc, box);
          });
    return hlfir::EntityWithAttributes{resultEntity};
  }
  // If the result has finalization, it cannot be moved because use of its
  // value have been created in the statement context and may be emitted
  // after the hlfir.expr destroy, so the result is kept as a variable in
  // HLFIR. This may lead to copies when passing the result to an argument
  // with VALUE, and this do not convey the fact that the result will not
  // change, but is correct, and using hlfir.expr without the move would
  // trigger a copy that may be avoided.

  // Load allocatable results before emitting the hlfir.declare and drop its
  // lower bounds: this is not a variable From the Fortran point of view, so
  // the lower bounds are ones when inquired on the caller side.
  const auto *allocatable = result.getBoxOf<fir::MutableBoxValue>();
  fir::ExtendedValue loadedResult =
      allocatable
          ? fir::factory::genMutableBoxRead(builder, loc, *allocatable,
                                            /*mayBePolymorphic=*/true,
                                            /*preserveLowerBounds=*/false)
          : result;
  return extendedValueToHlfirEntity(
      loc, builder, loadedResult, tempResultName,
      /*insertBefore=*/!allocatable ? callOp : nullptr);
}

/// Create an optional dummy argument value from an entity that may be
/// absent. \p actualGetter callback returns hlfir::Entity denoting
/// the lowered actual argument. \p actualGetter can only return numerical
/// or logical scalar entity.
/// If the entity is considered absent according to 15.5.2.12 point 1., the
/// returned value is zero (or false), otherwise it is the value of the entity.
/// \p eleType specifies the entity's Fortran element type.
template <typename T>
static ExvAndCleanup genOptionalValue(fir::FirOpBuilder &builder,
                                      mlir::Location loc, mlir::Type eleType,
                                      T actualGetter, mlir::Value isPresent) {
  return {builder
              .genIfOp(loc, {eleType}, isPresent,
                       /*withElseRegion=*/true)
              .genThen([&]() {
                hlfir::Entity entity = actualGetter(loc, builder);
                assert(eleType == entity.getFortranElementType() &&
                       "result type mismatch in genOptionalValue");
                assert(entity.isScalar() && fir::isa_trivial(eleType) &&
                       "must be a numerical or logical scalar");
                mlir::Value val =
                    hlfir::loadTrivialScalar(loc, builder, entity);
                fir::ResultOp::create(builder, loc, val);
              })
              .genElse([&]() {
                mlir::Value zero =
                    fir::factory::createZeroValue(builder, loc, eleType);
                fir::ResultOp::create(builder, loc, zero);
              })
              .getResults()[0],
          std::nullopt};
}

/// Create an optional dummy argument address from \p entity that may be
/// absent. If \p entity is considered absent according to 15.5.2.12 point 1.,
/// the returned value is a null pointer, otherwise it is the address of \p
/// entity.
static ExvAndCleanup genOptionalAddr(fir::FirOpBuilder &builder,
                                     mlir::Location loc, hlfir::Entity entity,
                                     mlir::Value isPresent) {
  auto [exv, cleanup] = hlfir::translateToExtendedValue(loc, builder, entity);
  // If it is an exv pointer/allocatable, then it cannot be absent
  // because it is passed to a non-pointer/non-allocatable.
  if (const auto *box = exv.getBoxOf<fir::MutableBoxValue>())
    return {fir::factory::genMutableBoxRead(builder, loc, *box), cleanup};
  // If this is not a POINTER or ALLOCATABLE, then it is already an OPTIONAL
  // address and can be passed directly.
  return {exv, cleanup};
}

/// Create an optional dummy argument address from \p entity that may be
/// absent. If \p entity is considered absent according to 15.5.2.12 point 1.,
/// the returned value is an absent fir.box, otherwise it is a fir.box
/// describing \p entity.
static ExvAndCleanup genOptionalBox(fir::FirOpBuilder &builder,
                                    mlir::Location loc, hlfir::Entity entity,
                                    mlir::Value isPresent) {
  auto [exv, cleanup] = hlfir::translateToExtendedValue(loc, builder, entity);

  // Non allocatable/pointer optional box -> simply forward
  if (exv.getBoxOf<fir::BoxValue>())
    return {exv, cleanup};

  fir::ExtendedValue newExv = exv;
  // Optional allocatable/pointer -> Cannot be absent, but need to translate
  // unallocated/diassociated into absent fir.box.
  if (const auto *box = exv.getBoxOf<fir::MutableBoxValue>())
    newExv = fir::factory::genMutableBoxRead(builder, loc, *box);

  // createBox will not do create any invalid memory dereferences if exv is
  // absent. The created fir.box will not be usable, but the SelectOp below
  // ensures it won't be.
  mlir::Value box = builder.createBox(loc, newExv);
  mlir::Type boxType = box.getType();
  auto absent = fir::AbsentOp::create(builder, loc, boxType);
  auto boxOrAbsent = mlir::arith::SelectOp::create(builder, loc, boxType,
                                                   isPresent, box, absent);
  return {fir::BoxValue(boxOrAbsent), cleanup};
}

/// Lower calls to intrinsic procedures with custom optional handling where the
/// actual arguments have been pre-lowered
static std::optional<hlfir::EntityWithAttributes> genCustomIntrinsicRefCore(
    Fortran::lower::PreparedActualArguments &loweredActuals,
    const Fortran::evaluate::SpecificIntrinsic *intrinsic,
    CallContext &callContext) {
  auto &builder = callContext.getBuilder();
  const auto &loc = callContext.loc;
  assert(intrinsic &&
         Fortran::lower::intrinsicRequiresCustomOptionalHandling(
             callContext.procRef, *intrinsic, callContext.converter));

  // helper to get a particular prepared argument
  auto getArgument = [&](std::size_t i, bool loadArg) -> fir::ExtendedValue {
    if (!loweredActuals[i])
      return fir::getAbsentIntrinsicArgument();
    hlfir::Entity actual = loweredActuals[i]->getActual(loc, builder);
    if (loadArg && fir::conformsWithPassByRef(actual.getType())) {
      return hlfir::loadTrivialScalar(loc, builder, actual);
    }
    return Fortran::lower::translateToExtendedValue(loc, builder, actual,
                                                    callContext.stmtCtx);
  };
  // helper to get the isPresent flag for a particular prepared argument
  auto isPresent = [&](std::size_t i) -> std::optional<mlir::Value> {
    if (!loweredActuals[i])
      return {builder.createBool(loc, false)};
    if (loweredActuals[i]->handleDynamicOptional())
      return {loweredActuals[i]->getIsPresent()};
    return std::nullopt;
  };

  assert(callContext.resultType &&
         "the elemental intrinsics with custom handling are all functions");
  // if callContext.resultType is an array then this was originally an elemental
  // call. What we are lowering here is inside the kernel of the hlfir.elemental
  // so we should return the scalar type. If the return type is already a scalar
  // then it should be unchanged here.
  mlir::Type resTy = hlfir::getFortranElementType(*callContext.resultType);
  fir::ExtendedValue result = Fortran::lower::lowerCustomIntrinsic(
      builder, loc, callContext.getProcedureName(), resTy, isPresent,
      getArgument, loweredActuals.size(), callContext.stmtCtx);

  return {hlfir::EntityWithAttributes{extendedValueToHlfirEntity(
      loc, builder, result, ".tmp.custom_intrinsic_result")}};
}

static unsigned getCorank(const Fortran::lower::SomeExpr &expr) {
  if (auto dataRef{Fortran::evaluate::ExtractDataRef(expr)}) {
    const Fortran::semantics::Symbol sym = dataRef->GetLastSymbol();
    if (const auto *object =
            sym.GetUltimate()
                .detailsIf<Fortran::semantics::ObjectEntityDetails>())
      return object->coshape().size();
  }
  return 0;
}

/// Lower calls to intrinsic procedures with actual arguments that have been
/// pre-lowered but have not yet been prepared according to the interface.
static std::optional<hlfir::EntityWithAttributes>
genIntrinsicRefCore(Fortran::lower::PreparedActualArguments &loweredActuals,
                    const Fortran::evaluate::SpecificIntrinsic *intrinsic,
                    const fir::IntrinsicHandlerEntry &intrinsicEntry,
                    CallContext &callContext) {
  auto &converter = callContext.converter;
  if (intrinsic && Fortran::lower::intrinsicRequiresCustomOptionalHandling(
                       callContext.procRef, *intrinsic, converter))
    return genCustomIntrinsicRefCore(loweredActuals, intrinsic, callContext);
  llvm::SmallVector<fir::ExtendedValue> operands;
  llvm::SmallVector<hlfir::CleanupFunction> cleanupFns;
  auto addToCleanups = [&cleanupFns](std::optional<hlfir::CleanupFunction> fn) {
    if (fn)
      cleanupFns.emplace_back(std::move(*fn));
  };
  auto &stmtCtx = callContext.stmtCtx;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  mlir::Location loc = callContext.loc;
  const fir::IntrinsicArgumentLoweringRules *argLowering =
      intrinsicEntry.getArgumentLoweringRules();
  for (auto arg : llvm::enumerate(loweredActuals)) {
    // Trying to retrieve the corank of a variable if this is a coarray
    unsigned corank = 0;
    if (const Fortran::lower::SomeExpr *expr =
            callContext.procRef.UnwrapArgExpr(arg.index())) {
      corank = getCorank(*expr);
      if (callContext.getProcedureName() == "event_query" && expr &&
          Fortran::evaluate::ExtractCoarrayRef(*expr))
        // The only argument that can be coindexed is COUNT.
        TODO(loc, "coarray: EVENT_QUERY with coindexed COUNT.");
    }

    if (!arg.value()) {
      operands.emplace_back(fir::getAbsentIntrinsicArgument());
      continue;
    }
    if (!argLowering) {
      // No argument lowering instruction, lower by value.
      assert(!arg.value()->handleDynamicOptional() &&
             "should use genOptionalValue");
      hlfir::Entity actual = arg.value()->getActual(loc, builder);
      operands.emplace_back(
          Fortran::lower::convertToValue(loc, converter, actual, stmtCtx));
      continue;
    }
    // Helper to get the type of the Fortran expression in case it is a
    // computed value that must be placed in memory (logicals are computed as
    // i1, but must be placed in memory as fir.logical).
    auto getActualFortranElementType = [&]() -> mlir::Type {
      // The consequent-args of a conditional argument all have the same type
      // (F2023 C1538), so GetArgExpr() gives it.
      const auto &actualArgs = callContext.procRef.arguments();
      const std::size_t i = arg.index();
      if (const Fortran::lower::SomeExpr *expr =
              i < actualArgs.size() && actualArgs[i]
                  ? actualArgs[i]->GetArgExpr()
                  : nullptr) {

        mlir::Type type = converter.genType(*expr);
        return hlfir::getFortranElementType(type);
      }
      // TYPE(*): is already in memory anyway. Can return none
      // here.
      return builder.getNoneType();
    };
    // Ad-hoc argument lowering handling.
    fir::ArgLoweringRule argRules =
        fir::lowerIntrinsicArgumentAs(*argLowering, arg.index());
    if (arg.value()->handleDynamicOptional()) {
      mlir::Value isPresent = arg.value()->getIsPresent();
      switch (argRules.lowerAs) {
      case fir::LowerIntrinsicArgAs::Value: {
        // In case of elemental call, getActual() may produce
        // a designator denoting the array element to be passed
        // to the subprogram. If the actual array is dynamically
        // optional the designator must be generated under
        // isPresent check, because the box bounds reads will be
        // generated in the codegen. These reads are illegal,
        // if the dynamically optional argument is absent.
        auto getActualCb = [&](mlir::Location loc,
                               fir::FirOpBuilder &builder) -> hlfir::Entity {
          return arg.value()->getActual(loc, builder);
        };
        auto [exv, cleanup] =
            genOptionalValue(builder, loc, getActualFortranElementType(),
                             getActualCb, isPresent);
        addToCleanups(std::move(cleanup));
        operands.emplace_back(exv);
        continue;
      }
      case fir::LowerIntrinsicArgAs::Addr: {
        hlfir::Entity actual = arg.value()->getActual(loc, builder);
        auto [exv, cleanup] = genOptionalAddr(builder, loc, actual, isPresent);
        addToCleanups(std::move(cleanup));
        operands.emplace_back(exv);
        continue;
      }
      case fir::LowerIntrinsicArgAs::Box: {
        hlfir::Entity actual = arg.value()->getActual(loc, builder);
        auto [exv, cleanup] = genOptionalBox(builder, loc, actual, isPresent);
        addToCleanups(std::move(cleanup));
        operands.emplace_back(exv);
        continue;
      }
      case fir::LowerIntrinsicArgAs::Inquired: {
        hlfir::Entity actual = arg.value()->getActual(loc, builder);
        auto [exv, cleanup] =
            hlfir::translateToExtendedValue(loc, builder, actual);
        addToCleanups(std::move(cleanup));
        operands.emplace_back(exv);
        continue;
      }
      }
      llvm_unreachable("bad switch");
    }

    fir::ExtendedValue exv;
    hlfir::Entity actual = arg.value()->getActual(loc, builder);
    switch (argRules.lowerAs) {
    case fir::LowerIntrinsicArgAs::Value:
      exv = Fortran::lower::convertToValue(loc, converter, actual, stmtCtx);
      operands.emplace_back(exv);
      continue;
    case fir::LowerIntrinsicArgAs::Addr:
      exv = Fortran::lower::convertToAddress(loc, converter, actual, stmtCtx,
                                             getActualFortranElementType());
      operands.emplace_back(exv);
      continue;
    case fir::LowerIntrinsicArgAs::Box:
      exv = Fortran::lower::convertToBox(loc, converter, actual, stmtCtx,
                                         getActualFortranElementType(), corank);
      operands.emplace_back(exv);
      continue;
    case fir::LowerIntrinsicArgAs::Inquired:
      if (const Fortran::lower::SomeExpr *expr =
              callContext.procRef.UnwrapArgExpr(arg.index())) {
        if (Fortran::evaluate::UnwrapExpr<Fortran::evaluate::NullPointer>(
                *expr)) {
          // NULL() pointer without a MOLD must be passed as a deallocated
          // pointer (see table 16.5 in Fortran 2018 standard).
          // !fir.box<!fir.ptr<none>> should always be valid in this context.
          mlir::Type noneTy = mlir::NoneType::get(builder.getContext());
          mlir::Type nullPtrTy = fir::PointerType::get(noneTy);
          mlir::Type boxTy = fir::BoxType::get(nullPtrTy);
          mlir::Value boxStorage =
              fir::factory::genNullBoxStorage(builder, loc, boxTy);
          hlfir::EntityWithAttributes nullBoxEntity =
              extendedValueToHlfirEntity(loc, builder, boxStorage,
                                         ".tmp.null_box");
          operands.emplace_back(Fortran::lower::translateToExtendedValue(
              loc, builder, nullBoxEntity, stmtCtx));
          continue;
        }
      }
      // Place hlfir.expr in memory, and unbox fir.boxchar. Other entities
      // are translated to fir::ExtendedValue without transformation (notably,
      // pointers/allocatable are not dereferenced).
      // TODO: once lowering to FIR retires, UBOUND and LBOUND can be simplified
      // since the fir.box lowered here are now guaranteed to contain the local
      // lower bounds thanks to the hlfir.declare (the extra rebox can be
      // removed).
      operands.emplace_back(Fortran::lower::translateToExtendedValue(
          loc, builder, actual, stmtCtx));
      continue;
    }
    llvm_unreachable("bad switch");
  }
  // genIntrinsicCall needs the scalar type, even if this is a transformational
  // procedure returning an array.
  std::optional<mlir::Type> scalarResultType;
  if (callContext.resultType)
    scalarResultType = hlfir::getFortranElementType(*callContext.resultType);
  const std::string intrinsicName = callContext.getProcedureName();
  // Let the intrinsic library lower the intrinsic procedure call.
  auto [resultExv, mustBeFreed] =
      genIntrinsicCall(builder, loc, intrinsicEntry, scalarResultType, operands,
                       Fortran::lower::getIntrinsicLoweringOptions(converter));
  for (const hlfir::CleanupFunction &fn : cleanupFns)
    fn();
  if (!fir::getBase(resultExv))
    return std::nullopt;
  hlfir::EntityWithAttributes resultEntity = extendedValueToHlfirEntity(
      loc, builder, resultExv, ".tmp.intrinsic_result");
  // Move result into memory into an hlfir.expr since they are immutable from
  // that point, and the result storage is some temp. "Null" is special: it
  // returns a null pointer variable that should not be transformed into a value
  // (what matters is the memory address).
  if (resultEntity.isVariable() && intrinsicName != "null") {
    assert(!fir::isa_trivial(fir::unwrapRefType(resultEntity.getType())) &&
           "expect intrinsic scalar results to not be in memory");
    hlfir::AsExprOp asExpr;
    // Character/Derived MERGE lowering returns one of its argument address
    // (this is the only intrinsic implemented in that way so far). The
    // ownership of this address cannot be taken here since it may not be a
    // temp.
    if (intrinsicName == "merge")
      asExpr = hlfir::AsExprOp::create(builder, loc, resultEntity);
    else
      asExpr = hlfir::AsExprOp::create(builder, loc, resultEntity,
                                       builder.createBool(loc, mustBeFreed));
    resultEntity = hlfir::EntityWithAttributes{asExpr.getResult()};
  }
  return resultEntity;
}

/// Scalar values may be computed in a type other than their Fortran type:
/// logicals as i1, which has no Fortran storage, and UNSIGNED constants as
/// signless integers. Give such actual arguments their Fortran type.
static void convertScalarValueActualsToFortranType(
    Fortran::lower::PreparedActualArguments &loweredActuals,
    CallContext &callContext) {
  fir::FirOpBuilder &builder = callContext.getBuilder();
  mlir::Location loc = callContext.loc;
  for (auto [index, actual] : llvm::enumerate(loweredActuals)) {
    if (!actual || actual->isArray())
      continue;
    hlfir::Entity value = actual->getActual(loc, builder);
    if (value.isVariable() || !fir::isa_trivial(value.getType()))
      continue;
    const Fortran::lower::SomeExpr *expr =
        callContext.procRef.UnwrapArgExpr(index);
    assert(expr && "scalar value actual arguments must be expressions");
    mlir::Type fortranType = callContext.converter.genType(*expr);
    if (value.getType() == fortranType)
      continue;
    mlir::Value converted = builder.createConvert(loc, fortranType, value);
    std::optional<mlir::Value> isPresent;
    if (actual->handleDynamicOptional())
      isPresent = actual->getIsPresent();
    actual = Fortran::lower::PreparedActualArgument{hlfir::Entity{converted},
                                                    isPresent};
  }
}

/// Lower calls to intrinsic procedures with actual arguments that have been
/// pre-lowered but have not yet been prepared according to the interface.
static std::optional<hlfir::EntityWithAttributes> genHLFIRIntrinsicRefCore(
    Fortran::lower::PreparedActualArguments &loweredActuals,
    const Fortran::evaluate::SpecificIntrinsic *intrinsic,
    const fir::IntrinsicHandlerEntry &intrinsicEntry,
    CallContext &callContext) {
  // Delegate intrinsics with custom optional handling to
  // genCustomIntrinsicRefCore before attempting any HLFIR op lowering. This
  // ensures consistent dispatch symmetry with genIntrinsicRefCore and
  // genIntrinsicRef, both of which check for custom optional handling before
  // reaching the HLFIR intrinsic path.
  if (intrinsic && Fortran::lower::intrinsicRequiresCustomOptionalHandling(
                       callContext.procRef, *intrinsic, callContext.converter))
    return genCustomIntrinsicRefCore(loweredActuals, intrinsic, callContext);
  // Try lowering transformational intrinsic ops to HLFIR ops if enabled
  // (transformational always have a result type)
  if (useHlfirIntrinsicOps && callContext.resultType) {
    fir::FirOpBuilder &builder = callContext.getBuilder();
    mlir::Location loc = callContext.loc;
    const std::string intrinsicName = callContext.getProcedureName();
    const fir::IntrinsicArgumentLoweringRules *argLowering =
        intrinsicEntry.getArgumentLoweringRules();
    mlir::Type resultType =
        callContext.isElementalProcWithArrayArgs()
            ? hlfir::getFortranElementType(*callContext.resultType)
            : *callContext.resultType;

    // TRANSFER reinterprets the storage of its arguments.
    if (intrinsicName == "transfer")
      convertScalarValueActualsToFortranType(loweredActuals, callContext);

    std::optional<hlfir::EntityWithAttributes> res =
        Fortran::lower::lowerHlfirIntrinsic(builder, loc, intrinsicName,
                                            loweredActuals, argLowering,
                                            resultType);
    if (res)
      return res;
  }

  // fallback to calling the intrinsic via fir.call
  return genIntrinsicRefCore(loweredActuals, intrinsic, intrinsicEntry,
                             callContext);
}

namespace {
template <typename ElementalCallBuilderImpl>
class ElementalCallBuilder {
public:
  std::optional<hlfir::EntityWithAttributes>
  genElementalCall(Fortran::lower::PreparedActualArguments &loweredActuals,
                   bool isImpure, CallContext &callContext) {
    mlir::Location loc = callContext.loc;
    fir::FirOpBuilder &builder = callContext.getBuilder();
    unsigned numArgs = loweredActuals.size();
    // Step 1: dereference pointers/allocatables and compute elemental shape.
    mlir::Value shape;
    Fortran::lower::PreparedActualArgument *optionalWithShape;
    // 10.1.4 p5. Impure elemental procedures must be called in element order.
    bool mustBeOrdered = isImpure;
    for (unsigned i = 0; i < numArgs; ++i) {
      auto &preparedActual = loweredActuals[i];
      if (preparedActual) {
        // Elemental procedure dummy arguments cannot be pointer/allocatables
        // (C15100), so it is safe to dereference any pointer or allocatable
        // actual argument now instead of doing this inside the elemental
        // region.
        preparedActual->derefPointersAndAllocatables(loc, builder);
        // Better to load scalars outside of the loop when possible.
        if (!preparedActual->handleDynamicOptional() &&
            impl().canLoadActualArgumentBeforeLoop(i))
          preparedActual->loadTrivialScalar(loc, builder);
        // TODO: merge shape instead of using the first one.
        if (!shape && preparedActual->isArray()) {
          if (preparedActual->handleDynamicOptional())
            optionalWithShape = &*preparedActual;
          else
            shape = preparedActual->genShape(loc, builder);
        }
        // 15.8.3 p1. Elemental procedure with intent(out)/intent(inout)
        // arguments must be called in element order.
        if (impl().argMayBeModifiedByCall(i))
          mustBeOrdered = true;
      }
    }
    if (!shape && optionalWithShape) {
      // If all array operands appear in optional positions, then none of them
      // is allowed to be absent as per 15.5.2.12 point 3. (6). Just pick the
      // first operand.
      shape = optionalWithShape->genShape(loc, builder);
      // TODO: There is an opportunity to add a runtime check here that
      // this array is present as required. Also, the optionality of all actual
      // could be checked and reset given the Fortran requirement.
      optionalWithShape->resetOptionalAspect();
    }
    assert(shape &&
           "elemental array calls must have at least one array arguments");

    // Evaluate the actual argument array expressions before the elemental
    // call of an impure subprogram or a subprogram with intent(out) or
    // intent(inout) arguments. Note that the scalar arguments are handled
    // above.
    if (mustBeOrdered && impl().mustEvaluateArrayArgsBeforeCall()) {
      for (auto &preparedActual : loweredActuals) {
        if (preparedActual) {
          if (hlfir::AssociateOp associate =
                  preparedActual->associateIfArrayExpr(loc, builder)) {
            fir::FirOpBuilder *bldr = &builder;
            callContext.stmtCtx.attachCleanup([=]() {
              hlfir::EndAssociateOp::create(*bldr, loc, associate);
            });
          }
        }
      }
    }

    // Push a new local scope so that any temps made inside the elemental
    // iterations are cleaned up inside the iterations.
    if (!callContext.resultType) {
      // Subroutine case. Generate call inside loop nest.
      hlfir::LoopNest loopNest =
          hlfir::genLoopNest(loc, builder, shape, !mustBeOrdered);
      mlir::ValueRange oneBasedIndices = loopNest.oneBasedIndices;
      auto insPt = builder.saveInsertionPoint();
      builder.setInsertionPointToStart(loopNest.body);
      callContext.stmtCtx.pushScope();
      for (auto &preparedActual : loweredActuals)
        if (preparedActual)
          preparedActual->setElementalIndices(oneBasedIndices);
      impl().genElementalKernel(loweredActuals, callContext);
      callContext.stmtCtx.finalizeAndPop();
      builder.restoreInsertionPoint(insPt);
      return std::nullopt;
    }
    // Function case: generate call inside hlfir.elemental
    mlir::Type elementType =
        hlfir::getFortranElementType(*callContext.resultType);
    // Get result length parameters.
    llvm::SmallVector<mlir::Value> typeParams;
    if (mlir::isa<fir::CharacterType>(elementType) ||
        fir::isRecordWithTypeParameters(elementType)) {
      auto charType = mlir::dyn_cast<fir::CharacterType>(elementType);
      if (charType && charType.hasConstantLen())
        typeParams.push_back(builder.createIntegerConstant(
            loc, builder.getIndexType(), charType.getLen()));
      else if (charType)
        typeParams.push_back(impl().computeDynamicCharacterResultLength(
            loweredActuals, callContext));
      else
        TODO(
            loc,
            "compute elemental PDT function result length parameters in HLFIR");
    }
    auto genKernel =
        [&](mlir::Location l, fir::FirOpBuilder &b,
            mlir::ValueRange oneBasedIndices) -> hlfir::ElementalKernelResult {
      callContext.stmtCtx.pushScope();
      for (auto &preparedActual : loweredActuals)
        if (preparedActual)
          preparedActual->setElementalIndices(oneBasedIndices);
      auto res = *impl().genElementalKernel(loweredActuals, callContext);
      if (mlir::isa<hlfir::ExprType>(res.getType())) {
        fir::FirOpBuilder *bldr = &b;
        callContext.stmtCtx.attachCleanup(
            [=]() { hlfir::DestroyOp::create(*bldr, l, res); });
      }
      return {res, [&callContext]() { callContext.stmtCtx.finalizeAndPop(); }};
    };
    mlir::Value polymorphicMold;
    if (fir::isPolymorphicType(*callContext.resultType))
      polymorphicMold =
          impl().getPolymorphicResultMold(loweredActuals, callContext);
    mlir::Value elemental =
        hlfir::genElementalOp(loc, builder, elementType, shape, typeParams,
                              genKernel, !mustBeOrdered, polymorphicMold);
    // If the function result requires finalization, then it has to be done
    // for the array result of the elemental call. We have to communicate
    // this via the DestroyOp's attribute.
    bool mustFinalizeExpr = impl().resultMayRequireFinalization(callContext);
    fir::FirOpBuilder *bldr = &builder;
    callContext.stmtCtx.attachCleanup([=]() {
      hlfir::DestroyOp::create(*bldr, loc, elemental, mustFinalizeExpr);
    });
    return hlfir::EntityWithAttributes{elemental};
  }

  bool mustEvaluateArrayArgsBeforeCall() const { return true; }

private:
  ElementalCallBuilderImpl &impl() {
    return *static_cast<ElementalCallBuilderImpl *>(this);
  }
};

/// Helper for computing elemental function result specification
/// expressions that depends on dummy symbols. See
/// computeDynamicCharacterResultLength below.
static mlir::Value genMockDummyForElementalResultSpecifications(
    fir::FirOpBuilder &builder, mlir::Location loc, mlir::Type dummyType,
    Fortran::lower::PreparedActualArgument &preparedActual) {
  // One is used as the mock address instead of NULL so that PRESENT inquires
  // work (this is the only valid thing that specification can do with the
  // address thanks to Fortran 2023 C15121).
  mlir::Value one =
      builder.createIntegerConstant(loc, builder.getIntPtrType(), 1);
  if (auto boxCharType = llvm::dyn_cast<fir::BoxCharType>(dummyType)) {
    mlir::Value addr = builder.createConvert(
        loc, fir::ReferenceType::get(boxCharType.getEleTy()), one);
    mlir::Value len = preparedActual.genCharLength(loc, builder);
    return fir::EmboxCharOp::create(builder, loc, boxCharType, addr, len);
  }
  if (auto box = llvm::dyn_cast<fir::BaseBoxType>(dummyType)) {
    mlir::Value addr =
        builder.createConvert(loc, box.getBaseAddressType(), one);
    llvm::SmallVector<mlir::Value> lenParams;
    preparedActual.genLengthParameters(loc, builder, lenParams);
    mlir::Value mold;
    if (fir::isPolymorphicType(box))
      mold = preparedActual.getPolymorphicMold(loc);
    return fir::EmboxOp::create(builder, loc, box, addr,
                                /*shape=*/mlir::Value{},
                                /*slice=*/mlir::Value{}, lenParams, mold);
  }
  // Values of arguments should not be used in elemental procedure specification
  // expressions as per C15121, so it makes no sense to have a specification
  // expression requiring a symbol that is passed by value (there is no good
  // value to create here).
  assert(fir::isa_ref_type(dummyType) &&
         (fir::isa_trivial(fir::unwrapRefType(dummyType)) ||
          fir::isa_char(fir::unwrapRefType(dummyType))) &&
         "Only expect symbols inquired in elemental procedure result "
         "specifications to be passed in memory");
  return builder.createConvert(loc, dummyType, one);
}

class ElementalUserCallBuilder
    : public ElementalCallBuilder<ElementalUserCallBuilder> {
public:
  ElementalUserCallBuilder(Fortran::lower::CallerInterface &caller,
                           mlir::FunctionType callSiteType)
      : caller{caller}, callSiteType{callSiteType} {}
  std::optional<hlfir::Entity>
  genElementalKernel(Fortran::lower::PreparedActualArguments &loweredActuals,
                     CallContext &callContext) {
    return genUserCall(loweredActuals, caller, callSiteType, callContext);
  }

  bool argMayBeModifiedByCall(unsigned argIdx) const {
    assert(argIdx < caller.getPassedArguments().size() && "bad argument index");
    return caller.getPassedArguments()[argIdx].mayBeModifiedByCall();
  }

  bool canLoadActualArgumentBeforeLoop(unsigned argIdx) const {
    using PassBy = Fortran::lower::CallerInterface::PassEntityBy;
    const auto &passedArgs{caller.getPassedArguments()};
    assert(argIdx < passedArgs.size() && "bad argument index");
    // If the actual argument does not need to be passed via an address,
    // or will be passed in the address of a temporary copy, it can be loaded
    // before the elemental loop nest.
    const auto &arg{passedArgs[argIdx]};
    return arg.passBy == PassBy::Value ||
           arg.passBy == PassBy::BaseAddressValueAttribute;
  }

  mlir::Value computeDynamicCharacterResultLength(
      Fortran::lower::PreparedActualArguments &loweredActuals,
      CallContext &callContext) {

    fir::FirOpBuilder &builder = callContext.getBuilder();
    mlir::Location loc = callContext.loc;
    auto &converter = callContext.converter;

    // Gather the dummy argument symbols required directly or indirectly to
    // evaluate the result symbol specification expressions.
    llvm::SmallPtrSet<const Fortran::semantics::Symbol *, 4>
        requiredDummySymbols;
    const Fortran::semantics::Symbol &result = caller.getResultSymbol();
    for (Fortran::lower::pft::Variable var :
         Fortran::lower::pft::getDependentVariableList(result))
      if (var.hasSymbol()) {
        const Fortran::semantics::Symbol &sym = var.getSymbol();
        if (Fortran::semantics::IsDummy(sym) && sym.owner() == result.owner())
          requiredDummySymbols.insert(&sym);
      }

    // Prepare mock FIR arguments for each dummy arguments required in the
    // result specifications. These mock arguments will have the same properties
    // (dynamic type and type parameters) as the actual arguments, except for
    // the address. Such mock argument are needed because this evaluation is
    // happening before the loop for the elemental call (the array result
    // storage must be allocated before the loops if any is needed, so the
    // result properties must be known before the loops). So it is not possible
    // to just pick an element (like the first one) and use that because the
    // normal argument preparation have effects (vector subscripted actual
    // argument will require reading the vector subscript and VALUE arguments
    // preparation involve copies of the data. This could cause segfaults in
    // case of zero size arrays and is in general pointless extra computation
    // since the data cannot be used in the specification expression as per
    // C15121).
    if (!requiredDummySymbols.empty()) {
      const Fortran::semantics::SubprogramDetails *iface =
          caller.getInterfaceDetails();
      assert(iface && "interface must be explicit when result specification "
                      "depends upon dummy symbols");
      for (auto [maybePreparedActual, arg, sym] : llvm::zip(
               loweredActuals, caller.getPassedArguments(), iface->dummyArgs()))
        if (requiredDummySymbols.contains(sym)) {
          mlir::Type dummyType = callSiteType.getInput(arg.firArgument);

          if (!maybePreparedActual.has_value()) {
            mlir::Value mockArgValue =
                fir::AbsentOp::create(builder, loc, dummyType);
            caller.placeInput(arg, mockArgValue);
            continue;
          }

          Fortran::lower::PreparedActualArgument &preparedActual =
              maybePreparedActual.value();

          if (preparedActual.handleDynamicOptional()) {
            mlir::Value isPresent = preparedActual.getIsPresent();
            mlir::Value mockArgValue =
                builder
                    .genIfOp(loc, {dummyType}, isPresent,
                             /*withElseRegion=*/true)
                    .genThen([&]() {
                      mlir::Value mockArgValue =
                          genMockDummyForElementalResultSpecifications(
                              builder, loc, dummyType, preparedActual);
                      fir::ResultOp::create(builder, loc, mockArgValue);
                    })
                    .genElse([&]() {
                      mlir::Value absent =
                          fir::AbsentOp::create(builder, loc, dummyType);
                      fir::ResultOp::create(builder, loc, absent);
                    })
                    .getResults()[0];
            caller.placeInput(arg, mockArgValue);
          } else {
            mlir::Value mockArgValue =
                genMockDummyForElementalResultSpecifications(
                    builder, loc, dummyType, preparedActual);
            caller.placeInput(arg, mockArgValue);
          }
        }
    }

    // Map symbols required by the result specification expressions to SSA
    // values. This will both finish mapping the mock value created above if
    // any, and deal with any module/common block variables accessed in the
    // specification expressions.
    // Map prepared argument to dummy symbol to be able to lower spec expr.
    callContext.symMap.pushScope();
    Fortran::lower::mapCallInterfaceSymbolsForResult(converter, caller,
                                                     callContext.symMap);

    // Evaluate the result length expression.
    mlir::Type idxTy = builder.getIndexType();
    auto lowerSpecExpr = [&](const auto &expr) -> mlir::Value {
      mlir::Value convertExpr = builder.createConvert(
          loc, idxTy,
          fir::getBase(converter.genExprValue(expr, callContext.stmtCtx)));
      return fir::factory::genMaxWithZero(builder, loc, convertExpr);
    };

    llvm::SmallVector<mlir::Value> lengths;
    caller.walkResultLengths(
        [&](const Fortran::lower::SomeExpr &e, bool isAssumedSizeExtent) {
          assert(!isAssumedSizeExtent && "result cannot be assumed-size");
          lengths.emplace_back(lowerSpecExpr(e));
        });
    callContext.symMap.popScope();
    assert(lengths.size() == 1 && "expect 1 length parameter for the result");
    return lengths[0];
  }

  mlir::Value getPolymorphicResultMold(
      Fortran::lower::PreparedActualArguments &loweredActuals,
      CallContext &callContext) {
    fir::emitFatalError(callContext.loc,
                        "elemental function call with polymorphic result");
    return {};
  }

  bool resultMayRequireFinalization(CallContext &callContext) const {
    std::optional<Fortran::evaluate::DynamicType> retTy =
        caller.getCallDescription().proc().GetType();
    if (!retTy)
      return false;

    if (retTy->IsPolymorphic() || retTy->IsUnlimitedPolymorphic())
      fir::emitFatalError(
          callContext.loc,
          "elemental function call with [unlimited-]polymorphic result");

    if (retTy->category() == Fortran::common::TypeCategory::Derived) {
      const Fortran::semantics::DerivedTypeSpec &typeSpec =
          retTy->GetDerivedTypeSpec();
      return Fortran::semantics::IsFinalizable(typeSpec);
    }

    return false;
  }

private:
  Fortran::lower::CallerInterface &caller;
  mlir::FunctionType callSiteType;
};

class ElementalIntrinsicCallBuilder
    : public ElementalCallBuilder<ElementalIntrinsicCallBuilder> {
public:
  ElementalIntrinsicCallBuilder(
      const Fortran::evaluate::SpecificIntrinsic *intrinsic,
      const fir::IntrinsicHandlerEntry &intrinsicEntry, bool isFunction)
      : intrinsic{intrinsic}, intrinsicEntry{intrinsicEntry},
        isFunction{isFunction} {}
  std::optional<hlfir::Entity>
  genElementalKernel(Fortran::lower::PreparedActualArguments &loweredActuals,
                     CallContext &callContext) {
    return genHLFIRIntrinsicRefCore(loweredActuals, intrinsic, intrinsicEntry,
                                    callContext);
  }
  // Elemental intrinsic functions cannot modify their arguments.
  bool argMayBeModifiedByCall(int) const { return !isFunction; }
  bool canLoadActualArgumentBeforeLoop(int) const {
    // Elemental intrinsic functions never need the actual addresses
    // of their arguments.
    return isFunction;
  }

  mlir::Value computeDynamicCharacterResultLength(
      Fortran::lower::PreparedActualArguments &loweredActuals,
      CallContext &callContext) {
    if (intrinsic)
      if (intrinsic->name == "adjustr" || intrinsic->name == "adjustl" ||
          intrinsic->name == "merge")
        return loweredActuals[0].value().genCharLength(
            callContext.loc, callContext.getBuilder());
    // Character MIN/MAX result length is the length of the longest
    // argument that is present.
    assert(intrinsic &&
           (intrinsic->name == "min" || intrinsic->name == "max") &&
           "unexpected elemental intrinsic with character result");
    fir::FirOpBuilder &builder = callContext.getBuilder();
    mlir::Location loc = callContext.loc;
    mlir::Type idxTy = builder.getIndexType();
    mlir::Value resultLength;
    for (auto &preparedActual : loweredActuals) {
      if (!preparedActual)
        continue;
      mlir::Value argLen;
      if (preparedActual->handleDynamicOptional()) {
        // genCharLength must not be called on an absent optional: the
        // descriptor may be unreadable (e.g. assumed-length character).
        // Guard it with a fir.if so the read only happens when present.
        mlir::Value zero = builder.createIntegerConstant(loc, idxTy, 0);
        mlir::Value isPresent = preparedActual->getIsPresent();
        auto &capture = *preparedActual;
        argLen =
            builder
                .genIfOp(loc, {idxTy}, isPresent,
                         /*withElseRegion=*/true)
                .genThen([&]() {
                  mlir::Value len = capture.genCharLength(loc, builder);
                  len = builder.createConvert(loc, idxTy, len);
                  fir::ResultOp::create(builder, loc, len);
                })
                .genElse([&]() { fir::ResultOp::create(builder, loc, zero); })
                .getResults()[0];
      } else {
        argLen = preparedActual->genCharLength(loc, builder);
        argLen = builder.createConvert(loc, idxTy, argLen);
      }
      if (!resultLength) {
        resultLength = argLen;
      } else {
        mlir::Value cmp = mlir::arith::CmpIOp::create(
            builder, loc, mlir::arith::CmpIPredicate::sgt, argLen,
            resultLength);
        resultLength = mlir::arith::SelectOp::create(builder, loc, cmp, argLen,
                                                     resultLength);
      }
    }
    assert(resultLength && "MIN/MAX must have at least two arguments");
    return resultLength;
  }

  mlir::Value getPolymorphicResultMold(
      Fortran::lower::PreparedActualArguments &loweredActuals,
      CallContext &callContext) {
    if (!intrinsic)
      return {};

    if (intrinsic->name == "merge") {
      // MERGE seems to be the only elemental function that can produce
      // polymorphic result. The MERGE's result is polymorphic iff
      // both TSOURCE and FSOURCE are polymorphic, and they also must have
      // the same declared and dynamic types. So any of them can be used
      // for the mold.
      assert(!loweredActuals.empty());
      return loweredActuals.front()->getPolymorphicMold(callContext.loc);
    }

    return {};
  }

  bool resultMayRequireFinalization(
      [[maybe_unused]] CallContext &callContext) const {
    // FIXME: need access to the CallerInterface's return type
    // to check if the result may need finalization (e.g. the result
    // of MERGE).
    return false;
  }

private:
  const Fortran::evaluate::SpecificIntrinsic *intrinsic;
  fir::IntrinsicHandlerEntry intrinsicEntry;
  const bool isFunction;
};

// Compute the NEXT (min(ordinal+1, count)) or PREVIOUS (max(ordinal-1, 1))
// ordinal, and an i1 telling whether ordinal was at the last/first enumerator.
static std::pair<mlir::Value, mlir::Value>
genEnumOrdinalStep(fir::FirOpBuilder &builder, mlir::Location loc,
                   mlir::Value ordinal, mlir::Type resType, int count,
                   bool isNext) {
  mlir::Value one = builder.createIntegerConstant(loc, resType, 1);
  if (isNext) {
    mlir::Value maxVal = builder.createIntegerConstant(loc, resType, count);
    mlir::Value incremented =
        mlir::arith::AddIOp::create(builder, loc, ordinal, one);
    mlir::Value cmp = mlir::arith::CmpIOp::create(
        builder, loc, mlir::arith::CmpIPredicate::sle, incremented, maxVal);
    mlir::Value result =
        mlir::arith::SelectOp::create(builder, loc, cmp, incremented, maxVal);
    mlir::Value atBoundary = mlir::arith::CmpIOp::create(
        builder, loc, mlir::arith::CmpIPredicate::eq, ordinal, maxVal);
    return {result, atBoundary};
  }
  mlir::Value decremented =
      mlir::arith::SubIOp::create(builder, loc, ordinal, one);
  mlir::Value cmp = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::sge, decremented, one);
  mlir::Value result =
      mlir::arith::SelectOp::create(builder, loc, cmp, decremented, one);
  mlir::Value atBoundary = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::eq, ordinal, one);
  return {result, atBoundary};
}

// NEXT/PREVIOUS of an F2023 enumeration type. As elemental intrinsics they are
// pure; only a present STAT (elemental INTENT(OUT)) forces element order.
// NOTE: STAT is listed as "scalar", but also as INTENT(OUT) and is in an
// elemental function.  Taking them together, this means that, by
// F2023 15.9.1 p4, it should be a conforming argument to A.
class EnumerationStepCallBuilder
    : public ElementalCallBuilder<EnumerationStepCallBuilder> {
public:
  EnumerationStepCallBuilder(int count, bool isNext)
      : count{count}, isNext{isNext} {}

  std::optional<hlfir::Entity>
  genElementalKernel(Fortran::lower::PreparedActualArguments &loweredActuals,
                     CallContext &callContext) {
    mlir::Location loc = callContext.loc;
    fir::FirOpBuilder &builder = callContext.getBuilder();
    hlfir::Entity arg = loweredActuals[0]->getActual(loc, builder);
    std::optional<hlfir::AssociateOp> associate;
    if (!arg.isVariable()) {
      associate = hlfir::genAssociateExpr(loc, builder, arg, arg.getType(),
                                          ".enum.arg");
      arg = hlfir::Entity{associate->getBase()};
    }
    mlir::Value ordinal = hlfir::loadTrivialScalar(
        loc, builder,
        Fortran::lower::genEnumerationOrdinalDesignator(loc, builder, arg));
    if (associate)
      hlfir::EndAssociateOp::create(builder, loc, *associate);
    std::pair<mlir::Value, mlir::Value> step = genEnumOrdinalStep(
        builder, loc, ordinal, ordinal.getType(), count, isNext);
    mlir::Value result = step.first;
    mlir::Value atBoundary = step.second;
    auto genBoundaryFatal = [&]() {
      builder.genIfThen(loc, atBoundary)
          .genThen([&]() {
            fir::runtime::genReportFatalUserError(
                builder, loc,
                "NEXT or PREVIOUS of enumeration type at boundary without "
                "STAT=");
          })
          .end();
    };
    std::optional<Fortran::lower::PreparedActualArgument> &stat =
        loweredActuals[1];
    if (!stat) {
      genBoundaryFatal();
    } else {
      auto genStatAssign = [&]() {
        hlfir::Entity statVar = stat->getActual(loc, builder);
        mlir::Type statType = statVar.getFortranElementType();
        mlir::Value statValue = mlir::arith::SelectOp::create(
            builder, loc, atBoundary,
            builder.createIntegerConstant(
                loc, statType, 112 /* FORTRAN_RUNTIME_STAT_ENUM_BOUNDARY */),
            builder.createIntegerConstant(loc, statType, 0));
        hlfir::AssignOp::create(builder, loc, statValue, statVar);
      };
      if (stat->handleDynamicOptional())
        builder.genIfThenElse(loc, stat->getIsPresent())
            .genThen(genStatAssign)
            .genElse(genBoundaryFatal)
            .end();
      else
        genStatAssign();
    }
    auto recTy = mlir::cast<fir::RecordType>(
        hlfir::getFortranElementType(*callContext.resultType));
    hlfir::Entity temp = Fortran::lower::genEnumerationTemp(
        loc, builder, recTy, result, ".tmp.intrinsic_result");
    return hlfir::Entity{hlfir::AsExprOp::create(
        builder, loc, temp, /*mustFree=*/builder.createBool(loc, false))};
  }

  bool argMayBeModifiedByCall(unsigned argIdx) const { return argIdx == 1; }
  bool canLoadActualArgumentBeforeLoop(unsigned) const { return false; }
  // STAT (integer) cannot alias A (enumeration): keep A masked/elemental.
  bool mustEvaluateArrayArgsBeforeCall() const { return false; }

  mlir::Value
  computeDynamicCharacterResultLength(Fortran::lower::PreparedActualArguments &,
                                      CallContext &callContext) {
    fir::emitFatalError(callContext.loc,
                        "NEXT/PREVIOUS cannot have a character result");
  }

  mlir::Value
  getPolymorphicResultMold(Fortran::lower::PreparedActualArguments &,
                           CallContext &callContext) {
    fir::emitFatalError(callContext.loc,
                        "NEXT/PREVIOUS cannot have a polymorphic result");
  }

  bool resultMayRequireFinalization(CallContext &) const { return false; }

private:
  int count;
  bool isNext;
};
} // namespace

static std::optional<mlir::Value>
genIsPresentIfArgMaybeAbsent(mlir::Location loc, hlfir::Entity actual,
                             const Fortran::lower::SomeExpr &expr,
                             CallContext &callContext,
                             bool passAsAllocatableOrPointer) {
  // A value given for the expression, e.g. by an expression override, is
  // present.
  if (!Fortran::evaluate::MayBePassedAsAbsentOptional(expr) ||
      fir::isa_trivial(actual.getType()))
    return std::nullopt;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  if (!passAsAllocatableOrPointer &&
      Fortran::evaluate::IsAllocatableOrPointerObject(expr)) {
    // Passing Allocatable/Pointer to non-pointer/non-allocatable OPTIONAL.
    // Fortran 2018 15.5.2.12 point 1: If unallocated/disassociated, it is
    // as if the argument was absent. The main care here is to not do a
    // copy-in/copy-out because the temp address, even though pointing to a
    // null size storage, would not be a nullptr and therefore the argument
    // would not be considered absent on the callee side. Note: if the
    // allocatable/pointer is also optional, it cannot be absent as per
    // 15.5.2.12 point 7. and 8. We rely on this to un-conditionally read
    // the allocatable/pointer descriptor here.
    mlir::Value addr = genVariableRawAddress(loc, builder, actual);
    return builder.genIsNotNullAddr(loc, addr);
  }
  // TODO: what if passing allocatable target to optional intent(in) pointer?
  // May fall into the category above if the allocatable is not optional.

  // Passing an optional to an optional.
  return fir::IsPresentOp::create(builder, loc, builder.getI1Type(), actual)
      .getResult();
}

/// Is \p expr a designator of a VOLATILE object? Such a designator is lowered
/// to a volatile reference.
static bool isVolatileDesignator(const Fortran::lower::SomeExpr &expr) {
  std::optional<Fortran::evaluate::DataRef> dataRef =
      Fortran::evaluate::ExtractDataRef(expr, /*intoSubstring=*/true,
                                        /*intoComplexPart=*/true);
  if (!dataRef)
    return false;
  // The attribute may be local to the scope that accesses the object.
  const Fortran::semantics::Symbol &symbol = dataRef->GetFirstSymbol();
  if (symbol.attrs().test(Fortran::semantics::Attr::VOLATILE) ||
      symbol.GetUltimate().attrs().test(Fortran::semantics::Attr::VOLATILE))
    return true;
  // Semantic analysis only gives an associate name the attribute if its
  // selector is a whole object that has it. A subobject of a VOLATILE object
  // is volatile too (F2023 8.5.20 p4).
  if (const auto *association =
          symbol.GetUltimate()
              .detailsIf<Fortran::semantics::AssocEntityDetails>())
    if (const auto &selector = association->expr())
      return isVolatileDesignator(*selector);
  return false;
}

/// Build the nested fir.if chain of a conditional argument (F2023 R1526),
/// starting at \p node. A node has a condition, a consequent, and a tail,
/// which is either the next node or the last consequent.
///
/// The chain yields the address of the chosen consequent-arg and not its
/// value: a variable consequent-arg is itself the actual argument (F2023
/// 15.5.2.3 p2), so the dummy argument must be associated with its storage.
/// With \p withPresenceFlag, the chain also yields whether the actual argument
/// is present.
///
/// Generated structure:
///   %cond = <condition>
///   %res:2 = fir.if %cond -> (!fir.ref<T>, i1) {
///     fir.result <consequent-arg address>, <is present>
///   } else {
///     <chain of the next node, or last consequent>
///   }
static std::pair<mlir::Value, mlir::Value> buildConditionalArgIfChain(
    mlir::Location loc, fir::FirOpBuilder &builder, CallContext &callContext,
    mlir::Type resultType, bool withPresenceFlag,
    const Fortran::evaluate::ActualArgument::ConditionalArg &node) {
  using Consequent =
      Fortran::evaluate::ActualArgument::ConditionalArg::Consequent;
  llvm::SmallVector<mlir::Type, 2> ifResultTypes{resultType};
  if (withPresenceFlag)
    ifResultTypes.push_back(builder.getI1Type());

  // Emit a fir.result with the given (address, isPresent) pair.
  auto genResult = [&](std::pair<mlir::Value, mlir::Value> vals) {
    llvm::SmallVector<mlir::Value, 2> results{vals.first};
    if (withPresenceFlag)
      results.push_back(vals.second);
    fir::ResultOp::create(builder, loc, results);
  };

  // Lower a consequent to its (address, isPresent) pair.
  auto lowerConsequent =
      [&](const Consequent &cons) -> std::pair<mlir::Value, mlir::Value> {
    if (!cons) {
      assert(withPresenceFlag && ".NIL. consequent needs a presence flag");
      return {builder.genAbsentOp(loc, resultType),
              builder.createBool(loc, false)};
    }
    // The temporaries of a consequent-arg only exist in this region, so their
    // clean-up must be emitted in this region too.
    Fortran::lower::StatementContext consStmtCtx;
    hlfir::Entity entity = Fortran::lower::convertExprToHLFIR(
        loc, callContext.converter, cons->value(), callContext.symMap,
        consStmtCtx);
    if (entity.isMutableBox()) {
      if (Fortran::evaluate::IsAllocatableOrPointerObject(cons->value()))
        TODO(loc, "conditional argument with a POINTER or ALLOCATABLE "
                  "consequent-arg");
      // Lowering also keeps a descriptor for an object that is neither, such
      // as a Cray pointee or a coarray. Such a consequent-arg denotes the
      // object that the descriptor addresses.
      entity = hlfir::derefPointersAndAllocatables(loc, builder, entity);
    }
    mlir::Value addr;
    mlir::Value isPresent;
    // Pass the storage of the entity only if the consequent-arg denotes it:
    // a designator, which may be a subobject of a named constant, or a
    // reference to a function with a data pointer result. Lowering may also
    // keep the value of another expression in memory, such as an ALLOCATABLE
    // function result, and the clean-up below may release that storage.
    const bool denotesStorage =
        Fortran::evaluate::IsVariable(cons->value()) ||
        Fortran::evaluate::ExtractDataRef(cons->value(),
                                          /*intoSubstring=*/true,
                                          /*intoComplexPart=*/true);
    if (entity.isVariable() && denotesStorage) {
      addr = hlfir::genVariableRawAddress(loc, builder, entity);
      if (withPresenceFlag)
        if (std::optional<mlir::Value> maybePresent =
                genIsPresentIfArgMaybeAbsent(
                    loc, entity, cons->value(), callContext,
                    /*passAsAllocatableOrPointer=*/false))
          isPresent = *maybePresent;
    } else {
      // The value of an expression has no storage that outlives the clean-up
      // below: copy it to a temporary. createTemporary hoists the alloca out
      // of this region, so the address stays valid after it.
      mlir::Type eleType = fir::unwrapRefType(resultType);
      mlir::Value temp = builder.createTemporary(loc, eleType, ".cond.arg.tmp");
      mlir::Value value = hlfir::loadTrivialScalar(loc, builder, entity);
      fir::StoreOp::create(builder, loc,
                           builder.createConvert(loc, eleType, value), temp);
      addr = temp;
    }
    consStmtCtx.finalizeAndReset();
    if (withPresenceFlag && !isPresent)
      isPresent = builder.createBool(loc, true);
    // Among the address types, only fir.ref can be volatile. The address of
    // an object in an EQUIVALENCE, for example, is a fir.ptr.
    if (!mlir::isa<fir::ReferenceType>(addr.getType()))
      addr = builder.createConvert(
          loc, builder.getRefType(fir::unwrapRefType(resultType)), addr);
    // The caller chooses the result type before the consequent-args are
    // lowered. The cast below would drop the volatility of an address whose
    // consequent-arg it took for nonvolatile.
    assert((!fir::isa_volatile_type(addr.getType()) ||
            fir::isa_volatile_type(resultType)) &&
           "result type misses the volatility of a consequent-arg");
    return {builder.createConvertWithVolatileCast(loc, resultType, addr),
            isPresent};
  };

  // The condition has its own statement context: the condition of an inner
  // node is evaluated in the else region of the enclosing fir.if, and the
  // clean-up of its temporaries must be emitted there too.
  mlir::Value condition;
  {
    Fortran::lower::StatementContext condStmtCtx;
    Fortran::lower::SomeExpr condExpr{Fortran::evaluate::AsGenericExpr(
        Fortran::common::Clone(node.condition()))};
    hlfir::EntityWithAttributes condEntity = Fortran::lower::convertExprToHLFIR(
        loc, callContext.converter, condExpr, callContext.symMap, condStmtCtx);
    mlir::Value loaded = hlfir::loadTrivialScalar(loc, builder, condEntity);
    condition = builder.createConvert(loc, builder.getI1Type(), loaded);
  }

  auto ifOp = builder.genIfOp(loc, ifResultTypes, condition,
                              /*withElseRegion=*/true);
  ifOp.genThen([&]() { genResult(lowerConsequent(node.consequent())); });
  ifOp.genElse([&]() {
    node.VisitTail(
        [&](const Fortran::evaluate::ActualArgument::ConditionalArg &inner) {
          genResult(buildConditionalArgIfChain(
              loc, builder, callContext, resultType, withPresenceFlag, inner));
        },
        [&](const Consequent &terminalCons) {
          genResult(lowerConsequent(terminalCons));
        });
  });
  auto results = ifOp.getResults();
  return {results[0], withPresenceFlag ? results[1] : mlir::Value{}};
}

/// Lower a conditional argument (F2023 R1526) to a fir.if chain that evaluates
/// the conditions in order (F2023 15.5.2.3 p1) and yields the address of the
/// chosen consequent-arg.
///
/// \p handleDynamicOptional tells whether the dummy argument can be absent at
/// run time. If it can, a consequent-arg that may be absent, such as an
/// OPTIONAL dummy argument of the caller (F2023 15.5.2.13 p4), is tested for
/// presence like any other actual argument. The returned argument has an
/// isPresent value if the chosen consequent can be .NIL. or such a
/// consequent-arg.
static Fortran::lower::PreparedActualArgument lowerConditionalArg(
    mlir::Location loc,
    const Fortran::evaluate::ActualArgument::ConditionalArg &condArg,
    CallContext &callContext, bool handleDynamicOptional) {
  using Consequent =
      Fortran::evaluate::ActualArgument::ConditionalArg::Consequent;
  fir::FirOpBuilder &builder = callContext.getBuilder();

  // F2023 C1538 and C1539: the consequent-args have the same declared type,
  // kind type parameters, and rank, so the first one gives the type of the
  // conditional argument.
  const Fortran::lower::SomeExpr *firstExpr = condArg.FirstNonNilConsequent();
  assert(firstExpr && "conditional argument without a consequent-arg");
  mlir::Type eleType = Fortran::lower::translateSomeExprToFIRType(
      callContext.converter, *firstExpr);
  // Only scalars of numeric or logical type are supported so far. Their
  // address is all that argument association needs, and the temporary that
  // holds the value of an expression of such a type needs no clean-up.
  if (!fir::isa_trivial(eleType))
    TODO(loc, "conditional argument that is not a scalar of numeric or "
              "logical type");

  // .NIL. requires an OPTIONAL dummy argument (F2023 C1540), which is
  // prepared according to the presence flag.
  bool withPresenceFlag = condArg.HasNilConsequent();
  // A VOLATILE consequent-arg makes the address volatile, so that an access
  // in the caller, such as the copy for a VALUE dummy argument, is volatile.
  bool isVolatile = false;
  condArg.ForEachConsequent([&](const Consequent &cons) {
    if (!cons)
      return;
    // A coarray without cosubscripts denotes the object on the executing
    // image, like any other variable (F2023 5.4.7 p7). A coindexed object is
    // on another image.
    if (Fortran::evaluate::ExtractCoarrayRef(cons->value()))
      TODO(loc, "conditional argument with a coindexed consequent-arg");
    withPresenceFlag |=
        handleDynamicOptional &&
        Fortran::evaluate::MayBePassedAsAbsentOptional(cons->value());
    isVolatile |= isVolatileDesignator(cons->value());
  });

  auto [addr, isPresent] = buildConditionalArgIfChain(
      loc, builder, callContext, fir::ReferenceType::get(eleType, isVolatile),
      withPresenceFlag, condArg);

  // Declare the chosen storage, so that later passes read its properties from
  // the declaration instead of guessing them from the fir.if that yields its
  // address. It can only be absent if the chain has a presence flag. The type
  // of the address already tells whether it is volatile.
  fir::FortranVariableFlagsAttr attrs;
  if (withPresenceFlag)
    attrs = fir::FortranVariableFlagsAttr::get(
        builder.getContext(), fir::FortranVariableFlagsEnum::optional);
  fir::FortranVariableOpInterface chosen = hlfir::genDeclare(
      loc, builder, fir::ExtendedValue{addr}, ".cond.arg", attrs);

  return Fortran::lower::PreparedActualArgument{
      hlfir::Entity{chosen},
      isPresent ? std::optional<mlir::Value>{isPresent} : std::nullopt};
}

/// Is a consequent-arg of \p condArg a coarray?
static bool hasCoarrayConsequent(
    const Fortran::evaluate::ActualArgument::ConditionalArg &condArg) {
  bool found = false;
  condArg.ForEachConsequent([&](const auto &cons) {
    found |= cons && Fortran::evaluate::IsCoarray(cons->value());
  });
  return found;
}

// Lower NEXT/PREVIOUS of an enumeration type (F2023 16.9.151 and 16.9.164).
static std::optional<hlfir::EntityWithAttributes> genEnumerationNextOrPrevious(
    const Fortran::evaluate::SpecificIntrinsic &intrinsic,
    CallContext &callContext) {
  mlir::Location loc = callContext.loc;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  const auto &args = callContext.procRef.arguments();
  if (args.size() > 1 && args[1]) {
    // FORALL scheduling ignores the STAT= write (see issue for #229873).
    mlir::Operation *parent = builder.getInsertionBlock()->getParentOp();
    if (mlir::isa<hlfir::ForallOp>(parent) ||
        parent->getParentOfType<hlfir::ForallOp>())
      TODO(loc, "NEXT/PREVIOUS with STAT= inside FORALL");
  }
  // A is of enumeration type, which conditional arguments don't support yet.
  if (!args.empty() && args[0] && args[0]->isConditionalArg())
    TODO(loc, "conditional argument of enumeration type");
  const Fortran::lower::SomeExpr *argExpr =
      !args.empty() && args[0] ? args[0]->UnwrapExpr() : nullptr;
  assert(argExpr && "NEXT/PREVIOUS requires argument A");
  Fortran::lower::PreparedActualArguments loweredActuals;
  if (Fortran::evaluate::ExtractDataRef(*argExpr) &&
      Fortran::evaluate::HasVectorSubscript(*argExpr)) {
    // Address each element: a gathered record value cannot be associated once
    // WHERE inlines it.
    loweredActuals.emplace_back(Fortran::lower::PreparedActualArgument{
        Fortran::lower::convertVectorSubscriptedExprToElementalAddr(
            loc, callContext.converter, *argExpr, callContext.symMap,
            callContext.stmtCtx)});
  } else {
    hlfir::Entity arg = Fortran::lower::convertExprToHLFIR(
        loc, callContext.converter, *argExpr, callContext.symMap,
        callContext.stmtCtx);
    if (arg.isScalar() && !arg.isVariable()) {
      hlfir::AssociateOp associate = hlfir::genAssociateExpr(
          loc, builder, arg, arg.getType(), ".enum.arg");
      arg = hlfir::Entity{associate.getBase()};
      fir::FirOpBuilder *bldr = &builder;
      callContext.stmtCtx.attachCleanup(
          [=]() { hlfir::EndAssociateOp::create(*bldr, loc, associate); });
    }
    loweredActuals.emplace_back(Fortran::lower::PreparedActualArgument{
        arg, /*isPresent=*/std::nullopt});
  }
  const Fortran::evaluate::ActualArgument *statArg =
      args.size() > 1 && args[1] ? &*args[1] : nullptr;
  const Fortran::lower::SomeExpr *statExpr =
      statArg ? statArg->UnwrapExpr() : nullptr;
  if (const auto *condArg = statArg ? statArg->GetConditionalArg() : nullptr) {
    loweredActuals.emplace_back(lowerConditionalArg(
        loc, *condArg, callContext, /*handleDynamicOptional=*/true));
  } else if (!statExpr) {
    loweredActuals.emplace_back(std::nullopt);
  } else if (Fortran::evaluate::HasVectorSubscript(*statExpr)) {
    // Elemental INTENT(OUT): write through each element address (F2023
    // 15.5.2.4 p21 applies only to nonelemental procedures).
    loweredActuals.emplace_back(Fortran::lower::PreparedActualArgument{
        Fortran::lower::convertVectorSubscriptedExprToElementalAddr(
            loc, callContext.converter, *statExpr, callContext.symMap,
            callContext.stmtCtx)});
  } else {
    hlfir::Entity stat = Fortran::lower::convertExprToHLFIR(
        loc, callContext.converter, *statExpr, callContext.symMap,
        callContext.stmtCtx);
    std::optional<mlir::Value> isPresent =
        genIsPresentIfArgMaybeAbsent(loc, stat, *statExpr, callContext,
                                     /*passAsAllocatableOrPointer=*/false);
    loweredActuals.emplace_back(
        Fortran::lower::PreparedActualArgument{stat, isPresent});
  }
  const Fortran::semantics::DerivedTypeSpec *spec =
      Fortran::evaluate::GetDerivedTypeSpec(
          callContext.procRef.proc().GetType());
  assert(spec && "NEXT/PREVIOUS result must be an enumeration type");
  int count = spec->typeSymbol()
                  .GetUltimate()
                  .get<Fortran::semantics::DerivedTypeDetails>()
                  .enumeratorCount();
  EnumerationStepCallBuilder stepBuilder{count, intrinsic.name == "next"};
  if (callContext.isElementalProcWithArrayArgs())
    return stepBuilder.genElementalCall(loweredActuals, /*isImpure=*/false,
                                        callContext);
  for (auto &actual : loweredActuals)
    if (actual)
      actual->derefPointersAndAllocatables(loc, builder);
  hlfir::EntityWithAttributes result{
      *stepBuilder.genElementalKernel(loweredActuals, callContext)};
  fir::FirOpBuilder *bldr = &builder;
  callContext.stmtCtx.attachCleanup(
      [=]() { hlfir::DestroyOp::create(*bldr, loc, result); });
  return result;
}

// Lower a reference to an elemental intrinsic procedure with array arguments
// and custom optional handling
static std::optional<hlfir::EntityWithAttributes>
genCustomElementalIntrinsicRef(
    const Fortran::evaluate::SpecificIntrinsic *intrinsic,
    CallContext &callContext) {
  assert(callContext.isElementalProcWithArrayArgs() &&
         "Use genCustomIntrinsicRef for scalar calls");
  mlir::Location loc = callContext.loc;
  auto &converter = callContext.converter;
  Fortran::lower::PreparedActualArguments operands;
  assert(intrinsic && Fortran::lower::intrinsicRequiresCustomOptionalHandling(
                          callContext.procRef, *intrinsic, converter));

  // callback for optional arguments
  auto prepareOptionalArg = [&](const Fortran::lower::SomeExpr &expr) {
    hlfir::EntityWithAttributes actual = Fortran::lower::convertExprToHLFIR(
        loc, converter, expr, callContext.symMap, callContext.stmtCtx);
    std::optional<mlir::Value> isPresent =
        genIsPresentIfArgMaybeAbsent(loc, actual, expr, callContext,
                                     /*passAsAllocatableOrPointer=*/false);
    operands.emplace_back(
        Fortran::lower::PreparedActualArgument{actual, isPresent});
  };

  // callback for non-optional arguments
  auto prepareOtherArg = [&](const Fortran::lower::SomeExpr &expr,
                             fir::LowerIntrinsicArgAs lowerAs) {
    hlfir::EntityWithAttributes actual = Fortran::lower::convertExprToHLFIR(
        loc, converter, expr, callContext.symMap, callContext.stmtCtx);
    operands.emplace_back(Fortran::lower::PreparedActualArgument{
        actual, /*isPresent=*/std::nullopt});
  };

  Fortran::lower::prepareCustomIntrinsicArgument(
      callContext.procRef, *intrinsic, callContext.resultType,
      prepareOptionalArg, prepareOtherArg, converter);

  std::optional<fir::IntrinsicHandlerEntry> intrinsicEntry =
      fir::lookupIntrinsicHandler(callContext.getBuilder(),
                                  callContext.getProcedureName(),
                                  callContext.resultType);
  assert(intrinsicEntry.has_value() &&
         "intrinsic with custom handling for OPTIONAL arguments must have "
         "lowering entries");
  // All of the custom intrinsic elementals with custom handling are pure
  // functions
  return ElementalIntrinsicCallBuilder{intrinsic, *intrinsicEntry,
                                       /*isFunction=*/true}
      .genElementalCall(operands, /*isImpure=*/false, callContext);
}

// Lower a reference to an intrinsic procedure with custom optional handling
static std::optional<hlfir::EntityWithAttributes>
genCustomIntrinsicRef(const Fortran::evaluate::SpecificIntrinsic *intrinsic,
                      CallContext &callContext) {
  assert(!callContext.isElementalProcWithArrayArgs() &&
         "Needs to be run through ElementalIntrinsicCallBuilder first");
  mlir::Location loc = callContext.loc;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  auto &converter = callContext.converter;
  auto &stmtCtx = callContext.stmtCtx;
  assert(intrinsic && Fortran::lower::intrinsicRequiresCustomOptionalHandling(
                          callContext.procRef, *intrinsic, converter));
  Fortran::lower::PreparedActualArguments loweredActuals;

  // callback for optional arguments
  auto prepareOptionalArg = [&](const Fortran::lower::SomeExpr &expr) {
    hlfir::EntityWithAttributes actual = Fortran::lower::convertExprToHLFIR(
        loc, converter, expr, callContext.symMap, callContext.stmtCtx);
    std::optional<mlir::Value> isPresent =
        genIsPresentIfArgMaybeAbsent(loc, actual, expr, callContext,
                                     /*passAsAllocatableOrPointer*/ false);
    loweredActuals.emplace_back(
        Fortran::lower::PreparedActualArgument{actual, isPresent});
  };

  // callback for non-optional arguments
  auto prepareOtherArg = [&](const Fortran::lower::SomeExpr &expr,
                             fir::LowerIntrinsicArgAs lowerAs) {
    auto getActualFortranElementType = [&]() -> mlir::Type {
      return hlfir::getFortranElementType(converter.genType(expr));
    };
    unsigned corank = getCorank(expr);
    hlfir::EntityWithAttributes actual = Fortran::lower::convertExprToHLFIR(
        loc, converter, expr, callContext.symMap, callContext.stmtCtx);
    std::optional<fir::ExtendedValue> exv;
    switch (lowerAs) {
    case fir::LowerIntrinsicArgAs::Value:
      exv = Fortran::lower::convertToValue(loc, converter, actual, stmtCtx);
      break;
    case fir::LowerIntrinsicArgAs::Addr:
      exv = Fortran::lower::convertToAddress(loc, converter, actual, stmtCtx,
                                             getActualFortranElementType());
      break;
    case fir::LowerIntrinsicArgAs::Box:
      exv = Fortran::lower::convertToBox(loc, converter, actual, stmtCtx,
                                         getActualFortranElementType(), corank);
      break;
    case fir::LowerIntrinsicArgAs::Inquired:
      exv = Fortran::lower::translateToExtendedValue(loc, builder, actual,
                                                     stmtCtx);
      break;
    }
    if (!exv)
      llvm_unreachable("bad switch");
    actual = extendedValueToHlfirEntity(loc, builder, exv.value(),
                                        "tmp.custom_intrinsic_arg");
    loweredActuals.emplace_back(Fortran::lower::PreparedActualArgument{
        actual, /*isPresent=*/std::nullopt});
  };

  Fortran::lower::prepareCustomIntrinsicArgument(
      callContext.procRef, *intrinsic, callContext.resultType,
      prepareOptionalArg, prepareOtherArg, converter);

  return genCustomIntrinsicRefCore(loweredActuals, intrinsic, callContext);
}

/// Lower an intrinsic procedure reference.
/// \p intrinsic is null if this is an intrinsic module procedure that must be
/// lowered as if it were an intrinsic module procedure (like C_LOC which is a
/// procedure from intrinsic module iso_c_binding). Otherwise, \p intrinsic
/// must not be null.

static std::optional<hlfir::EntityWithAttributes>
genIntrinsicRef(const Fortran::evaluate::SpecificIntrinsic *intrinsic,
                const fir::IntrinsicHandlerEntry &intrinsicEntry,
                CallContext &callContext) {
  mlir::Location loc = callContext.loc;
  Fortran::lower::PreparedActualArguments loweredActuals;
  const fir::IntrinsicArgumentLoweringRules *argLowering =
      intrinsicEntry.getArgumentLoweringRules();
  // arguments of bitwise comparison functions may not have nsw flag
  // even if -fno-wrapv is enabled
  auto isBitwiseComparison = [](const std::string intrinsicName) -> bool {
    if (intrinsicName == "bge" || intrinsicName == "bgt" ||
        intrinsicName == "ble" || intrinsicName == "blt")
      return true;
    return false;
  };
  for (const auto &arg : llvm::enumerate(callContext.procRef.arguments())) {

    if (!arg.value()) {
      // Absent optional.
      loweredActuals.push_back(std::nullopt);
      continue;
    }
    if (const auto *condArg = arg.value()->GetConditionalArg()) {
      // Without lowering rules, an argument is lowered by value.
      const fir::ArgLoweringRule argRules =
          argLowering ? fir::lowerIntrinsicArgumentAs(*argLowering, arg.index())
                      : fir::ArgLoweringRule{fir::LowerIntrinsicArgAs::Value,
                                             /*handleDynamicOptional=*/false};
      // The descriptor of an argument gets its corank from the argument's
      // expression (see genIntrinsicRefCore), which a conditional argument
      // doesn't have.
      if (argRules.lowerAs == fir::LowerIntrinsicArgAs::Box &&
          hasCoarrayConsequent(*condArg))
        TODO(loc, "conditional argument with a coarray consequent-arg as an "
                  "argument of an intrinsic that requires a descriptor");
      // As for an expression, a consequent-arg may only be absent at run time
      // where the intrinsic argument is lowered as dynamically optional, and
      // the argument of a bitwise comparison gets no nsw flag.
      mlir::arith::IntegerOverflowFlags iofBackup{};
      if (isBitwiseComparison(callContext.getProcedureName())) {
        iofBackup = callContext.getBuilder().getIntegerOverflowFlags();
        callContext.getBuilder().setIntegerOverflowFlags(
            mlir::arith::IntegerOverflowFlags::none);
      }
      loweredActuals.push_back(lowerConditionalArg(
          loc, *condArg, callContext, argRules.handleDynamicOptional));
      if (isBitwiseComparison(callContext.getProcedureName()))
        callContext.getBuilder().setIntegerOverflowFlags(iofBackup);
      continue;
    }
    auto *expr =
        Fortran::evaluate::UnwrapExpr<Fortran::lower::SomeExpr>(arg.value());
    if (!expr) {
      // TYPE(*) dummy. They are only allowed as argument of a few intrinsics
      // that do not take optional arguments: see Fortran 2018 standard C710.
      const Fortran::evaluate::Symbol *assumedTypeSym =
          arg.value()->GetAssumedTypeDummy();
      if (!assumedTypeSym)
        fir::emitFatalError(loc,
                            "expected assumed-type symbol as actual argument");
      std::optional<fir::FortranVariableOpInterface> var =
          callContext.symMap.lookupVariableDefinition(*assumedTypeSym);
      if (!var)
        fir::emitFatalError(loc, "assumed-type symbol was not lowered");
      assert(
          (!argLowering ||
           !fir::lowerIntrinsicArgumentAs(*argLowering, arg.index())
                .handleDynamicOptional) &&
          "TYPE(*) are not expected to appear as optional intrinsic arguments");
      loweredActuals.push_back(Fortran::lower::PreparedActualArgument{
          hlfir::Entity{*var}, /*isPresent=*/std::nullopt});
      continue;
    }
    mlir::arith::IntegerOverflowFlags iofBackup{};
    if (isBitwiseComparison(callContext.getProcedureName())) {
      iofBackup = callContext.getBuilder().getIntegerOverflowFlags();
      callContext.getBuilder().setIntegerOverflowFlags(
          mlir::arith::IntegerOverflowFlags::none);
    }
    auto loweredActual = Fortran::lower::convertExprToHLFIR(
        loc, callContext.converter, *expr, callContext.symMap,
        callContext.stmtCtx);
    if (isBitwiseComparison(callContext.getProcedureName()))
      callContext.getBuilder().setIntegerOverflowFlags(iofBackup);

    std::optional<mlir::Value> isPresent;
    if (argLowering) {
      fir::ArgLoweringRule argRules =
          fir::lowerIntrinsicArgumentAs(*argLowering, arg.index());
      if (argRules.handleDynamicOptional)
        isPresent =
            genIsPresentIfArgMaybeAbsent(loc, loweredActual, *expr, callContext,
                                         /*passAsAllocatableOrPointer=*/false);
    }
    loweredActuals.push_back(
        Fortran::lower::PreparedActualArgument{loweredActual, isPresent});
  }

  if (callContext.isElementalProcWithArrayArgs()) {
    // All intrinsic elemental functions are pure.
    const bool isFunction = callContext.resultType.has_value();
    return ElementalIntrinsicCallBuilder{intrinsic, intrinsicEntry, isFunction}
        .genElementalCall(loweredActuals, /*isImpure=*/!isFunction,
                          callContext);
  }
  std::optional<hlfir::EntityWithAttributes> result = genHLFIRIntrinsicRefCore(
      loweredActuals, intrinsic, intrinsicEntry, callContext);
  if (result && mlir::isa<hlfir::ExprType>(result->getType())) {
    fir::FirOpBuilder *bldr = &callContext.getBuilder();
    callContext.stmtCtx.attachCleanup(
        [=]() { hlfir::DestroyOp::create(*bldr, loc, *result); });
  }
  return result;
}

/// Does \p procRef have a conditional argument (F2023 R1526)?
static bool hasConditionalArg(const Fortran::evaluate::ProcedureRef &procRef) {
  return llvm::any_of(procRef.arguments(), [](const auto &arg) {
    return arg && arg->isConditionalArg();
  });
}

/// Stop on a reference to an intrinsic procedure whose conditional argument
/// (F2023 R1526) lowering can't handle yet.
static void checkConditionalArgsOfIntrinsic(
    mlir::Location loc, llvm::StringRef name,
    const Fortran::evaluate::ProcedureRef &procRef) {
  if (!hasConditionalArg(procRef))
    return;
  using Fortran::common::TypeCategory;
  using Fortran::evaluate::DynamicType;
  const Fortran::evaluate::ActualArguments &args = procRef.arguments();
  auto isConditional = [&](std::size_t index) {
    return index < args.size() && args[index] &&
           args[index]->isConditionalArg();
  };

  // With DIM=, the result has one dimension less than ARRAY. Without it, the
  // result is a vector with one element for each dimension of ARRAY. Shape
  // analysis takes a conditional DIM= for an absent one, so the shape that it
  // gives for an array result is wrong. The result is a scalar if ARRAY has
  // rank one.
  // TODO: remove when evaluate::GetShape() handles a conditional DIM=.
  if ((name == "maxloc" || name == "minloc" || name == "findloc") &&
      isConditional(name == "findloc" ? 2 : 1) && args[0] &&
      args[0]->Rank() > 1)
    TODO(loc, "conditional argument as DIM= of MAXLOC, MINLOC or FINDLOC");

  // Semantic analysis doesn't fold a reference that has a conditional
  // argument. Folding also gives a BOZ literal constant the type that its
  // dummy argument needs, and it converts the arguments of the functions
  // below to the types that their lowering relies on. So such a reference
  // can only be lowered if no argument needs a conversion.
  // TODO: convert the arguments in lowering.
  auto isBOZ = [](const std::optional<Fortran::evaluate::ActualArgument> &arg) {
    const Fortran::lower::SomeExpr *expr = arg ? arg->UnwrapExpr() : nullptr;
    return expr &&
           std::holds_alternative<Fortran::evaluate::BOZLiteralConstant>(
               expr->u);
  };
  // Does an argument have a type that \p isExpected rejects?
  auto hasArgToConvert =
      [&](llvm::function_ref<bool(const DynamicType &)> isExpected) {
        return llvm::any_of(args, [&](const auto &arg) {
          const std::optional<DynamicType> type =
              arg ? arg->GetType() : std::nullopt;
          return type && !isExpected(*type);
        });
      };
  const std::optional<DynamicType> resultType = procRef.proc().GetType();
  bool needsConversion = llvm::any_of(args, isBOZ);
  if (name == "cmplx") {
    // CMPLX of a COMPLEX becomes a conversion.
    needsConversion |= hasArgToConvert([](const DynamicType &type) {
      return type.category() != TypeCategory::Complex;
    });
  } else if (name == "bessel_jn" || name == "bessel_yn") {
    // The orders become INTEGER(4), which the runtime functions take.
    const DynamicType int4{TypeCategory::Integer, 4};
    needsConversion |= hasArgToConvert([&](const DynamicType &type) {
      return type.category() != TypeCategory::Integer ||
             int4.IsTkCompatibleWith(type);
    });
  } else if (name == "dim" || name == "iand" || name == "ieor" ||
             name == "ior" || name == "max" || name == "min" || name == "mod" ||
             name == "modulo" ||
             (name == "sign" && resultType &&
              resultType->category() == TypeCategory::Integer)) {
    // The arguments get the type and kind of the result. Their kinds may
    // differ as an extension and, for B of SIGN, by the standard. SIGN of a
    // REAL isn't in this list: its lowering converts the arguments.
    needsConversion |= hasArgToConvert([&](const DynamicType &type) {
      return resultType && resultType->IsTkCompatibleWith(type);
    });
  }
  if (needsConversion)
    TODO(loc, "conditional argument of intrinsic " + llvm::Twine(name.upper()) +
                  " when an argument requires a type conversion");
}

static std::optional<hlfir::EntityWithAttributes>
genIntrinsicRef(const Fortran::evaluate::SpecificIntrinsic *intrinsic,
                CallContext &callContext) {
  mlir::Location loc = callContext.loc;
  auto &converter = callContext.converter;
  if (intrinsic && (intrinsic->name == "next" || intrinsic->name == "previous"))
    return genEnumerationNextOrPrevious(*intrinsic, callContext);
  if (intrinsic)
    checkConditionalArgsOfIntrinsic(loc, intrinsic->name, callContext.procRef);
  if (intrinsic && Fortran::lower::intrinsicRequiresCustomOptionalHandling(
                       callContext.procRef, *intrinsic, converter)) {
    if (callContext.isElementalProcWithArrayArgs())
      return genCustomElementalIntrinsicRef(intrinsic, callContext);
    return genCustomIntrinsicRef(intrinsic, callContext);
  }
  std::optional<fir::IntrinsicHandlerEntry> intrinsicEntry =
      fir::lookupIntrinsicHandler(callContext.getBuilder(),
                                  callContext.getProcedureName(),
                                  callContext.resultType);
  if (!intrinsicEntry) {
    // Semantic analysis rewrites a reference to a function such as INT or
    // AMAX1 into a conversion or into a reference to another function, so
    // lowering has no handler for it. It leaves a reference that has a
    // conditional argument (F2023 R1526) as it is.
    // TODO: lower such a reference.
    if (callContext.resultType && hasConditionalArg(callContext.procRef))
      TODO(loc,
           "conditional argument of intrinsic " +
               llvm::Twine(
                   llvm::StringRef(callContext.getProcedureName()).upper()));
    fir::crashOnMissingIntrinsic(loc, callContext.getProcedureName());
  }
  return genIntrinsicRef(intrinsic, *intrinsicEntry, callContext);
}

static bool isCUDADeviceDummy(
    const Fortran::evaluate::characteristics::DummyArgument *dummy) {
  if (!dummy)
    return false;
  return Fortran::common::visit(
      Fortran::common::visitors{
          [](const Fortran::evaluate::characteristics::DummyDataObject
                 &object) {
            return object.cudaDataAttr == Fortran::common::CUDADataAttr::Device;
          },
          [](const auto &) { return false; },
      },
      dummy->u);
}

/// Make the objects of \p expr that are mapped by an enclosing structured
/// OpenACC data construct denote their device copy in the current symbol map
/// scope. Returns true if any such binding was found, in which case \p expr
/// must be lowered while that scope is alive.
static bool mapOpenACCDeviceBindings(const Fortran::lower::SomeExpr &expr,
                                     Fortran::lower::SymMap &symMap) {
  bool found = false;
  for (const Fortran::semantics::Symbol &symbol :
       Fortran::evaluate::GetSymbolVector(expr))
    found |= symMap.copyDeviceBindingToCurrentScope(symbol);
  return found;
}

/// Does a variable consequent-arg of \p condArg denote an object that is
/// mapped by an enclosing structured OpenACC data construct?
static bool hasOpenACCDeviceBinding(
    const Fortran::evaluate::ActualArgument::ConditionalArg &condArg,
    Fortran::lower::SymMap &symMap) {
  bool found = false;
  condArg.ForEachConsequent([&](const auto &cons) {
    if (cons && Fortran::evaluate::IsVariable(cons->value()))
      for (const Fortran::semantics::Symbol &symbol :
           Fortran::evaluate::GetSymbolVector(cons->value()))
        found |= static_cast<bool>(symMap.lookupDeviceSymbol(symbol));
  });
  return found;
}

/// Is this a reference, in a CUDA Fortran or OpenACC compilation, to an
/// external procedure that is only declared by an interface body or an
/// EXTERNAL statement, and not defined in this compilation unit?
static bool isDeclaredOnlyExternalCall(CallContext &callContext) {
  const Fortran::semantics::Symbol *symbol =
      callContext.procRef.proc().GetSymbol();
  if (!symbol)
    return false;
  const auto &features =
      callContext.converter.getFoldingContext().languageFeatures();
  if (!features.IsEnabled(Fortran::common::LanguageFeature::CUDA) &&
      !features.IsEnabled(Fortran::common::LanguageFeature::OpenACC))
    return false;
  const Fortran::semantics::Symbol &ultimate = symbol->GetUltimate();
  if (Fortran::semantics::IsDummy(ultimate) ||
      Fortran::semantics::IsPointer(ultimate) || ultimate.GetBindName())
    return false;
  if (const auto *subp =
          ultimate.detailsIf<Fortran::semantics::SubprogramDetails>()) {
    if (!subp->isInterface())
      return false;
  } else if (!Fortran::semantics::IsExternal(ultimate)) {
    return false;
  }
  if (const Fortran::semantics::Symbol *global =
          Fortran::semantics::FindGlobal(ultimate))
    if (const auto *details =
            global->detailsIf<Fortran::semantics::SubprogramDetails>())
      return details->isInterface();
  return true;
}

/// Main entry point to lower procedure references, regardless of what they are.
static std::optional<hlfir::EntityWithAttributes>
genProcedureRef(CallContext &callContext) {
  mlir::Location loc = callContext.loc;
  fir::FirOpBuilder &builder = callContext.getBuilder();
  if (auto *intrinsic = callContext.procRef.proc().GetSpecificIntrinsic())
    return genIntrinsicRef(intrinsic, callContext);
  // Intercept module procedure references that have lowering handlers defined
  // for their name. Otherwise, lower them as user procedure calls and expect
  // the implementation to be part of runtime libraries with the proper name
  // mangling.
  if (Fortran::lower::isIntrinsicModuleProcRef(callContext.procRef)) {
    const bool isBindcCall = callContext.isBindcCall();
    if (std::optional<fir::IntrinsicHandlerEntry> intrinsicEntry =
            fir::lookupIntrinsicHandler(builder, callContext.getProcedureName(),
                                        callContext.resultType, isBindcCall))
      return genIntrinsicRef(nullptr, *intrinsicEntry, callContext);
  }

  const auto &features =
      callContext.converter.getFoldingContext().languageFeatures();
  if (features.IsEnabled(Fortran::common::LanguageFeature::CUDA) ||
      features.IsEnabled(Fortran::common::LanguageFeature::OpenACC)) {
    // Only on_device() is recognized this way: other handler names, such as
    // clock, are common names for user procedures defined in other files.
    if (callContext.getProcedureName() == "on_device" &&
        isDeclaredOnlyExternalCall(callContext))
      if (const fir::IntrinsicHandler *handler =
              fir::findCUDAIntrinsicHandler(callContext.getProcedureName()))
        return genIntrinsicRef(nullptr, fir::IntrinsicHandlerEntry{handler},
                               callContext);
  }

  if (callContext.isStatementFunctionCall())
    return genStmtFunctionRef(loc, callContext.converter, callContext.symMap,
                              callContext.stmtCtx, callContext.procRef);

  Fortran::lower::CallerInterface caller(callContext.procRef,
                                         callContext.converter);
  mlir::FunctionType callSiteType = caller.genFunctionType();
  const bool isElemental = callContext.isElementalProcWithArrayArgs();
  // A kernel launch already maps its arguments onto the device through the
  // CUDA Fortran launch lowering. Substituting an OpenACC device binding here
  // would pass an address the launch does not expect.
  const bool isKernelLaunch = !callContext.procRef.chevrons().empty();
  Fortran::lower::PreparedActualArguments loweredActuals;
  // Lower the actual arguments
  for (const Fortran::lower::CallInterface<
           Fortran::lower::CallerInterface>::PassedEntity &arg :
       caller.getPassedArguments())
    if (const auto *actual = arg.entity) {
      if (const auto *condArg = actual->GetConditionalArg()) {
        // Inside an OpenACC data construct, a variable that is associated
        // with a CUDA DEVICE dummy argument denotes its device copy (see
        // below). A consequent-arg doesn't yet.
        if (!isKernelLaunch && isCUDADeviceDummy(arg.characteristics) &&
            !Fortran::lower::isInsideOpenACCComputeConstruct(builder) &&
            hasOpenACCDeviceBinding(*condArg, callContext.symMap))
          TODO(loc, "conditional argument associated with a CUDA DEVICE "
                    "dummy argument inside an OpenACC data construct");
        loweredActuals.push_back(
            lowerConditionalArg(loc, *condArg, callContext,
                                /*handleDynamicOptional=*/arg.isOptional()));
        continue;
      }
      const auto *expr = actual->UnwrapExpr();
      if (!expr) {
        // TYPE(*) actual argument.
        const Fortran::evaluate::Symbol *assumedTypeSym =
            actual->GetAssumedTypeDummy();
        if (!assumedTypeSym)
          fir::emitFatalError(
              loc, "expected assumed-type symbol as actual argument");
        std::optional<fir::FortranVariableOpInterface> var =
            callContext.symMap.lookupVariableDefinition(*assumedTypeSym);
        if (!var)
          fir::emitFatalError(loc, "assumed-type symbol was not lowered");
        hlfir::Entity actual{*var};
        std::optional<mlir::Value> isPresent;
        if (arg.isOptional()) {
          // Passing an optional TYPE(*) to an optional TYPE(*). Note that
          // TYPE(*) cannot be ALLOCATABLE/POINTER (C709) so there is no
          // need to cover the case of passing an ALLOCATABLE/POINTER to an
          // OPTIONAL.
          isPresent = fir::IsPresentOp::create(builder, loc,
                                               builder.getI1Type(), actual)
                          .getResult();
        }
        loweredActuals.push_back(Fortran::lower::PreparedActualArgument{
            hlfir::Entity{*var}, isPresent});
        continue;
      }

      if (Fortran::evaluate::UnwrapExpr<Fortran::evaluate::NullPointer>(
              *expr)) {
        if ((arg.passBy !=
             Fortran::lower::CallerInterface::PassEntityBy::MutableBox) &&
            (arg.passBy !=
             Fortran::lower::CallerInterface::PassEntityBy::BoxProcRef)) {
          assert(
              arg.isOptional() &&
              "NULL must be passed only to pointer, allocatable, or OPTIONAL");
          // Trying to lower NULL() outside of any context would lead to
          // trouble. NULL() here is equivalent to not providing the
          // actual argument.
          loweredActuals.emplace_back(std::nullopt);
          continue;
        }
      }

      if (isElemental && !arg.hasValueAttribute() &&
          Fortran::evaluate::IsVariable(*expr) &&
          Fortran::evaluate::HasVectorSubscript(*expr)) {
        // Vector subscripted arguments are copied in calls, except in elemental
        // calls without VALUE attribute where Fortran 2018 15.5.2.4 point 21
        // does not apply and the address of each element must be passed.
        hlfir::ElementalAddrOp elementalAddr =
            Fortran::lower::convertVectorSubscriptedExprToElementalAddr(
                loc, callContext.converter, *expr, callContext.symMap,
                callContext.stmtCtx);
        loweredActuals.emplace_back(
            Fortran::lower::PreparedActualArgument{elementalAddr});
        continue;
      }

      // An object mapped by an enclosing structured OpenACC data construct is
      // associated with a CUDA DEVICE dummy through its device copy. The
      // binding must be in place for this lowering, which is the only one of
      // the actual argument: lowering it again would duplicate any side
      // effect of its subscripts.
      // Inside OpenACC compute constructs, keep the ordinary binding so that
      // calls use the same mapping as other references, including any mapping
      // or privatization on the compute construct itself. The OpenACC data
      // legalization handles references to enclosing data constructs.
      std::optional<Fortran::lower::SymMapScope> deviceScope;
      if (!isKernelLaunch && isCUDADeviceDummy(arg.characteristics) &&
          !Fortran::lower::isInsideOpenACCComputeConstruct(builder) &&
          Fortran::evaluate::IsVariable(*expr)) {
        deviceScope.emplace(callContext.symMap);
        if (!mapOpenACCDeviceBindings(*expr, callContext.symMap))
          deviceScope.reset();
      }

      auto loweredActual = Fortran::lower::convertExprToHLFIR(
          loc, callContext.converter, *expr, callContext.symMap,
          callContext.stmtCtx);
      deviceScope.reset();

      std::optional<mlir::Value> isPresent;
      if (arg.isOptional())
        isPresent = genIsPresentIfArgMaybeAbsent(
            loc, loweredActual, *expr, callContext,
            arg.passBy ==
                Fortran::lower::CallerInterface::PassEntityBy::MutableBox);

      loweredActuals.emplace_back(
          Fortran::lower::PreparedActualArgument{loweredActual, isPresent});
    } else {
      // Optional dummy argument for which there is no actual argument.
      loweredActuals.emplace_back(std::nullopt);
    }
  if (isElemental) {
    bool isImpure = false;
    if (const Fortran::semantics::Symbol *procSym =
            callContext.procRef.proc().GetSymbol())
      isImpure = !Fortran::semantics::IsPureProcedure(*procSym);
    return ElementalUserCallBuilder{caller, callSiteType}.genElementalCall(
        loweredActuals, isImpure, callContext);
  }
  return genUserCall(loweredActuals, caller, callSiteType, callContext);
}

hlfir::Entity Fortran::lower::PreparedActualArgument::getActual(
    mlir::Location loc, fir::FirOpBuilder &builder) const {
  if (auto *actualEntity = std::get_if<hlfir::Entity>(&actual)) {
    if (oneBasedElementalIndices)
      return hlfir::getElementAt(loc, builder, *actualEntity,
                                 *oneBasedElementalIndices);
    return *actualEntity;
  }
  assert(oneBasedElementalIndices && "expect elemental context");
  hlfir::ElementalAddrOp elementalAddr =
      std::get<hlfir::ElementalAddrOp>(actual);
  mlir::IRMapping mapper;
  auto alwaysFalse = [](hlfir::ElementalOp) -> bool { return false; };
  llvm::SmallVector<hlfir::CleanupFunction> cleanups;
  mlir::Value addr = hlfir::inlineElementalOp(
      loc, builder, elementalAddr, *oneBasedElementalIndices, mapper,
      /*mustRecursivelyInline=*/alwaysFalse, cleanups);
  // Subscript expressions are evaluated outside elemental_addr and cleaned
  // up by the enclosing statement. This call only clones the address kernel:
  // it does not recursively inline applies (which could add element cleanups).
  assert(cleanups.empty() && "non-recursive address inlining has no cleanups");
  assert(elementalAddr.getCleanup().empty() && "no clean-up expected");
  elementalAddr.erase();
  return hlfir::Entity{addr};
}

bool Fortran::lower::isIntrinsicModuleProcRef(
    const Fortran::evaluate::ProcedureRef &procRef) {
  const Fortran::semantics::Symbol *symbol = procRef.proc().GetSymbol();
  if (!symbol)
    return false;
  const Fortran::semantics::Symbol *module =
      symbol->GetUltimate().owner().GetSymbol();
  return module && module->attrs().test(Fortran::semantics::Attr::INTRINSIC);
}

std::optional<hlfir::EntityWithAttributes> Fortran::lower::convertCallToHLFIR(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    const evaluate::ProcedureRef &procRef, std::optional<mlir::Type> resultType,
    Fortran::lower::SymMap &symMap, Fortran::lower::StatementContext &stmtCtx) {
  auto &builder = converter.getFirOpBuilder();
  if (resultType && !procRef.IsElemental() &&
      hlfir::isInsideHlfirWhereMaskedExpression(builder.getRegion()) &&
      !builder.getRegion().getParentOfType<hlfir::ExactlyOnceOp>()) {
    // Non elemental calls inside a where-assignment-stmt must be executed
    // exactly once without mask control. Lower them in a special region so that
    // this can be enforced whenscheduling forall/where expression evaluations.
    //
    // The scheduling only looks for hlfir.exactly_once among the operations
    // of the masked expression region itself. A call that is lowered inside
    // another operation of that region, such as the fir.if that chooses a
    // consequent of a conditional argument (F2023 R1526) or a branch of a
    // conditional expression (F2023 R1002), must also be executed at most
    // once, but only if its consequent or branch is chosen.
    // TODO(llvm-project#250682): schedule such a call.
    if (!mlir::isa<hlfir::WhereOp, hlfir::ElseWhereOp, hlfir::RegionAssignOp>(
            builder.getRegion().getParentOp()))
      TODO(loc, "conditionally evaluated non-elemental function reference "
                "inside WHERE");
    Fortran::lower::StatementContext localStmtCtx;
    mlir::Type bogusType = builder.getIndexType();
    auto exactlyOnce = hlfir::ExactlyOnceOp::create(builder, loc, bogusType);
    mlir::Block *block = builder.createBlock(&exactlyOnce.getBody());
    builder.setInsertionPointToStart(block);
    CallContext callContext(procRef, resultType, loc, converter, symMap,
                            localStmtCtx);
    std::optional<hlfir::EntityWithAttributes> res =
        genProcedureRef(callContext);
    assert(res.has_value() && "must be a function");
    auto yield = hlfir::YieldOp::create(builder, loc, *res);
    Fortran::lower::genCleanUpInRegionIfAny(loc, builder, yield.getCleanup(),
                                            localStmtCtx);
    builder.setInsertionPointAfter(exactlyOnce);
    exactlyOnce->getResult(0).setType(res->getType());
    if (hlfir::isFortranValue(exactlyOnce.getResult()))
      return hlfir::EntityWithAttributes{exactlyOnce.getResult()};
    // Create hlfir.declare for the result to satisfy
    // hlfir::EntityWithAttributes requirements.
    auto [exv, cleanup] = hlfir::translateToExtendedValue(
        loc, builder, hlfir::Entity{exactlyOnce});
    assert(!cleanup && "resut is a variable");
    return hlfir::genDeclare(loc, builder, exv, ".func.pointer.result",
                             fir::FortranVariableFlagsAttr{});
  }
  CallContext callContext(procRef, resultType, loc, converter, symMap, stmtCtx);
  return genProcedureRef(callContext);
}

void Fortran::lower::convertUserDefinedAssignmentToHLFIR(
    mlir::Location loc, Fortran::lower::AbstractConverter &converter,
    const evaluate::ProcedureRef &procRef, hlfir::Entity lhs, hlfir::Entity rhs,
    Fortran::lower::SymMap &symMap) {
  Fortran::lower::StatementContext definedAssignmentContext;
  // For defined assignment, don't use regular copy-in/copy-out mechanism:
  // defined assignment generates hlfir.region_assign construct, and this
  // construct automatically handles any copy-in.
  CallContext callContext(procRef, /*resultType=*/std::nullopt, loc, converter,
                          symMap, definedAssignmentContext, /*doCopyIn=*/false);
  Fortran::lower::CallerInterface caller(procRef, converter);
  mlir::FunctionType callSiteType = caller.genFunctionType();
  PreparedActualArgument preparedLhs{lhs, /*isPresent=*/std::nullopt};
  PreparedActualArgument preparedRhs{rhs, /*isPresent=*/std::nullopt};
  PreparedActualArguments loweredActuals{preparedLhs, preparedRhs};
  genUserCall(loweredActuals, caller, callSiteType, callContext);
  return;
}
