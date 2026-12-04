//===-- CIROps.td - CIR dialect definition -----------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// Definition of the CIR dialect
///
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIROPS_TD
#define CLANG_CIR_DIALECT_IR_CIROPS_TD

include "clang/CIR/Dialect/IR/CIRDialect.td"
include "clang/CIR/Dialect/IR/CIRTypes.td"
include "clang/CIR/Dialect/IR/CIRAttrs.td"
include "clang/CIR/Dialect/IR/CIRAttrConstraints.td"

include "clang/CIR/Interfaces/CIROpInterfaces.td"
include "clang/CIR/Interfaces/CIRLoopOpInterface.td"

include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/EnumAttr.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/MemorySlotInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// CIR Ops
//===----------------------------------------------------------------------===//

// LLVMLoweringInfo is used by cir-tablegen to generate LLVM lowering logic
// automatically for CIR operations. The `llvmOp` field gives the name of the
// LLVM IR dialect operation that the CIR operation will be lowered to. The
// input arguments of the CIR operation will be passed in the same order to the
// lowered LLVM IR operation.
//
// Example:
//
// For the following CIR operation definition:
//
//   def FooOp : CIR_Op<"foo"> {
//     // ...
//     let arguments = (ins CIR_AnyType:$arg1, CIR_AnyType:$arg2);
//     let llvmOp = "BarOp";
//   }
//
// cir-tablegen will generate LLVM lowering code for the FooOp similar to the
// following:
//
//   class CIRFooOpLowering
//       : public mlir::OpConversionPattern<cir::FooOp> {
//   public:
//     using OpConversionPattern<cir::FooOp>::OpConversionPattern;
//
//     mlir::LogicalResult matchAndRewrite(
//         cir::FooOp op,
//         OpAdaptor adaptor,
//         mlir::ConversionPatternRewriter &rewriter) const override {
//       rewriter.replaceOpWithNewOp<mlir::LLVM::BarOp>(
//         op, adaptor.getOperands()[0], adaptor.getOperands()[1]);
//       return mlir::success();
//     }
//   }
//
// The LLVM operation is built with default properties. `llvmOpProps` lists
// CIR attributes and properties whose values are forwarded to it. Each value
// is converted by the `convertToLLVMProperty` overload for its C++ type and
// stored into the LLVM property of the same name, or of the name given as a
// string when the two differ:
//
//   let llvmOp = "AddOp";
//   let llvmOpProps = (ins $overflow_flags);
//
//   let llvmOp = "CountLeadingZerosOp";
//   let llvmOpProps = (ins "is_zero_poison":$poison_zero);
//
// If you want fully customized LLVM IR lowering logic, simply exclude the
// `llvmOp` field from your CIR operation definition.
//
// The `constrainedLLVMIntrinsic` field enables a specialized variant of this
// generated lowering for floating-point operations that carry an optional
// `fenv` attribute. When it is set and the operation has an `fenv` attribute
// the operation is lowering to a call to the corresponding constrained fp
// intrinsic. If `constrainedLLVMIntrinsic` is set `llvmOp` must be set as well.
//
// `constrainedLLVMIntrinsicHasRoundingMode` indicates whether the constrained
// intrinsic takes a rounding-mode metadata argument in addition to the
// exception-behavior metadata argument.
class LLVMLoweringInfo {
  string llvmOp = "";
  dag llvmOpProps = (ins);
  string constrainedLLVMIntrinsic = "";
  bit constrainedLLVMIntrinsicHasRoundingMode = true;
}

class LoweringBuilders<dag p> {
  dag dagParams = p;
}

class CIR_Op<string mnemonic, list<Trait> traits = []> :
    Op<CIR_Dialect, mnemonic, traits>, LLVMLoweringInfo {
  // Should we generate an ABI lowering pattern for this op?
  bit hasCXXABILowering = false;
  // Should we generate an LLVM lowering pattern for this op?
  bit hasLLVMLowering = true;
  // Is the LLVM lowering pattern for this operation recursive?
  bit isLLVMLoweringRecursive = false;
  // Extra class declarations to be included in the generated LLVM lowering
  // pattern.
  code extraLLVMLoweringPatternDecl = "";
  // Optional custom constructor for the generated LLVM lowering pattern.
  //
  // By default, CIR generates a standard lowering pattern constructor that
  // receives the TypeConverter, MLIRContext, LowerModule, and DataLayout.
  // Some operations require additional state or external context to be passed
  // to the lowering pattern.
  //
  // This field allows an operation to define a single custom constructor for
  // its LLVM lowering pattern. When specified, the default constructor is not
  // generated, and only this custom constructor is emitted.
  // NOTE: When providing a custom constructor, the corresponding lowering
  // pattern is not automatically added to the RewritePatternSet. Users are
  // responsible for manually registering the lowering pattern in the lowering
  // pass.
  LoweringBuilders customLLVMLoweringConstructorDecl = ?;
}

// Base class for structured control flow ops whose regions take no inputs and
// yield the parent's results on the way out. Users still have to define
// `getSuccessorRegions` themselves, and the optional `RegionBranchOpInterface`
// methods they list in `regionBranchMethods`.
class CIR_RegionBranchOpBase<string mnemonic, list<Trait> traits = [],
                             list<string> regionBranchMethods = []>
    : CIR_Op<mnemonic, !listconcat([
        DeclareOpInterfaceMethods<RegionBranchOpInterface,
            !listconcat(["getSuccessorInputs"], regionBranchMethods)>],
        traits)> {
  let extraClassDefinition = [{
    ValueRange $cppClass::getSuccessorInputs(
        mlir::RegionSuccessor successor) {
      // Regions take no inputs; returning to the parent yields its results.
      return successor.isOperation()
                 ? ValueRange(getOperation()->getResults())
                 : ValueRange();
    }
  }];
}

// Base class for the region-branch ops whose successors do not depend on the
// operation: any of their regions may be entered from the parent operation, and
// every region returns to it on exit. Subclasses may narrow which regions are
// entered for constant operands, through `getEntrySuccessorRegions`.
class CIR_EnterAnyRegionBranchOpBase<string mnemonic, list<Trait> traits = [],
                                     list<string> regionBranchMethods = []>
    : CIR_RegionBranchOpBase<mnemonic, traits, regionBranchMethods> {
  let append extraClassDefinition = [{
    void $cppClass::getSuccessorRegions(
        mlir::RegionBranchPoint point,
        llvm::SmallVectorImpl<mlir::RegionSuccessor> &regions) {
      if (!point.isParent()) {
        regions.emplace_back(getOperation());
        return;
      }

      for (mlir::Region &region : getOperation()->getRegions())
        regions.emplace_back(&region);
    }
  }];
}

//===----------------------------------------------------------------------===//
// CIR Operation Traits
//===----------------------------------------------------------------------===//

class HasAtMostOneOfAttrsPred<list<string> names> :
  CPred<!foldl("0", names, acc, name,  acc # " + (" # name # " ? 1 : 0)")
        # " <= 1">;

class HasAtMostOneOfAttrs<list<string> names> : PredOpTrait<
  "has only one of the optional attributes: " # !interleave(names, ", "),
  HasAtMostOneOfAttrsPred<!foreach(name, names, "$" # name)>
>;

// The loop_hints lowering requires a loop_id, to identify the branches that get
// created during flatten. Predicate makes sure the loop_id is available to
// loop_hints.
def LoopHintsRequireLoopId : PredOpTrait<
  "'loop_hints' requires a 'loop_id'",
  CPred<"!$loop_hints || $loop_id">
>;

// 'vectorized' describes a loop that is the result of vectorizing another one,
// so it is only meaningful in the hints in 'unroll_and_jam_inner'.
def LoopHintsNotVectorized : PredOpTrait<
  "'loop_hints' can only have 'vectorized' in 'unroll_and_jam_inner'",
  CPred<"!$loop_hints || !$loop_hints->getVectorized()">
>;

// Like `SameTypeOperands`, but the operands are pointers that are only required
// to share the same pointee type; they may still differ in address space (e.g.
// a `cir.copy` that assigns through an address-space-qualified pointer).
def SameOperandsPointeeType : PredOpTrait<
  "all operands have the same pointee type (address spaces may differ)",
  CPred<[{
    llvm::all_equal(llvm::map_range($_op.getOperands(), [](mlir::Value v) {
      return mlir::cast<cir::PointerType>(v.getType()).getPointee();
    }))
  }]>
>;

//===----------------------------------------------------------------------===//
// Floating-Point Environment Traits
//===----------------------------------------------------------------------===//

def CIR_FenvOpTrait : NativeOpTrait<"FenvOpTrait"> {
  let cppNamespace = "::cir";
}

defvar CIR_FenvOpTraits = [
  ConditionallySpeculatable,
  MemoryEffectsOpInterface,
  CIR_FenvOpTrait
];

// Base class for operations constrained by an optional `fenv` attribute.
// Subclasses prepend their own arguments.
class CIR_FenvOp<string mnemonic, list<Trait> traits = []>
    : CIR_Op<mnemonic, traits> {
  let append traits = CIR_FenvOpTraits;
  let arguments = (ins OptionalAttr<CIR_FenvAttr>:$fenv);
}

// Passed as CIR_BinaryOp's hasNoMemoryEffect: fenv ops compute effects
// dynamically via FenvOpTrait, so they must not inherit NoMemoryEffect.
defvar CIR_DynamicMemoryEffects = 0;

// Declares isVolatileOrAtomic() on cir.load and cir.store.
defvar CIR_VolatileOrAtomicAccessDecl = [{
  /// Returns true if the access is volatile or atomic. Such an access must
  /// stay as written: it cannot be removed, merged or reordered.
  bool isVolatileOrAtomic() {
    return getIsVolatile() || getMemOrder().has_value();
  }
}];

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

def CIR_CastKind : CIR_I32Enum<"CastKind", "cast kind", [
  I32EnumCase<"bitcast", 1>,
  // CK_LValueBitCast
  // CK_LValueToRValueBitCast
  // CK_LValueToRValue
  // CK_NoOp
  // CK_BaseToDerived
  // CK_DerivedToBase
  // CK_UncheckedDerivedToBase
  // CK_Dynamic
  // CK_ToUnion
  I32EnumCase<"array_to_ptrdecay", 11>,
  // CK_FunctionToPointerDecay
  // CK_NullToPointer
  // CK_NullToMemberPointer
  // CK_BaseToDerivedMemberPointer
  // CK_DerivedToBaseMemberPointer
  I32EnumCase<"member_ptr_to_bool", 17>,
  // CK_ReinterpretMemberPointer
  // CK_UserDefinedConversion
  // CK_ConstructorConversion
  I32EnumCase<"int_to_ptr", 21>,
  I32EnumCase<"ptr_to_int", 22>,
  I32EnumCase<"ptr_to_bool", 23>,
  // CK_ToVoid
  // CK_MatrixCast
  // CK_CoopMatrixCast
  // CK_VectorSplat
  I32EnumCase<"integral", 27>,
  I32EnumCase<"int_to_bool", 28>,
  I32EnumCase<"int_to_float", 29>,
  // CK_FloatingToFixedPoint
  // CK_FixedPointToFloating
  // CK_FixedPointCast
  // CK_FixedPointToIntegral
  // CK_IntegralToFixedPoint
  // CK_FixedPointToBoolean
  I32EnumCase<"float_to_int", 36>,
  I32EnumCase<"float_to_bool", 37>,
  I32EnumCase<"bool_to_int", 38>,
  I32EnumCase<"floating", 39>,
  // CK_CPointerToObjCPointerCast
  // CK_BlockPointerToObjCPointerCast
  // CK_AnyPointerToBlockPointerCast
  // CK_ObjCObjectLValueCast
  I32EnumCase<"float_to_complex", 44>,
  I32EnumCase<"float_complex_to_real", 45>,
  I32EnumCase<"float_complex_to_bool", 46>,
  I32EnumCase<"float_complex", 47>,
  I32EnumCase<"float_complex_to_int_complex", 48>,
  I32EnumCase<"int_to_complex", 49>,
  I32EnumCase<"int_complex_to_real", 50>,
  I32EnumCase<"int_complex_to_bool", 51>,
  I32EnumCase<"int_complex", 52>,
  I32EnumCase<"int_complex_to_float_complex", 53>,
  // CK_ARCProduceObject
  // CK_ARCConsumeObject
  // CK_ARCReclaimReturnedObject
  // CK_ARCExtendBlockObject
  // CK_AtomicToNonAtomic
  // CK_NonAtomicToAtomic
  // CK_CopyAndAutoreleaseBlockObject
  // CK_BuiltinFnToFnPtr
  // CK_ZeroToOCLOpaqueType
  I32EnumCase<"address_space", 63>,
  // CK_IntToOCLSampler
  // CK_HLSLVectorTruncation
  // CK_HLSLArrayRValue
  // CK_HLSLElementwiseCast
  // CK_HLSLAggregateSplatCast

  // Enums below are specific to CIR and don't have a correspondence to classic
  // codegen:
  I32EnumCase<"bool_to_float", 1000>,
]>;

def CIR_CastKindAttr : CIR_EnumAttr<CIR_CastKind, "cast">;

def CIR_CastOp : CIR_FenvOp<"cast", [
  DeclareOpInterfaceMethods<PromotableOpInterface>
]> {
  let summary = "Conversion between values of different types";
  let description = [{
    Apply the usual C/C++ conversion rules between values. This operation models
    a subset of conversions as defined in Clang's `OperationKinds.def`
    (`llvm-project/clang/include/clang/AST/OperationKinds.def`).

    Note: not all conversions are implemented using `cir.cast`. For instance,
    lvalue-to-rvalue conversion is modeled as a `cir.load` instead.  Currently
    supported kinds:

    - `bitcast`
    - `array_to_ptrdecay`
    - `member_ptr_to_bool
    - `int_to_ptr`
    - `ptr_to_int`
    - `ptr_to_bool`
    - `integral`
    - `int_to_bool`
    - `int_to_float`
    - `float_to_int`
    - `float_to_bool`
    - `bool_to_int`
    - `floating`
    - `float_complex`
    - `int_complex_to_real`
    - `int_complex_to_bool`
    - `int_complex`
    - `int_complex_to_float_complex`
    - `address_space`

    CIR also supports some additional conversions that are not part of the classic
    Clang codegen:

    - `bool_to_float`

    A `bitcast` also converts between a scalable SVE vector and a fixed-length
    vector, in either direction. The fixed-length vector is either an SVE
    vector of the same kind or a generic vector. This models the conversion
    between a sizeless SVE type and a type declared with `arm_sve_vector_bits`
    or a GNU vector of the same size, and the coercion of a fixed-length SVE
    argument or return value to its scalable ABI type. The fixed length is the
    vector length set by `-msve-vector-bits`, and the operation assumes the
    runtime vector length equals it, so both values hold the same bits. The
    result is undefined if the runtime vector length differs. A data vector
    keeps its element type. A predicate converts between a fixed-length form
    with 8-bit integer elements, one bit per byte of a data vector, and its
    scalable `!cir.int<u, 1>` form. When lowered to LLVM IR, the fixed-length
    value occupies the low lanes of the scalable value, using
    `llvm.vector.insert` or `llvm.vector.extract` and a bitcast between `i8`
    and `i1` elements for a predicate.

    The optional `fenv` attribute describes constraints on the floating-point
    handling of the operation. It is only valid for floating-point cast kinds:
    `floating`, `int_to_float`, `float_to_int`, `float_to_bool`,
    `bool_to_float`, `float_to_complex`, `float_complex_to_real`,
    `float_complex_to_bool`, `float_complex`, `float_complex_to_int_complex`,
    and `int_complex_to_float_complex`.

    Example:

    ```
    %4 = cir.cast int_to_bool %3 : i32 -> !cir.bool
    ...
    %x = cir.cast array_to_ptrdecay %0 
       : !cir.ptr<!cir.array<!s32i x 10>> -> !cir.ptr<!s32i>
    %y = cir.cast floating %f : !cir.double -> !cir.float fenv<>
    // With -msve-vector-bits=512, vscale is 4.
    %z = cir.cast bitcast %v
       : !cir.vector<16 x !s32i, sve_data> -> !cir.vector<[4] x !s32i, sve_data>
    ```
  }];

  let prepend arguments = (ins CIR_CastKindAttr:$kind, CIR_AnyType:$src);
  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    enum($kind) $src `:` type($src) `->` type($result)
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$result, "cir::CastKind":$kind,
                   "mlir::Value":$src), [{
      build($_builder, $_state, result, kind, src, cir::FenvAttr{});
    }]>
  ];

  // The input and output types should match the cast kind.
  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCXXABILowering = 1;

  let extraLLVMLoweringPatternDecl = [{
    mlir::Type convertTy(mlir::Type ty) const;
  }];

  let extraClassDeclaration = [{
    // Return true if the result of this cast refers to the same underlying
    // storage as its operand, so any defining alloca reached transitively
    // through such casts can still be considered the underlying object of the
    // result.
    //
    // Note: array_to_pointer decay preserves the pointer value, but it changes
    // the scope of the memory object, so we exclude it here.
    bool isAllocaPreservingCast() {
      if (!mlir::isa<cir::PointerType>(getSrc().getType()))
        return false;
      switch (getKind()) {
      case cir::CastKind::bitcast:
      case cir::CastKind::address_space:
        return true;
      default:
        return false;
      }
    }
  }];

}

//===----------------------------------------------------------------------===//
// BuiltinIntCastOp
//===----------------------------------------------------------------------===//

def CIR_IntOrBuiltinIntType : AnyTypeOf<[CIR_IntType, AnyInteger, Index]>;

def CIR_BuiltinIntCastOp : CIR_Op<"builtin_int_cast", [Pure]> {
  let summary = "Cast between a CIR integer and a builtin integer";
  let description = [{
    Convert between a CIR integer type (`!cir.int`) and a builtin MLIR integer
    type (`AnyInteger`, e.g. `i32`, `si32`, `ui32`) or `index`, and vice versa.

    This allows using operations from e.g. OpenMP or OpenACC dialects
    that expect the builtin types with CIR operations. Casting can be done
    in either direction.

    Example:

    ```mlir
    // CIR integer cast to a builtin integer.
    %0 = cir.builtin_int_cast %ciri : !cir.int<s, 32> -> i32

    // Builtin induction variable / bound cast to CIR type.
    %1 = cir.builtin_int_cast %iv : index -> !cir.int<u, 64>
    ```
  }];

  let arguments = (ins CIR_IntOrBuiltinIntType:$src);
  let results = (outs CIR_IntOrBuiltinIntType:$result);

  let assemblyFormat = [{
    $src `:` type($src) `->` type($result) attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// DynamicCastOp
//===----------------------------------------------------------------------===//

def CIR_DynamicCastKind : CIR_I32Enum<
  "DynamicCastKind", "dynamic cast kind", [
    I32EnumCase<"Ptr", 0, "ptr">,
    I32EnumCase<"Ref", 1, "ref">
]>;

def CIR_DynamicCastKindAttr
    : CIR_EnumAttr<CIR_DynamicCastKind, "dynamic_cast">;

def CIR_DynamicCastOp : CIR_Op<"dyn_cast"> {
  let summary = "Perform dynamic cast on record pointers";
  let description = [{
    The `cir.dyn_cast` operation models part of the semantics of the
    `dynamic_cast` operator in C++. It can be used to perform 3 kinds of casts
    on record pointers:

    - Down-cast, which casts a base class pointer to a derived class pointer;
    - Side-cast, which casts a class pointer to a sibling class pointer;
    - Cast-to-complete, which casts a class pointer to a void pointer.

    The input of the operation must be a record pointer. The result of the
    operation is either a record pointer or a void pointer.

    The parameter `kind` specifies the semantics of this operation. If its value
    is `ptr`, then the operation models dynamic casts on pointers. Otherwise, if
    its value is `ref`, the operation models dynamic casts on references.
    Specifically:

    - When the input pointer is a null pointer value:
      - If `kind` is `ref`, the operation will invoke undefined behavior. A
        sanitizer check will be emitted if sanitizer is on.
      - Otherwise, the operation will return a null pointer value as its result.
    - When the runtime type check fails:
      - If `kind` is `ref`, the operation will throw a `bad_cast` exception.
      - Otherwise, the operation will return a null pointer value as its result.

    The `info` argument gives detailed information about the requested dynamic
    cast operation. It is an optional `#cir.dyn_cast_info` attribute that is
    only present when the operation models a down-cast or a side-cast.

    The optional `tbaa` attribute holds the type-based alias analysis access
    tag of the vtable pointer load that a cast to void pointer is lowered to.
    It is only allowed on a cast to void pointer.

    Examples:

    ```
    %0 = cir.dyn_cast ptr %p : !cir.ptr<!rec_Base> -> !cir.ptr<!rec_Derived>
    %1 = cir.dyn_cast ref %r : !cir.ptr<!rec_Base> -> !cir.ptr<!rec_Derived>
              #cir.dyn_cast_info<
                srcRtti = #cir.global_view<@_ZTI4Base> : !cir.ptr<!u8i>,
                destRtti = #cir.global_view<@_ZTI7Derived> : !cir.ptr<!u8i>,
                runtimeFunc = @__dynamic_cast,
                badCastFunc = @__cxa_bad_cast,
                offsetHint = #cir.int<0> : !s64i
              >
    ```
  }];

  let arguments = (ins
    CIR_DynamicCastKindAttr:$kind,
    CIR_PtrToRecordType:$src,
    OptionalAttr<CIR_DynamicCastInfoAttr>:$info,
    OptionalAttr<CIR_TBAATagAttr>:$tbaa
  );

  let results = (outs
    CIR_PtrToAnyOf<[CIR_VoidType, CIR_StructType, CIR_UnionType]>:$result
  );

  let assemblyFormat = [{
    enum($kind) $src
    `:` qualified(type($src)) `->` qualified(type($result))
    (qualified($info)^)? (`tbaa` `(` $tbaa^ `)`)? attr-dict
  }];

  let extraClassDeclaration = [{
    /// Determine whether this operation models reference casting in C++.
    bool isRefCast() {
      return getKind() == ::cir::DynamicCastKind::Ref;
    }

    /// Determine whether this operation represents a dynamic cast to a void
    /// pointer.
    bool isCastToVoid() {
      return getType().isVoidPtr();
    }
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// PtrStrideOp
//===----------------------------------------------------------------------===//

def CIR_PtrStrideOp : CIR_Op<"ptr_stride", [
  Pure, AllTypesMatch<["base", "result"]>
]> {
  let summary = "Pointer access with stride";
  let description = [{
    The `cir.ptr_stride` operation computes a new pointer from a base pointer
    and an integer stride, similar to a single-index `getelementptr` in LLVM IR.
    It moves the pointer by `stride * sizeof(element_type)` bytes.

    The optional `inbounds` and `nuw` (no unsigned wrap) flags have the
    semantics of the same flags on LLVM's `getelementptr`.  With `inbounds`,
    unless `stride` is zero, `base` and the result both point into the same
    allocated object, or to its end.  `inbounds` also guarantees that scaling
    `stride` by the element size does not overflow as a signed value, and that
    adding that signed offset to the unsigned address of `base` does not wrap.
    With `nuw`, the scaling and the addition do not wrap when `stride` and the
    address are both treated as unsigned.  The result is poison if the
    guarantee of a present flag does not hold.

    ```
    %2 = cir.const #cir.int<1> : !s32i
    %3 = cir.ptr_stride %1, %2 : (!cir.ptr<!s32i>, !s32i) -> !cir.ptr<!s32i>
    %4 = cir.ptr_stride inbounds nuw %1, %u : (!cir.ptr<!s32i>, !u32i)
      -> !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$base,
    CIR_AnyFundamentalIntType:$stride,
    UnitProp:$in_bounds,
    UnitProp:$no_unsigned_wrap
  );

  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    (`inbounds` $in_bounds^)?
    (`nuw` $no_unsigned_wrap^)?
    $base`,` $stride `:` functional-type(operands, results) attr-dict
  }];

  let extraClassDeclaration = [{
    // Get type pointed by the base pointer.
    mlir::Type getElementType() {
      return getBase().getType().getPointee();
    }
  }];
}

//===----------------------------------------------------------------------===//
// PtrMaskOp
//===----------------------------------------------------------------------===//

def CIR_PtrMaskOp : CIR_Op<"ptr_mask", [
  Pure, AllTypesMatch<["ptr", "result"]>
]> {
  let summary = "Clear bits of a pointer";
  let description = [{
    The `cir.ptr_mask` operation clears the bits of `ptr` that are not set in
    `mask`.  The result stays a pointer, whereas masking it as an integer
    would lose provenance.

    `mask` must be exactly the target's pointer index width.

    ```
    %m = cir.const #cir.int<-32> : !s64i
    %0 = cir.ptr_mask %p, %m : (!cir.ptr<!u8i>, !s64i) -> !cir.ptr<!u8i>
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$ptr,
    CIR_AnyFundamentalIntType:$mask
  );

  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    $ptr`,` $mask `:` functional-type(operands, results) attr-dict
  }];

  let llvmOp = "PtrMaskOp";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

def CIR_ConstantOp : CIR_Op<"const", [
  ConstantLike, Pure, AllTypesMatch<["value", "res"]>
]> {
  let summary = "Create a CIR constant from a literal attribute";
  let description = [{
    The `cir.const` operation turns a literal into an SSA value. The data is
    attached to the operation as an attribute.

    ```
      %0 = cir.const #cir.int<4> : !u32i
      %1 = cir.const #cir.fp<1.500000e+00> : !cir.float
      %2 = cir.const #cir.ptr<null> : !cir.ptr<!void>
    ```
  }];

  let arguments = (ins TypedAttrInterface:$value);
  let results = (outs CIR_AnyType:$res);

  let assemblyFormat = "$value attr-dict";

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    bool isNullPtr() {
      if (const auto ptrAttr = mlir::dyn_cast<cir::ConstPtrAttr>(getValue()))
        return ptrAttr.isNullValue();
      return false;
    }

    template <typename T>
    T getValueAttr() { return mlir::dyn_cast<T>(getValue()); }

    llvm::APInt getIntValue() {
      if (const auto intAttr = getValueAttr<cir::IntAttr>())
        return intAttr.getValue();
      llvm_unreachable("Expected an IntAttr in ConstantOp");
    }

    llvm::APFloat getFloatValue() {
      if (const auto fpAttr = getValueAttr<cir::FPAttr>())
        return fpAttr.getValue();
      llvm_unreachable("Expected an FPAttr in ConstantOp");
    }

    bool getBoolValue() {
      if (const auto boolAttr = getValueAttr<cir::BoolAttr>())
        return boolAttr.getValue();
      llvm_unreachable("Expected a BoolAttr in ConstantOp");
    }

    bool isAllOnesValue() {
      // Check for -1 integers
      if (auto intAttr = getValueAttr<cir::IntAttr>())
        return intAttr.getValue().isAllOnes();

      // Check for FP which are bitcasted from -1 integers
      if (auto fpAttr = getValueAttr<cir::FPAttr>())
        return fpAttr.getValue().bitcastToAPInt().isAllOnes();

      // Check for constant vectors with splat values
      if (cir::VectorType v = mlir::dyn_cast<cir::VectorType>(getType()))
        if (auto vecAttr = getValueAttr<mlir::DenseElementsAttr>())
          if (vecAttr.isSplat()) {
            auto splatAttr = vecAttr.getSplatValue<mlir::Attribute>();
            if (auto splatInt = mlir::dyn_cast<cir::IntAttr>(splatAttr)) {
              return splatInt.getValue().isAllOnes();
          }
      }

      return false;
    }
  }];

  let hasFolder = 1;

  let hasCXXABILowering = true;
  let isLLVMLoweringRecursive = true;
  let customLLVMLoweringConstructorDecl = LoweringBuilders<(
      ins "LLVMBlockAddressInfo &":$blockInfoAddr,
      "const CIRPreConversionTypeMap &":$preConversionTypes)>;
}

//===----------------------------------------------------------------------===//
// SignBitOp
//===----------------------------------------------------------------------===//

def CIR_SignBitOp : CIR_Op<"signbit", [Pure]> {
  let summary = "Checks the sign of a floating-point number";
  let description = [{
    It returns whether the sign bit (i.e. the highest bit) of the input operand
    is set.
  }];
  let arguments = (ins CIR_AnyFloatType:$input);
  let results = (outs CIR_BoolType:$res);
  let assemblyFormat = [{
      $input attr-dict `:` type($input) `->` qualified(type($res))
  }];
}

//===----------------------------------------------------------------------===//
// C/C++ memory order definitions
//===----------------------------------------------------------------------===//

def CIR_MemOrder : CIR_I32Enum<
  "MemOrder", "Memory order according to C++11 memory model", [
    I32EnumCase<"Relaxed", 0, "relaxed">,
    I32EnumCase<"Consume", 1, "consume">,
    I32EnumCase<"Acquire", 2, "acquire">,
    I32EnumCase<"Release", 3, "release">,
    I32EnumCase<"AcquireRelease", 4, "acq_rel">,
    I32EnumCase<"SequentiallyConsistent", 5, "seq_cst">
]>;

def CIR_MemOrderAttr : CIR_EnumAttr<CIR_MemOrder, "mem_order">;

//===----------------------------------------------------------------------===//
// C/C++ sync scope definitions
//===----------------------------------------------------------------------===//

def CIR_SyncScopeKind : CIR_I32Enum<"SyncScopeKind", "sync scope kind", [
  I32EnumCase<"SingleThread", 0, "single_thread">,
  I32EnumCase<"System", 1, "system">,
  I32EnumCase<"Device", 2, "device">,
  I32EnumCase<"Workgroup", 3, "workgroup">,
  I32EnumCase<"Wavefront", 4, "wavefront">,
  I32EnumCase<"Cluster", 5, "cluster">,

  // HIP sync scopes
  I32EnumCase<"HIPSingleThread", 6, "hip_single_thread">,
  I32EnumCase<"HIPSystem", 7, "hip_system">,
  I32EnumCase<"HIPAgent", 8, "hip_agent">,
  I32EnumCase<"HIPWorkgroup", 9, "hip_workgroup">,
  I32EnumCase<"HIPWavefront", 10, "hip_wavefront">,
  I32EnumCase<"HIPCluster", 11, "hip_cluster">,

  // OpenCL sync scopes
  I32EnumCase<"OpenCLWorkGroup", 12, "opencl_work_group">,
  I32EnumCase<"OpenCLDevice", 13, "opencl_device">,
  I32EnumCase<"OpenCLAllSVMDevices", 14, "opencl_all_svm_devices">,
  I32EnumCase<"OpenCLSubGroup", 15, "opencl_sub_group">,
]>;

def CIR_SyncScopeKindAttr : CIR_EnumAttr<CIR_SyncScopeKind, "sync_scope">;

//===----------------------------------------------------------------------===//
// AllocaOp
//===----------------------------------------------------------------------===//

def CIR_AllocaOp : CIR_Op<"alloca", [
  DeclareOpInterfaceMethods<PromotableAllocationOpInterface>
]> {
  let summary = "Defines a scope-local variable";
  let description = [{
    The `cir.alloca` operation defines a scope-local variable.

    The presence of the `const` attribute indicates that the local variable is
    declared with C/C++ `const` keyword.

    The `dynAllocSize` specifies the size to dynamically allocate on the stack
    and ignores the allocation size based on the original type. This is useful
    when handling VLAs or the `alloca` builtin and is omitted when declaring
    regular local variables.

    The `cleanup_dest_slot` attribute indicates that this was a temporary
    alloca generated by the compiler to handle cleanup exit dispatching.

    The `return_slot` attribute marks where a function builds its return value
    (possibly an NRVO variable) and the temporaries made for sret call results.

    The result type is a pointer to the input's type.

    Example:

    ```
    // int count;
    %0 = cir.alloca "count" align(4) : !cir.ptr<!s32i>

    // int *ptr;
    %1 = cir.alloca "ptr" align(8) : !cir.ptr<!cir.ptr<!s32i>>
    ...
    ```
  }];

  let arguments = (ins
    Optional<CIR_UInt64>:$dynAllocSize,
    StrAttr:$name,
    UnitAttr:$init,
    UnitAttr:$constant,
    UnitAttr:$cleanup_dest_slot,
    UnitAttr:$return_slot,
    CIR_AlignmentAttr:$alignment
  );

  let results = (outs Res<CIR_PointerType, "",
                      [MemAlloc<AutomaticAllocationScopeResource>]>:$addr);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::Type":$addr,
                   "llvm::StringRef":$name,
                   "mlir::IntegerAttr":$alignment)>,

    OpBuilder<(ins "mlir::Type":$addr,
                   "llvm::StringRef":$name,
                   "mlir::IntegerAttr":$alignment,
                   "mlir::Value":$dynAllocSize),
    [{
      if (dynAllocSize)
        $_state.addOperands(dynAllocSize);
      build($_builder, $_state, addr, name, alignment);
    }]>
  ];

  let extraClassDeclaration = [{
    mlir::Type getAllocaType() {
      return mlir::cast<cir::PointerType>(getAddr().getType()).getPointee();
    }
    // Whether the alloca input type is a pointer.
    bool isPointerType() { return ::mlir::isa<::cir::PointerType>(getAllocaType()); }
    bool isDynamic() { return (bool)getDynAllocSize(); }
  }];

  let assemblyFormat = [{
    $name
    `align` `(` $alignment `)`
    oilist( `init`              $init
          | `const`             $constant
          | `cleanup_dest_slot` $cleanup_dest_slot
          | `return_slot`       $return_slot)
    (`size` `(` $dynAllocSize^ `)`)? `:` qualified(type($addr))
    attr-dict
  }];

  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

def CIR_LoadOp : CIR_Op<"load", [
  TypesMatchWith<"type of 'result' matches pointee type of 'addr'",
    "addr", "result", "mlir::cast<cir::PointerType>($_self).getPointee()">,
  DeclareOpInterfaceMethods<PromotableMemOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Load value from memory adddress";
  let description = [{
    `cir.load` reads a value (lvalue to rvalue conversion) given an address
    backed up by a `cir.ptr` type. A unit attribute `deref` can be used to
    mark the resulting value as used by another operation to dereference
    a pointer. A unit attribute `volatile` can be used to indicate a volatile
    loading. Load can be marked atomic by using `atomic(<mem_order>)`.

    `alignment` can be used to specify an alignment that's different from the
    default, which is computed from `result`'s type ABI data layout.

    A unit attribute `invariant` can be used to indicate that the loaded memory
    never changes, mapping to LLVM IR's `!invariant.load` metadata.

    The optional `tbaa` attribute holds the type-based alias analysis access
    tag of the load.

    Example:

    ```

    // Read from local variable, address in %0.
    %1 = cir.load %0 : !cir.ptr<!s32i>, !s32i

    // Load address from memory at address %0. %3 is used by at least one
    // operation that dereferences a pointer.
    %3 = cir.load deref %0 : !cir.ptr<!cir.ptr<!s32i>>

    // Perform a volatile load from address in %0.
    %4 = cir.load volatile %0 : !cir.ptr<!s32i>, !s32i

    // Perform an invariant load from address in %0.
    %5 = cir.load invariant %0 : !cir.ptr<!s32i>, !s32i

    // Others
    %x = cir.load align(16) atomic(seq_cst) %0 : !cir.ptr<!s32i>, !s32i
    ```
  }];

  let arguments = (ins Arg<CIR_PointerType, "the address to load from">:$addr,
                       UnitAttr:$isDeref,
                       UnitAttr:$is_volatile,
                       UnitAttr:$is_nontemporal,
                       OptionalAttr<CIR_AlignmentAttr>:$alignment,
                       OptionalAttr<CIR_SyncScopeKindAttr>:$sync_scope,
                       OptionalAttr<CIR_MemOrderAttr>:$mem_order,
                       UnitAttr:$invariant,
                       OptionalAttr<CIR_TBAATagAttr>:$tbaa);
  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    (`deref` $isDeref^)?
    (`volatile` $is_volatile^)?
    (`nontemporal` $is_nontemporal^)?
    (`invariant` $invariant^)?
    (`align` `(` $alignment^ `)`)?
    (`syncscope` `(` enum($sync_scope)^ `)`)?
    (`atomic` `(` enum($mem_order)^ `)`)?
    $addr `:` qualified(type($addr)) `,` type($result)
    (`tbaa` `(` $tbaa^ `)`)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$addr), [{
      build($_builder, $_state, addr, /*isDeref=*/false,
            /*is_volatile=*/false, /*is_nontemporal=*/false,
            /*alignment=*/mlir::IntegerAttr{}, cir::SyncScopeKindAttr{},
            cir::MemOrderAttr{}, /*invariant=*/false, /*tbaa=*/{});
    }]>,
    OpBuilder<(ins "mlir::Type":$result, "mlir::Value":$addr), [{
      build($_builder, $_state, result, addr, /*isDeref=*/false,
            /*is_volatile=*/false, /*is_nontemporal=*/false,
            /*alignment=*/mlir::IntegerAttr{}, cir::SyncScopeKindAttr{},
            cir::MemOrderAttr{}, /*invariant=*/false, /*tbaa=*/{});
    }]>
  ];

  let extraClassDeclaration = CIR_VolatileOrAtomicAccessDecl;
  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "LLVMTBAALowering &":$tbaaLowering)>;

  // FIXME: add verifier.
}

//===----------------------------------------------------------------------===//
// MaskLoadOp
//===----------------------------------------------------------------------===//

def CIR_VecMaskedLoadOp : CIR_Op<"vec.masked_load"> {
  let summary = "Masked vector load from memory";
  let description = [{
    `cir.masked_load` conditionally loads elements from memory based on a mask.
    Elements for which the mask is false are taken from `pass_thru`.

    This operation corresponds to LLVM's masked load op (`llvm.intr.maskedload`)
    and lower directly to it.

    `alignment` can be provided to override the default alignment derived from
    the pointee/element type data layout.

    Example:

    ```
    %v = cir.masked_load align(16) %ptr, %mask, %passthru
         : !cir.ptr<!s32i>, <4xi1>, <4xi32> -> <4xi32>
    ```
  }];

  let arguments = (ins
    Arg<CIR_PointerType, "base address (points to element type)", [MemRead]>:$addr,
    CIR_VectorType:$mask,
    CIR_VectorType:$pass_thru,
    OptionalAttr<CIR_AlignmentAttr>:$alignment
  );

  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    (`align` `(` $alignment^ `)`)? 
    $addr `,` $mask `,` $pass_thru
    `:` qualified(type($addr)) `,` type($mask) `,` type($pass_thru)
    `->` type($result)
    attr-dict
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// StoreOp
//===----------------------------------------------------------------------===//

def CIR_StoreOp : CIR_Op<"store", [
  TypesMatchWith<"type of 'value' matches pointee type of 'addr'",
    "addr", "value", "mlir::cast<cir::PointerType>($_self).getPointee()">,
  DeclareOpInterfaceMethods<PromotableMemOpInterface>
]> {
  let summary = "Store value to memory address";
  let description = [{
    `cir.store` stores a value (first operand) to the memory address specified
    in the second operand. A unit attribute `volatile` can be used to indicate
    a volatile store. Store's can be marked atomic by using
    `atomic(<mem_order>)`.

    The optional `tbaa` attribute holds the type-based alias analysis access
    tag of the store.

    `alignment` can be used to specify an alignment that's different from the
    default, which is computed from `result`'s type ABI data layout.

    Example:

    ```
    // Store a function argument to local storage, address in %0.
    cir.store %arg0, %0 : !s32i, !cir.ptr<!s32i>

    // Perform a volatile store into memory location at the address in %0.
    cir.store volatile %arg0, %0 : !s32i, !cir.ptr<!s32i>

    // Others
    cir.store align(16) atomic(seq_cst) %x, %addr : !s32i, !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins CIR_AnyType:$value,
                       Arg<CIR_PointerType, "the address to store the value",
                           [MemWrite]>:$addr,
                       UnitAttr:$is_volatile,
                       UnitAttr:$is_nontemporal,
                       OptionalAttr<CIR_AlignmentAttr>:$alignment,
                       OptionalAttr<CIR_SyncScopeKindAttr>:$sync_scope,
                       OptionalAttr<CIR_MemOrderAttr>:$mem_order,
                       OptionalAttr<CIR_TBAATagAttr>:$tbaa);

  let assemblyFormat = [{
    (`volatile` $is_volatile^)?
    (`nontemporal` $is_nontemporal^)?
    (`align` `(` $alignment^ `)`)?
    (`syncscope` `(` enum($sync_scope)^ `)`)?
    (`atomic` `(` enum($mem_order)^ `)`)?
    $value `,` $addr attr-dict `:` type($value) `,` qualified(type($addr))
    (`tbaa` `(` $tbaa^ `)`)?
  }];

  let builders = [
    // Non-volatile, non-atomic store with default alignment.
    OpBuilder<(ins "mlir::Value":$value, "mlir::Value":$addr), [{
      build($_builder, $_state, value, addr, /*is_volatile=*/mlir::UnitAttr(),
            /*is_nontemporal=*/mlir::UnitAttr(),
            /*alignment=*/mlir::IntegerAttr(),
            /*sync_scope=*/cir::SyncScopeKindAttr(),
            /*mem_order=*/cir::MemOrderAttr(), /*tbaa=*/cir::TBAATagAttr());
    }]>
  ];

  let extraClassDeclaration = CIR_VolatileOrAtomicAccessDecl;
  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "LLVMTBAALowering &":$tbaaLowering)>;

  // FIXME: add verifier.
}

//===----------------------------------------------------------------------===//
// ReturnOp
//===----------------------------------------------------------------------===//

defvar CIR_ReturnableScopes = [
  "FuncOp", "ScopeOp", "IfOp", "SwitchOp", "CaseOp", "CleanupScopeOp",
  "CoroutineOp", "DoWhileOp", "WhileOp", "ForOp", "TryOp"
];

def CIR_ReturnOp : CIR_Op<"return", [
  ParentOneOf<CIR_ReturnableScopes>, Terminator
]> {
  let summary = "Return from function";
  let description = [{
    The "return" operation represents a return operation within a function.
    The operation takes an optional operand and produces no results.
    The operand type must match the signature of the function that contains
    the operation.

    The `implicit` keyword marks a return that CIRGen synthesized because
    control flows off the end of the function body.

    ```
      func @foo() -> i32 {
        ...
        cir.return %0 : i32
      }
    ```
  }];

  // The return operation takes an optional input operand to return. This
  // value must match the return type of the enclosing function.
  let arguments = (ins Variadic<CIR_AnyType>:$input, UnitAttr:$implicit);

  // The return operation only emits the input in the format if it is present.
  let assemblyFormat = [{
    (`implicit` $implicit^)? ($input^ `:` type($input))? attr-dict
  }];

  // Allow building a ReturnOp with no return operand.
  let builders = [
    OpBuilder<(ins), [{ build($_builder, $_state, {}); }]>
  ];

  // Provide extra utility definitions on the c++ operation class definition.
  let extraClassDeclaration = [{
    bool hasOperand() { return getNumOperands() != 0; }
  }];

  let hasVerifier = 1;

  let llvmOp = "ReturnOp";
}

//===----------------------------------------------------------------------===//
// IfOp
//===----------------------------------------------------------------------===//

def CIR_IfOp : CIR_RegionBranchOpBase<"if", [
  DeclareOpInterfaceMethods<PromotableRegionOpInterface>,
  RecursivelySpeculatable, AutomaticAllocationScope, NoRegionArguments
], ["getEntrySuccessorRegions"]> {
  let summary = "the if-then-else operation";
  let description = [{
    The `cir.if` operation represents an if-then-else construct for
    conditionally executing two regions of code. The operand is a `cir.bool`
    type.

    Examples:

    ```
    cir.if %cond  {
      ...
    } else {
      ...
    }

    cir.if %cond  {
      ...
    }

    cir.if %cond  {
      ...
      cir.br ^a
    ^a:
      cir.yield
    }
    ```

    `cir.if` defines no values and the 'else' can be omitted. The if/else
    regions must be terminated. If the region has only one block, the terminator
    can be left out, and `cir.yield` terminator will be inserted implictly.
    Otherwise, the region must be explicitly terminated.
  }];
  let arguments = (ins CIR_BoolType:$condition);
  let regions = (region AnyRegion:$thenRegion, AnyRegion:$elseRegion);
  let hasCustomAssemblyFormat=1;
  let hasCanonicalizer = 1;
  let skipDefaultBuilders=1;
  let builders = [
    OpBuilder<(ins "mlir::Value":$cond, "bool":$withElseRegion,
      CArg<"BuilderCallbackRef", "buildTerminatedBody">:$thenBuilder,
      CArg<"BuilderCallbackRef", "nullptr">:$elseBuilder)>
  ];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// ConditionOp
//===----------------------------------------------------------------------===//

def CIR_ConditionOp : CIR_Op<"condition", [
  Terminator,
  DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface, [
    "getSuccessorRegions",
    "getMutableSuccessorOperands"
  ]>
]> {
  let summary = "Loop continuation condition.";
  let description = [{
    The `cir.condition` terminates conditional regions. It takes a single
    `cir.bool` operand and, depending on its value, may branch to different
    regions:

     - When in the `cond` region of a loop, it continues the loop
       if true, or exits it if false.
     - When in the `ready` region of a `cir.await`, it branches to the `resume`
       region when true, and to the `suspend` region when false.

    Example:

    ```
    cir.for : cond {
      cir.condition(%val) // Branches to `body` region or exits.
    } body {
      cir.yield
    } step {
      cir.yield
    }

    cir.await(user, ready : {
      cir.condition(%arg0) // Branches to `resume` or `suspend` region.
    }, suspend : {
      [...]
    }, resume : {
      [...]
    },)
    ```
  }];
  let arguments = (ins CIR_BoolType:$condition);
  let assemblyFormat = " `(` $condition `)` attr-dict ";
  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// YieldOp
//===----------------------------------------------------------------------===//

defvar CIR_YieldableScopes = [
  "ArrayCtor", "ArrayDtor", "AwaitOp", "CaseOp", "CleanupScopeOp", "CoroutineOp",
  "DoWhileOp", "ForOp", "GlobalOp", "IfOp", "LocalInitOp", "RegisterExitDtorOp",
  "ScopeOp", "SwitchOp", "TernaryOp", "TryOp", "WhileOp"
];

def CIR_YieldOp : CIR_Op<"yield", [
  ReturnLike, Terminator, ParentOneOf<CIR_YieldableScopes>, NoMemoryEffect
]> {
  let summary = "Represents the default branching behaviour of a region";
  let description = [{
    The `cir.yield` operation terminates regions on different CIR operations,
    and it is used to represent the default branching behaviour of a region.
    Said branching behaviour is determinted by the parent operation. For
    example, a yield in a `switch-case` region implies a fallthrough, while
    a yield in a `cir.if` region implies a branch to the exit block, and so
    on.

    In some cases, it might yield an SSA value and the semantics of how the
    values are yielded is defined by the parent operation. For example, a
    `cir.ternary` operation yields a value from one of its regions.

    As a general rule, `cir.yield` must be explicitly used whenever a region has
    more than one block and no terminator, or within `cir.switch` regions not
    `cir.return` terminated.

    Examples:
    ```
    cir.if %4 {
      ...
      cir.yield
    }

    cir.switch (%5) [
      case (equal, 3) {
        ...
        cir.yield
      }, ...
    ]

    cir.scope {
      ...
      cir.yield
    }

    %x = cir.scope {
      ...
      cir.yield %val
    }

    %y = cir.ternary {
      ...
      cir.yield %val : i32
    } : i32
    ```
  }];

  let arguments = (ins Variadic<CIR_AnyType>:$args);
  let assemblyFormat = "($args^ `:` type($args))? attr-dict";
  let builders = [
    OpBuilder<(ins), [{ /* nothing to do */ }]>,
  ];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// BreakOp
//===----------------------------------------------------------------------===//

defvar CIR_LoopScopes = ["WhileOp", "DoWhileOp", "ForOp"];
defvar CIR_BreakableScopes = !listconcat(CIR_LoopScopes, ["SwitchOp"]);

def CIR_BreakOp : CIR_Op<"break", [
  Terminator, AncestorOneOf<CIR_BreakableScopes>
]> {
  let summary = "C/C++ `break` statement equivalent";
  let description = [{
    The `cir.break` operation is used to cease the execution of the current loop
    or switch operation and transfer control to the parent operation. It is only
    allowed within a breakable operations (loops and switches).
  }];
  let assemblyFormat = "attr-dict";
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// ContinueOp
//===----------------------------------------------------------------------===//

def CIR_ContinueOp : CIR_Op<"continue", [
  Terminator, AncestorOneOf<CIR_LoopScopes>
]> {
  let summary = "C/C++ `continue` statement equivalent";
  let description = [{
    The `cir.continue` operation is used to end execution of the current
    iteration of a loop and resume execution beginning at the next iteration.
    It is only allowed within loop regions.
  }];
  let assemblyFormat = "attr-dict";
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Resume
//===----------------------------------------------------------------------===//

// Note: cir.resume can appear transiently inside any structured CIR op
// during FlattenCFG. Its final position (inside cir.try, cir.cleanup.scope,
// or cir.func) is validated by post-flattening verification.
def CIR_ResumeOp : CIR_Op<"resume", [
  DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface, [
    "getMutableSuccessorOperands"
  ]>,
  Terminator
]> {
  let summary = "Resumes execution after not catching exceptions";
  let description = [{
    The `cir.resume` operation handles an uncaught exception scenario.

    Before CFG flattening, this operation is used as the terminator of a
    `CatchUnwind` region of `cir.try`, where it receives an `!cir.eh_token`
    argument representing the in-flight exception.

    During CFG flattening, this operation may temporarily appear inside any
    structured CIR operation (scope, loop, switch, etc.) when an inner cleanup
    scope is flattened before the enclosing structured op. When the enclosing
    op is subsequently flattened, the resume will end up in a `cir.try`
    operation or at function level.

    After CFG flattening, this operation appears at the function level (inside
    `cir.func`) to indicate that the exception should be re-thrown to the
    caller after cleanup code has been executed.

    Examples:
    ```
    // Before CFG flattening (in try unwind region)
    cir.try {
      cir.yield
    } unwind (%eh_token : !cir.eh_token) {
      cir.resume %eh_token : !cir.eh_token
    }

    // After CFG flattening (at function level, after cleanup)
    ^eh_cleanup(%eh_token : !cir.eh_token):
      %ct = cir.begin_cleanup %eh_token : !cir.eh_token -> !cir.cleanup_token
      cir.call @destructor() : () -> ()
      cir.end_cleanup %ct : !cir.cleanup_token
      cir.resume %eh_token : !cir.eh_token
    ```
  }];

  let arguments = (ins CIR_EhTokenType:$eh_token);
  let assemblyFormat = "$eh_token `:` type($eh_token) attr-dict";
  let hasLLVMLowering = false;
}

def CIR_ResumeFlatOp : CIR_Op<"resume.flat", [
  ReturnLike, Terminator
]> {
  let summary = "A flattened version of `cir.resume`";
  let description = [{
    The `cir.resume.flat` operation is a region-less and simplified
    version of the `cir.resume`.

    Its representation is closer to LLVM IR dialect
    than the C/C++ language feature.

    This operation is used only after the CFG flatterning pass.

    Examples:
    ```
    cir.resume.flat %exception_ptr, %type_id
    ```
  }];

  let arguments = (ins
    CIR_VoidPtrType:$exception_ptr,
    CIR_UInt32:$type_id
  );

  let assemblyFormat = [{
    $exception_ptr `,` $type_id
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// ScopeOp
//===----------------------------------------------------------------------===//

def CIR_ScopeOp : CIR_EnterAnyRegionBranchOpBase<"scope", [
  DeclareOpInterfaceMethods<PromotableRegionOpInterface>,
  RecursivelySpeculatable, AutomaticAllocationScope, NoRegionArguments,
  RecursiveMemoryEffects
]> {
  let summary = "Represents a C/C++ scope";
  let description = [{
    `cir.scope` contains one region and defines a strict "scope" for all new
    values produced within its blocks.

    The region can contain an arbitrary number of blocks but usually defaults
    to one and can optionally return a value (useful for representing values
    coming out of C++ full-expressions) via `cir.yield`:


    ```
    %rvalue = cir.scope {
      ...
      cir.yield %value
    }
    ```

    The blocks can be terminated by `cir.yield`, `cir.return` or `cir.throw`.
    If `cir.scope` yields no value, the `cir.yield` can be left out, and
    will be inserted implicitly.
  }];

  let results = (outs Optional<CIR_AnyType>:$results);
  let regions = (region AnyRegion:$scopeRegion);

  let hasFolder = 1;
  let hasVerifier = 1;
  let skipDefaultBuilders = 1;
  let assemblyFormat = [{
    custom<OmittedTerminatorRegion>($scopeRegion) (`:` type($results)^)? attr-dict
  }];

  let extraClassDeclaration = [{
    /// Determine whether the scope is empty, meaning it contains a single block
    /// terminated by a cir.yield.
    bool isEmpty() {
      auto &entry = getRegion().front();
      return getRegion().hasOneBlock() &&
        llvm::isa<YieldOp>(entry.front());
      }
    }];

  let builders = [
    // Scopes for yielding values.
    OpBuilder<(ins
              "llvm::function_ref<void(mlir::OpBuilder &, mlir::Type &, mlir::Location)>":$scopeBuilder)>,
    // Scopes without yielding values.
    OpBuilder<(ins "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$scopeBuilder)>
  ];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// CleanupScopeOp
//===----------------------------------------------------------------------===//

def CIR_CleanupKind : CIR_I32Enum<"CleanupKind", "cleanup kind", [
  I32EnumCase<"Normal", 1, "normal">,
  I32EnumCase<"EH", 2, "eh">,
  I32EnumCase<"All", 3, "all">
]>;

def CIR_CleanupKindAttr : CIR_EnumAttr<CIR_CleanupKind, "cleanup"> {
  let extraClassDeclaration = [{
    bool isNormal() const {
      return getValue() == CleanupKind::Normal ||
             getValue() == CleanupKind::All;
    };
    bool isEH() const {
      return getValue() == CleanupKind::EH || getValue() == CleanupKind::All;
    };
    bool isNormalAndEH() const { return getValue() == CleanupKind::All; };
  }];
}

def CIR_CleanupScopeOp : CIR_RegionBranchOpBase<"cleanup.scope", [
  RecursivelySpeculatable, AutomaticAllocationScope, NoRegionArguments,
  RecursiveMemoryEffects
]> {
  let summary = "Represents a scope with associated cleanup code";
  let description = [{
    `cir.cleanup.scope` contains a body region and a cleanup region. The body
    region runs first, and the cleanup region may run when the body region is
    exited.

    The cleanup kind attribute specifies which exits from the body region run
    the cleanup region:
    - `normal`: Cleanup is executed only on normal exit
    - `eh`: Cleanup is executed only on exception unwinding
    - `all`: Cleanup is executed on both normal exit and exception unwinding

    Examples:

    ```
    // Cleanup that runs on both normal and exception paths
    cir.cleanup.scope {
      cir.call @mayThrow() : () -> ()
      cir.yield
    } cleanup all {
      cir.call @destructor() : () -> ()
      cir.yield
    }

    // EH-only cleanup (destructor only called on exception)
    cir.cleanup.scope {
      cir.call @mayThrow() : () -> ()
      cir.yield
    } cleanup eh {
      cir.call @destructor() : () -> ()
      cir.yield
    }
    ```

    Both regions must be terminated. If a region has only one block, the
    terminator can be left out, and `cir.yield` will be inserted implicitly.
  }];

  let arguments = (ins CIR_CleanupKindAttr:$cleanupKind);
  let regions = (region AnyRegion:$bodyRegion, AnyRegion:$cleanupRegion);

  let skipDefaultBuilders = 1;

  let assemblyFormat = [{
    $bodyRegion `cleanup` enum($cleanupKind) $cleanupRegion attr-dict
  }];

  let builders = [
    OpBuilder<(ins "CleanupKind":$cleanupKind,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$bodyBuilder,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$cleanupBuilder)>
  ];

  let hasCanonicalizeMethod = 1;
  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// CmpThreeWayOp
//===----------------------------------------------------------------------===//

def CIR_CmpThreeWayOp : CIR_Op<"cmp3way", [Pure, SameTypeOperands]> {
  let summary = "Compare two values with C++ three-way comparison semantics";
  let description = [{
    The `cir.cmp3way` operation models the builtin `<=>` operator in C++20.
    It takes two operands with the same type and produces a result indicating
    the ordering between the two input operands.

    The result of the operation is a signed integer that indicates the ordering
    between the two input operands.

    There are three kinds of ordering: strong, weak and partial ordering.
    Comparing different types of values yields different kinds of orderings.
    The `info` parameter gives the ordering kind and other necessary information
    about the comparison.

    Example:

    ```
    !s32i = !cir.int<s, 32>

    #cmpinfo_partial_ltn1eq0gt1unn127 =
      #cir.cmp3way_info<partial, lt = -1, eq = 0, gt = 1, unordered = -127>
    #cmpinfo_strong_ltn1eq0gt1 =
      #cir.cmp3way_info<strong, lt = -1, eq = 0, gt = 1>

    %0 = cir.const #cir.int<0> : !s32i
    %1 = cir.const #cir.int<1> : !s32i
    %2 = cir.cmp3way #cmpinfo_strong_ltn1eq0gt1 %0, %1 : !s32i -> !s8i

    %3 = cir.const #cir.fp<0.0> : !cir.float
    %4 = cir.const #cir.fp<1.0> : !cir.float
    %5 = cir.cmp3way #cmpinfo_partial_ltn1eq0gt1unn127 %3, %4 : !cir.float -> !s8i
    ```
  }];

  let arguments = (ins
    CIR_AnyType:$lhs,
    CIR_AnyType:$rhs,
    CIR_CmpThreeWayInfoAttr:$info
  );

  let results = (outs CIR_AnySIntType:$result);

  let assemblyFormat = [{
    qualified($info) $lhs `,` $rhs `:` qualified(type($lhs))
    `->` qualified(type($result)) attr-dict
  }];

  let extraClassDeclaration = [{
    /// Determine whether this three-way comparison produces a partial ordering
    bool isPartialOrdering() {
      cir::CmpOrdering o = getInfo().getOrdering();
      return o == cir::CmpOrdering::Partial;
    }

    /// Determine whether this three-way comparison compares integral operands.
    bool isIntegralComparison() {
      return mlir::isa<cir::IntType>(getLhs().getType());
    }
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// SwitchOp
//===----------------------------------------------------------------------===//

def CIR_CaseOpKind : CIR_I32Enum<"CaseOpKind", "case kind", [
  I32EnumCase<"Default", 0, "default">,
  I32EnumCase<"Equal", 1, "equal">,
  I32EnumCase<"Anyof", 2, "anyof">,
  I32EnumCase<"Range", 3, "range">
]>;

def CIR_CaseOpKindAttr : CIR_EnumAttr<CIR_CaseOpKind, "case">;

def CIR_CaseOp : CIR_EnterAnyRegionBranchOpBase<"case", [
  RecursivelySpeculatable, AutomaticAllocationScope
]> {
  let summary = "Case operation";
  let description = [{
    The `cir.case` operation represents a case within a C/C++ switch.
    The `cir.case` operation must be in a `cir.switch` operation directly
    or indirectly.

    The `cir.case` have 4 kinds:
    - `equal, <constant>`: equality of the second case operand against the
    condition.
    - `anyof, [constant-list]`: equals to any of the values in a subsequent
    following list.
    - `range, [lower-bound, upper-bound]`: the condition is within the closed
                                           interval.
    - `default`: any other value.

    Each case region must be explicitly terminated.
  }];

  let arguments = (ins ArrayAttr:$value, CIR_CaseOpKindAttr:$kind);
  let regions = (region AnyRegion:$caseRegion);

  let assemblyFormat =
      "`(` enum($kind) `,` $value `)` $caseRegion attr-dict";

  let skipDefaultBuilders = 1;
  let builders = [
      OpBuilder<(ins "mlir::ArrayAttr":$value,
                   "CaseOpKind":$kind,
                   "mlir::OpBuilder::InsertPoint &":$insertPoint)>
  ];

  let hasLLVMLowering = false;
}

def CIR_SwitchOp : CIR_EnterAnyRegionBranchOpBase<"switch", [
  SameVariadicOperandSize,
  RecursivelySpeculatable, AutomaticAllocationScope, NoRegionArguments,
  RecursiveMemoryEffects
]> {
  let summary = "Switch operation";
  let description = [{
    The `cir.switch` operation represents C/C++ switch functionality for
    conditionally executing multiple regions of code. The operand to an switch
    is an integral condition value.

    Besides taking an integer condition and CIR regions, it also accepts an
    `all_enum_cases_covered` attribute indicating whether all enum cases are 
    handled by the operation. Note that the presence of a default CaseOp does 
    not imply `all_enum_cases_covered`. The original AST switch must explicitly list 
    every enum case.

    The set of `cir.case` operations and their enclosing `cir.switch`
    represent the semantics of a C/C++ switch statement. Users can use
    `collectCases(llvm::SmallVector<CaseOp> &cases)` to collect the `cir.case`
    operation in the `cir.switch` operation easily.

    The `cir.case` operations don't have to be in the region of `cir.switch`
    directly. However, when all the `cir.case` operations live in the region
    of `cir.switch` directly and there are no other operations except the ending
    `cir.yield` operation in the region of `cir.switch` directly, we say the
    `cir.switch` operation is in a simple form. Users can use
    `bool isSimpleForm(llvm::SmallVector<CaseOp> &cases)` member function to
    detect if the `cir.switch` operation is in a simple form. The simple form
    makes it easier for analyses to handle the `cir.switch` operation
    and makes the boundary to give up clear.

    To make the simple form as common as possible, CIR code generation attaches
    operations corresponding to the statements that lives between top level
    cases into the closest `cir.case` operation.

    For example,

    ```
    switch(int cond) {
      case 4:
        a++;
        b++;
      case 5:
        c++;

      ...
    }
    ```

    The statement `b++` is not a sub-statement of the case statement `case 4`.
    But to make the generated `cir.switch` a simple form, we will attach the
    statement `b++` into the closest `cir.case` operation. So that the generated
    code will be like:

    ```
    cir.switch(int cond) {
      cir.case(equal, 4) {
        a++;
        b++;
        cir.yield
      }
      cir.case(equal, 5) {
        c++;
        cir.yield
      }
      ...
    }
    ```

    For the same reason, we will hoist the case statement as the substatement
    of another case statement so that they will be in the same level. For
    example,

    ```
    switch(int cond) {
      case 4:
      default;
      case 5:
        a++;
      ...
    }
    ```

    will be generated as

    ```
    cir.switch(int cond) {
      cir.case(equal, 4) {
        cir.yield
      }
      cir.case(default) {
        cir.yield
      }
      cir.case(equal, 5) {
        a++;
        cir.yield
      }
      ...
    }
    ```

    The cir.switch is not be considered "simple" if any of the following is
    true:
    - There are case statements of the switch statement that are scope
      other than the top level compound statement scope. Note that a case
      statement itself doesn't form a scope.
    - The sub-statement of the switch statement is not a compound statement.
    - There is any code before the first case statement. For example,

    ```
    switch(int cond) {
      l:
        b++;

      case 4:
        a++;
        break;

      case 5:
        goto l;
      ...
    }
    ```

    the generated CIR for this non-simple switch would be:

    ```
    cir.switch(int cond) {
      cir.label "l"
      b++;
      cir.case(4) {
        a++;
        cir.break
      }
      cir.case(5) {
        goto "l"
      }
      cir.yield
    }
    ```
  }];

  let arguments = (ins 
    CIR_IntType:$condition,
    UnitAttr:$all_enum_cases_covered
  );

  let regions = (region AnyRegion:$body);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::Value":$condition,
               "BuilderOpStateCallbackRef":$switchBuilder)>
  ];

  let assemblyFormat = [{
    `(` $condition `:` qualified(type($condition)) `)` 
     (`all_enum_cases_covered` $all_enum_cases_covered^)?
    $body
    attr-dict
  }];

  let extraClassDeclaration = [{
    // Collect cases in the switch.
    void collectCases(llvm::SmallVectorImpl<CaseOp> &cases);

    // Check if the switch is in a simple form.
    // If yes, collect the cases to \param cases.
    // This is an expensive and need to be used with caution.
    bool isSimpleForm(llvm::SmallVectorImpl<CaseOp> &cases);
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// IsConstantOp
//===----------------------------------------------------------------------===//

def CIR_IsConstantOp : CIR_Op<"is_constant", [Pure]> {
  let summary = "Test for manifest compile-time constant";
  let description = [{
    Returns `true` if the argument is known to be a manifest compile-time
    constant otherwise returns `false`. If the argument is a constant expression
    which refers to a global (the address of which _is_ a constant, but not
    manifest during the compile), then the intrinsic evaluates to `false`.

    This is used to represent `__builtin_constant_p` in cases where the argument
    isn't known to be constant during initial translation of the source code but
    might be proven to be constant after later optimizations.

    Example:
    ```
    %1 = cir.is_constant %2 : !s32i -> !cir.bool
    ```
  }];
  let arguments = (ins CIR_AnyType:$val);
  let results = (outs CIR_BoolType:$result);

  let assemblyFormat = [{
    $val `:` qualified(type($val)) `->` qualified(type($result)) attr-dict
  }];

  let llvmOp = "IsConstantOp";
}

//===----------------------------------------------------------------------===//
// SwitchFlatOp
//===----------------------------------------------------------------------===//

def CIR_SwitchFlatOp : CIR_Op<"switch.flat", [
  DeclareOpInterfaceMethods<BranchOpInterface, ["getSuccessorForOperands"]>,
  AttrSizedOperandSegments, Pure, Terminator
]> {
  let summary = "A flattened version of cir.switch";

  let description = [{
    The `cir.switch.flat` operation is a region-less and simplified
    version of the `cir.switch`.
    Its representation is closer to LLVM IR dialect
    than the C/C++ language feature.
  }];

  let arguments = (ins
    CIR_IntType:$condition,
    Variadic<AnyType>:$defaultOperands,
    VariadicOfVariadic<AnyType, "case_operand_segments">:$caseOperands,
    ArrayAttr:$caseValues,
    DenseI32ArrayAttr:$case_operand_segments
  );

  let successors = (successor
    AnySuccessor:$defaultDestination,
    VariadicSuccessor<AnySuccessor>:$caseDestinations
  );

  let assemblyFormat = [{
    $condition `:` type($condition) `,`
    $defaultDestination (`(` $defaultOperands^ `:` type($defaultOperands) `)`)?
    custom<SwitchFlatOpCases>(ref(type($condition)), $caseValues,
                              $caseDestinations, $caseOperands,
                              type($caseOperands))
    attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$condition,
      "mlir::Block *":$defaultDestination,
      "mlir::ValueRange":$defaultOperands,
      CArg<"llvm::ArrayRef<llvm::APInt>", "{}">:$caseValues,
      CArg<"mlir::BlockRange", "{}">:$caseDestinations,
      CArg<"llvm::ArrayRef<mlir::ValueRange>", "{}">:$caseOperands)>
  ];
}

//===----------------------------------------------------------------------===//
// BrOp
//===----------------------------------------------------------------------===//

def CIR_BrOp : CIR_Op<"br",[
  DeclareOpInterfaceMethods<BranchOpInterface, ["getSuccessorForOperands"]>,
  Pure, Terminator, LoopHintsRequireLoopId, LoopHintsNotVectorized
]> {
  let summary = "Unconditional branch";
  let description = [{
    The `cir.br` branches unconditionally to a block. Used to represent C/C++
    goto's and general block branching.

    Note that for source level `goto`'s crossing scope boundaries, those are
    usually represented with the "symbolic" `cir.goto` operation.

    When a loop is flattened, the optional `loop_id` and `loop_hints`
    attributes are placed on the branches that form the loop's back edge (see
    `cir.brcond`).

    Example:

    ```
      ...
        cir.br ^bb3
      ^bb3:
        cir.return
    ```
  }];

  let builders = [
    OpBuilder<(ins "mlir::Block *":$dest,
              CArg<"mlir::ValueRange", "{}">:$destOperands), [{
      $_state.addSuccessors(dest);
      $_state.addOperands(destOperands);
    }]>
  ];

  let arguments = (ins Variadic<CIR_AnyType>:$destOperands,
                       OptionalAttr<AnyDistinctAttr>:$loop_id,
                       OptionalAttr<CIR_LoopHintAttr>:$loop_hints);
  let successors = (successor AnySuccessor:$dest);
  let assemblyFormat = [{
    $dest (`(` $destOperands^ `:` type($destOperands) `)`)?
    (`loop_id` $loop_id^)? (`loop_hints` $loop_hints^)? attr-dict
  }];

  let hasCanonicalizeMethod = 1;
}

//===----------------------------------------------------------------------===//
// GotoOp
//===----------------------------------------------------------------------===//

def CIR_GotoOp : CIR_Op<"goto", [Terminator]> {
  let description = [{

  Transfers control to the specified `label`. This requires a corresponding
  `cir.label` to exist and is used by to represent source level `goto`s
  that jump across region boundaries. Alternatively, `cir.br` is used to
  construct goto's that don't violate such boundaries.

  `cir.goto` is completely symbolic (i.e. it "jumps" on a label that isn't
  yet materialized) and should be taken into account by passes and analysis
  when deciding if it's safe to make some assumptions about a given region
  or basic block.

  Example:
  ```C++
    int test(int x) {
      if (x)
        goto label;
      {
        x = 10;
    label:
        return x;
      }
    }
  ```

  ```
    cir.scope {  // REGION #1
      %2 = cir.load %0 : !cir.ptr<!s32i>, !s32i
      %3 = cir.cast int_to_bool %2 : !s32i -> !cir.bool
      cir.if %3 {
        cir.goto "label"
      }
      }
      cir.scope {  // REGION #2
        %2 = cir.const #cir.int<10> : !s32i
        cir.store %2, %0 : !s32i, !cir.ptr<!s32i>
        cir.br ^bb1
      ^bb1:  // pred: ^bb0
        cir.label "label"
        %3 = cir.load %0 : !cir.ptr<!s32i>, !s32i
        cir.store %3, %1 : !s32i, !cir.ptr<!s32i>
        %4 = cir.load %1 : !cir.ptr<!s32i>, !s32i
        cir.return %4 : !s32i
      }
      cir.unreachable
  ```
  }];
  let arguments = (ins CIR_LabelAttr:$label);
  let assemblyFormat = [{ $label attr-dict }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// IndirectGotoOp
//===----------------------------------------------------------------------===//

def CIR_IndirectGotoOp : CIR_Op<"indirect_goto", [Terminator]> {
  let summary = "Symbolic indirect goto";
  let description = [{
    Transfers control to the block whose address is held in `$addr`, the
    void-pointer value of a `goto *expr;` (the GNU computed-goto extension).
    Like `cir.goto`, it is symbolic: it references no successor block, so it is
    valid inside any region even before `FlattenCFG` merges nested scopes.
    `GotoSolver` runs after `FlattenCFG` and rewrites each `cir.indirect_goto`
    into a `cir.br` to a shared block holding a `cir.indirect_br` over every
    address-taken label.

    Example:

    ```mlir
      %0 = cir.load %p : !cir.ptr<!cir.ptr<!void>>, !cir.ptr<!void>
      cir.indirect_goto %0 : !cir.ptr<!void>
    ```
  }];

  let arguments = (ins CIR_VoidPtrType:$addr);
  let assemblyFormat = [{ $addr `:` qualified(type($addr)) attr-dict }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// LabelOp
//===----------------------------------------------------------------------===//

// The LabelOp has AlwaysSpeculatable trait in order to not to be swept
// by canonicalizer
def CIR_LabelOp : CIR_Op<"label", [AlwaysSpeculatable]> {
  let description = [{
    An identifier which may be referred by cir.goto operation
  }];
  let arguments = (ins CIR_LabelAttr:$label);
  let assemblyFormat = [{ $label attr-dict }];
  let hasVerifier = 1;

  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "LLVMBlockAddressInfo &":$blockInfoAddr)>;
}

//===----------------------------------------------------------------------===//
// Unary Operations
//===----------------------------------------------------------------------===//

// Base class for all CIR unary operations.
// `type` constrains the input/result type.
class CIR_UnaryOp<string mnemonic, Type type, list<Trait> traits = []>
    : CIR_Op<mnemonic, !listconcat([
        Pure, SameOperandsAndResultType,
        DeclareOpInterfaceMethods<CIR_UnaryOpInterface>
      ], traits)>
{
  dag commonArgs = (ins type:$input);

  let arguments = commonArgs;

  let results = (outs type:$result);

  let assemblyFormat = [{
    $input `:` type($input) attr-dict
  }];
}

// Base class for unary ops that support the nsw (no signed wrap) flag.
class CIR_UnaryOpWithOverflowFlag<string mnemonic, Type type,
                                   list<Trait> traits = []>
    : CIR_UnaryOp<mnemonic, type, traits>
{
  let arguments = (ins type:$input, UnitProp:$no_signed_wrap);

  let assemblyFormat = [{
    (`nsw` $no_signed_wrap^)?
    $input `:` type($input) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// IncOp
//===----------------------------------------------------------------------===//

def CIR_IncOp
    : CIR_UnaryOpWithOverflowFlag<"inc", CIR_AnyIntOrVecOfIntType> {
  let summary = "Increment an integer by one";
  let description = [{
    The `cir.inc` operation increments the operand by one. The operand and
    result must have the same type.

    The optional `nsw` (no signed wrap) attribute indicates that the result
    is poison if signed overflow occurs.

    Example:

    ```
    %1 = cir.inc %0 : !s32i
    %3 = cir.inc nsw %2 : !s32i
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// DecOp
//===----------------------------------------------------------------------===//

def CIR_DecOp
    : CIR_UnaryOpWithOverflowFlag<"dec", CIR_AnyIntOrVecOfIntType> {
  let summary = "Decrement an integer by one";
  let description = [{
    The `cir.dec` operation decrements the operand by one. The operand and
    result must have the same type.

    The optional `nsw` (no signed wrap) attribute indicates that the result
    is poison if signed overflow occurs.

    Example:

    ```
    %1 = cir.dec %0 : !s32i
    %3 = cir.dec nsw %2 : !s32i
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// MinusOp
//===----------------------------------------------------------------------===//

def CIR_MinusOp
    : CIR_UnaryOpWithOverflowFlag<"minus", CIR_AnyIntOrVecOfIntOrBoolType> {
  let summary = "Integer unary minus (negation)";
  let description = [{
    The `cir.minus` operation negates the operand. The operand and result
    must have the same type.

    The optional `nsw` (no signed wrap) attribute indicates that the result
    is poison if signed overflow occurs (e.g. negating the minimum signed
    integer).

    Example:

    ```
    %1 = cir.minus %0 : !s32i
    %3 = cir.minus nsw %2 : !s32i
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// NotOp
//===----------------------------------------------------------------------===//

def CIR_NotOp : CIR_UnaryOp<"not", CIR_AnyBitwiseType, [Involution]> {
  let summary = "Bitwise NOT / logical NOT";
  let description = [{
    The `cir.not` operation performs a bitwise NOT on integer types or a
    logical NOT on boolean types. The operand and result must have the same
    type.

    Example:

    ```
    %1 = cir.not %0 : !s32i
    %3 = cir.not %2 : !cir.bool
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// FNegOp
//===----------------------------------------------------------------------===//

def CIR_FNegOp : CIR_UnaryOp<"fneg", CIR_AnyFloatOrVecOfFloatType> {
  let summary = "Floating-point negation";
  let description = [{
    The `cir.fneg` operation negates the operand. The operand and result must
    have the same type.

    The optional `fastmath_flags` attribute holds the fast-math flags of the
    operation.

    Example:

    ```
    %1 = cir.fneg %0 : !cir.float
    %3 = cir.fneg %2 : !cir.double
    %5 = cir.fneg %4 : !cir.vector<4 x !cir.float>
    ```
  }];

  let arguments = !con(commonArgs, (ins
      OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags));

  let assemblyFormat = [{
    $input `:` type($input) prop-dict attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$input), [{
      build($_builder, $_state, input, cir::FastMathFlagsAttr{});
    }]>
  ];

  let hasFolder = 1;

  let llvmOp = "FNegOp";
}

//===----------------------------------------------------------------------===//
// FreezeOp
//===----------------------------------------------------------------------===//

def CIR_FreezeOp : CIR_Op<"freeze", [Pure, SameOperandsAndResultType]> {
  let summary = "Stop propagation of undef and poison values";
  let description = [{
    The `cir.freeze` operation takes a single operand and returns a value of the
    same type. If the operand is a poison or undef value, `cir.freeze` returns
    an arbitrary, but fixed, value of the operand type. Otherwise it returns
    the operand unchanged.

    Example:

    ```mlir
    %1 = cir.freeze %0 : !s32i
    ```
  }];

  let arguments = (ins CIR_AnyType:$input);
  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    $input `:` type($input) attr-dict
  }];

  let llvmOp = "FreezeOp";
}

//===----------------------------------------------------------------------===//
// BrCondOp
//===----------------------------------------------------------------------===//

def CIR_BrCondOp : CIR_Op<"brcond", [
  DeclareOpInterfaceMethods<BranchOpInterface, ["getSuccessorForOperands"]>,
  Pure, Terminator, AttrSizedOperandSegments, LoopHintsRequireLoopId,
  LoopHintsNotVectorized
]> {
  let summary = "Conditional branch";
  let description = [{
    The `cir.brcond %cond, ^bb0, ^bb1` branches to 'bb0' block in case
    %cond (which must be a !cir.bool type) evaluates to true, otherwise
    it branches to 'bb1'.

    The optional `loop_id` and `loop_hints` attributes are attached to the
    `cir.br` and `cir.brcond` attributes during CFG flattening, which takes the
    hints/id from the original loop and applies it to the branch that targets
    the loop header. `loop_id` is a distinct attribute per-loop, so we can
    identify which branches come from the same loop. At the moment, the id is
    only used/generated for `loop_hints`, but is likely independently useful.

    Example:

    ```
      ...
        cir.brcond %a, ^bb3, ^bb4
      ^bb3:
        cir.return
      ^bb4:
        cir.yield
    ```
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$cond, "mlir::Block *":$destTrue,
               "mlir::Block *":$destFalse,
               CArg<"mlir::ValueRange", "{}">:$destOperandsTrue,
               CArg<"mlir::ValueRange", "{}">:$destOperandsFalse), [{
      build($_builder, $_state, cond, destOperandsTrue,
            destOperandsFalse, /*loop_id=*/nullptr, /*loop_hints=*/nullptr,
            destTrue, destFalse);
    }]>
  ];

  let arguments = (ins CIR_BoolType:$cond,
                       Variadic<CIR_AnyType>:$destOperandsTrue,
                       Variadic<CIR_AnyType>:$destOperandsFalse,
                       OptionalAttr<AnyDistinctAttr>:$loop_id,
                       OptionalAttr<CIR_LoopHintAttr>:$loop_hints);
  let successors = (successor AnySuccessor:$destTrue, AnySuccessor:$destFalse);
  let assemblyFormat = [{
    $cond
    $destTrue (`(` $destOperandsTrue^ `:` type($destOperandsTrue) `)`)?
    `,`
    $destFalse (`(` $destOperandsFalse^ `:` type($destOperandsFalse) `)`)?
    (`loop_id` $loop_id^)? (`loop_hints` $loop_hints^)? attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// IndirectBrOp
//===----------------------------------------------------------------------===//

def CIR_IndirectBrOp : CIR_Op<"indirect_br", [
  DeclareOpInterfaceMethods<BranchOpInterface>,
  SameVariadicOperandSize, Terminator, Pure
]> {
  let summary = "Indirect branch";
  let description = [{
    The `cir.indirectbr` operation represents an indirect branch to one of
    several possible successor blocks. The target block is computed from
    the value of the given address operand.

    This operation is typically generated when handling constructs like
    the GCC extension `&&label` combined with an indirect `goto *ptr;`.

    The `poison` attribute is used to mark an `indirectbr` that was created
    but is known to be invalid, for instance when a label address was
    taken but no indirect branch was ever emitted.

    Example:

    ```
      %0 = cir.block_address <@A, "A"> : !cir.ptr<!void>
      cir.indirectbr %0 poison : <!void>, [
      ^bb1
      ]
    ```
  }];

  let arguments = (ins
    CIR_VoidPtrType:$addr,
    UnitAttr:$poison,
    VariadicOfVariadic<AnyType, "operand_segments">:$succ_operands,
    DenseI32ArrayAttr:$operand_segments
    );

  let successors = (successor VariadicSuccessor<AnySuccessor>:$successors);
  let assemblyFormat = [{
    $addr ( `poison` $poison^ )? `:` qualified(type($addr)) `,`
    custom<IndirectBrOpSucessors>(ref(type($addr)),
                                  $successors,
                                  $succ_operands,
                                  type($succ_operands))
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Common loop op definitions
//===----------------------------------------------------------------------===//

class CIR_LoopOpBase<string mnemonic> : CIR_Op<mnemonic, [
  LoopOpInterface, NoRegionArguments, LoopHintsRequireLoopId,
  LoopHintsNotVectorized
]> {
  let extraClassDefinition = [{
    void $cppClass::getSuccessorRegions(
        mlir::RegionBranchPoint point,
        llvm::SmallVectorImpl<mlir::RegionSuccessor> &regions) {
      LoopOpInterface::getLoopOpSuccessorRegions(*this, point, regions);
    }
    ValueRange $cppClass::getSuccessorInputs(
        mlir::RegionSuccessor successor) {
      return LoopOpInterface::getLoopOpSuccessorInputs(*this, successor);
    }
    llvm::SmallVector<Region *> $cppClass::getLoopRegions() {
      return {&getBody()};
    }
  }];
}

//===----------------------------------------------------------------------===//
// While & DoWhileOp
//===----------------------------------------------------------------------===//

class CIR_WhileOpBase<string mnemonic> : CIR_LoopOpBase<mnemonic> {
  defvar isWhile = !eq(mnemonic, "while");
  let summary = "C/C++ " # !if(isWhile, "while", "do-while") # " loop";
  let builders = [
    OpBuilder<(ins "BuilderCallbackRef":$condBuilder,
                   "BuilderCallbackRef":$bodyBuilder), [{
        mlir::OpBuilder::InsertionGuard guard($_builder);
        $_builder.createBlock($_state.addRegion());
      }] # !if(isWhile, [{
        condBuilder($_builder, $_state.location);
        $_builder.createBlock($_state.addRegion());
        bodyBuilder($_builder, $_state.location);
      }], [{
        bodyBuilder($_builder, $_state.location);
        $_builder.createBlock($_state.addRegion());
        condBuilder($_builder, $_state.location);
      }])>
  ];
}

def CIR_WhileOp : CIR_WhileOpBase<"while"> {
  let arguments = (ins OptionalAttr<CIR_CleanupKindAttr>:$cleanupKind,
                       OptionalAttr<AnyDistinctAttr>:$loop_id,
                       OptionalAttr<CIR_LoopHintAttr>:$loop_hints);
  let regions = (region MinSizedRegion<1>:$cond, MinSizedRegion<1>:$body,
                        MaxSizedRegion<1>:$cleanup);
  let assemblyFormat = [{
    $cond `do` $body (`cleanup` enum($cleanupKind) $cleanup^)?
    (`loop_id` $loop_id^)? (`loop_hints` $loop_hints^)? attr-dict
  }];

  let description = [{
    Represents a C/C++ while loop. It consists of two or three regions:

     - `cond`: single block region with the loop's condition. Should be
     terminated with a `cir.condition` operation.
     - `body`: contains the loop body and an arbitrary number of blocks.
     - `cleanup`: optional region that runs on every per-iteration exit edge
     (condition-false exit, end-of-iteration, break/continue, and EH unwinding
     when the cleanup kind includes EH). This is used to destroy a condition
     variable whose lifetime is a single iteration. When present, it carries a
     cleanup kind matching `cir.cleanup.scope` (`normal` or `all`). Note that
     a `DoWhileOp` cannot contain a `cleanup` region.

    Example:

    ```
    cir.while {
      cir.condition(%cond)
    } do {
      cir.yield
    }

    cir.while {
      cir.condition(%cond)
    } do {
      cir.yield
    } cleanup all {
      cir.yield
    }
    ```
  }];

  let builders = [
    OpBuilder<(ins "BuilderCallbackRef":$condBuilder,
                   "BuilderCallbackRef":$bodyBuilder,
                   CArg<"BuilderCallbackRef", "nullptr">:$cleanupBuilder,
                   CArg<"cir::CleanupKind", "cir::CleanupKind::All">:$cleanupKind), [{
        mlir::OpBuilder::InsertionGuard guard($_builder);
        $_builder.createBlock($_state.addRegion());
        condBuilder($_builder, $_state.location);
        $_builder.createBlock($_state.addRegion());
        bodyBuilder($_builder, $_state.location);
        mlir::Region *cleanupRegion = $_state.addRegion();
        if (cleanupBuilder) {
          $_state.addAttribute(
              getCleanupKindAttrName($_state.name),
              cir::CleanupKindAttr::get($_builder.getContext(), cleanupKind));
          $_builder.createBlock(cleanupRegion);
          cleanupBuilder($_builder, $_state.location);
        }
      }]>
  ];

  let extraClassDeclaration = [{
    mlir::Region *maybeGetCleanup() {
      return getCleanup().empty() ? nullptr : &getCleanup();
    }
    cir::CleanupKindAttr maybeGetCleanupKind() {
      return getCleanupKindAttr();
    }
    llvm::SmallVector<mlir::Region *> getRegionsInExecutionOrder() {
      llvm::SmallVector<mlir::Region *> regions{&getCond(), &getBody()};
      if (mlir::Region *cleanup = maybeGetCleanup())
        regions.push_back(cleanup);
      return regions;
    }
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

def CIR_DoWhileOp : CIR_WhileOpBase<"do"> {
  let arguments = (ins OptionalAttr<AnyDistinctAttr>:$loop_id,
                       OptionalAttr<CIR_LoopHintAttr>:$loop_hints);
  let regions = (region MinSizedRegion<1>:$body, MinSizedRegion<1>:$cond);
  let assemblyFormat = [{
    $body `while` $cond (`loop_id` $loop_id^)? (`loop_hints` $loop_hints^)?
    attr-dict
  }];

  let extraClassDeclaration = [{
    mlir::Region &getEntry() { return getBody(); }
  }];

  let description = [{
    Represents a C/C++ do-while loop. Identical to `cir.while` but the
    condition is evaluated after the body. Because a variable cannot be
    declared in the condition of a do-while loop, this operation cannot
    have a `cleanup` region. A cleanup scope should be created within the
    body region for any variables within the loop that require cleanup.

    Example:

    ```
    cir.do {
      cir.break
    ^bb2:
      cir.yield
    } while {
      cir.condition(%cond)
    }
    ```
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// ForOp
//===----------------------------------------------------------------------===//

def CIR_ForOp : CIR_LoopOpBase<"for"> {
  let summary = "C/C++ for loop counterpart";
  let description = [{
    Represents a C/C++ for loop. It consists of three or four regions:

     - `cond`: single block region with the loop's condition. Should be
     terminated with a `cir.condition` operation.
     - `body`: contains the loop body and an arbitrary number of blocks.
     - `step`: single block region with the loop's step.
     - `cleanup`: optional region that runs on every per-iteration exit edge
     (condition-false exit, end-of-iteration after the step, break/continue,
     and EH unwinding when the cleanup kind includes EH). This is used to
     destroy a condition variable whose lifetime is a single iteration. When
     present, it carries a cleanup kind matching `cir.cleanup.scope` (`normal`
     or `all`).

    Example:

    ```
    cir.for : cond {
      cir.condition(%val)
    } body {
      cir.break
    ^bb2:
      cir.yield
    } step {
      cir.yield
    }

    cir.for : cond {
      cir.condition(%val)
    } body {
      cir.yield
    } step {
      cir.yield
    } cleanup all {
      cir.yield
    }
    ```
  }];

  let arguments = (ins OptionalAttr<CIR_CleanupKindAttr>:$cleanupKind,
                       OptionalAttr<AnyDistinctAttr>:$loop_id,
                       OptionalAttr<CIR_LoopHintAttr>:$loop_hints);
  let regions = (region MinSizedRegion<1>:$cond,
                        MinSizedRegion<1>:$body,
                        MinSizedRegion<1>:$step,
                        MaxSizedRegion<1>:$cleanup);
  let assemblyFormat = [{
    `:` `cond` $cond
    `body` $body
    `step` $step
    (`cleanup` enum($cleanupKind) $cleanup^)?
    (`loop_id` $loop_id^)?
    (`loop_hints` $loop_hints^)?
    attr-dict
  }];

  let builders = [
    OpBuilder<(ins "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$condBuilder,
                   "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$bodyBuilder,
                   "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$stepBuilder,
                   CArg<"llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>", "nullptr">:$cleanupBuilder,
                   CArg<"cir::CleanupKind", "cir::CleanupKind::All">:$cleanupKind), [{
        mlir::OpBuilder::InsertionGuard guard($_builder);

        // Build condition region.
        $_builder.createBlock($_state.addRegion());
        condBuilder($_builder, $_state.location);

        // Build body region.
        $_builder.createBlock($_state.addRegion());
        bodyBuilder($_builder, $_state.location);

        // Build step region.
        $_builder.createBlock($_state.addRegion());
        stepBuilder($_builder, $_state.location);

        // Build optional cleanup region.
        mlir::Region *cleanupRegion = $_state.addRegion();
        if (cleanupBuilder) {
          $_state.addAttribute(
              getCleanupKindAttrName($_state.name),
              cir::CleanupKindAttr::get($_builder.getContext(), cleanupKind));
          $_builder.createBlock(cleanupRegion);
          cleanupBuilder($_builder, $_state.location);
        }
      }]>
  ];

  let extraClassDeclaration = [{
    mlir::Region *maybeGetStep() { return &getStep(); }
    mlir::Region *maybeGetCleanup() {
      return getCleanup().empty() ? nullptr : &getCleanup();
    }
    cir::CleanupKindAttr maybeGetCleanupKind() {
      return getCleanupKindAttr();
    }
    llvm::SmallVector<mlir::Region *> getRegionsInExecutionOrder() {
      llvm::SmallVector<mlir::Region *> regions{&getCond(), &getBody(),
                                                &getStep()};
      if (mlir::Region *cleanup = maybeGetCleanup())
        regions.push_back(cleanup);
      return regions;
    }
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// CmpOp
//===----------------------------------------------------------------------===//

def CIR_CmpOpKind : CIR_I32Enum<"CmpOpKind", "compare operation kind", [
  I32EnumCase<"lt", 0>,
  I32EnumCase<"le", 1>,
  I32EnumCase<"gt", 2>,
  I32EnumCase<"ge", 3>,
  I32EnumCase<"eq", 4>,
  I32EnumCase<"ne", 5>,
  I32EnumCase<"one", 6>,
  I32EnumCase<"uno", 7>
]>;

def CIR_CmpOpKindAttr : CIR_EnumAttr<CIR_CmpOpKind, "cmp">;

def CIR_CmpOp : CIR_FenvOp<"cmp", [SameTypeOperands]> {
  let summary = "Compare two values and produce a boolean result";
  let description = [{
    The `cir.cmp` operation compares two operands of the same type and produces
    a `!cir.bool` result. It supports integral, boolean, floating-point, and
    pointer types.  Booleans (including enums with a boolean underlying type)
    are compared as unsigned integers.

    The following comparison predicates are available:

    - `lt`: less than
    - `le`: less than or equal
    - `gt`: greater than
    - `ge`: greater than or equal
    - `eq`: equal
    - `ne`: not equal
    - `one`: ordered and not equal (floating-point only)
    - `uno`: unordered (floating-point only, true if either operand is NaN)

    For floating-point comparisons, the predicate follows C semantics (e.g.
    NaN comparisons return false for all predicates except `ne`).
    The `one` and `uno` predicates are floating-point specific: `one` is
    ordered not-equal (false for NaN), `uno` tests if either operand is NaN.

    The optional `fenv` attribute describes constraints on the floating-point
    handling of the operation. It is only valid for floating-point
    comparisons.

    ```
    %0 = cir.cmp gt %1, %2 : !s32i
    %1 = cir.cmp eq %a, %b : !cir.ptr<!u8i>
    %2 = cir.cmp lt %x, %y : !cir.float fenv<>
    ```
  }];

  let prepend arguments = (ins
    CIR_CmpOpKindAttr:$kind,
    CIR_ComparableType:$lhs,
    CIR_ComparableType:$rhs
  );

  let results = (outs CIR_BoolType:$result);

  let assemblyFormat = [{
    enum($kind) $lhs `,` $rhs `:` type($lhs)
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "cir::CmpOpKind":$kind, "mlir::Value":$lhs,
                   "mlir::Value":$rhs), [{
      build($_builder, $_state, kind, lhs, rhs, cir::FenvAttr{});
    }]>,
    OpBuilder<(ins "mlir::Type":$result, "cir::CmpOpKind":$kind,
                   "mlir::Value":$lhs, "mlir::Value":$rhs), [{
      build($_builder, $_state, result, kind, lhs, rhs, cir::FenvAttr{});
    }]>
  ];

  let extraClassDeclaration = [{
    /// The comparison of `lhs` and `rhs` as a `#cir.bool`, when both are
    /// integer or boolean constants; null otherwise.
    // TODO: Make this the op's folder. That folds constant comparisons in
    // the default pipeline too.
    mlir::Attribute foldConstantOperands(mlir::Attribute lhs,
                                         mlir::Attribute rhs);
  }];

  let hasVerifier = 1;
  let isLLVMLoweringRecursive = true;
  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// FCmpOp
//===----------------------------------------------------------------------===//

def CIR_FCmpOpKind : CIR_I32Enum<"FCmpOpKind", "floating compare operation kind", [
  I32EnumCase<"_false", 0, "false">,
  I32EnumCase<"oeq", 1>,
  I32EnumCase<"ogt", 2>,
  I32EnumCase<"oge", 3>,
  I32EnumCase<"olt", 4>,
  I32EnumCase<"ole", 5>,
  I32EnumCase<"one", 6>,
  I32EnumCase<"ord", 7>,
  I32EnumCase<"ueq", 8>,
  I32EnumCase<"ugt", 9>,
  I32EnumCase<"uge", 10>,
  I32EnumCase<"ult", 11>,
  I32EnumCase<"ule", 12>,
  I32EnumCase<"une", 13>,
  I32EnumCase<"uno", 14>,
  I32EnumCase<"_true", 15, "true">
]>;

def CIR_FCmpOpKindAttr : CIR_EnumAttr<CIR_FCmpOpKind, "fcmp">;

def CIR_FCmpOp : CIR_FenvOp<"fcmp", [SameTypeOperands]> {
  let summary = "Compare two floating point values and produce a boolean result";
  let description = [{
    The `cir.fcmp` operation compares two operands of the same floating type and
    produces a `!cir.bool` result.

    The following comparison predicates are available:

    - `false`: no comparison, always returns false
    - `oeq`: ordered and equal
    - `ogt`: ordered and greater than
    - `oge`: ordered and greater than or equal
    - `olt`: ordered and less than
    - `ole`: ordered and less than or equal
    - `one`: ordered and not equal
    - `ord`: ordered (no nans)
    - `ueq`: unordered or equal
    - `ugt`: unordered or greater than
    - `uge`: unordered or greater than or equal
    - `ult`: unordered or less than
    - `ule`: unordered or less than or equal
    - `une`: unordered or not equal
    - `uno`: unordered (either nans)
    - `true`: no comparison, always returns true

    The optional `fenv` attribute describes constraints on the floating-point
    handling of the operation. It is only valid for floating-point
    comparisons.

    `signaling` attribute overrides whether a floating-point
    comparison raises an invalid exception for quiet NaN operands if fenv
    attribute is present.

    ```
    %0 = cir.fcmp olt %x, %y : !cir.float fenv<>
    ```
  }];

  let prepend arguments = (ins
    CIR_FCmpOpKindAttr:$kind,
    CIR_AnyFloatType:$lhs,
    CIR_AnyFloatType:$rhs,
    UnitAttr:$signaling
  );

  let results = (outs CIR_BoolType:$result);

  let assemblyFormat = [{
    enum($kind) $lhs `,` $rhs `:` type($lhs)
    (`signaling` $signaling^)?
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "cir::FCmpOpKind":$kind, "mlir::Value":$lhs,
                   "mlir::Value":$rhs), [{
      build($_builder, $_state, kind, lhs, rhs, /*signaling=*/false,
        cir::FenvAttr{});
    }]>,
    OpBuilder<(ins "mlir::Type":$result, "cir::FCmpOpKind":$kind,
                   "mlir::Value":$lhs, "mlir::Value":$rhs), [{
      build($_builder, $_state, result, kind, lhs, rhs, /*signaling=*/false,
        cir::FenvAttr{});
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Checked Binary Arithmetic Operations (with overflow)
//===----------------------------------------------------------------------===//

// Base class for binary arithmetic operations with overflow checking.
//
// Each op produces two SSA values: `result` is the arithmetic result truncated
// to its specified type, and `overflow` is a boolean indicating whether
// overflow occurred.
//
// The exact semantics are:
//   - `lhs` and `rhs` are promoted to an imaginary infinite-precision
//     integral type.
//   - The arithmetic operation is performed on the promoted operands.
//   - The infinite-precision result is truncated to the type of `result`.
//   - `overflow` is true if the truncated result differs from the
//     infinite-precision result.
//
// The type of `result` may differ from the operand type. This models C
// builtins like `__builtin_*_overflow` where operands and the result can
// have different widths or signedness.
class CIR_BinOpOverflow<string mnemonic, list<Trait> traits = []>
    : CIR_Op<mnemonic, !listconcat([Pure, SameTypeOperands], traits)> {

  let arguments = (ins
    CIR_IntType:$lhs,
    CIR_IntType:$rhs
  );

  let results = (outs CIR_AnyIntOrBoolType:$result, CIR_BoolType:$overflow);

  let assemblyFormat = [{
    $lhs `,` $rhs `:` qualified(type($lhs)) `->` qualified(type($result))
    attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$resultTy,
                   "mlir::Value":$lhs,
                   "mlir::Value":$rhs), [{
      auto overflowTy = cir::BoolType::get($_builder.getContext());
      build($_builder, $_state, resultTy, overflowTy, lhs, rhs);
    }]>
  ];

}

def CIR_AddOverflowOp : CIR_BinOpOverflow<"add.overflow", [Commutative]> {
  let summary = "Integer addition with overflow checking";
  let description = [{
    `cir.add.overflow` performs addition with overflow checking on integral
    operands. See `CIR_BinOpOverflow` for semantics.

    Example:

    ```
    %result, %overflow = cir.add.overflow %a, %b : !u32i -> !u32i
    %result, %overflow = cir.add.overflow %a, %b : !cir.int<s, 33> -> !s32i
    %result, %overflow = cir.add.overflow %a, %b : !s32i -> !cir.bool
    ```
  }];
}

def CIR_SubOverflowOp : CIR_BinOpOverflow<"sub.overflow"> {
  let summary = "Integer subtraction with overflow checking";
  let description = [{
    `cir.sub.overflow` performs subtraction with overflow checking on integral
    operands. See `CIR_BinOpOverflow` for semantics.

    Example:

    ```
    %result, %overflow = cir.sub.overflow %a, %b : !u32i -> !u32i
    ```
  }];
}

def CIR_MulOverflowOp : CIR_BinOpOverflow<"mul.overflow", [Commutative]> {
  let summary = "Integer multiplication with overflow checking";
  let description = [{
    `cir.mul.overflow` performs multiplication with overflow checking on
    integral operands. See `CIR_BinOpOverflow` for semantics.

    Example:

    ```
    %result, %overflow = cir.mul.overflow %a, %b : !u32i -> !u32i
    ```
  }];
}


//===----------------------------------------------------------------------===//
// Binary Arithmetic and Logic Operations
//===----------------------------------------------------------------------===//

// Base class for all CIR binary arithmetic/logic operations.
// `type` constrains the lhs/rhs/result type.
class CIR_BinaryOp<string mnemonic, Type type, list<Trait> traits = [],
                   bit hasNoMemoryEffect = 1>
    : CIR_Op<mnemonic, !listconcat(
      !if(hasNoMemoryEffect, [NoMemoryEffect], []), [
        SameOperandsAndResultType,
        DeclareOpInterfaceMethods<CIR_BinaryOpInterface>
      ], traits)>
{
  let arguments = (ins
    type:$lhs,
    type:$rhs
  );

  let results = (outs type:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `:` type($lhs) attr-dict
  }];
}

class CIR_BinaryOpWithOverflowFlags<string mnemonic, string llvmOpName,
                                    Type type, list<Trait> traits = []>
    : CIR_BinaryOp<mnemonic, type, traits>
{
  let append traits = [Pure];

  let append arguments = (ins
    DefaultValuedEnumProp<CIR_OverflowFlags, CIR_OFNone>:$overflow_flags
  );

  let hasFolder = 1;

  let assemblyFormat = [{
    ($overflow_flags^)? $lhs `,` $rhs `:` type($lhs) attr-dict
  }];

  let llvmOp = llvmOpName;
  let llvmOpProps = (ins $overflow_flags);
}

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//

def CIR_AddOp
    : CIR_BinaryOpWithOverflowFlags<"add", "AddOp",
                                    CIR_AnyIntOrVecOrMatrixOfIntType> {
  let summary = "Integer addition";
  let description = [{
    The `cir.add` operation performs addition on integer operands. Both
    operands and the result must have the same integer, vector-of-integer or
    matrix-of-integer type.

    The optional `nuw` (no unsigned wrap) and `nsw` (no signed wrap) flags
    indicate that the result is poison if unsigned or signed overflow occurs,
    respectively; both may be given as `nuw nsw`. Saturating addition is
    `cir.add.sat`.

    Example:

    ```
    %0 = cir.add %a, %b : !s32i
    %1 = cir.add nsw %a, %b : !s32i
    %2 = cir.add nuw nsw %a, %b : !s32i
    %3 = cir.add %va, %vb : !cir.vector<4 x !s32i>
    %4 = cir.add %ma, %mb : !cir.matrix<3 x 3 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//

def CIR_SubOp
    : CIR_BinaryOpWithOverflowFlags<"sub", "SubOp",
                                    CIR_AnyIntOrVecOrMatrixOfIntType> {
  let summary = "Integer subtraction";
  let description = [{
    The `cir.sub` operation performs subtraction on integer operands. Both
    operands and the result must have the same integer, vector-of-integer or
    matrix-of-integer type.

    The optional `nuw` (no unsigned wrap) and `nsw` (no signed wrap) flags
    indicate that the result is poison if unsigned or signed overflow occurs,
    respectively; both may be given as `nuw nsw`. Saturating subtraction is
    `cir.sub.sat`.

    Example:

    ```
    %0 = cir.sub %a, %b : !s32i
    %1 = cir.sub nsw %a, %b : !s32i
    %2 = cir.sub nuw nsw %a, %b : !s32i
    %3 = cir.sub %va, %vb : !cir.vector<4 x !s32i>
    %4 = cir.sub %ma, %mb : !cir.matrix<3 x 3 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// MulOp
//===----------------------------------------------------------------------===//

def CIR_MulOp
    : CIR_BinaryOpWithOverflowFlags<"mul", "MulOp",
                                    CIR_AnyIntOrVecOrMatrixOfIntType> {
  let summary = "Integer multiplication";
  let description = [{
    The `cir.mul` operation performs multiplication on integer operands. Both
    operands and the result must have the same integer or vector-of-integer
    or matrix-of-integer type.

    The optional `nuw` (no unsigned wrap) and `nsw` (no signed wrap) flags
    indicate that the result is poison if unsigned or signed overflow occurs,
    respectively; both may be given as `nuw nsw`.

    Example:

    ```
    %0 = cir.mul %a, %b : !s32i
    %1 = cir.mul nsw %a, %b : !s32i
    %2 = cir.mul nuw nsw %a, %b : !u32i
    %3 = cir.mul %va, %vb : !cir.vector<4 x !s32i>
    %4 = cir.mul %ma, %mb : !cir.matrix<3 x 3 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// AddSatOp / SubSatOp
//===----------------------------------------------------------------------===//

def CIR_AddSatOp
    : CIR_BinaryOp<"add.sat", CIR_AnyIntOrVecOrMatrixOfIntType, [Pure]> {
  let summary = "Saturating integer addition";
  let description = [{
    The `cir.add.sat` operation adds its integer operands and clamps the
    result to the range of the element type instead of wrapping. The clamp is
    signed or unsigned according to the element type; vectors and matrices
    saturate elementwise.

    Example:

    ```
    %0 = cir.add.sat %a, %b : !s32i
    %1 = cir.add.sat %va, %vb : !cir.vector<4 x !u8i>
    ```
  }];
}

def CIR_SubSatOp
    : CIR_BinaryOp<"sub.sat", CIR_AnyIntOrVecOrMatrixOfIntType, [Pure]> {
  let summary = "Saturating integer subtraction";
  let description = [{
    The `cir.sub.sat` operation subtracts its integer operands and clamps the
    result to the range of the element type instead of wrapping. The clamp is
    signed or unsigned according to the element type; vectors and matrices
    saturate elementwise.

    Example:

    ```
    %0 = cir.sub.sat %a, %b : !u32i
    %1 = cir.sub.sat %va, %vb : !cir.vector<4 x !s16i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// DivOp
//===----------------------------------------------------------------------===//

def CIR_DivOp : CIR_BinaryOp<"div", CIR_AnyIntOrVecOrMatrixOfIntType> {
  let summary = "Integer division";
  let description = [{
    The `cir.div` operation performs division on integer operands. Both
    operands and the result must have the same integer or vector-of-integer
    or matrix-of-integer type.

    When constant folded, division by zero, and `INT_MIN / -1` results in a
    `cir.poison` value.

    Example:

    ```
    %0 = cir.div %a, %b : !s32i
    %1 = cir.div %a, %b : !u32i
    %2 = cir.div %va, %vb : !cir.vector<4 x !s32i>
    %3 = cir.div %ma, %mb : !cir.matrix<3 x 3 x !s32i>
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// RemOp
//===----------------------------------------------------------------------===//

def CIR_RemOp : CIR_BinaryOp<"rem", CIR_AnyIntOrVecOfIntType> {
  let summary = "Integer remainder";
  let description = [{
    The `cir.rem` operation computes the remainder of division on integer
    operands. Both operands and the result must have the same integer or
    vector-of-integer type.

    When constant folded, division by zero, and `INT_MIN % -1` results in a
    `cir.poison` value.

    Example:

    ```
    %0 = cir.rem %a, %b : !s32i
    %1 = cir.rem %a, %b : !u32i
    %2 = cir.rem %va, %vb : !cir.vector<4 x !s32i>
    ```
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Floating-Point Binary Arithmetic Operations
//===----------------------------------------------------------------------===//

// Base class for floating-point binary arithmetic operations. The lhs, rhs,
// and result must all be the same floating-point scalar or vector type.
//
// The optional `fenv` attribute describes constraints on the floating-point
// handling of the operation. The optional `fastmath_flags` attribute holds the
// fast-math flags of the operation.
class CIR_FPBinaryOp<string mnemonic, list<Trait> traits = [],
                     Type type = CIR_AnyFloatOrVecOfFloatType>
    : CIR_BinaryOp<mnemonic, type,
                   !listconcat(CIR_FenvOpTraits, traits),
                   CIR_DynamicMemoryEffects> {
  let append arguments = (ins
    OptionalAttr<CIR_FenvAttr>:$fenv,
    OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags
  );
  let assemblyFormat = [{
    $lhs `,` $rhs `:` type($lhs) (`fenv` `` $fenv^)? prop-dict attr-dict
  }];

  let constrainedLLVMIntrinsic = mnemonic;

  let builders = [
    OpBuilder<(ins "mlir::Value":$lhs, "mlir::Value":$rhs), [{
      build($_builder, $_state, lhs, rhs, cir::FenvAttr{},
            cir::FastMathFlagsAttr{});
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// FAddOp
//===----------------------------------------------------------------------===//

def CIR_FAddOp
    : CIR_FPBinaryOp<"fadd", [], CIR_AnyFloatOrVecOrMatrixOfFloatType> {
  let summary = "Floating-point addition";
  let description = [{
    The `cir.fadd` operation performs floating-point addition on its operands.
    Both operands and the result must have the same floating-point scalar,
    vector-of-float or matrix-of-float type.

    Example:

    ```
    %0 = cir.fadd %a, %b : !cir.float
    %1 = cir.fadd %a, %b : !cir.double
    %2 = cir.fadd %va, %vb : !cir.vector<4 x !cir.float>
    %3 = cir.fadd %ma, %mb : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let llvmOp = "FAddOp";
}

//===----------------------------------------------------------------------===//
// FSubOp
//===----------------------------------------------------------------------===//

def CIR_FSubOp
    : CIR_FPBinaryOp<"fsub", [], CIR_AnyFloatOrVecOrMatrixOfFloatType> {
  let summary = "Floating-point subtraction";
  let description = [{
    The `cir.fsub` operation performs floating-point subtraction on its
    operands. Both operands and the result must have the same floating-point
    scalar vector-of-float or matrix-of-float type.


    Example:

    ```
    %0 = cir.fsub %a, %b : !cir.float
    %1 = cir.fsub %a, %b : !cir.double
    %2 = cir.fsub %va, %vb : !cir.vector<4 x !cir.float>
    %3 = cir.fsub %ma, %mb : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let llvmOp = "FSubOp";
}

//===----------------------------------------------------------------------===//
// FMulOp
//===----------------------------------------------------------------------===//

def CIR_FMulOp : CIR_FPBinaryOp<"fmul", [], CIR_AnyFloatOrVecOrMatrixOfFloatType> {
  let summary = "Floating-point multiplication";
  let description = [{
    The `cir.fmul` operation performs floating-point multiplication on its
    operands. Both operands and the result must have the same floating-point
    scalar or vector-of-float type.

    Example:

    ```
    %0 = cir.fmul %a, %b : !cir.float
    %1 = cir.fmul %a, %b : !cir.double
    %2 = cir.fmul %va, %vb : !cir.vector<4 x !cir.float>
    ```
  }];

  let llvmOp = "FMulOp";
}

//===----------------------------------------------------------------------===//
// FDivOp
//===----------------------------------------------------------------------===//

def CIR_FDivOp : CIR_FPBinaryOp<"fdiv", [], CIR_AnyFloatOrVecOrMatrixOfFloatType> {
  let summary = "Floating-point division";
  let description = [{
    The `cir.fdiv` operation performs floating-point division on its operands.
    Both operands and the result must have the same floating-point scalar or
    ector-of-float or matrix-of-float type.

    Example:

    ```
    %0 = cir.fdiv %a, %b : !cir.float
    %1 = cir.fdiv %a, %b : !cir.double
    %2 = cir.fdiv %va, %vb : !cir.vector<4 x !cir.float>
    %3 = cir.fdiv %ma, %mb : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let llvmOp = "FDivOp";
}

//===----------------------------------------------------------------------===//
// FRemOp
//===----------------------------------------------------------------------===//

def CIR_FRemOp : CIR_FPBinaryOp<"frem"> {
  let summary = "Floating-point remainder";
  let description = [{
    The `cir.frem` operation computes the floating-point remainder of its
    operands. Both operands and the result must have the same floating-point
    scalar or vector-of-float type.

    Example:

    ```
    %0 = cir.frem %a, %b : !cir.float
    %1 = cir.frem %a, %b : !cir.double
    %2 = cir.frem %va, %vb : !cir.vector<4 x !cir.float>
    ```
  }];

  let llvmOp = "FRemOp";
}

//===----------------------------------------------------------------------===//
// AndOp
//===----------------------------------------------------------------------===//

def CIR_AndOp : CIR_BinaryOp<"and", CIR_AnyBitwiseType, [
  Commutative, Idempotent
]> {
  let summary = "Bitwise AND";
  let description = [{
    The `cir.and` operation performs a bitwise AND on integer operands.
    Both operands and the result must have the same integer type.
    
    Example:

    ```
    %0 = cir.and %a, %b : !s32i
    %1 = cir.and %a, %b : !cir.bool
    ```
  }];

  let llvmOp = "AndOp";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// OrOp
//===----------------------------------------------------------------------===//

def CIR_OrOp : CIR_BinaryOp<"or", CIR_AnyBitwiseType, [
  Commutative, Idempotent
]> {
  let summary = "Bitwise OR";
  let description = [{
    The `cir.or` operation performs a bitwise OR on integer operands.
    Both operands and the result must have the same integer type.
    
    Example:

    ```
    %0 = cir.or %a, %b : !s32i
    %1 = cir.or %a, %b : !cir.bool
    ```
  }];

  let llvmOp = "OrOp";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// XorOp
//===----------------------------------------------------------------------===//

def CIR_XorOp : CIR_BinaryOp<"xor", CIR_AnyBitwiseType, [Commutative]> {
  let summary = "Bitwise XOR";
  let description = [{
    The `cir.xor` operation performs a bitwise XOR on integer operands.
    Both operands and the result must have the same integer type.

    Example:

    ```
    %0 = cir.xor %a, %b : !s32i
    %1 = cir.xor %a, %b : !cir.bool
    ```
  }];

  let llvmOp = "XOrOp";
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// MaxOp
//===----------------------------------------------------------------------===//

def CIR_MaxOp : CIR_BinaryOp<"max", CIR_AnyIntOrVecOfIntType, [
  Commutative, Idempotent
]> {
  let summary = "Integer maximum";
  let description = [{
    The `cir.max` operation computes the maximum of two integer operands.
    Both operands and the result must have the same integer type or vector of
    integer type.

    Example:

    ```
    %0 = cir.max %a, %b : !s32i
    %1 = cir.max %a, %b : !u32i
    %2 = cir.max %a, %b : !cir.vector<4 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// MinOp
//===----------------------------------------------------------------------===//

def CIR_MinOp : CIR_BinaryOp<"min", CIR_AnyIntOrVecOfIntType, [
  Commutative, Idempotent
]> {
  let summary = "Integer minimum";
  let description = [{
    The `cir.min` operation computes the minimum of two integer operands.
    Both operands and the result must have the same integer type or vector of
    integer type.

    Example:

    ```
    %0 = cir.min %a, %b : !s32i
    %1 = cir.min %a, %b : !u32i
    %2 = cir.min %a, %b : !cir.vector<4 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// ShiftOp
//===----------------------------------------------------------------------===//

def CIR_ShiftOp : CIR_Op<"shift", [Pure]> {
  let summary = "Shift";
  let description = [{
    The `cir.shift` operation performs a bitwise shift, either to the left or to
    the right, based on the first operand. The second operand specifies the
    value to be shifted, and the third operand determines the number of
    positions by which the shift is applied, They must be either all vector of
    integer type, or all integer type. If they are vectors, each vector element of
    the shift target is shifted by the corresponding shift amount in
    the shift amount vector.

    When constant folded, negative shift amounts, or amounts greater than the bit
    width of `lhs` result in a `cir.poison` value.

    ```
    %res = cir.shift(left, %lhs : !u64i, %amount : !s32i) -> !u64i
    %new_vec = cir.shift(left, %lhs : !cir.vector<2 x !s32i>, %rhs :
        !cir.vector<2 x !s32i>) -> !cir.vector<2 x !s32i>
    ```
  }];

  let arguments = (ins
    CIR_AnyIntOrVecOfIntType:$value,
    CIR_AnyIntOrVecOfIntType:$amount,
    UnitAttr:$isShiftleft
  );

  let results = (outs CIR_AnyIntOrVecOfIntType:$result);

  let assemblyFormat = [{
    `(`
      (`left` $isShiftleft^) : (```right`)?
      `,` $value `:` type($value)
      `,` $amount `:` type($amount)
    `)` `->` type($result) attr-dict
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// SelectOp
//===----------------------------------------------------------------------===//

def CIR_SelectOp : CIR_Op<"select", [
  Pure, AllTypesMatch<["true_value", "false_value", "result"]>
]> {
  let summary = "Yield one of two values based on a boolean value";
  let description = [{
    The `cir.select` operation takes three operands. The first operand
    `condition` is either a boolean value of type `!cir.bool` or a boolean
    vector of type `!cir.bool`.  The second and the third operand can be of
    any CIR types, but their types must be the same. If the first operand 
    is `true`, the operation yields its second operand. Otherwise, the
    operation yields its third operand.

    In the case where the first operand is a boolean vector, then the second 
    and third operand needs to also be of some vectors of the same type to
    each other and that the number of elements of all three operands needs to 
    be the same as well.

    Example:

    ```
    %0 = cir.const #cir.bool<true> : !cir.bool
    %1 = cir.const #cir.int<42> : !s32i
    %2 = cir.const #cir.int<72> : !s32i
    %3 = cir.select if %0 then %1 else %2 : (!cir.bool, !s32i, !s32i) -> !s32i
    ```
  }];

  let arguments = (ins 
    CIR_ScalarOrVectorOf<CIR_BoolType>:$condition,
    CIR_AnyType:$true_value,
    CIR_AnyType:$false_value
  );

  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    `if` $condition `then` $true_value `else` $false_value
    `:` `(`
      qualified(type($condition)) `,`
      qualified(type($true_value)) `,`
      qualified(type($false_value))
    `)` `->` qualified(type($result)) attr-dict
  }];

  let hasFolder = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// TernaryOp
//===----------------------------------------------------------------------===//

def CIR_TernaryOp : CIR_EnterAnyRegionBranchOpBase<"ternary", [
  DeclareOpInterfaceMethods<PromotableRegionOpInterface>,
  RecursivelySpeculatable, AutomaticAllocationScope, NoRegionArguments
], ["getEntrySuccessorRegions"]> {
  let summary = "The `cond ? a : b` C/C++ ternary operation";
  let description = [{
    The `cir.ternary` operation represents C/C++ ternary, much like a `select`
    operation. The first argument is a `cir.bool` condition to evaluate, followed
    by two regions to execute (true or false). This is different from `cir.if`
    since each region is one block sized and the `cir.yield` closing the block
    scope should have one argument.

    `cir.ternary` also represents the GNU binary conditional operator ?: which
    reuses the parent operation for both the condition and the true branch to
    evaluate it only once.

    Example:

    ```
    // cond = a && b;

    %x = cir.ternary (%cond, true_region {
      ...
      cir.yield %a : i32
    }, false_region {
      ...
      cir.yield %b : i32
    }) -> i32
    ```
  }];
  let arguments = (ins CIR_BoolType:$cond);
  let regions = (region AnyRegion:$trueRegion,
                        AnyRegion:$falseRegion);
  let results = (outs Optional<CIR_AnyType>:$result);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "mlir::Value":$cond,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$trueBuilder,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$falseBuilder)
      >
  ];

  let assemblyFormat = [{
    `(` $cond `,`
      `true` $trueRegion `,`
      `false` $falseRegion
    `)` `:` functional-type(operands, results) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// GlobalOp
//===----------------------------------------------------------------------===//

// Linkage types. This is currently a replay of llvm/IR/GlobalValue.h, this is
// currently handy as part of forwarding appropriate linkage types for LLVM
// lowering, specially useful for C++ support.

/// An enumeration for the kinds of linkage for global values.
def CIR_GlobalLinkageKind : CIR_I32Enum<
  "GlobalLinkageKind", "linkage kind", [
    // Externally visible function
    I32EnumCase<"ExternalLinkage", 0, "external">,
    // Available for inspection, not emission.
    I32EnumCase<"AvailableExternallyLinkage", 1, "available_externally">,
    // Keep one copy of function when linking (inline)
    I32EnumCase<"LinkOnceAnyLinkage", 2, "linkonce">,
    // Same, but only replaced by something equivalent.
    I32EnumCase<"LinkOnceODRLinkage", 3, "linkonce_odr">,
    // Keep one copy of named function when linking (weak)
    I32EnumCase<"WeakAnyLinkage", 4, "weak">,
    // Same, but only replaced by something equivalent.
    I32EnumCase<"WeakODRLinkage", 5, "weak_odr">,
    // Special purpose, only applies to global arrays
    I32EnumCase<"AppendingLinkage", 6, "appending">,
    // Rename collisions when linking (static functions).
    I32EnumCase<"InternalLinkage", 7, "internal">,
    // Like Internal, but omit from symbol table, prefix it with
    // "cir_" to prevent clash with MLIR's symbol "private".
    I32EnumCase<"PrivateLinkage", 8, "cir_private">,
    // ExternalWeak linkage description.
    I32EnumCase<"ExternalWeakLinkage", 9, "extern_weak">,
    // Tentative definitions.
    I32EnumCase<"CommonLinkage", 10, "common">
]>;

def CIR_GlobalLinkageKindAttr
    : CIR_EnumAttr<CIR_GlobalLinkageKind, "linkage">;

// TODO(CIR): For starters, cir.global has only name and type.  The other
// properties of a global variable will be added over time as more of ClangIR
// is upstreamed.

def CIR_TLSModel : CIR_I32Enum<"TLSModel", "TLS model", [
  I32EnumCase<"GeneralDynamic", 1, "tls_dyn">,
  I32EnumCase<"LocalDynamic", 2, "tls_local_dyn">,
  I32EnumCase<"InitialExec", 3, "tls_init_exec">,
  I32EnumCase<"LocalExec", 4, "tls_local_exec">
]>;

def CIR_TLSModelAttr: CIR_EnumAttr<CIR_TLSModel, "tls_model"> {
  let description = [{
     The TLS mode for the global, which comes from either the
    `tls_model` attribute, or `-ftls-model` flag.
  }];
}

def CIR_GlobalOp : CIR_RegionBranchOpBase<"global", [
  SymbolName, SymbolVisibility,
  DeclareOpInterfaceMethods<CIRGlobalValueInterface>,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>,
  NoRegionArguments
]> {
  let summary = "Declare or define a global variable";
  let description = [{
    The `cir.global` operation declares or defines a named global variable.

    The backing memory for the variable is allocated statically and is
    described by the type of the variable.

    The `linkage` tracks C/C++ linkage types, currently very similar to LLVM's.
    Symbol visibility in `sym_visibility` is defined in terms of MLIR's visibility
    and verified to be in accordance to `linkage`.

    The `unnamed_addr` attribute indicates that the address of the global is
    not significant, only its contents are. Such globals may be merged with
    other globals that have identical contents. It is lowered to LLVM's
    `unnamed_addr` (as opposed to `local_unnamed_addr`).

    The `dynamic_init_guard` attribute indicates that this global requires
    guarded dynamic initialization via the Itanium `__cxa_guard_*` protocol
    (e.g., C++ static local variables with non-constant initializers, or
    namespace-scope variables with vague linkage such as weak/linkonce_odr
    inline variables). It contains the mangled name of the guard variable.

    The `strictfp` attribute indicates that the dynamic initialization emitted
    into the `ctorRegion`/`dtorRegion` runs under a constrained floating-point
    environment. LoweringPrepare forwards it to the `strictfp` attribute of the
    generated `__cxx_global_var_init` function.

    The `init_priority` attribute records the priority specified by a
    C++ `init_priority` attribute on the source variable declaration.
    LoweringPrepare uses it to place the dynamic initializer emitted from
    `ctorRegion` into a priority-specific `_GLOBAL__I_<priority>` function
    instead of the default `_GLOBAL__sub_I_*` function.

    The `type_metadata` attribute holds `!type` entries, see
    `#cir.type_metadata`.

    The `sanitizer_metadata` attribute controls sanitizer instrumentation of
    the global, see `SanitizerMetadataAttr`.

    The `partition` attribute contains the ELF linking partition that can be
    used later byt he linker to split some global variables into separate
    outputs.
  }];

  // Note that both sym_name and sym_visibility are tied to Symbol trait.
  // TODO: sym_visibility can possibly be represented by implementing the
  // necessary Symbol's interface in terms of linkage instead.
  let arguments = (ins SymbolNameAttr:$sym_name,
                       DefaultValuedEnumProp<
                        CIR_VisibilityKind, CIR_VisibilityDefault
                       >:$global_visibility,
                       OptionalAttr<StrAttr>:$sym_visibility,
                       TypeAttr:$sym_type,
                       CIR_GlobalLinkageKindAttr:$linkage,
                       OptionalAttr<MemorySpaceAttrInterface>:$addr_space,
                       OptionalAttr<CIR_TLSModelAttr>:$tls_model,
                       OptionalAttr<CIR_ThreadLocalGlobalWrapperInitAttr>:$tls_refs,
                       OptionalAttr<AnyAttr>:$initial_value,
                       OptionalAttr<StrAttr>:$comdat,
                       UnitProp:$constant,
                       UnitProp:$dso_local,
                       UnitAttr:$unnamed_addr,
                       OptionalAttr<CIR_DynamicInitGuardAttr>:$dynamic_init_guard,
                       OptionalAttr<CIR_AlignmentAttr>:$alignment,
                       OptionalAttr<ASTVarDeclInterface>:$ast,
                       OptionalAttr<CIR_DynamicInitInfoAttr>:$dynamic_init_info,
                       OptionalAttr<StrAttr>:$section,
                       OptionalAttr<CIR_AnnotationArrayAttr>:$annotations,
                       OptionalAttr<CIR_TypeMetadataArrayAttr>:$type_metadata,
                       OptionalAttr<FlatSymbolRefAttr>:$aliasee,
                       UnitAttr:$strictfp,
                       OptionalAttr<I32Attr>:$init_priority,
                       OptionalAttr<CIR_SanitizerMetadataAttr>:$sanitizer_metadata,
                       OptionalAttr<StrAttr>:$partition,
                       OptionalAttr<CIR_VCallVisibilityAttr>:$vcall_visibility
                       );

  let regions = (region MaxSizedRegion<1>:$ctorRegion,
                        MaxSizedRegion<1>:$dtorRegion);

  let assemblyFormat = [{
    ($sym_visibility^)?
    ($global_visibility^)?
    (`constant` $constant^)?
    enum($linkage)
    custom<ComdatName>($comdat)
    (`tls_model` `=` enum($tls_model)^)?
    (`tls_refs` `=` $tls_refs^)?
    (`dso_local` $dso_local^)?
    (`unnamed_addr` $unnamed_addr^)?
    (`dynamic_init_guard` `` $dynamic_init_guard^)?
    (` ` custom<GlobalMemorySpace>($addr_space)^ )?
    $sym_name
    (`alias` `(` $aliasee^ `)`)?
    custom<GlobalOpTypeAndInitialValue>($sym_type, $initial_value,
                                        $ctorRegion, $dtorRegion)
    ($annotations^)?
    (`align` `(` $alignment^ `)`)?
    (`ast` `(` $ast^ `)`)?
    (`dynamic_init_info` `` $dynamic_init_info^)?
    (`section` `(` $section^ `)`)?
    (`strictfp` $strictfp^)?
    (`init_priority` `(` $init_priority^ `)`)?
    (`type_metadata` `(` $type_metadata^ `)`)?
    (`vcall_visibility` `` $vcall_visibility^)?
    (`sanitizer_metadata` `` $sanitizer_metadata^)?
    (`partition` `(` $partition^ `)`)?
    attr-dict
  }];

  let extraClassDeclaration = [{
    // An appending global (llvm.used, llvm.global_ctors) is used without a
    // symbol use. The offload runtime module is used by cir-offload-lower.
    bool canDiscardOnUseEmpty() {
      return getVisibility() != mlir::SymbolTable::Visibility::Public &&
             !cir::isAppendingLinkage(getLinkage()) &&
             !cir::isOffloadRuntimeModule((*this)->getParentOp());
    }

    bool isDeclaration() {
      // Aliases are always definitions.
      if (getAliasee())
        return false;
      return !getInitialValue() && getCtorRegion().empty() && getDtorRegion().empty();
    }
    bool hasInitializer() { return !isDeclaration(); }
  }];

  let skipDefaultBuilders = 1;

  let builders = [
    OpBuilder<(ins
      "llvm::StringRef":$sym_name,
      "mlir::Type":$sym_type,
      CArg<"bool", "false">:$isConstant,
      CArg<"mlir::ptr::MemorySpaceAttrInterface", "{}">:$addrSpace,
      // CIR defaults to external linkage.
      CArg<"cir::GlobalLinkageKind",
           "cir::GlobalLinkageKind::ExternalLinkage">:$linkage,
      CArg<"llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>",
           "nullptr">:$ctorBuilder,
      CArg<"llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>",
           "nullptr">:$dtorBuilder)
    >
  ];

  let hasVerifier = 1;

  let hasCXXABILowering = true;

  let isLLVMLoweringRecursive = true;
  let extraLLVMLoweringPatternDecl = [{
    mlir::LogicalResult matchAndRewriteRegionInitializedGlobal(
      cir::GlobalOp op, mlir::Attribute init,
      mlir::ConversionPatternRewriter &rewriter) const;

    mlir::LLVM::GlobalOp setupRegionInitializedLLVMGlobalOp(
        cir::GlobalOp op, mlir::ConversionPatternRewriter &rewriter) const;

    llvm::SmallVector<mlir::NamedAttribute> lowerGlobalAttributes(
        cir::GlobalOp op,
        mlir::ConversionPatternRewriter &rewriter) const;

    mutable mlir::LLVM::ComdatOp comdatOp = nullptr;
    mlir::SymbolRefAttr getComdatAttr(cir::GlobalOp &op,
                                      mlir::OpBuilder &builder) const;
  }];

  let customLLVMLoweringConstructorDecl = LoweringBuilders<(
      ins "LLVMBlockAddressInfo &":$blockInfoAddr,
      "const CIRPreConversionTypeMap &":$preConversionTypes)>;
}

//===----------------------------------------------------------------------===//
// GetGlobalOp
//===----------------------------------------------------------------------===//

def CIR_GetGlobalOp : CIR_Op<"get_global", [
  Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Get the address of a global variable";
  let description = [{
    The `cir.get_global` operation retrieves the address pointing to a
    named global variable. If the global variable is marked constant, writing
    to the resulting address (such as through a `cir.store` operation) is
    undefined. The resulting type must always be a `!cir.ptr<...>` type with the
    same address space as the global variable.

    Addresses of thread local globals can only be retrieved if this operation
    is marked `thread_local`, which indicates the address isn't constant.

    The `static_local` attribute indicates that this global is a function-local
    static variable that requires guarded initialization (e.g., C++ static
    local variables with non-constant initializers).

    Example:
    ```
    %x = cir.get_global @gv : !cir.ptr<!s32i>
    ...
    %y = cir.get_global thread_local @tls_gv : !cir.ptr<!s32i>
    ...
    %w = cir.get_global static_local @func_static : !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$name, UnitAttr:$tls,
                       UnitAttr:$static_local);
  let results = (outs Res<CIR_PointerType, "", []>:$addr);

  let assemblyFormat = [{
    (`thread_local` $tls^)?
    (`static_local` $static_local^)?
    $name `:` qualified(type($addr)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// VTableAddrPointOp
//===----------------------------------------------------------------------===//

def CIR_VTableAddrPointOp : CIR_Op<"vtable.address_point", [
  Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Get the vtable (global variable) address point";
  let description = [{
    The `vtable.address_point` operation retrieves the "effective" address
    (address point) of a C++ virtual table. An object internal `__vptr`
    gets initializated on top of the value returned by this operation.

    `address_point.index` (vtable index) provides the appropriate vtable within
    the vtable group (as specified by Itanium ABI), and `address_point.offset`
    (address point index) the actual address point within that vtable.

    The return type is always `!cir.vptr`.

    Example:
    ```
    cir.global linkonce_odr @_ZTV1B = ...
    ...
    %3 = cir.vtable.address_point(@_ZTV1B,
              address_point = <index = 0, offset = 2>) : !cir.vptr
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$name,
    CIR_AddressPointAttr:$address_point
  );

  let results = (outs Res<CIR_VPtrType, "", []>:$addr);

  let assemblyFormat = [{
    `(`
      $name `,` `address_point` `=` $address_point
    `)`
    `:` qualified(type($addr)) attr-dict
  }];

  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "const CIRPreConversionTypeMap &":$preConversionTypes)>;
}

//===----------------------------------------------------------------------===//
// VTableGetVPtr
//===----------------------------------------------------------------------===//

def CIR_VTableGetVPtrOp : CIR_Op<"vtable.get_vptr", [
  Pure,
  TypesMatchWith<
      "result is a vptr pointer in the address space of 'src'",
      "src", "result",
      "cir::PointerType::get(cir::VPtrType::get($_self.getContext()), "
      "mlir::cast<cir::PointerType>($_self).getAddrSpace())">
]> {
  let summary = "Get a the address of the vtable pointer for an object";
  let description = [{
    The `vtable.get_vptr` operation retrieves the address of the vptr for a
    C++ object. This operation requires that the object pointer points to
    the start of a complete object. (TODO: Describe how we get that).
    The vptr will always be at offset zero in the object, but this operation
    is more explicit about what is being retrieved than a direct bitcast.

    The return type is `!cir.ptr<!cir.vptr>` in the address space of `src`.

    Example:
    ```
    %2 = cir.load %0 : !cir.ptr<!cir.ptr<!rec_C>>, !cir.ptr<!rec_C>
    %3 = cir.vtable.get_vptr %2 : !cir.ptr<!rec_C> -> !cir.ptr<!cir.vptr>
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$src
  );

  let results = (outs CIR_PtrToVPtr:$result);

  let assemblyFormat = [{
      $src `:` qualified(type($src)) `->` qualified(type($result)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// VTableGetVirtualFnOp
//===----------------------------------------------------------------------===//

def CIR_VTableGetVirtualFnOp : CIR_Op<"vtable.get_virtual_fn", [
  MemoryEffects<[MemRead]>
]> {
  let summary = "Get a virtual function pointer from a vtable";
  let description = [{
    The `vtable.get_virtual_fn` operation retrieves the pointer to a virtual
    function from an object's vtable (__vptr). This is an ABI independent
    abstraction of this operation: how the entry is stored and read is decided
    when the operation is lowered.

    The `vptr` operand must be a `!cir.vptr` value, which would have been
    returned by a previous call to `cir.vtable.get_vptr`. The `index` operand
    is the index of the virtual function in the vtable, counted from the
    address point.

    The `invariant` attribute marks that the entry does not change for as long
    as the vtable is live, which allows the load of it to be optimized.

    The result is the pointer to the function.

    Example:
    ```
    %2 = cir.load %0 : !cir.ptr<!cir.ptr<!rec_C>>, !cir.ptr<!rec_C>
    %3 = cir.vtable.get_vptr %2 : !cir.ptr<!rec_C> -> !cir.ptr<!cir.vptr>
    %4 = cir.load %3 : !cir.ptr<!cir.vptr>, !cir.vptr
    %5 = cir.vtable.get_virtual_fn %4[2] : !cir.vptr
                  -> !cir.ptr<!cir.func<(!cir.ptr<!rec_C>) -> !s32i>>
    %6 = cir.call %5(%2) : (!cir.ptr<!cir.func<(!cir.ptr<!rec_C>) -> !s32i>>,
                            !cir.ptr<!rec_C>) -> !s32i
    ```
  }];

  let arguments = (ins
    CIR_VPtrType:$vptr,
    I64Attr:$index,
    UnitAttr:$invariant);

  let results = (outs CIR_PtrToFunc:$result);

  let assemblyFormat = [{
    $vptr `[` $index `]` (`invariant` $invariant^)? attr-dict
    `:` qualified(type($vptr)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// VTableGetVirtualFnByOffsetOp
//===----------------------------------------------------------------------===//

def CIR_VTableGetVirtualFnByOffsetOp : CIR_Op<"vtable.get_virtual_fn_by_offset", [
  MemoryEffects<[MemRead]>
]> {
  let summary = "Get a virtual function pointer from a vtable by its offset";
  let description = [{
    The `vtable.get_virtual_fn_by_offset` operation is the counterpart of
    `cir.vtable.get_virtual_fn` for when the entry is only known at run time,
    such as when calling through a pointer to member function. The entry is
    identified by its `offset` operand, which is the distance in bytes of the
    entry from the address point of the vtable, as it is stored in the
    pointer to member function. How the entry is stored and read is decided
    when the operation is lowered.

    The `vptr` operand must be a `!cir.vptr` value, which would have been
    returned by a previous call to `cir.vtable.get_vptr`.

    The result is the pointer to the function.

    Example:
    ```
    %4 = cir.load %3 : !cir.ptr<!cir.vptr>, !cir.vptr
    %5 = cir.vtable.get_virtual_fn_by_offset %4[%offset : !s64i] : !cir.vptr
                  -> !cir.ptr<!cir.func<(!cir.ptr<!rec_C>) -> !s32i>>
    ```
  }];

  let arguments = (ins CIR_VPtrType:$vptr, CIR_IntType:$offset);
  let results = (outs CIR_PtrToFunc:$result);

  let assemblyFormat = [{
    $vptr `[` $offset `:` qualified(type($offset)) `]` attr-dict
    `:` qualified(type($vptr)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// VTableTypeTestOp
//===----------------------------------------------------------------------===//

def CIR_VTableTypeTestOp : CIR_Op<"vtable.type_test", [Pure]> {
  let summary = "Test whether a vtable belongs to a type";
  let description = [{
    The `vtable.type_test` operation returns whether the vtable pointed to by
    `vptr` belongs to the class hierarchy that `type_id` identifies. It is
    lowered to `llvm.type.test`.

    `public` marks a type that is not known to have hidden LTO visibility. The
    operation is then lowered to `llvm.public.type.test`, which LTO turns into
    `llvm.type.test` only if the whole program is visible to it.

    `internal` marks the type id of a class with internal linkage. Such a type
    id is local to the module: it only matches the `internal` entries of the
    `type_metadata` of globals with the same `type_id`. A class with internal
    linkage has hidden LTO visibility, so `public` and `internal` are mutually
    exclusive.

    Example:
    ```
    %1 = cir.vtable.type_test %0, "_ZTS1A" public : !cir.vptr
    cir.assume %1 : !cir.bool
    %2 = cir.vtable.type_test %0, "_ZTSN12_GLOBAL__N_11BE" internal : !cir.vptr
    ```
  }];

  let arguments = (ins
    CIR_VPtrType:$vptr,
    StrAttr:$type_id,
    UnitAttr:$public_visibility,
    UnitAttr:$internal);

  let results = (outs CIR_BoolType:$result);

  let assemblyFormat = [{
    $vptr `,` $type_id (`public` $public_visibility^)? (`internal` $internal^)?
    attr-dict `:` qualified(type($vptr))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// VTableGetOffsetOp
//===----------------------------------------------------------------------===//

def CIR_VTableGetOffsetOp : CIR_Op<"vtable.get_offset", [
  MemoryEffects<[MemRead]>
]> {
  let summary = "Get an offset stored in a vtable";
  let description = [{
    The `vtable.get_offset` operation reads an offset that is stored in an
    object's vtable, such as the offset of a virtual base class or a virtual
    adjustment for a thunk, in an ABI independent way.

    The `vptr` operand must be a `!cir.vptr` value, which would have been
    returned by a previous call to `cir.vtable.get_vptr`. The `index` operand
    is the index of the entry in the vtable, counted from the address point.
    Entries that precede the address point have a negative index.

    The result is the value of the offset, in bytes.

    The optional `inbounds` flag has the semantics of the same flag on LLVM's
    `getelementptr` that addresses the entry: the entry is within the vtable.

    Example:
    ```
    %3 = cir.vtable.get_vptr %2 : !cir.ptr<!rec_D> -> !cir.ptr<!cir.vptr>
    %4 = cir.load %3 : !cir.ptr<!cir.vptr>, !cir.vptr
    %5 = cir.vtable.get_offset %4[-4] : !cir.vptr -> !s64i
    %6 = cir.vtable.get_offset inbounds %4[-2] : !cir.vptr -> !s64i
    ```
  }];

  let arguments = (ins CIR_VPtrType:$vptr, I64Attr:$index,
                       UnitProp:$in_bounds);
  let results = (outs CIR_IntType:$result);

  let assemblyFormat = [{
    (`inbounds` $in_bounds^)?
    $vptr `[` $index `]` attr-dict
    `:` qualified(type($vptr)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// VTableGetEntryOp
//===----------------------------------------------------------------------===//

def CIR_VTableGetEntryOp : CIR_Op<"vtable.get_entry", [
  MemoryEffects<[MemRead]>
]> {
  let summary = "Get a pointer entry from a vtable";
  let description = [{
    The `vtable.get_entry` operation reads an entry of an object's vtable that
    holds a pointer, other than a virtual function. This is an ABI independent
    abstraction of this operation: how the entry is stored and read is decided
    when the operation is lowered.

    The `vptr` operand must be a `!cir.vptr` value, which would have been
    returned by a previous call to `cir.vtable.get_vptr`. The `index` operand
    is the index of the entry in the vtable, counted from the address point.
    Entries that precede the address point have a negative index.

    The result is the pointer that the entry holds.

    Example:
    ```
    %3 = cir.vtable.get_vptr %2 : !cir.ptr<!rec_A> -> !cir.ptr<!cir.vptr>
    %4 = cir.load %3 : !cir.ptr<!cir.vptr>, !cir.vptr
    %5 = cir.vtable.get_entry %4[-1] : !cir.vptr
                  -> !cir.ptr<!rec_std3A3Atype_info>
    ```
  }];

  let arguments = (ins CIR_VPtrType:$vptr, I64Attr:$index);
  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    $vptr `[` $index `]` attr-dict
    `:` qualified(type($vptr)) `->` qualified(type($result))
  }];
}

//===----------------------------------------------------------------------===//
// VTableGetTypeInfoOp
//===----------------------------------------------------------------------===//

def CIR_VTableGetTypeInfoOp : CIR_Op<"vtable.get_type_info", [
  MemoryEffects<[MemRead]>
]> {
  let summary = "Get the type_info of an object from its vtable";
  let description = [{
    The `vtable.get_type_info` operation retrieves the pointer to the dynamic
    type_info/rtti object from an object's vtable (__vptr). This is an ABI
    independent abstraction of this operation: where the entry is, and how it
    is stored and read, is decided when the operation is lowered.

    The `vptr` operand must be a `!cir.vptr` value, which would have been
    returned by a previous call to `cir.vtable.get_vptr`.

    The result is the pointer to the `type_info` struct.

    Example:
    ```
    %5 = cir.vtable.get_vptr %2 : !cir.ptr<!rec_A> -> !cir.ptr<!cir.vptr>
    %6 = cir.load align(8) %5 : !cir.ptr<!cir.vptr>, !cir.vptr
    %7 = cir.vtable.get_type_info %6 : !cir.vptr -> !cir.ptr<!rec_std3A3Atype_info>
    ```
  }];

  let arguments = (ins CIR_VPtrType:$vptr);
  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    $vptr attr-dict `:` qualified(type($vptr)) `->` qualified(type($result))
  }];

  let hasLLVMLowering = false;
  let hasCXXABILowering = true;
}


//===----------------------------------------------------------------------===//
// VTTAddrPointOp
//===----------------------------------------------------------------------===//

def CIR_VTTAddrPointOp : CIR_Op<"vtt.address_point", [
  Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Get the VTT address point";
  let description = [{
    The `vtt.address_point` operation retrieves an element from the virtual
    table table (VTT), which is the address point of a C++ vtable. In virtual
    inheritance, a set of internal `__vptr` members for an object are
    initialized by this operation, which assigns an element from the VTT. The
    initialization order is as follows:

    The complete object constructors and destructors find the VTT,
    via the mangled name of the VTT global variable. They pass the address of
    the subobject's sub-VTT entry in the VTT as a second parameter
    when calling the base object constructors and destructors.
    The base object constructors and destructors use the address passed to
    initialize the primary virtual pointer and virtual pointers that point to
    the classes which either have virtual bases or override virtual functions
    with a virtual step.

    The first parameter is either the mangled name of VTT global variable
    or the address of the subobject's sub-VTT entry in the VTT.
    The second parameter `offset` provides a virtual step to adjust to
    the actual address point of the vtable.

    The return type is always a `!cir.ptr<!cir.ptr<void>>`. Either pointer
    level may carry an address space.

    Example:
    ```
    cir.global linkonce_odr @_ZTV1B = ...
    ...
    %3 = cir.base_class_addr(%1 : !cir.ptr<!rec_D> nonnull) [0]
             -> !cir.ptr<!rec_B>
    %4 = cir.vtt.address_point @_ZTT1D, offset = 1
             -> !cir.ptr<!cir.ptr<!void>>
    cir.call @_ZN1BC2Ev(%3, %4)
    ```
    Or:
    ```
    %7 = cir.vtt.address_point %3 : !cir.ptr<!cir.ptr<!void>>, offset = 1
             -> !cir.ptr<!cir.ptr<!void>>
    ```
  }];

  let arguments = (ins OptionalAttr<FlatSymbolRefAttr>:$name,
                       Optional<CIR_AnyType>:$sym_addr,
                       I32Attr:$offset);
  let results = (outs CIR_PointerType:$addr);

  let assemblyFormat = [{
      ($name^)?
      ($sym_addr^ `:` type($sym_addr))?
      `,`
      `offset` `=` $offset
    `->` qualified(type($addr)) attr-dict
  }];

  let hasVerifier = 1;

  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "const CIRPreConversionTypeMap &":$preConversionTypes)>;
}

//===----------------------------------------------------------------------===//
// SetBitfieldOp
//===----------------------------------------------------------------------===//

def CIR_SetBitfieldOp : CIR_Op<"set_bitfield"> {
  let summary = "Set the value of a bitfield member";
  let description = [{
    The `cir.set_bitfield` operation provides a store-like access to
    a bit field of a record.

    A bitfield info attribute must be provided to describe the location of
    the bitfield within the memory referenced by the $addr argument.
    The $src argument is inserted at the appropriate place in the memory and
    the value that was stored. Returns the value being stored.

    A unit attribute `volatile` can be used to indicate a volatile store of the
    bitfield.
      ```
        cir.set_bitfield(#bfi, %0 : !cir.ptr<!u32i>, %1 : !s32i) {is_volatile}
                                                                       -> !s32i
      ```

    Example.
    Suppose we have a struct with multiple bitfields stored in
    different storages. The `cir.set_bitfield` operation sets the value
    of the bitfield.
    ```C++
    typedef struct {
      int a : 4;
      int b : 27;
      int c : 17;
      int d : 2;
      int e : 15;
    } S;

    void store_bitfield(S& s) {
      s.e = 3;
    }
    ```

    ```
    // 'e' is in the storage with the index 1
    !record_type = !cir.struct<"S" packed {!u64i, !u16i,
                                           pad !cir.array<!u8i x 2>}>
    #bfi_e = #cir.bitfield_info<name = "e", storage_type = !u16i, size = 15,
                                offset = 0, is_signed = true>

    %1 = cir.const #cir.int<3> : !s32i
    %2 = cir.load %0 : !cir.ptr<!cir.ptr<!record_type>>, !cir.ptr<!record_type>
    %3 = cir.get_member %2[1] {name = "e"} : !cir.ptr<!record_type>
                                                             -> !cir.ptr<!u16i>
    %4 = cir.set_bitfield align(4) (#bfi_e, %3 : !cir.ptr<!u16i>, %1 : !s32i)
                                                                       -> !s32i
    ```
   }];

  let arguments = (ins
    Arg<CIR_PointerType, "the address to store the value", [MemWrite]>:$addr,
    CIR_AnyType:$src,
    CIR_BitfieldInfoAttr:$bitfield_info,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile
  );

  let results = (outs CIR_AnyIntOrBoolType:$result);

  let assemblyFormat = [{
    (`align` `(` $alignment^ `)`)?
    ` ` `(`$bitfield_info`,` $addr`:`qualified(type($addr))`,`
    $src`:`type($src) `)`
    (`{` `is_volatile` $is_volatile^ `}`)? attr-dict `->` type($result) }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$type,
                   "mlir::Value":$addr,
                   "mlir::Type":$storage_type,
                   "mlir::Value":$src,
                   "llvm::StringRef":$name,
                   "unsigned":$size,
                   "unsigned":$offset,
                   "bool":$is_signed,
                   "bool":$is_volatile,
                   CArg<"unsigned", "0">:$alignment
                   ),
   [{
      BitfieldInfoAttr info =
        BitfieldInfoAttr::get($_builder.getContext(),
                              name, storage_type,
                              size, offset, is_signed);
      mlir::IntegerAttr alignAttr =
          alignment ? $_builder.getI64IntegerAttr(alignment)
                    : mlir::IntegerAttr{};
      build($_builder, $_state, type, addr, src, info, alignAttr, is_volatile);
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// GetBitfieldOp
//===----------------------------------------------------------------------===//

def CIR_GetBitfieldOp : CIR_Op<"get_bitfield", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Get the information for a bitfield member";
  let description = [{
    The `cir.get_bitfield` operation provides a load-like access to
    a bit field of a record.

    It expects a name if a bit field, a pointer to a storage in the
    base record, a type of the storage, a name of the bitfield,
    a size the bit field, an offset of the bit field and a sign.

    A unit attribute `volatile` can be used to indicate a volatile load of the
    bitfield.
    ```
      cir.get_bitfield(#bfi, %0 {is_volatile} : !cir.ptr<!u64i>) -> !s32i
    ```

    Example:
    Suppose we have a struct with multiple bitfields stored in
    different members. The `cir.get_bitfield` operation gets the value
    of the bitfield.
    ```C++
    typedef struct {
      int a : 4;
      int b : 27;
      int c : 17;
      int d : 2;
      int e : 15;
    } S;

    int load_bitfield(S& s) {
      return s.e;
    }
    ```

    ```
    // 'e' is in the storage with the index 1
    !cir.struct<"S" packed {!u64i, !u16i,
                            pad !cir.array<!u8i x 2>}>
    #bfi_e = #cir.bitfield_info<name = "e", storage_type = !u16i, size = 15,
                                offset = 0, is_signed = true>

    %2 = cir.load %0 : !cir.ptr<!cir.ptr<!record_type>>, !cir.ptr<!record_type>
    %3 = cir.get_member %2[1] {name = "e"} : !cir.ptr<!record_type>
                                                             -> !cir.ptr<!u16i>
    %4 = cir.get_bitfield align(4) (#bfi_e, %3 : !cir.ptr<!u16i>) -> !s32i
    ```
    }];

  let arguments = (ins
    Arg<CIR_PointerType, "the address to load from">:$addr,
    CIR_BitfieldInfoAttr:$bitfield_info,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile
    );

  let results = (outs CIR_AnyIntOrBoolType:$result);

  let assemblyFormat = [{
    (`align` `(` $alignment^ `)`)?
    ` ` `(`$bitfield_info `,` $addr
    (` ` `{` `is_volatile` $is_volatile^ `}`)? attr-dict `:`
    qualified(type($addr)) `)` `->` type($result) }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$type,
                   "mlir::Value":$addr,
                   "mlir::Type":$storage_type,
                   "llvm::StringRef":$name,
                   "unsigned":$size,
                   "unsigned":$offset,
                   "bool":$is_signed,
                   "bool":$is_volatile,
                   CArg<"unsigned", "0">:$alignment
                   ),
   [{
      BitfieldInfoAttr info =
        BitfieldInfoAttr::get($_builder.getContext(),
                              name, storage_type,
                              size, offset, is_signed);
      mlir::IntegerAttr alignAttr =
          alignment ? $_builder.getI64IntegerAttr(alignment)
                    : mlir::IntegerAttr{};
      build($_builder, $_state, type, addr, info, alignAttr, is_volatile);
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// GetMemberOp
//===----------------------------------------------------------------------===//

def CIR_GetMemberOp : CIR_Op<"get_member", [Pure]> {
  let summary = "Get the address of a member of a record";
  let description = [{
    The `cir.get_member` operation gets the address of a particular named
    member from the input record.

    It expects a pointer to the base record as well as the name of the member
    and its field index.

    Example:
    ```
    // Suppose we have a record with multiple members.
    !s32i = !cir.int<s, 32>
    !s8i = !cir.int<s, 8>
    !ty_B = !cir.record<"struct.B" {!s32i, !s8i}>

    // Get the address of the member at index 1.
    %1 = cir.get_member %0[1] {name = "i"} : (!cir.ptr<!ty_B>) -> !cir.ptr<!s8i>
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$addr,
    StrAttr:$name,
    IndexAttr:$index_attr);

  let results = (outs Res<CIR_PointerType, "">:$result);

  let assemblyFormat = [{
    $addr `[` $index_attr `]` `{` `name` `=` $name `}` attr-dict
    `:` qualified(type($addr)) `->` qualified(type($result))
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$type,
                   "mlir::Value":$value,
                   "llvm::StringRef":$name,
                   "unsigned":$index),
    [{
      mlir::APInt fieldIdx(64, index);
      build($_builder, $_state, type, value, name, fieldIdx);
    }]>
  ];

  let extraClassDeclaration = [{
    /// Return the index of the record member being accessed.
    uint64_t getIndex() { return getIndexAttr().getZExtValue(); }

    /// Return the record type pointed by the base pointer.
    cir::PointerType getAddrTy() { return getAddr().getType(); }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ExtractMemberOp
//===----------------------------------------------------------------------===//

def CIR_ExtractMemberOp : CIR_Op<"extract_member", [Pure]> {
  let summary = "Extract the value of a member of a record value";
  let description = [{
    The `cir.extract_member` operation extracts the value of a particular member
    from the input record. Unlike `cir.get_member` which derives pointers, this
    operation operates on values. It takes a value of record type and extracts
    the value of the specified record member from the input record value.

    Currently `cir.extract_member` does not work on unions.

    Example:

    ```
    // Suppose we have a record with multiple members.
    !s32i = !cir.int<s, 32>
    !s8i = !cir.int<s, 32>
    !record_ty = !cir.record<"struct.Bar" {!s32i, !s8i}>

    // And suppose we have a value of the record type.
    %0 = cir.const #cir.const_record<{#cir.int<1> : !s32i,
	                                 #cir.int<2> : !s8i}> : !record_ty

    // Extract the value of the second member of the record.
    %1 = cir.extract_member %0[1] : !record_ty -> !s8i
    ```
  }];

  let arguments = (ins CIRRecordType:$record, I64Attr:$index);
  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    $record `[` $index `]` attr-dict
    `:` qualified(type($record)) `->` qualified(type($result))
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$record, "uint64_t":$index), [{
      auto recordTy = mlir::cast<cir::RecordType>(record.getType());
      mlir::Type memberTy = recordTy.getMembers()[index];
      build($_builder, $_state, memberTy, record, index);
    }]>
  ];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// InsertMemberOp
//===----------------------------------------------------------------------===//

def CIR_InsertMemberOp : CIR_Op<"insert_member", [
  Pure, AllTypesMatch<["record", "result"]>
]> {
  let summary = "Overwrite the value of a member of a record value";
  let description = [{
    The `cir.insert_member` operation overwrites the value of a particular
    member in the input record, and returns the modified record. The result of
    this operation is equal to the input record, except for the member specified
    by `index_attr` whose value is equal to the given value.

    This operation is named after the LLVM instruction `insertvalue`.

    Currently `cir.insert_member` does not work on unions.

    Example:

    ```
    // Suppose we have a record with multiple members.
    !s32i = !cir.int<s, 32>
    !s8i = !cir.int<s, 32>
    !record_ty = !cir.record<"struct.Bar" {!s32i, !s8i}>

    // And suppose we have a value of the record type.
    %0 = cir.const #cir.const_record<{#cir.int<1> : !s32i, #cir.int<2> : !s8i}> : !record_ty
    // %0 is {1, 2}

    // Overwrite the second member of the record value.
    %1 = cir.const #cir.int<3> : !s8i
    %2 = cir.insert_member %0[1], %1 : !record_ty, !s8i
    // %2 is {1, 3}
    ```
  }];

  let arguments = (ins CIRRecordType:$record, I64Attr:$index,
                       CIR_AnyType:$value);
  let results = (outs CIRRecordType:$result);

  let assemblyFormat = [{
    $record `[` $index `]` `,` $value attr-dict
    `:` qualified(type($record)) `,` qualified(type($value))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// TupleExtractOp
//===----------------------------------------------------------------------===//

def CIR_TupleExtractOp : CIR_Op<"tuple.extract", [
  Pure,
  TypesMatchWith<"type of 'result' matches vector type of 'tuple'",
                 "tuple", "result",
                 "mlir::cast<cir::SveTupleType>($_self).getVectorType()">
]> {
  let summary = "Extract a vector from an SVE tuple value";
  let description = [{
    The `cir.tuple.extract` operation returns the vector at position `index`
    of an SVE tuple value. The index must be less than the number of vectors
    in the tuple.

    Example:

    ```
    !tuple = !cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>
    %1 = cir.tuple.extract %0[1] : !tuple
    ```
  }];

  let arguments = (ins CIR_AnySveTupleType:$tuple, I64Attr:$index);
  let results = (outs CIR_AnyVectorType:$result);

  let assemblyFormat = [{
    $tuple `[` $index `]` attr-dict `:` qualified(type($tuple))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// TupleInsertOp
//===----------------------------------------------------------------------===//

def CIR_TupleInsertOp : CIR_Op<"tuple.insert", [
  Pure,
  AllTypesMatch<["tuple", "result"]>,
  TypesMatchWith<"type of 'value' matches vector type of 'tuple'",
                 "tuple", "value",
                 "mlir::cast<cir::SveTupleType>($_self).getVectorType()">
]> {
  let summary = "Replace a vector in an SVE tuple value";
  let description = [{
    The `cir.tuple.insert` operation returns a copy of an SVE tuple value with
    the vector at position `index` replaced by `value`. The index must be less
    than the number of vectors in the tuple.

    Example:

    ```
    !tuple = !cir.sve_tuple<!cir.vector<[4] x !s32i, sve_data> x 2>
    %2 = cir.tuple.insert %0[1], %1 : !tuple
    ```
  }];

  let arguments = (ins CIR_AnySveTupleType:$tuple, I64Attr:$index,
                       CIR_AnyVectorType:$value);
  let results = (outs CIR_AnySveTupleType:$result);

  let assemblyFormat = [{
    $tuple `[` $index `]` `,` $value attr-dict `:` qualified(type($tuple))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// GetElementOp
//===----------------------------------------------------------------------===//

def CIR_GetElementOp : CIR_Op<"get_element", [
  TypesMatchWith<
      "type of 'result' matches element type of 'base'", "base", "result",
      "cir::PointerType::get("
      "mlir::cast<cir::ArrayType>(mlir::cast<cir::PointerType>($_self).getPointee()).getElementType(), "
      "mlir::cast<cir::PointerType>($_self).getAddrSpace())">
]> {
  let summary = "Get the address of an array element";

  let description = [{
    The `cir.get_element` operation gets the address of a particular element
    from the `base` array.

    It expects a pointer to the `base` array and the `index` of the element.
    The result pointer preserves the address space of the base pointer.

    The optional `inbounds` and `nuw` (no unsigned wrap) flags have the
    semantics of the same flags on LLVM's `getelementptr`.  With `inbounds`,
    unless `index` is zero, `base` and the result both point into the same
    allocated object, or to its end.  `inbounds` also guarantees that scaling
    `index` by the element size does not overflow as a signed value, and that
    adding that signed offset to the unsigned address of `base` does not wrap.
    With `nuw`, the scaling and the addition do not wrap when `index` and the
    address are both treated as unsigned.  The result is poison if the
    guarantee of a present flag does not hold.

    Example:
    ```
    // Suppose we have an array.
    !s32i = !cir.int<s, 32>
    !u32i = !cir.int<u, 32>
    !arr_ty = !cir.array<!s32i x 4>

    // Get the address of the element at index 1.
    %elem_1 = cir.get_element %0[1 : !s32i] :
      !cir.ptr<!arr_ty> -> !cir.ptr<!s32i>

    // Get the address of the element at index %i.
    %i = ...
    %elem_i = cir.get_element %0[%i : !s32i] :
      !cir.ptr<!arr_ty> -> !cir.ptr<!s32i>

    // The same, when %0 and the result are known to be in bounds of the same
    // allocated object.
    %elem_ib = cir.get_element inbounds %0[%i : !s32i] :
      !cir.ptr<!arr_ty> -> !cir.ptr<!s32i>

    // The same, when scaling %u and adding it to %0 are also known not to
    // wrap as unsigned arithmetic.
    %u = ...
    %elem_ibnuw = cir.get_element inbounds nuw %0[%u : !u32i] :
      !cir.ptr<!arr_ty> -> !cir.ptr<!s32i>

    // With address space (e.g., GPU private memory):
    %elem_gpu = cir.get_element %gpu_arr[%i : !s32i] :
      !cir.ptr<!cir.array<!s32i x 10>, target_address_space(5)> ->
      !cir.ptr<!s32i, target_address_space(5)>

    ```
  }];

  let arguments = (ins
    Arg<CIR_PtrToArray, "the base address of the array ">:$base,
    Arg<CIR_AnyFundamentalIntType, "the index of the element">:$index,
    UnitProp:$in_bounds,
    UnitProp:$no_unsigned_wrap
  );
  let results = (outs CIR_PointerType : $result);

  let assemblyFormat = [{
    (`inbounds` $in_bounds^)?
    (`nuw` $no_unsigned_wrap^)?
    $base`[` $index `:` type($index) `]` attr-dict
      `:` qualified(type($base)) `->` qualified(type($result))
  }];

  let extraClassDeclaration = [{
    // Get the type of the element of the array.
    mlir::Type getElementType() {
      return getType().getPointee();
}

    cir::PointerType getBaseType() {
      return mlir::cast<cir::PointerType>(getBase().getType());
    }
  }];
}

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

// TODO(CIR): FuncOp is still a tiny shell of what it will become.  Many more
// properties and attributes will be added as upstreaming continues.

def CIR_OptionalPriorityAttr : OptionalAttr<
  DefaultValuedAttr<
    ConfinedAttr<I32Attr, [IntMinValue<101>, IntMaxValue<65535>]>,
    "65535"
  >
>;

// Keep these values in sync with llvm::CallingConv in llvm/IR/CallingConv.h.
def CIR_CallingConv : CIR_I32Enum<"CallingConv", "calling convention", [
  I32EnumCase<"C", 0, "c">,
  I32EnumCase<"PreserveNone", 21, "preserve_none">,
  I32EnumCase<"PTXKernel", 71, "ptx_kernel">,
  I32EnumCase<"SpirFunction", 75, "spir_function">,
  I32EnumCase<"SpirKernel", 76, "spir_kernel">,
  I32EnumCase<"AMDGPUKernel", 91, "amdgpu_kernel">,
  I32EnumCase<"AArch64VectorCall", 97, "aarch64_vector_pcs">,
]>;

def CIR_CallingConvAttr : CIR_EnumAttr<CIR_CallingConv, "calling_conv">;

def CIR_FuncOp : CIR_Op<"func", [
  AutomaticAllocationScope, CallableOpInterface, SymbolName, SymbolVisibility,
  FunctionOpInterface,
  DeclareOpInterfaceMethods<CIRGlobalValueInterface>,
  HasAtMostOneOfAttrs<["global_ctor_priority", "global_dtor_priority"]>,
  IsolatedFromAbove
]> {
  let summary = "Declare or define a function";
  let description = [{
    The `cir.func` operation defines a function, similar to the `mlir::FuncOp`
    built-in.

    The function linkage information is specified by `linkage`, as defined by
    `GlobalLinkageKind` attribute.

    The `calling_conv` attribute specifies the calling convention of the function.
    By default calling convention is `CallingConv::C`. When printed, C calling
    convention is omitted. Other calling conventions are printed as `cc(<mnemonic>)`,
    e.g. `cc(amdgpu_kernel)`.

    A compiler builtin function must be marked as `builtin` for further
    processing when lowering from CIR.

    The `coroutine` keyword is used to mark a coroutine function, which requires
    at least one `cir.await` instruction to be used in its body.

    The `lambda` translates to a C++ `operator()` that implements a lambda, this
    allow callsites to make certain assumptions about the real function nature
    when writing analysis.

    The `no_proto` keyword is used to identify functions that were declared
    without a prototype and, consequently, may contain calls with invalid
    arguments and undefined behavior.

    The `requires_call_conv_lowering` keyword marks a function whose signature
    and call sites still have to be rewritten to match the target ABI by
    CallConvLowering. Every function built in C++ starts out with it, and the
    pass drops it once the function is lowered. A lowered signature uses
    ordinary CIR types and cannot be told apart from one that still needs
    lowering, so the pass works only on functions that carry the keyword.

    The `global_ctor` keyword indicates whether a function should execute before
    `main()` function, as specified by `__attribute__((constructor))`. An
    execution priority can also be specified `global_ctor(<priority>)`.
    Similarly, for global destructors both `global_dtor` and
    `global_dtor(<priority>)` are available.

    The `no_inline` attribute marks a function that should not be inlined.
    The `always_inline` attribute marks a function that should always be inlined.
    The `inline_hint` attribute suggests that the function should be inlined.

    The `personality` attribute specifies the personality function to use for
    exception handling. This is a symbol reference to the personality function
    (e.g., `@__gxx_personality_v0` for C++ exceptions).

    The 'comdat' attribute marks the function as belonging to a COMDAT group.
    This attribute includes an optional 'group' name, which if not provided,
    results in the function's symbol name being used.

    The `partition` attribute contains the ELF linking partition that can be
    used later byt he linker to split some global variables into separate
    outputs.

    Example:

    ```
    // External function definitions.
    cir.func @abort()

    // A function with internal linkage.
    cir.func internal @count(%x: i64) -> (i64)
      return %x : i64

    // Linkage information
    cir.func linkonce_odr @some_method(...)

    // Calling convention information
    cir.func @func1(...) cc(amdgpu_kernel)

    // Inline information
    cir.func no_inline @some_method(...)

    // The address of the function is not taken.
    cir.func dso_local unnamed_addr @_ZN1SC2Ev(...)
    
    // Builtin function
    cir.func builtin @__builtin_coro_end(!cir.ptr<!s8i>, !cir.bool) -> !cir.bool
    // Coroutine
    cir.func coroutine @_Z10silly_taskv() -> !CoroTask {
      ...
      cir.await(...)
      ...
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    DefaultValuedEnumProp<
      CIR_VisibilityKind, CIR_VisibilityDefault
    >:$global_visibility,
    TypeAttrOf<CIR_FuncType>:$function_type,
    UnitAttr:$builtin,
    OptionalAttr<CIR_CoroutineKindAttr>:$coroutine_kind,
    OptionalAttr<CIR_InlineKindAttr>:$inline_kind,
    UnitAttr:$lambda,
    UnitAttr:$no_proto,
    UnitAttr:$requires_call_conv_lowering,
    UnitAttr:$dso_local,
    UnitAttr:$unnamed_addr,
    DefaultValuedAttr<
      CIR_GlobalLinkageKindAttr,
      "cir::GlobalLinkageKind::ExternalLinkage"
    >:$linkage,
    DefaultValuedAttr<
      CIR_CallingConvAttr,
      "cir::CallingConv::C"
    >:$calling_conv,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<StrAttr>:$comdat,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    OptionalAttr<CIR_AlignmentAttr>:$preferred_alignment,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    OptionalAttr<FlatSymbolRefAttr>:$aliasee,
    OptionalAttr<CIR_MemoryEffectsAttr>:$memory_effects,
    OptionalAttr<FlatSymbolRefAttr>:$personality,
    CIR_OptionalPriorityAttr:$global_ctor_priority,
    CIR_OptionalPriorityAttr:$global_dtor_priority,
    OptionalAttr<CIR_FuncInfoAttr>:$func_info,
    OptionalAttr<CIR_AnnotationArrayAttr>:$annotations,
    OptionalAttr<CIR_UnwindTableKindAttr>:$uwtable,
    OptionalAttr<CIR_FramePointerKindAttr>:$frame_pointer,
    OptionalAttr<CIR_VScaleRangeAttr>:$vscale_range,
    OptionalAttr<StrAttr>:$partition
  );

  let regions = (region AnyRegion:$body);

  let skipDefaultBuilders = 1;

  let builders = [OpBuilder<(ins
    "llvm::StringRef":$sym_name, "FuncType":$type,
    CArg<"cir::GlobalLinkageKind", "cir::GlobalLinkageKind::ExternalLinkage">:$linkage,
    CArg<"cir::CallingConv", "cir::CallingConv::C">:$callingConv)
  >];

  let extraClassDeclaration = [{
    // A global ctor/dtor is used without a symbol use. The offload runtime
    // module is used by cir-offload-lower.
    bool canDiscardOnUseEmpty() {
      return getVisibility() != mlir::SymbolTable::Visibility::Public &&
             !getGlobalCtorPriority() && !getGlobalDtorPriority() &&
             !cir::isOffloadRuntimeModule((*this)->getParentOp());
    }

    /// Returns the region on the current operation that is callable. This may
    /// return null in the case of an external callable object, e.g. an external
    /// function.
    ::mlir::Region *getCallableRegion();

    /// Returns the results types that the callable region produces when
    /// executed.
    llvm::ArrayRef<mlir::Type> getCallableResults() {
      return getFunctionType().getReturnTypes();
    }

    /// Returns the argument types of this function.
    llvm::ArrayRef<mlir::Type> getArgumentTypes() {
       return getFunctionType().getInputs();
    }

    /// Returns 0 or 1 result type of this function (0 in the case of a function
    /// returing void)
    llvm::ArrayRef<mlir::Type> getResultTypes() {
       return getFunctionType().getReturnTypes();
    }

    //===------------------------------------------------------------------===//
    // SymbolOpInterface Methods
    //===------------------------------------------------------------------===//

    bool isDeclaration();

    //===------------------------------------------------------------------===//
    // C++ Special Member Functions
    //===------------------------------------------------------------------===//

    /// Returns true if this function is a C++ special member function.
    bool isCXXSpecialMemberFunction();

    bool isCxxConstructor();
    bool isCxxDestructor();

    /// Returns true if this function is a copy or move assignment operator.
    bool isCxxSpecialAssignment();

    /// Returns the kind of constructor this function represents, if any.
    std::optional<CtorKind> getCxxConstructorKind();

    /// Returns the kind of assignment operator (move, copy) this function
    /// represents, if any.
    std::optional<AssignKind> getCxxSpecialAssignKind();

    /// Returns true if the function is a trivial C++ member functions such as
    /// trivial default constructor, copy/move constructor, copy/move assignment,
    /// or destructor.
    bool isCxxTrivialMemberFunction();
}];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;

  let hasCXXABILowering = true;

  let extraLLVMLoweringPatternDecl = [{
    static mlir::StringRef getLinkageAttrNameString() { return "linkage"; }

    mlir::LogicalResult lowerFuncAttributes(
        cir::FuncOp func, bool includeFunctionOnlyAttrs,
        mlir::SmallVectorImpl<mlir::NamedAttribute> &result) const;

    mlir::LogicalResult
    matchAndRewriteAlias(cir::FuncOp op, llvm::StringRef aliasee, mlir::Type ty,
                         OpAdaptor adaptor,
                         mlir::ConversionPatternRewriter &rewriter) const;

    mutable mlir::LLVM::ComdatOp comdatOp = nullptr;
    mlir::SymbolRefAttr getComdatAttr(cir::FuncOp &op,
                                      mlir::OpBuilder &builder) const;
  }];
}

//===----------------------------------------------------------------------===//
// LocalInitOp
//===----------------------------------------------------------------------===//

def CIR_LocalInitOp : CIR_Op<"local_init", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>, NoRegionArguments,
  HasAncestor<"FuncOp">
]> {
  let summary = "initialize a static or thread local object";
  let description = [{
    The 'cir.local_init' operation has no result, but is responsible for
    containing the regions to initialize and destroy the static local
    variable. This will be handled during lowering-prepare to include the
    guard variables correctly for the variable.

    This operation may also represent a static local thread local variable,
    which would be indicated by the 'tls' flag.

    Example:
    ```
    // Note: despite this always being static_local, we print it anyway to be
    // visually consistent with get_global, and as a 'counter' to 'tls'.
    cir.local_init static_local @GlobalName ctor {
      %4 = cir.get_global static_local @GlobalName : !cir.ptr<!rec_CtorDtor>
      %5 = cir.call @_Z5get_iv() : () -> !s32i
      cir.call @_ZN8CtorDtorC1Ei(%4, %5) : !cir.ptr<!rec_CtorDtor>
      cir.yield
    }, dtor {
      %4 = cir.get_global static_local @_ZZ3foovE8localCD2 :
                                                  !cir.ptr<!rec_CtorDtor>
      cir.call @_ZN8CtorDtorD1Ev(%4) : (!cir.ptr<!rec_CtorDtor>) -> ()
      cir.yield
    }
  }];
  let arguments = (ins
    FlatSymbolRefAttr : $globalName,
    UnitProp : $tls
  );

  let regions = (region
    MaxSizedRegion<1>:$ctorRegion,
    MaxSizedRegion<1>:$dtorRegion
  );

  let assemblyFormat = [{
    (`thread_local` $tls^) : (`static_local`)?
    $globalName attr-dict
    (`ctor` $ctorRegion^)?
    (`dtor` $dtorRegion^)?
  }];

  let extraClassDeclaration = [{
    /// Look up the cir.global this op references. Returns null if the symbol
    /// is absent or is not a cir.global, callers that run after verification
    /// can assume non-null.
    cir::GlobalOp getReferencedGlobal(mlir::SymbolTableCollection &tables) {
      return llvm::dyn_cast_or_null<cir::GlobalOp>(
          tables.lookupNearestSymbolFrom(*this, getGlobalNameAttr()));
}
}];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// RegisterExitDtorOp
//===----------------------------------------------------------------------===//

def CIR_RegisterExitDtorOp : CIR_Op<"register_exit_dtor", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>, IsolatedFromAbove,
  NoRegionArguments, SingleBlockImplicitTerminator<"cir::YieldOp">
]> {
  let summary =
      "Register the destruction of a global at program or thread exit";
  let description = [{
    The `cir.register_exit_dtor` operation registers its body to run when the
    storage duration of the global `object` ends: at program exit, or at
    thread exit when `object` is thread local.  The registration happens when
    the operation executes, so objects registered later are destroyed earlier.

    It must be nested in the ctor region of a `cir.global` or
    `cir.local_init`, but not inside another `cir.register_exit_dtor`,
    typically right after the construction of a temporary whose lifetime that
    variable extends.  `object` must have no ctor or dtor region of its own.
    The body destroys `object`, which it reaches through `cir.get_global`.

    Example:

    ```
    cir.global external @r = #cir.zero : !rec_Refs ctor {
      %0 = cir.get_global @_ZGR1r_ : !cir.ptr<!rec_Tmp>
      cir.call @_ZN3TmpC1Ei(%0, %1) : (!cir.ptr<!rec_Tmp>, !s32i) -> ()
      cir.register_exit_dtor @_ZGR1r_ {
        %2 = cir.get_global @_ZGR1r_ : !cir.ptr<!rec_Tmp>
        cir.call @_ZN3TmpD1Ev(%2) : (!cir.ptr<!rec_Tmp>) -> ()
      }
      ...
    }
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$object);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$object $body attr-dict";

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// LLVMIntrinsicCallOp
//===----------------------------------------------------------------------===//

def CIR_LLVMIntrinsicCallOp : CIR_Op<"call_llvm_intrinsic"> {
  let summary = "Call to llvm intrinsic functions that is not defined in CIR";
  let description = [{
    `cir.call_llvm_intrinsic` operation represents a call-like expression which has
    return type and arguments that maps directly to a llvm intrinsic.
    It only records intrinsic `intrinsic_name`.
  }];

  let results = (outs Optional<CIR_AnyType>:$result);
  let arguments = (ins
                   StrAttr:$intrinsic_name,
                   OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags,
                   Variadic<CIR_AnyType>:$arg_ops);

  let skipDefaultBuilders = 1;

  let assemblyFormat = [{
    $intrinsic_name $arg_ops `:` functional-type($arg_ops, $result)
    (`fastmath` `` $fastmath_flags^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::StringAttr":$intrinsic_name, "mlir::Type":$resType,
              CArg<"mlir::ValueRange", "{}">:$operands,
              CArg<"cir::FastMathFlagsAttr", "{}">:$fastmath), [{
      $_state.addAttribute("intrinsic_name", intrinsic_name);
      if (fastmath)
        $_state.addAttribute("fastmath_flags", fastmath);
      $_state.addOperands(operands);
      if (resType)
        $_state.addTypes(resType);
    }]>,
  ];
}

//===----------------------------------------------------------------------===//
// NewArrayOp
//===----------------------------------------------------------------------===//

def CIR_NewArrayOp : CIR_Op<"new_array", [
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Allocate memory for an array";
  let description = [{
    The `cir.new_array` operation allocates memory for an array. This represents
    a `new T[n]` expression.

    The `callee` attribute specifies the operator `new` function to call. The
    `args` are passed onto this function to perform the allocation.

    The result of this operation is a pointer to the allocation.

    The other attributes of this are passed directly onto the call to the
    callee function.

    Example:

    ```
    %0 = cir.new_array @_Znam(%size) : (!u64i) -> !cir.ptr<!void>
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$callee,
    Variadic<CIR_AnyType>:$args,
    UnitAttr:$nothrow,
    UnitAttr:$nounwind,
    UnitAttr:$willreturn,
    OptionalAttr<CIR_InlineKindAttr>:$inline_kind,
    OptionalAttr<CIR_MemoryEffectsAttr>:$memory_effects,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs,
    DefaultValuedAttr<CIR_CallingConvAttr, "cir::CallingConv::C">
      :$calling_conv
  );

  let results = (outs CIR_PointerType:$allocation);

  let assemblyFormat = [{
    $callee `(` $args `)` `:` functional-type($args, $allocation)
    prop-dict attr-dict
  }];

  let hasLLVMLowering = false;
  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// DeleteArrayOp
//===----------------------------------------------------------------------===//

def CIR_DeleteArrayOp : CIR_Op<"delete_array"> {
  let summary = "Delete address representing an array";
  let description = [{
    `cir.delete_array` operation deletes an array. For example, `delete[] ptr;`
    will be translated to `cir.delete_array %ptr`.

    The `delete_fn` attribute specifies the operator delete function to call.
    The optional `delete_params` attribute describes the parameters needed by
    the operator delete call. When absent, all parameters have default values.

    The `element_dtor` attribute, when present, specifies the destructor to call
    on each array element before deallocation.

    The `dtor_may_throw` unit property, when present, indicates that the
    element destructor may throw exceptions.

    The `element_align` attribute gives the element type's alignment in bytes,
    as the C++ ABI uses it to size the array cookie. It must be the same value
    the corresponding `new[]` used. It is required when the operation has an
    `element_dtor` or the `delete_params` takes an allocation size.
  }];

  let arguments = (ins
    CIR_PointerType:$address,
    FlatSymbolRefAttr:$delete_fn,
    OptionalAttr<CIR_UsualDeleteParamsAttr>:$delete_params,
    OptionalAttr<FlatSymbolRefAttr>:$element_dtor,
    UnitProp:$dtor_may_throw,
    OptionalAttr<CIR_AlignmentAttr>:$element_align
  );

  let extraClassDeclaration = [{
    /// Whether this operation reads an array cookie, which requires
    /// 'element_align'.
    bool hasArrayCookie() {
      return getElementDtorAttr() ||
             (getDeleteParamsAttr() && getDeleteParamsAttr().getSize());
    }
  }];

  let assemblyFormat = [{
    $address `:` qualified(type($address))
    `delete_fn` `(` $delete_fn `)`
    (`delete_params` `` $delete_params^)?
    (`element_dtor` `(` $element_dtor^ `)`)?
    (`dtor_may_throw` $dtor_may_throw^)?
    (`element_align` `(` $element_align^ `)`)?
    attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// CallOp and TryCallOp
//===----------------------------------------------------------------------===//

class CIR_CallOpBase<string mnemonic, list<Trait> extra_traits = []>
    : CIR_Op<mnemonic, !listconcat(extra_traits, [
        DeclareOpInterfaceMethods<ArgAndResultAttrsOpInterface>,
        DeclareOpInterfaceMethods<CIRCallOpInterface>,
        DeclareOpInterfaceMethods<SymbolUserOpInterface>
      ])> {
  let extraClassDeclaration = [{
    /// Get the argument operands to the called function.
    mlir::OperandRange getArgOperands();
    mlir::MutableOperandRange getArgOperandsMutable();

    /// Return the callee of this operation
    mlir::CallInterfaceCallable getCallableForCallee() {
      if (auto calling =
              (*this)->getAttrOfType<mlir::SymbolRefAttr>(getCalleeAttrName()))
        return calling;
      return getOperand(0);
    }

    void setCalleeFromCallable(::mlir::CallInterfaceCallable callee);

    /// Returns the `cir.func` being called or null if the call is indirect or
    /// cannot be resolved.
    cir::FuncOp resolveCalleeInTable(mlir::SymbolTableCollection &symbolTable);

    void setArg(unsigned index, mlir::Value value) {
      if (!isIndirect()) {
        setOperand(index, value);
        return;
      }

      // For indirect call, the operand list is shifted by one.
      setOperand(index + 1, value);
    }
  }];

  let extraClassDefinition = [{
    bool $cppClass::isIndirect() { return !getCallee(); }

    bool $cppClass::isNoReturn() {
      return cir::hasUnitAttr(getOperation(), cir::UnitAttrKind::NoReturn);
    }

    void $cppClass::setCalleeFromCallable(
        ::mlir::CallInterfaceCallable callee) {
      bool wasIndirect = isIndirect();
      if (auto symbol = llvm::dyn_cast<mlir::SymbolRefAttr>(callee)) {
        if (wasIndirect)
          (*this)->eraseOperand(0);
        (*this)->setAttr(getCalleeAttrName(), symbol);
        return;
      }

      auto calleeValue = llvm::cast<mlir::Value>(callee);
      if (wasIndirect) {
        setOperand(0, calleeValue);
        return;
      }
      (*this)->removeAttr(getCalleeAttrName());
      (*this)->insertOperands(0, calleeValue);
    }

    cir::FuncOp $cppClass::resolveCalleeInTable(
        mlir::SymbolTableCollection &symbolTable) {
      mlir::FlatSymbolRefAttr callee = getCalleeAttr();
      if (!callee)
        return {};
      return symbolTable.lookupNearestSymbolFrom<cir::FuncOp>(*this, callee);
    }
  }];

  let hasCustomAssemblyFormat = 1;
  let skipDefaultBuilders = 1;

  // TODO(cir): for now cir.call is just a tiny shell of what it will become.
  // More attributes, arguments, and properties will be added in the future as
  // the upstreaming process moves on. The verifiers is also missing for now,
  // will add in the future.

  dag commonArgs = (ins OptionalAttr<FlatSymbolRefAttr>:$callee,
      Variadic<CIR_AnyType>:$args,
      UnitAttr:$nothrow,
      UnitAttr:$nounwind,
      UnitAttr:$willreturn,
      OptionalAttr<CIR_InlineKindAttr>:$inline_kind,
      DefaultValuedAttr<CIR_TailCallKindAttr, "cir::TailCallKind::None">
        :$tail_call_kind,
      OptionalAttr<CIR_MemoryEffectsAttr>:$memory_effects,
      OptionalAttr<DictArrayAttr>:$arg_attrs,
      OptionalAttr<DictArrayAttr>:$res_attrs,
      DefaultValuedAttr<CIR_CallingConvAttr, "cir::CallingConv::C">
        :$calling_conv
      );
}

def CIR_CallOp : CIR_CallOpBase<"call", [NoRegionArguments]> {
  let summary = "call a function";
  let description = [{
    The `cir.call` operation represents a function call. It could represent
    either a direct call or an indirect call.

    If the operation represents a direct call, the callee should be defined
    within the same symbol scope as the call. The `callee` attribute contains a
    symbol reference to the callee function. All operands of this operation are
    arguments to the callee function.

    If the operation represents an indirect call, the `callee` attribute is
    empty. The first operand of this operation must be a pointer to the callee
    function. The rest operands are arguments to the callee function.

    The `calling_conv` attribute specifies the calling convention used at the
    call site. It defaults to `CallingConv::C`, which is omitted when printed.
    Other calling conventions are printed as `cc(<mnemonic>)`, e.g.
    `cc(spir_function)`.

    The `tail_call_kind` attribute says whether the call is a tail call, with
    the same four states as a call in LLVM IR: `none`, which is the default and
    is omitted when printed, `tail`, `musttail` and `notail`. A `tail` call is a
    candidate to be a tail call, such as the call of a thunk to its target,
    while a `musttail` call is required to be one. A call can only be one of
    them. They are printed as a keyword after the calling convention.

    Example:

    ```
    %0 = cir.call @foo()
    cir.call @bar() cc(spir_function) : () -> ()
    %1 = cir.call @baz() tail : () -> !s32i
    %2 = cir.call @qux() musttail : () -> !s32i
    ```
  }];

  let results = (outs Optional<CIR_AnyType>:$result);
  let arguments = commonArgs;

  let skipDefaultBuilders = 1;

  let builders = [
    OpBuilder<(ins "mlir::SymbolRefAttr":$callee, "mlir::Type":$resType,
                   "mlir::ValueRange":$operands), [{
      $_state.addOperands(operands);
      if (callee)
        $_state.addAttribute("callee", callee);
      if (resType && !isa<VoidType>(resType))
        $_state.addTypes(resType);
    }]>
  ];
}

def CIR_TryCallOp : CIR_CallOpBase<"try_call",[
  Terminator
]> {
  let summary = "try_call operation";
  let description = [{
    Similar to `cir.call` but requires two destination blocks,
    one which is used if the call returns without throwing an
    exception (the "normal" destination) and another which is used
    if an exception is thrown (the "unwind" destination). 

    This operation is used only after the CFG flatterning pass.

    Example:

    ```
    // Before CFG flattening
    cir.try {
      %call = cir.call @division(%a, %b) : () -> !s32i
      cir.yield
    } catch all {
      cir.yield
    }

    // After CFG flattening
    %call = cir.try_call @division(%a, %b) ^normalDest, ^unwindDest
      : (f32, f32) -> f32
    ^normalDest:
      cir.br ^afterTryBlock
    ^unwindDest:
      %exception_ptr, %type_id = cir.eh.inflight_exception
      cir.br ^catchHandlerBlock(%exception_ptr : !cir.ptr<!void>)
    ^catchHandlerBlock:
      ...
    ```
  }];

  let arguments = commonArgs;
  let results = (outs Optional<CIR_AnyType>:$result);
  let successors = (successor 
    AnySuccessor:$normalDest,
    AnySuccessor:$unwindDest
  );

  let skipDefaultBuilders = 1;

  let builders = [
    OpBuilder<(ins "mlir::SymbolRefAttr":$callee,
                "mlir::Type":$resType,
               "mlir::Block *":$normalDest,
               "mlir::Block *":$unwindDest,
               CArg<"mlir::ValueRange", "{}">:$callOperands,
               CArg<"cir::MemoryEffectsAttr", "{}">:$memoryEffects), [{
      $_state.addOperands(callOperands);

      if (callee)
        $_state.addAttribute("callee", callee);
      if (resType && !isa<VoidType>(resType))
        $_state.addTypes(resType);

      if (memoryEffects)
        $_state.addAttribute("memory_effects", memoryEffects);

      // Handle branches
      $_state.addSuccessors(normalDest);
      $_state.addSuccessors(unwindDest);
    }]>,
    OpBuilder<(ins "mlir::Value":$ind_target,
               "FuncType":$fn_type,
               "mlir::Block *":$normalDest,
               "mlir::Block *":$unwindDest,
               CArg<"mlir::ValueRange", "{}">:$callOperands,
               CArg<"cir::MemoryEffectsAttr", "{}">:$memoryEffects), [{
      ::llvm::SmallVector<mlir::Value, 4> finalCallOperands({ind_target});
      finalCallOperands.append(callOperands.begin(), callOperands.end());
      $_state.addOperands(finalCallOperands);

      if (!fn_type.hasVoidReturn())
        $_state.addTypes(fn_type.getReturnType());

      if (memoryEffects)
        $_state.addAttribute("memory_effects", memoryEffects);

      // Handle branches
      $_state.addSuccessors(normalDest);
      $_state.addSuccessors(unwindDest);
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// CoroutineOp
//===----------------------------------------------------------------------===//

def CIR_CoroutineOp : CIR_Op<"coroutine", [
  DeclareOpInterfaceMethods<RegionBranchOpInterface, ["getSuccessorInputs"]>,
  NoRegionArguments, RecursivelySpeculatable, AutomaticAllocationScope
]> {

  let summary = "Groups a coroutine's structured suspend/resume/destroy control flow";
  let description = [{
    `cir.coroutine` is an op consisting of seven regions: `initial_suspend`,
    `body`, `final_suspend`, grp (TODO),`unwind` (TODO), `destroy`, and`exit`.

    - `initial_suspend`: the coroutine ramp/setup region. Its `cir.await` marked
      `init` is the ramp boundary: the coroutine frame and its associated state
      are established before this point, and crossing the await transfers
      execution to `body`.

    - `body`: the user-written coroutine body, arbitrary CFG, zero or more
      `cir.await`s at any nesting depth, terminated by `cir.co_return` or a
      plain `cir.yield` if control simply falls off the end. This region is
      a structural boundary separating the coroutine's setup and teardown
      logic (initial suspend, final suspend, destroy) from the
      user-provided statements of the original function body, including
      `co_await` and `co_return` expressions. In particular,
      `cir.co_return` operations inside this region mark coroutine exit
      points and introduce structured control flow that transfers
      execution to `final_suspend`.

    - `final_suspend`: at most one `cir.await`, marked `final`. Nothing
      else. Corresponds to `co_await promise.final_suspend()`. Suspending
      at this final suspend point is valid: the coroutine stays suspended
      until it is destroyed. Resuming past this point is undefined behavior
      in valid programs, so its `resume` edge is expected to be dead in
      practice, but is kept for structural symmetry with the other two
      suspend regions.

    - `gro`: TODO.

    - `unwind`: TODO.

    - `destroy`: destroys the coroutine state: the promise, then the
      parameter copies, then the coroutine frame (`coro.free` + `delete`).
      Reached by an explicit `destroy()` call on a suspended handle, or by
      normal completion through `initial_suspend` or `final_suspend`, and
      falls through to `exit`. It runs the destructors unconditionally, so an
      exception must not reach it. An exception from one of these destructors
      still destroys the remaining parameter copies and frees the frame before
      it leaves the op, through `cir.cleanup.scope` operations of kind `all`
      around them.

    - `exit`: the shared return-to-caller path. Reached directly from any
      suspend point that isn't being destroyed (the coroutine is just
      pausing), and from `destroy`. Holds `coro.end` + the actual
      `cir.return`.

  }];

  // TODO(cir): Add GRO and EH
  let regions = (region AnyRegion:$initialSuspend,
                        AnyRegion:$body,
                        AnyRegion:$finalSuspend,
                        AnyRegion:$destroy,
                        AnyRegion:$exit);

  let skipDefaultBuilders = 1;

  let builders = [
    OpBuilder<(ins "BuilderCallbackRef":$initialSuspendBuilder,
      "BuilderCallbackRef":$bodyBuilder,
      "BuilderCallbackRef":$finalSuspendBuilder,
      "BuilderCallbackRef":$destroyBuilder,
      "BuilderCallbackRef":$exitBuilder)>
  ];

  let assemblyFormat = [{
    `initialSuspend` `:` $initialSuspend `,`
    `body` `:` $body `,`
    `finalSuspend` `:` $finalSuspend `,`
    `destroy` `:` $destroy `,`
    `exit` `:` $exit
    attr-dict
  }];

  let hasLLVMLowering = false;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// AwaitOp
//===----------------------------------------------------------------------===//

def CIR_AwaitKind : CIR_I32Enum<"AwaitKind", "await kind", [
  I32EnumCase<"Init", 0, "init">,
  I32EnumCase<"User", 1, "user">,
  I32EnumCase<"Yield", 2, "yield">,
  I32EnumCase<"Final", 3, "final">
]>;

def CIR_AwaitKindAttr : CIR_EnumAttr<CIR_AwaitKind, "await">;

def CIR_AwaitOp : CIR_RegionBranchOpBase<"await", [
  RecursivelySpeculatable, NoRegionArguments, HasAncestor<"CoroutineOp">
]> {
  let summary = "Wraps C++ co_await implicit logic";
  let description = [{
    The under the hood effect of using C++ `co_await expr` roughly
    translates to:

    ```c++
    // co_await expr;

    auto &&x = CommonExpr();
    if (!x.await_ready()) {
       ...
       x.await_suspend(...);
       ...
    }
    x.await_resume();
    ```

    `cir.await` represents this logic by using 3 regions:
      - ready: covers veto power from x.await_ready()
      - suspend: wraps actual x.await_suspend() logic
      - resume: handles x.await_resume()

    Breaking this up in regions allows individual scrutiny of conditions
    which might lead to folding some of them out. Lowerings coming out
    of CIR, e.g. LLVM, should use the `suspend` region to track more
    lower level codegen (e.g. intrinsic emission for coro.save/coro.suspend).

    There are also 4 flavors of `cir.await` available:
    - `init`: compiler generated initial suspend via implicit `co_await`.
    - `user`: also known as normal, representing a user written `co_await`.
    - `yield`: user written `co_yield` expressions.
    - `final`: compiler generated final suspend via implicit `co_await`.

    ```
      cir.scope {
        ... // auto &&x = CommonExpr();
        cir.await(user, ready : {
          ... // x.await_ready()
        }, suspend : {
          ... // x.await_suspend()
        }, resume : {
          ... // x.await_resume()
        })
      }
    ```

    Note that resulution of the common expression is assumed to happen
    as part of the enclosing await scope.
  }];

  let arguments = (ins CIR_AwaitKindAttr:$kind);
  let regions = (region SizedRegion<1>:$ready,
                        SizedRegion<1>:$suspend,
                        SizedRegion<1>:$resume);
  let assemblyFormat = [{
    `(` enum($kind) `,`
    `ready` `:` $ready `,`
    `suspend` `:` $suspend `,`
    `resume` `:` $resume `,`
    `)`
    attr-dict
  }];

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins
      "cir::AwaitKind":$kind,
      CArg<"BuilderCallbackRef",
           "nullptr">:$readyBuilder,
      CArg<"BuilderCallbackRef",
           "nullptr">:$suspendBuilder,
      CArg<"BuilderCallbackRef",
           "nullptr">:$resumeBuilder
      )>
  ];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// CoReturnOp
//===----------------------------------------------------------------------===//

def CIR_CoReturnOp : CIR_Op<"co_return", [
  ReturnLike, Pure, Terminator, HasAncestor<"CoroutineOp">
]> {
  let summary = "Coroutine return operation";
  let description = [{
    The `cir.co_return` operation models a coroutine return point inside the
    `body` region of a `cir.coroutine`. It may be nested within other
    operations or regions inside that body.
  }];

  let assemblyFormat = [{
    attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsics
//===----------------------------------------------------------------------===//

class CIR_CoroIntrinsicOp<string mnem, dag ins, dag outs,
                          list<Trait> traits = []>
                          : CIR_Op<"coro.intrinsic." # mnem, traits> {
  let hasLLVMLowering = 1;
  let arguments = ins;
  let results = outs;

  let assemblyFormat = [{
    `(` operands `)` `:` functional-type(operands, results) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic IdOp
//===----------------------------------------------------------------------===//

def CIR_CoroIdOp : CIR_CoroIntrinsicOp<"id",
    (ins CIR_AnyIntType:$align, CIR_VoidPtrType:$promise,
         CIR_VoidPtrType:$coroaddr, CIR_VoidPtrType:$fnaddrs),
    (outs Token:$result), [TokenProducerTrait]> {
  let summary = "Represents llvm.coro.id";
  let description = [{
    Marks the beginning of a coroutine's lifetime and identifies it to the
    rest of the coroutine intrinsics. Takes the required alignment of the
    coroutine frame, a pointer to the coroutine promise (or null if none),
    the address of the coroutine function itself, and an opaque pointer used
    by the frontend to convey additional information to the coroutine
    lowering passes (or null).

    The result is a token that must be passed to every other
    `coro.intrinsic.*` operation associated with this coroutine
    (`coro.alloc`, `coro.begin`, `coro.free`, etc.), tying them all to the
    same coroutine instance.
  }];
  let llvmOp = "CoroIdOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic AllocOp
//===----------------------------------------------------------------------===//

def CIR_CoroAllocOp : CIR_CoroIntrinsicOp<"alloc", (ins Token:$id),
    (outs CIR_AnyBoolType:$result), [TokenConsumerTrait]> {
  let summary = "Represents llvm.coro.alloc";
  let description = [{
    Queries whether the coroutine identified by `id` needs a dynamically
    allocated frame. Returns `true` if the coroutine frame must be allocated,
    or `false` otherwise.
  }];
  let llvmOp = "CoroAllocOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic BeginOp
//===----------------------------------------------------------------------===//

def CIR_CoroBeginOp : CIR_CoroIntrinsicOp<"begin",
    (ins Token:$id, CIR_VoidPtrType:$coroframeAddr),
    (outs CIR_VoidPtrType:$result), [TokenConsumerTrait]> {
  let summary = "Represents llvm.coro.begin";
  let description = [{
    Initializes the coroutine frame using `coroframeAddr`. `id` is the token
    from `coro.intrinsic.id`, and `coroframeAddr` points to the memory used
    for the coroutine frame. Returns the coroutine handle.
  }];
  let llvmOp = "CoroBeginOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic EndOp
//===----------------------------------------------------------------------===//

def CIR_CoroEndOp : CIR_CoroIntrinsicOp<"end",
    (ins CIR_VoidPtrType:$handle, CIR_AnyBoolType:$unwind, Token:$resultToken),
    (outs CIR_AnyVoidType:$result), [TokenConsumerTrait]> {
  let summary = "Represents llvm.coro.end";
  let description = [{
    Marks a point at which a coroutine must be suspended or destroyed for the
    last time, e.g. right before the coroutine returns control to its caller
    for the final time, or along an exceptional unwind path. `handle` is the
    coroutine handle produced by `coro.intrinsic.begin`, and `unwind`
    indicates whether this occurrence of `coro.intrinsic.end` lies on the
    unwind path (`true`) or the normal control-flow path (`false`).
  }];
  let llvmOp = "CoroEndOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic FreeOp
//===----------------------------------------------------------------------===//

def CIR_CoroFreeOp : CIR_CoroIntrinsicOp<"free",
    (ins Token:$id, CIR_VoidPtrType:$coroframe),
    (outs CIR_VoidPtrType:$result), [TokenConsumerTrait]> {
  let summary = "Represents llvm.coro.free";
  let description = [{
    Given the coroutine identified by `id` and its frame pointer `coroframe`
    (the handle from `coro.intrinsic.begin`), returns the pointer that must
    be passed to the deallocation function to free the coroutine frame, or a
    null pointer if the coroutine frame was not dynamically allocated.
  }];
  let llvmOp = "CoroFreeOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic SizeOp
//===----------------------------------------------------------------------===//

def CIR_CoroSizeOp
    : CIR_CoroIntrinsicOp<"size", (ins),
                          (outs CIR_AnyFundamentalUIntType:$result)> {
  let summary = "Represents llvm.coro.size";
  let description = [{
    Returns the size, in bytes, of the coroutine frame.
  }];
  let llvmOp = "CoroSizeOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic AlignOp
//===----------------------------------------------------------------------===//

def CIR_CoroAlignOp
    : CIR_CoroIntrinsicOp<"align", (ins),
                          (outs CIR_AnyFundamentalUIntType:$result)> {
  let summary = "Represents llvm.coro.align";
  let description = [{
    Returns the alignment requirement, in bytes, of the coroutine frame.
  }];
  let llvmOp = "CoroAlignOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic SuspendOp
//===----------------------------------------------------------------------===//

def CIR_CoroSuspendOp : CIR_CoroIntrinsicOp<"suspend",
    (ins Token:$save, CIR_AnyBoolType: $final),
    (outs CIR_SInt8:$result), [TokenConsumerTrait]> {
  let summary = "Represents llvm.coro.suspend";
  let description = [{
    `cir.coro.intrinsic.suspend` represents the `llvm.coro.suspend` intrinsic.

    It marks the point where execution of a switched-resume coroutine is
    suspended and control returns to the caller. The result value indicates
    how the coroutine should proceed: -1 if suspended, 0 if resumed, or 1
    if destroyed.

    The `id` operand is the token produced by a `cir.coro.save` that marks
    the point when the coroutine state is prepared for suspension.

    The `final` operand indicates whether this is a final suspend point.
    If more than one suspend point is marked final, the resume and destroy
    branches must lead to the same basic blocks.
  }];
  let llvmOp = "CoroSuspendOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic SaveOp
//===----------------------------------------------------------------------===//

def CIR_CoroSaveOp : CIR_CoroIntrinsicOp<"save",
    (ins CIR_VoidPtrType:$coroaddr),
    (outs Token:$result), [TokenProducerTrait]> {
  let summary = "Represents llvm.coro.save";
  let description = [{
    `cir.coro.intrinsic.save` represents the `llvm.coro.save` intrinsic.

    It marks the point where a coroutine needs to update its state to
    prepare for resumption, so that it is considered suspended (and thus
    eligible for resumption).
  }];
  let llvmOp = "CoroSaveOp";
}

//===----------------------------------------------------------------------===//
// Coroutine CoroExitOP
//===----------------------------------------------------------------------===//

def CIR_CoroExitOp : CIR_Op<"coro.exit", [
  Terminator
]> {
  let summary = "Branches to the enclosing cir.coroutine's exit region";
  let description = [{
    Placeholder emitted while flattening `cir.await`. `cir.coroutine`flattening
    rewrites it into a `cir.br` to the `exit` block.
    It must not survive flattening.
  }];
  let assemblyFormat = "attr-dict";
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Coroutine CoroCleanupOP
//===----------------------------------------------------------------------===//

def CIR_CoroCleanupOp : CIR_Op<"coro.cleanup", [
  Terminator
]> {
  let summary = "Branches through the enclosing cleanups to the coroutine cleanup";
  let description = [{
    Placeholder emitted for the destroy case of a flattened `cir.await`.
    Like `cir.co_return`, it leaves every enclosing `cir.cleanup.scope`
    through its cleanup, so the destructors of locals in scope run first.
    `cir.coroutine` flattening then rewrites it into a branch to the
    `destroy` region, which frees the frame and continues to the `exit`
    region. It must not survive flattening.
  }];
  let assemblyFormat = "attr-dict";
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic PromiseOp
//===----------------------------------------------------------------------===//

def CIR_CoroPromiseOp : CIR_CoroIntrinsicOp<"promise",
    (ins CIR_VoidPtrType:$coroframe, CIR_AnyIntType:$align,
    CIR_BoolType:$isFromPromise),
    (outs CIR_VoidPtrType:$result)> {
  let summary = "Represents llvm.coro.promise";
  let description = [{
    Given a coroutine handle (if `isFromPromise` is false) or a pointer to a
    coroutine promise (if `isFromPromise` is true), obtains a pointer to the
    coroutine promise or the coroutine handle, respectively. `align` is the
    alignment requirement of the promise, and `isFromPromise` indicates the
    direction of the transformation: `true` recovers the coroutine handle
    from a promise pointer, `false` recovers the promise pointer from a
    coroutine handle. Using this op on a coroutine without a coroutine
    promise is undefined behavior.
  }];

  let llvmOp = "CoroPromiseOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic ResumeOp
//===----------------------------------------------------------------------===//

def CIR_CoroResumeOp : CIR_CoroIntrinsicOp<"resume",
    (ins CIR_VoidPtrType:$handle), (outs )> {
  let summary = "Represents llvm.coro.resume";
  let description = [{
    Resumes a suspended coroutine identified by `handle`. Resuming a
    coroutine that is not currently suspended is undefined behavior.
  }];
  let llvmOp = "CoroResumeOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic DestroyOp
//===----------------------------------------------------------------------===//

def CIR_CoroDestroyOp : CIR_CoroIntrinsicOp<"destroy",
    (ins CIR_VoidPtrType:$handle), (outs )> {
  let summary = "Represents llvm.coro.destroy";
  let description = [{
    Destroys a suspended coroutine identified by `handle`. Destroying a
    coroutine that is not currently suspended is undefined behavior.
  }];
  let llvmOp = "CoroDestroyOp";
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic DoneOp
//===----------------------------------------------------------------------===//

def CIR_CoroDoneOp : CIR_CoroIntrinsicOp<"done", (ins CIR_VoidPtrType:$handle),
    (outs CIR_BoolType:$done)> {
  let summary = "Represents llvm.coro.done";
  let description = [{
    Checks whether the coroutine identified by `handle` is currently
    suspended at its final suspend point. `handle` must be a handle to a
    suspended coroutine.
  }];
  let llvmOp = "CoroDoneOp";
}

//===----------------------------------------------------------------------===//
// CoroSuspendPoint
//===----------------------------------------------------------------------===//

def CIR_CoroSuspendPoint : CIR_Op<"coro.suspend_point", [
  Pure, Terminator, HasParent<"AwaitOp">,
  DeclareOpInterfaceMethods<RegionBranchTerminatorOpInterface, [
    "getMutableSuccessorOperands"
  ]>
]> {
  let summary = "Marks the point where a coroutine actually suspends";
  let description = [{
    Terminates the `suspend` region of a `cir.await`. It has no explicit
    successors; the destination is determined by `CoroutineOp`
    according to how the suspended coroutine is subsequently handled:

    - resume: continues execution through the `cir.await`'s `resume` region
      when the coroutine handle is resumed.

    - exit: transfers directly to the enclosing `cir.coroutine`'s `exit`
      region when the coroutine remains suspended. The coroutine frame remains
      alive and no cleanups are performed.

    - destroy: transfers through the enclosing `cir.cleanup.scope`s to the
      `cir.coroutine`'s `destroy` region when the coroutine handle is
      destroyed.

    When the optional `cond` operand is present, a `false` value vetoes the
    suspension and control branches directly to the `resume` region of the
    enclosing `cir.await`. A `true` value indicates the coroutine actually
    suspends.
  }];

  let arguments = (ins Optional<CIR_AnyBoolType>:$cond);

  let assemblyFormat = [{
    (`(` $cond^ `)`)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins), [{
      /* No operands. */
    }]>
  ];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Coroutine intrinsic NoopOp
//===----------------------------------------------------------------------===//

def CIR_CoroNoopOp : CIR_CoroIntrinsicOp<"noop", (ins),
    (outs CIR_VoidPtrType:$result)> {
  let summary = "Represents llvm.coro.noop";
  let description = [{
    Returns a coroutine handle to a no-op coroutine.
  }];
  let llvmOp = "CoroNoopOp";
}

//===----------------------------------------------------------------------===//
// CopyOp
//===----------------------------------------------------------------------===//

def CIR_CopyOp : CIR_Op<"copy",[
  SameOperandsPointeeType,
  DeclareOpInterfaceMethods<PromotableMemOpInterface>
]> {
  let summary = "Copies contents from a CIR pointer to another";
  let description = [{
    Given two CIR pointers, `src` and `dst`, `cir.copy` will copy the memory
    pointed by `src` to the memory pointed by `dst`.

    The number of bytes copied is inferred from the pointee type. The pointee
    type of `src` and `dst` must match and both must implement the
    `DataLayoutTypeInterface`. The pointers may differ in address space (e.g.
    when assigning through an address-space-qualified pointer); when the two
    pointer types differ, both are printed, `src` first.

    The `volatile` keyword indicates that the operation is volatile.

    The `skip_tail_padding` keyword indicates that only the data bytes should
    be copied, excluding any tail padding. This is used when copying
    potentially-overlapping subobjects where the tail padding might be occupied
    by other objects (e.g. fields marked with `[[no_unique_address]]`). This
    is only valid when the pointee type is a record type.

    The optional `tbaa_struct` attribute describes the fields the copy touches
    and their TBAA access tags, in case the copy is expanded into scalar memory
    operations.

    Examples:

    ```
      // Copying contents from one record to another:
      cir.copy %0 to %1 : !cir.ptr<!record_ty>

      // Copying without tail padding (for overlapping subobjects):
      cir.copy %0 to %1 skip_tail_padding : !cir.ptr<!record_ty>
    ```
  }];

  let arguments = (ins
      Arg<CIR_PointerType, "", [MemWrite]>:$dst,
      Arg<CIR_PointerType, "", [MemRead]>:$src,
      OptionalAttr<CIR_AlignmentAttr>:$dst_alignment,
      OptionalAttr<CIR_AlignmentAttr>:$src_alignment,
      UnitAttr:$is_volatile,
      UnitAttr:$skip_tail_padding,
      OptionalAttr<CIR_TBAAStructFieldArrayAttr>:$tbaa_struct
  );

  let assemblyFormat = [{
    $src (`align` `(` $src_alignment^ `)`)?
    `to`
    $dst (`align` `(` $dst_alignment^ `)`)?
    (`volatile` $is_volatile^)?
    (`skip_tail_padding` $skip_tail_padding^)?
    (`tbaa_struct` `(` $tbaa_struct^ `)`)?
    attr-dict `:` custom<CopyTypes>(type($src), type($dst))
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$dst, "mlir::Value":$src,
                   "mlir::IntegerAttr":$dst_alignment,
                   "mlir::IntegerAttr":$src_alignment,
                   CArg<"bool", "false">:$is_volatile,
                   CArg<"bool", "false">:$skip_tail_padding), [{
      build($_builder, $_state, dst, src, dst_alignment, src_alignment,
            is_volatile, skip_tail_padding, /*tbaa_struct=*/mlir::ArrayAttr());
    }]>
  ];
  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "LLVMTBAALowering &":$tbaaLowering)>;
  let hasVerifier = 1;

  let extraClassDeclaration = [{
    /// Returns the pointer type being copied.
    cir::PointerType getType() { return getSrc().getType(); }

    /// Returns the number of bytes to be copied. When skip_tail_padding is
    /// set, returns the data size (excluding tail padding) of the pointee
    /// record type. Otherwise returns the full type size.
    unsigned getCopySizeInBytes(const mlir::DataLayout &dl) {
      if (getSkipTailPadding())
        return mlir::cast<cir::StructType>(getType().getPointee())
            .computeStructDataSize(dl);
      return dl.getTypeSize(getType().getPointee());
    }
  }];
}

//===----------------------------------------------------------------------===//
// MemCpyOp && MemMoveOp
//===----------------------------------------------------------------------===//

class CIR_MemOp<string mnemonic> : CIR_Op<mnemonic, [
  AllTypesMatch<["dst", "src"]>
]> {
  dag commonArgs = (ins
    Arg<CIR_VoidPtrType, "", [MemWrite]>:$dst,
    Arg<CIR_VoidPtrType, "", [MemRead]>:$src
  );
}

def CIR_MemCpyOp : CIR_MemOp<"libc.memcpy"> {
  let summary = "Equivalent to libc's `memcpy`";
  let description = [{
    Given two CIR pointers, `src` and `dst`, `cir.libc.memcpy` will copy `len`
    bytes from the memory pointed by `src` to the memory pointed by `dst`.

    While `cir.copy` is meant to be used for implicit copies in the code where
    the length of the copy is known, `cir.memcpy` copies only from and to void
    pointers, requiring the copy length to be passed as an argument.

    As is the case for memcpy in the C standard library, this operation
    exhibits undefined behavior (UB) if any of the following conditions hold:
      * `src` and/or `dst` are null pointers; or
      * the memory regions referenced by `src` and `dst` overlap.

    Examples:

    ```
      // Copying 2 bytes from one array to a record:
      %2 = cir.const #cir.int<2> : !u32i
      cir.libc.memcpy %2 bytes from %arr to %record : !cir.ptr<!arr> -> !cir.ptr<!record>
    ```
  }];

  let arguments = !con(commonArgs, (ins
    CIR_AnyFundamentalUIntType:$len,
    OptionalAttr<CIR_AlignmentAttr>:$dst_alignment,
    OptionalAttr<CIR_AlignmentAttr>:$src_alignment
  ));

  let assemblyFormat = [{
    $len `bytes` `from` $src (`align` `(` $src_alignment^ `)`)?
    `to` $dst (`align` `(` $dst_alignment^ `)`)? attr-dict
    `:` type($len) `,` qualified(type($src)) `->` qualified(type($dst))
  }];

  let extraClassDeclaration = [{
    /// Returns the byte length type.
    cir::IntType getLenTy() { return getLen().getType(); }
  }];
}

def CIR_MemMoveOp : CIR_MemOp<"libc.memmove"> {
  let summary = "Equivalent to libc's `memmove`";
  let description = [{
    Given two CIR pointers, `src` and `dst`, `cir.libc.memmove` will copy `len`
    bytes from the memory pointed by `src` to the memory pointed by `dst`.

    similiar to `cir.libc.memcpy` but accounts for overlapping memory.

    Examples:

    ```
      // Copying 2 bytes from one array to a record:
      %2 = cir.const #cir.int<2> : !u32i
      cir.libc.memmove %2 bytes from %arr to %record : !cir.ptr<!void>, !u64i
    ```
  }];

  let arguments = !con(commonArgs, (ins
    CIR_AnyFundamentalUIntType:$len,
    OptionalAttr<CIR_AlignmentAttr>:$dst_alignment,
    OptionalAttr<CIR_AlignmentAttr>:$src_alignment
  ));

  let assemblyFormat = [{
    $len `bytes` `from` $src (`align` `(` $src_alignment^ `)`)?
    `to` $dst (`align` `(` $dst_alignment^ `)`)? attr-dict
    `:` qualified(type($dst)) `,` type($len)
  }];

  let extraClassDeclaration = [{
    /// Returns the byte length type.
    cir::IntType getLenTy() { return getLen().getType(); }
  }];
}

//===----------------------------------------------------------------------===//
// MemSetOp
//===----------------------------------------------------------------------===//

def CIR_MemSetOp : CIR_Op<"libc.memset"> {
  let summary = "Equivalent to libc's `memset`";
  let description = [{
    Given the CIR pointer, `dst`, `cir.libc.memset` will set the first `len`
    bytes of the memory pointed by `dst` to the specified `val`.

    Examples:

    ```
      // Set 2 bytes in a record to 0:
      %len = cir.const #cir.int<2> : !u32i
      %zero = cir.const #cir.int<0> : !u8i
      cir.libc.memset %len bytes at %record to %zero : !cir.ptr<!void>,
                                                       !s32i, !u64i
    ```
  }];

  let arguments = (ins
    Arg<CIR_VoidPtrType, "", [MemWrite]>:$dst,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    CIR_UInt8:$val,
    CIR_AnyFundamentalUIntType:$len
  );

  let assemblyFormat = [{
    $len `bytes` `at` $dst (`align` `(` $alignment^ `)`)? `to` $val attr-dict
    `:` qualified(type($dst)) `,` type($val) `,` type($len)
  }];
}

//===----------------------------------------------------------------------===//
// ReturnAddrOp and FrameAddrOp
//===----------------------------------------------------------------------===//

def CIR_ReturnAddrOp : CIR_Op<"return_address"> {
  let summary =
      "The return address of the current function, or of one of its callers";

  let description = [{
    Represents a call to builtin function ` __builtin_return_address` in CIR.
    This builtin function returns the return address of the current function,
    or of one of its callers.

    The `level` argument is number of frames to scan up the call stack.
    For instance, value of 0 yields the return address of the current function,
    value of 1 yields the return address of the caller of the current function,
    and so forth.

    Examples:

    ```
    %p = return_address(%level) : !cir.ptr<!void>
    ```
  }];

  let arguments = (ins CIR_UInt32:$level);
  let results = (outs CIR_VoidPtrType:$result);
  let assemblyFormat = "`(` $level `)` attr-dict";
}

def CIR_FrameAddrOp : CIR_Op<"frame_address"> {
  let summary =
      "The frame address of the current function, or of one of its callers";

  let description = [{
    Represents a call to builtin function ` __builtin_frame_address` in CIR.
    This builtin function returns the frame address of the current function,
    or of one of its callers. The frame is the area on the stack that holds
    local variables and saved registers. The frame address is normally the
    address of the first word pushed on to the stack by the function.
    However, the exact definition depends upon the processor and the calling
    convention. If the processor has a dedicated frame pointer register, and
    the function has a frame, then __builtin_frame_address returns the value of
    the frame pointer register.

    The `level` argument is number of frames to scan up the call stack.
    For instance, value of 0 yields the frame address of the current function,
    value of 1 yields the frame address of the caller of the current function,
    and so forth.

    Examples:

    ```
    %p = frame_address(%level) : !cir.ptr<!u8i>
    ```
  }];

  let arguments = (ins CIR_UInt32:$level);
  let results = (outs CIR_PointerType:$result);
  let assemblyFormat = "`(` $level `)` attr-dict `:` qualified(type($result))";
}

//===----------------------------------------------------------------------===//
// AddrOfReturnAddrOp
//===----------------------------------------------------------------------===//

def CIR_AddrOfReturnAddrOp : CIR_Op<"address_of_return_address"> {
  let summary = "The place stores the return address of the current function";

  let description = [{
    Represents a call to builtin function `_AddressOfReturnAddress` in CIR.
    This builtin function returns a pointer to the place in the stack frame
    where the return address of the current function is stored.

    Examples:

    ```
    %addr = address_of_return_address() : !cir.ptr<!u8i>
    ```
  }];

  let results = (outs CIR_PointerType:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
}

//===----------------------------------------------------------------------===//
// AMDGPUFeaturePredicateOp
//===----------------------------------------------------------------------===//

def CIR_AMDGPUFeaturePredicateOp : CIR_Op<"amdgpu_feature_predicate"> {
  let summary = "AMDGPU feature predicate resolved at JIT time";

  let description = [{
    Represents `__builtin_amdgcn_processor_is` and
    `__builtin_amdgcn_is_invocable` when targeting AMDGCN-flavored SPIR-V.
    The result is a specialization constant resolved once the concrete
    processor is known.

    `predicate` is `is.<processor>` or `has.<features>`.

    Example:

    ```mlir
    %0 = cir.amdgpu_feature_predicate "is.gfx900"
    ```
  }];

  let arguments = (ins StrAttr:$predicate);
  let results = (outs CIR_BoolType:$result);
  let assemblyFormat = "$predicate attr-dict";
}

//===----------------------------------------------------------------------===//
// StackSaveOp & StackRestoreOp
//===----------------------------------------------------------------------===//

def CIR_StackSaveOp : CIR_Op<"stacksave"> {
  let summary = "remembers the current state of the function stack";
  let description = [{
    Saves current state of the function stack. Returns a pointer to an opaque object
    that later can be passed into cir.stackrestore.
    This is used during the lowering of variable length array allocas.

    This operation corresponds to LLVM intrinsic `stacksave`.

    ```
    %0 = cir.stacksave : <!u8i>
    ```
  }];

  let results = (outs CIR_PointerType:$result);
  let assemblyFormat = "attr-dict `:` qualified(type($result))";
  let llvmOp = "StackSaveOp";
}

def CIR_StackRestoreOp : CIR_Op<"stackrestore"> {
  let summary = "restores the state of the function stack";
  let description = [{
    Restore the state of the function stack to the state it was
    in when the corresponding cir.stacksave executed.
    This is used during the lowering of variable length array allocas.

    This operation corresponds to LLVM intrinsic `stackrestore`.

    ```
    %0 = cir.alloca "saved_stack" align(8) : !cir.ptr<!cir.ptr<!u8i>>
    %1 = cir.stacksave : <!u8i>
    cir.store %1, %0 : !cir.ptr<!u8i>, !cir.ptr<!cir.ptr<!u8i>>
    %2 = cir.load %0 : !cir.ptr<!cir.ptr<!u8i>>, !cir.ptr<!u8i>
    cir.stackrestore %2 : !cir.ptr<!u8i>
    ```
  }];

  let arguments = (ins CIR_PointerType:$ptr);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
  let llvmOp = "StackRestoreOp";
}

//===----------------------------------------------------------------------===//
// LifetimeStartOp & LifetimeEndOp
//===----------------------------------------------------------------------===//

def CIR_LifetimeStartOp : CIR_Op<"lifetime.start", [
  DeclareOpInterfaceMethods<PromotableOpInterface>
]> {
  let summary = "Marks the start of the lifetime of a variable produced by a cir.alloca operation";
  let description = [{
    The `cir.lifetime.start` operation marks the beginning of the lifetime
    of the storage pointed to by `$ptr`. Between this operation and a
    matching `cir.lifetime.end` on the same pointer, the underlying storage
    is considered live; outside that range it is considered dead, and the
    optimizer is free to reuse the storage for other purposes.

    The `cir.scope` is the operation that models the block scope of the C/C++
    source. Once ClangIR is no longer structured, `cir.scope` can no longer express
    the lifetime of a local variable. This happens, for example, after `FlattenCFG`,
    where `cir.scope` regions are dissolved into plain basic blocks, or after
    `HoistAllocas`, where an alloca is moved to the function entry so that its
    position no longer reflects the scope it was declared in. In that form, these
    lifetime markers are what delimit the beginning and end of a variable's
    lifetime.

    The verifier requires `$ptr` to be produced by a `cir.alloca`. For the
    lifetime to be meaningful, a matching `cir.lifetime.end` on the same
    pointer should follow on every control-flow path. This is different from
    LLVM, where an `llvm.lifetime.start` may appear without a matching
    `llvm.lifetime.end` -- there the storage is also implicitly marked dead
    when the function returns (see the
    [LLVM LangRef](https://llvm.org/docs/LangRef.html#int-lifestart)).

    This operation corresponds to the LLVM intrinsic `llvm.lifetime.start`.

    Example:
    ```
    cir.lifetime.start %ptr : !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins CIR_PointerType:$ptr);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
  let hasVerifier = 1;
  let llvmOp = "LifetimeStartOp";
}

def CIR_LifetimeEndOp : CIR_Op<"lifetime.end", [
  DeclareOpInterfaceMethods<PromotableOpInterface>
]> {
  let summary = "Marks the end of the lifetime of a variable produced by a cir.alloca operation";
  let description = [{
    The `cir.lifetime.end` operation marks the end of the lifetime of the
    storage pointed to by `$ptr`. After this operation the underlying storage
    is considered dead, and the optimizer is free to reuse the storage for
    other purposes, until a subsequent `cir.lifetime.start` on the same
    pointer revives it.

    The `cir.scope` is the operation that models the block scope of the C/C++
    source. Once ClangIR is no longer structured, `cir.scope` can no longer express
    the lifetime of a local variable. This happens, for example, after `FlattenCFG`,
    where `cir.scope` regions are dissolved into plain basic blocks, or after
    `HoistAllocas`, where an alloca is moved to the function entry so that its
    position no longer reflects the scope it was declared in. In that form, these
    lifetime markers are what delimit the beginning and end of a variable's
    lifetime.

    The verifier requires `$ptr` to be produced by a `cir.alloca`.
    `cir.lifetime.end` should be preceded by a matching `cir.lifetime.start` on
    the same pointer on every control-flow path that reaches it.

    This operation corresponds to the LLVM intrinsic `llvm.lifetime.end`.

    Example:
    ```
    cir.lifetime.end %ptr : !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins CIR_PointerType:$ptr);
  let assemblyFormat = "$ptr attr-dict `:` qualified(type($ptr))";
  let hasVerifier = 1;
  let llvmOp = "LifetimeEndOp";
}

//===----------------------------------------------------------------------===//
// InlineAsmOp
//===----------------------------------------------------------------------===//

def CIR_AsmFlavor : CIR_I32Enum<"AsmFlavor", "ATT or Intel",
                                    [I32EnumCase<"x86_att", 0>,
                                     I32EnumCase<"x86_intel", 1>]>;

def CIR_AsmFlavorAttr : CIR_EnumAttr<CIR_AsmFlavor, "asm_flavor">;

def CIR_EmptyDictAttr : Attr<CPred<
  "::llvm::isa<::mlir::DictionaryAttr>($_self) && "
  "::llvm::cast<::mlir::DictionaryAttr>($_self).empty()">,
  "empty dictionary">;

def CIR_AsmOperandAttrArray : CIR_TypedArrayAttrBase<
  AnyAttrOf<[UnitAttr, CIR_EmptyDictAttr]>,
  "array of unit attributes or empty dictionaries">;

def CIR_InlineAsmOp : CIR_Op<"asm",
    [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let description = [{
    The `cir.asm` operation represents C/C++ asm inline.

    CIR constraints strings follow the same rules that are established for
    the C level assembler constraints with several differences caused by
    clang::AsmStmt processing.

    Thus, numbers that appears in the constraint string may also refer to:
    - the output variable index referenced by the input operands.
    - the index of early-clobber operand

    `operand_attrs` has one entry per operand, in operand order: a unit
    attribute marks a memory operand (printed as `maybe_memory`) and an empty
    dictionary marks any other operand.
    The operands themselves are stored as VariadicOfVariadic in the following
    order: output, input and then in/out operands. When several output operands
    are present, the result type may be represented as an anonymous record type.

    The `convergent` attribute marks asm that may contain convergent
    operations, so it must not be moved across divergent control flow.

    Example:
    ```C++
    __asm__("foo" : : : );
    __asm__("bar $42 %[val]" : [val] "=r" (x), "+&r"(x));
    __asm__("baz $42 %[val]" : [val] "=r" (x), "+&r"(x) : "[val]"(y));
    ```

    ```
    !rec_22anon2E022 = !cir.record<struct "anon.0" {!cir.int<s, 32>, !cir.int<s, 32>}>
    !rec_22anon2E122 = !cir.record<struct "anon.1" {!cir.int<s, 32>, !cir.int<s, 32>}>
    ...
    %0 = cir.alloca "x" align(4) init : !cir.ptr<!s32i>
    %1 = cir.alloca "y" align(4) init : !cir.ptr<!s32i>
    ...
    %2 = cir.load %0 : !cir.ptr<!s32i>, !s32i
    %3 = cir.load %1 : !cir.ptr<!s32i>, !s32i

    cir.asm(x86_att,
      out = [],
      in = [],
      in_out = [],
      {"foo" "~{dirflag},~{fpsr},~{flags}"}) side_effects

    cir.asm(x86_att,
      out = [],
      in = [],
      in_out = [%2 : !s32i],
      {"bar $$42 $0" "=r,=&r,1,~{dirflag},~{fpsr},~{flags}"}) -> !rec_22anon2E022

    cir.asm(x86_att,
      out = [],
      in = [%3 : !s32i],
      in_out = [%2 : !s32i],
      {"baz $$42 $0" "=r,=&r,0,1,~{dirflag},~{fpsr},~{flags}"}) -> !rec_22anon2E122
    ```
  }];

  let results = (outs Optional<CIR_AnyType>:$res);

  let arguments =
      (ins VariadicOfVariadic<AnyType, "operands_segments">:$asm_operands,
          StrAttr:$asm_string, StrAttr:$constraints, UnitAttr:$side_effects,
          UnitAttr:$convergent, CIR_AsmFlavorAttr:$asm_flavor,
          CIR_AsmOperandAttrArray:$operand_attrs,
          DenseI32ArrayAttr:$operands_segments);

  let builders = [OpBuilder<(ins
      "llvm::ArrayRef<mlir::ValueRange>":$asmOperands,
      "llvm::StringRef":$asmString, "llvm::StringRef":$constraints,
      "bool":$sideEffects, "bool":$convergent, "AsmFlavor":$asmFlavor,
      "llvm::ArrayRef<mlir::Attribute>":$operandAttrs)>];

  let extraClassDeclaration = [{
    /// Returns true if the asm operand at `index`, counted over all asm
    /// operands, is a memory operand: the address of an lvalue that the asm
    /// reads or writes, from a constraint such as "=*m". It is printed as
    /// `maybe_memory`.
    bool isMemoryOperand(unsigned index) {
      assert(index < getOperandAttrs().size() && "operand index out of range");
      return mlir::isa<mlir::UnitAttr>(getOperandAttrs()[index]);
    }
  }];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// UnreachableOp
//===----------------------------------------------------------------------===//

def CIR_UnreachableOp : CIR_Op<"unreachable", [Terminator]> {
  let summary = "invoke immediate undefined behavior";
  let description = [{
    If the program control flow reaches a `cir.unreachable` operation, the
    program exhibits undefined behavior immediately. This operation is useful
    in cases where the unreachability of a program point needs to be explicitly
    marked.

    The `implicit` keyword marks an unreachable that CIRGen synthesized because
    control flows off the end of a non-void function body.
  }];

  let arguments = (ins UnitAttr:$implicit);

  let assemblyFormat = "(`implicit` $implicit^)? attr-dict";

  let llvmOp = "UnreachableOp";
}

//===----------------------------------------------------------------------===//
// TrapOp
//===----------------------------------------------------------------------===//

def CIR_TrapOp : CIR_Op<"trap", [Terminator]> {
  let summary = "Exit the program abnormally";
  let description = [{
    The cir.trap operation causes the program to exit abnormally. The
    implementations may implement this operation with different mechanisms. For
    example, an implementation may implement this operation by calling abort,
    while another implementation may implement this operation by executing an
    illegal instruction.

    The `implicit` keyword marks a trap that CIRGen synthesized because control
    flows off the end of a non-void function body.
  }];

  let arguments = (ins UnitAttr:$implicit);

  let assemblyFormat = "(`implicit` $implicit^)? attr-dict";
}

//===----------------------------------------------------------------------===//
// ArrayCtor & ArrayDtor
//===----------------------------------------------------------------------===//

def CIR_ArrayCtor : CIR_Op<"array.ctor", [
  SingleBlockImplicitTerminator<"cir::YieldOp">
]> {
  let summary = "Initialize array elements with C++ constructors";
  let description = [{
    Initialize each array element using the same C++ constructor. This
    operation has a `body` region and an optional `partial_dtor` region.
    Both regions have a single block whose argument is a pointer to the
    current array element.

    The `body` region contains the constructor call for one element.

    The `partial_dtor` region, when non-empty, contains the destructor call
    for one element. During lowering, it is used to build a cleanup that
    destroys already-constructed elements if a constructor throws. When the
    element type has a trivial destructor or exceptions are disabled, the
    `partial_dtor` region is left empty.

    When `num_elements` is absent, `addr` must be a pointer to a fixed-size
    CIR array type and the element count is derived from that array type.

    When `num_elements` is present, `addr` is a pointer to the first element
    and `num_elements` provides the runtime element count (for example `new
    T[n]`).

    Examples:

    ```
    // Fixed size without partial destructor:
    cir.array.ctor(%0 : !cir.ptr<!cir.array<!rec_S x 42>>) {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @some_ctor(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }

    // Variable size without partial destructor:
    cir.array.ctor(%ptr, %n : !cir.ptr<!rec_S>, !u64i) {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @some_ctor(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }

    // Fixed size with partial destructor:
    cir.array.ctor(%0 : !cir.ptr<!cir.array<!rec_S x 42>>) {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @some_ctor(%arg0) : (!cir.ptr<!rec_S>) -> ()
    } partial_dtor {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @some_dtor(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }
    ```
  }];

  let arguments = (ins
    Arg<CIR_AnyPtrType, "array or element address", [MemWrite, MemRead]>:$addr,
    Optional<CIR_AnyIntType>:$num_elements
  );

  let regions = (region SizedRegion<1>:$body, AnyRegion:$partial_dtor);
  let assemblyFormat = [{
    $addr (`,` $num_elements^)? `:` qualified(type($addr))
    (`,` type($num_elements)^)? $body
    (`partial_dtor` $partial_dtor^)?
    attr-dict
  }];

  let builders = [
    // Static form: addr is ptr<array<T x N>>, no num_elements.
    OpBuilder<(ins "mlir::Value":$addr,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$bodyBuilder,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$partialDtorBuilder), [{
        assert(bodyBuilder && "builder callback expected");
        mlir::OpBuilder::InsertionGuard guard($_builder);
        $_state.addOperands(ValueRange{addr});
        mlir::Region *body = $_state.addRegion();
        $_builder.createBlock(body);
        bodyBuilder($_builder, $_state.location);
        mlir::Region *partialDtor = $_state.addRegion();
        if (partialDtorBuilder) {
          $_builder.createBlock(partialDtor);
          partialDtorBuilder($_builder, $_state.location);
        }
    }]>,
    // Dynamic form: addr is ptr<T>, num_elements is the runtime count.
    OpBuilder<(ins "mlir::Value":$addr, "mlir::Value":$num_elements,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$bodyBuilder,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$partialDtorBuilder), [{
        assert(bodyBuilder && "builder callback expected");
        mlir::OpBuilder::InsertionGuard guard($_builder);
        $_state.addOperands({addr, num_elements});
        mlir::Region *body = $_state.addRegion();
        $_builder.createBlock(body);
        bodyBuilder($_builder, $_state.location);
        mlir::Region *partialDtor = $_state.addRegion();
        if (partialDtorBuilder) {
          $_builder.createBlock(partialDtor);
          partialDtorBuilder($_builder, $_state.location);
        }
    }]>
  ];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

def CIR_ArrayDtor : CIR_Op<"array.dtor", [
  SingleBlockImplicitTerminator<"cir::YieldOp">
]> {
  let summary = "Destroy array elements with C++ destructors";
  let description = [{
    Destroy each array element using the same C++ destructor. This operation
    has one region with one block whose argument is a pointer to the current
    array element.

    When `num_elements` is absent, `addr` must be a pointer to a fixed-size
    CIR array type and the element count is derived from that array type.

    When `num_elements` is present, `addr` is a pointer to the first element
    and `num_elements` provides the runtime element count (e.g. from an array
    cookie for `delete[]`).

    When `dtor_may_throw` is present, the element destructor call may throw
    an exception.

    Elements are destroyed in reverse order.

    Examples:

    ```
    // Fixed-size (stack array, global):
    cir.array.dtor %0 : !cir.ptr<!cir.array<!rec_S x 42>> {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @_ZN1SD1Ev(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }

    // Dynamic count (delete[] with destructor):
    cir.array.dtor %ptr, %n : !cir.ptr<!rec_S>, !u64i {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @_ZN1SD1Ev(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }

    // Dynamic count (delete[] with throwing destructor):
    cir.array.dtor %ptr, %n : !cir.ptr<!rec_S>, !u64i dtor_may_throw {
      ^bb0(%arg0: !cir.ptr<!rec_S>):
        cir.call @_ZN1SD1Ev(%arg0) : (!cir.ptr<!rec_S>) -> ()
    }
    ```
  }];

  let arguments = (ins
    Arg<CIR_AnyPtrType, "array or element address", [MemWrite, MemRead]>:$addr,
    Optional<CIR_AnyIntType>:$num_elements,
    UnitProp:$dtor_may_throw
  );

  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    $addr (`,` $num_elements^)? `:` qualified(type($addr))
    (`,` type($num_elements)^)? (`dtor_may_throw` $dtor_may_throw^)? $body
    attr-dict
  }];

  let builders = [
    // Static form: addr is ptr<array<T x N>>, no num_elements.
    OpBuilder<(ins "mlir::Value":$addr,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$regionBuilder), [{
        assert(regionBuilder && "builder callback expected");
        mlir::OpBuilder::InsertionGuard guard($_builder);
        mlir::Region *r = $_state.addRegion();
        $_state.addOperands(ValueRange{addr});
        $_builder.createBlock(r);
        regionBuilder($_builder, $_state.location);
    }]>,
    // Dynamic form: addr is ptr<T>, num_elements is the runtime count.
    OpBuilder<(ins "mlir::Value":$addr, "mlir::Value":$num_elements,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location)>":$regionBuilder), [{
        assert(regionBuilder && "builder callback expected");
        mlir::OpBuilder::InsertionGuard guard($_builder);
        mlir::Region *r = $_state.addRegion();
        $_state.addOperands({addr, num_elements});
        $_builder.createBlock(r);
        regionBuilder($_builder, $_state.location);
    }]>
  ];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// GetRuntimeMemberOp
//===----------------------------------------------------------------------===//

def CIR_GetRuntimeMemberOp : CIR_Op<"get_runtime_member", [Pure]> {
  let summary = "Get the address of a member of a record";
  let description = [{
    The `cir.get_runtime_member` operation gets the address of a member from
    the input record. The target member is given by a value of type
    `!cir.data_member` (i.e. a pointer-to-data-member value).

    This operation differs from `cir.get_member` in when the target member can
    be determined. For the `cir.get_member` operation, the target member is
    specified as a constant index so the member it returns access to is known
    when the operation is constructed. For the `cir.get_runtime_member`
    operation, the target member is given through a pointer-to-data-member
    value which is unknown until the program being compiled is executed. In
    other words, `cir.get_member` represents a normal member access through the
    `.` operator in C/C++:

    ```cpp
    struct Foo { int x; };
    Foo f;
    (void)f.x;  // cir.get_member
    ```

    And `cir.get_runtime_member` represents a member access through the `.*` or
    the `->*` operator in C++:

    ```cpp
    struct Foo { int x; }
    Foo f;
    Foo *p;
    int Foo::*member;

    (void)f.*member;   // cir.get_runtime_member
    (void)p->*member;  // cir.get_runtime_member
    ```

    This operation expects a pointer to the base record as well as the pointer
    to the target member.
  }];

  let arguments = (ins
    CIR_PtrToRecordType:$addr,
    CIR_DataMemberType:$member);

  let results = (outs Res<CIR_PointerType, "">:$result);

  let assemblyFormat = [{
    $addr `[` $member `:` qualified(type($member)) `]` attr-dict
    `:` qualified(type($addr)) `->` qualified(type($result))
  }];

  let hasVerifier = 1;

  let hasCXXABILowering = true;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// GetMethodOp
//===----------------------------------------------------------------------===//

def CIR_GetMethodOp : CIR_Op<"get_method"> {
  let summary = "Resolve a method to a function pointer as callee";
  let description = [{
    The `cir.get_method` operation takes a pointer to method (!cir.method) and
    a pointer to a class object (!cir.ptr<!cir.record>>) as input, and
    yields a function pointer that points to the actual function corresponding
    to the input method. The operation also applies any necessary adjustments to
    the input object pointer for calling the method and yields the adjusted
    pointer.

    This operation is generated when calling a method through a pointer-to-
    member-function in C++:

    ```cpp
    // Foo *object;
    // int arg;
    // void (Foo::*method)(int);

    (object->*method)(arg);
    ```

    The code above will generate CIR similar to:

    ```
    %callee, %this = cir.get_method %method, %object
    cir.call %callee(%this, %arg)
    ```

    The method type must match the callee type. That is:
    - The return type of the method must match the return type of the callee.
    - The first parameter of the callee must have type `!cir.ptr<!cir.void>`.
    - Types of other parameters of the callee must match the method's
      parameters after the implicit `this` pointer.

    The optional `tbaa` attribute holds the type-based alias analysis access
    tag of the vtable pointer load that resolving a virtual method needs.
  }];

  let arguments = (ins CIR_MethodType:$method, CIR_PtrToRecordType:$object,
                       OptionalAttr<CIR_TBAATagAttr>:$tbaa);
  let results = (outs CIR_PtrToFunc:$callee, CIR_VoidPtrType:$adjusted_this);

  let assemblyFormat = [{
    $method `,` $object
    `:` `(` qualified(type($method)) `,` qualified(type($object)) `)`
    `->` `(` qualified(type($callee)) `,` qualified(type($adjusted_this)) `)`
    (`tbaa` `(` $tbaa^ `)`)? attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;
}

//===----------------------------------------------------------------------===//
// VecCreate
//===----------------------------------------------------------------------===//

def CIR_VecCreateOp : CIR_Op<"vec.create", [Pure]> {
  let summary = "Create a vector value";
  let description = [{
    The `cir.vec.create` operation creates a vector value with the given element
    values. The number of element arguments must match the number of elements
    in the vector type.
  }];

  let arguments = (ins Variadic<CIR_VectorElementType>:$elements);
  let results = (outs CIR_VectorType:$result);

  let assemblyFormat = [{
    `(` ($elements^ `:` type($elements))? `)` `:` qualified(type($result))
    attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecInsertOp
//===----------------------------------------------------------------------===//

def CIR_VecInsertOp : CIR_Op<"vec.insert", [
  Pure,
  TypesMatchWith<"argument type matches vector element type",
    "vec", "value", "mlir::cast<cir::VectorType>($_self).getElementType()">,
  AllTypesMatch<["result", "vec"]>
]> {
  let summary = "Insert one element into a vector object";
  let description = [{
    The `cir.vec.insert` operation produces a new vector by replacing
    the element of the input vector at `index` with `value`.

    ```
    %value = cir.const #cir.int<5> : !s32i
    %index = cir.const #cir.int<2> : !s32i
    %vec_tmp = cir.load %0 : !cir.ptr<!cir.vector<4 x !s32i>>, !cir.vector<4 x !s32i>
    %new_vec = cir.vec.insert %value, %vec_tmp[%index : !s32i] : !cir.vector<4 x !s32i>
    ```
  }];

  let arguments = (ins
    CIR_VectorType:$vec,
    CIR_VectorElementType:$value,
    CIR_AnyFundamentalIntType:$index
  );

  let results = (outs CIR_VectorType:$result);

  let assemblyFormat = [{
    $value `,` $vec `[` $index `:` type($index) `]` attr-dict `:`
    qualified(type($vec))
  }];
}

//===----------------------------------------------------------------------===//
// VecExtractOp
//===----------------------------------------------------------------------===//

def CIR_VecExtractOp : CIR_Op<"vec.extract", [
  Pure,
  TypesMatchWith<"type of 'result' matches element type of 'vec'",
    "vec", "result", "mlir::cast<cir::VectorType>($_self).getElementType()">
]> {
  let summary = "Extract one element from a vector object";
  let description = [{
    The `cir.vec.extract` operation extracts the element at the given index
    from a vector object.

    ```
    %tmp = cir.load %vec : !cir.ptr<!cir.vector<4 x !s32i>>, !cir.vector<4 x !s32i>
    %idx = cir.const #cir.int<1> : !s32i
    %element = cir.vec.extract %tmp[%idx : !s32i] : !cir.vector<4 x !s32i>
    ```
  }];

  let arguments = (ins CIR_VectorType:$vec, CIR_AnyFundamentalIntType:$index);
  let results = (outs CIR_VectorElementType:$result);

  let assemblyFormat = [{
    $vec `[` $index `:` type($index) `]` attr-dict `:` qualified(type($vec))
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Vector reduction operations
//===----------------------------------------------------------------------===//

class CIR_VecReduceOp<string mnemonic, Type inputType, string llvmOpName>
    : CIR_Op<"vec.reduce." # mnemonic, [
  Pure,
  TypesMatchWith<"type of 'result' matches element type of 'input'",
    "input", "result",
    "mlir::cast<cir::VectorType>($_self).getElementType()">
]> {
  let summary = "Reduce a vector using " # mnemonic;
  let description = [{
    Reduces the elements of a vector to a scalar of the vector element type.
  }];

  let arguments = (ins inputType:$input);
  let results = (outs CIR_VectorElementType:$result);

  let assemblyFormat = [{
    `(` $input `)` `:` functional-type(operands, results) attr-dict
  }];

  let llvmOp = llvmOpName;
}

def CIR_VecReduceAddOp
    : CIR_VecReduceOp<"add", CIR_VectorOfIntOrBoolType,
                      "vector_reduce_add">;
def CIR_VecReduceAndOp
    : CIR_VecReduceOp<"and", CIR_VectorOfIntOrBoolType,
                      "vector_reduce_and">;
def CIR_VecReduceMulOp
    : CIR_VecReduceOp<"mul", CIR_VectorOfIntOrBoolType,
                      "vector_reduce_mul">;
def CIR_VecReduceOrOp
    : CIR_VecReduceOp<"or", CIR_VectorOfIntOrBoolType,
                      "vector_reduce_or">;
def CIR_VecReduceSMaxOp
    : CIR_VecReduceOp<"smax", CIR_VectorOfSIntType,
                      "vector_reduce_smax">;
def CIR_VecReduceSMinOp
    : CIR_VecReduceOp<"smin", CIR_VectorOfSIntType,
                      "vector_reduce_smin">;
def CIR_VecReduceUMaxOp
    : CIR_VecReduceOp<"umax",
                      CIR_VectorTypeOf<[CIR_AnyUIntType, CIR_AnyBoolType]>,
                      "vector_reduce_umax">;
def CIR_VecReduceUMinOp
    : CIR_VecReduceOp<"umin",
                      CIR_VectorTypeOf<[CIR_AnyUIntType, CIR_AnyBoolType]>,
                      "vector_reduce_umin">;
def CIR_VecReduceXorOp
    : CIR_VecReduceOp<"xor", CIR_VectorOfIntOrBoolType,
                      "vector_reduce_xor">;

// Floating-point reductions carry fast-math flags, forwarded to the LLVM op
// through `llvmOpProps`.
class CIR_VecReduceFPOp<string mnemonic, string llvmOpName>
    : CIR_Op<"vec.reduce." # mnemonic, [
  Pure,
  TypesMatchWith<"type of 'result' matches element type of 'input'",
    "input", "result",
    "mlir::cast<cir::VectorType>($_self).getElementType()">
]> {
  let summary = "Reduce a floating-point vector using " # mnemonic;
  let arguments = (ins
    CIR_VectorOfFloatType:$input,
    OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags
  );
  let results = (outs CIR_AnyFloatType:$result);

  let assemblyFormat = [{
    `(` $input `)` `:` functional-type(operands, results)
    prop-dict attr-dict
  }];

  let llvmOp = llvmOpName;
  let llvmOpProps = (ins $fastmath_flags);
}

def CIR_VecReduceFMaxOp : CIR_VecReduceFPOp<"fmax", "vector_reduce_fmax">;
def CIR_VecReduceFMinOp : CIR_VecReduceFPOp<"fmin", "vector_reduce_fmin">;

class CIR_VecReduceAccFPOp<string mnemonic, string llvmOpName>
    : CIR_Op<"vec.reduce." # mnemonic, [
  Pure,
  TypesMatchWith<"type of 'accumulator' matches element type of 'input'",
    "input", "accumulator",
    "mlir::cast<cir::VectorType>($_self).getElementType()">,
  TypesMatchWith<"type of 'result' matches element type of 'input'",
    "input", "result",
    "mlir::cast<cir::VectorType>($_self).getElementType()">
]> {
  let summary = "Reduce a floating-point vector using " # mnemonic;
  let arguments = (ins
    CIR_AnyFloatType:$accumulator,
    CIR_VectorOfFloatType:$input,
    OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags
  );
  let results = (outs CIR_AnyFloatType:$result);

  let assemblyFormat = [{
    `(` $accumulator `,` $input `)` `:` functional-type(operands, results)
    prop-dict attr-dict
  }];

  let llvmOp = llvmOpName;
  let llvmOpProps = (ins $fastmath_flags);
}

def CIR_VecReduceFAddOp : CIR_VecReduceAccFPOp<"fadd", "vector_reduce_fadd">;
def CIR_VecReduceFMulOp : CIR_VecReduceAccFPOp<"fmul", "vector_reduce_fmul">;

//===----------------------------------------------------------------------===//
// VecCmpOp
//===----------------------------------------------------------------------===//

def CIR_VecCmpOp : CIR_Op<"vec.cmp", [Pure, SameTypeOperands]> {
  let summary = "Compare two vectors";
  let description = [{
    The `cir.vec.cmp` operation does an element-wise comparison of two vectors
    of the same non-fp type. The result is a vector of the same size as the operands
    whose element type is the signed integral type that is the same size as the
    element type of the operands. The values in the result are 0 or -1.

    ```
    %eq = cir.vec.cmp(eq, %vec_a, %vec_b) : !cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>
    %lt = cir.vec.cmp(lt, %vec_a, %vec_b) : !cir.vector<4 x !s32i>, !cir.vector<4 x !s32i>
    ```
  }];

  let arguments = (ins
    CIR_CmpOpKindAttr:$kind,
    CIR_VectorOfIntOrBoolType:$lhs,
    CIR_VectorOfIntOrBoolType:$rhs
  );

  let results = (outs CIR_VectorType:$result);

  let assemblyFormat = [{
    `(` enum($kind) `,` $lhs `,` $rhs `)` `:` qualified(type($lhs)) `,`
    qualified(type($result)) attr-dict
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecFCmpOp
//===----------------------------------------------------------------------===//

def CIR_VecFCmpOp : CIR_FenvOp<"vec.fcmp", [SameTypeOperands]> {
  let summary = "Compare two floating point vectors";
  let description = [{
    The `cir.vec.fcmp` operation does an element-wise comparison of two vectors
    of the same floating type. The result is a vector of the same size as the
    operands whose element type is signed integral type. The values in the
    result are 0 or -1.

    The optional `fenv` attribute describes constraints on the floating-point
    handling of the operation.

    `signaling` attribute overrides whether a floating-point
    comparison raises an invalid exception for quiet NaN operands if fenv
    attribute is present.

    ```
    %ogt = cir.vec.fcmp(ogt, %va, %vb) : !cir.vector<4 x !cir.float>,
        !cir.vector<4 x !s32i> signaling fenv<>
    ```
  }];

  let prepend arguments = (ins
    CIR_FCmpOpKindAttr:$kind,
    CIR_VectorOfFloatType:$lhs,
    CIR_VectorOfFloatType:$rhs,
    UnitAttr:$signaling
  );

  let results = (outs CIR_VectorType:$result);

  let assemblyFormat = [{
    `(` enum($kind) `,` $lhs `,` $rhs `)` `:` qualified(type($lhs)) `,`
    qualified(type($result)) (`signaling` $signaling^)?
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$result, "cir::FCmpOpKind":$kind,
                   "mlir::Value":$lhs, "mlir::Value":$rhs), [{
      build($_builder, $_state, result, kind, lhs, rhs, /*signaling=*/false,
            cir::FenvAttr{});
    }]>
  ];
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecShuffleOp
//===----------------------------------------------------------------------===//

// TODO: Create an interface that both VecShuffleOp and VecShuffleDynamicOp
// implement.  This could be useful for passes that don't care how the vector
// shuffle was specified.

def CIR_VecShuffleOp : CIR_Op<"vec.shuffle", [
  Pure, AllTypesMatch<["vec1", "vec2"]>
]> {
  let summary = "Combine two vectors using indices passed as constant integers";
  let description = [{
    The `cir.vec.shuffle` operation implements the documented form of Clang's
    `__builtin_shufflevector`, where the indices of the shuffled result are
    integer constants.

    The two input vectors, which must have the same type, are concatenated.
    Each of the integer constant arguments is interpreted as an index into that
    concatenated vector, with a value of -1 meaning that the result value
    doesn't matter. The result vector, which must have the same element type as
    the input vectors and the same number of elements as the list of integer
    constant indices, is constructed by taking the elements at the given
    indices from the concatenated vector. The size of the result vector does
    not have to match the size of the individual input vectors or of the
    concatenated vector.

    ```
    %new_vec = cir.vec.shuffle(%vec_1, %vec_2 : !cir.vector<2 x !s32i>)
        [#cir.int<3> : !s64i, #cir.int<1> : !s64i] : !cir.vector<2 x !s32i>
    ```
  }];

  let arguments = (ins
    CIR_AnyVectorOrMatrixType:$vec1,
    CIR_AnyVectorOrMatrixType:$vec2,
    CIR_IntArrayAttr:$indices
  );

  let results = (outs CIR_AnyVectorOrMatrixType:$result);
  let assemblyFormat = [{
    `(` $vec1 `,` $vec2 `:` qualified(type($vec1)) `)` $indices `:`
     qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecShuffleDynamicOp
//===----------------------------------------------------------------------===//

def CIR_VecShuffleDynamicOp : CIR_Op<"vec.shuffle.dynamic", [
  Pure, AllTypesMatch<["vec", "result"]>
]> {
  let summary = "Shuffle a vector using indices in another vector";
  let description = [{
    The `cir.vec.shuffle.dynamic` operation implements the undocumented form of
    Clang's __builtin_shufflevector, where the indices of the shuffled result
    can be runtime values.

    There are two input vectors, which must have the same number of elements.
    The second input vector must have an integral element type. The elements of
    the second vector are interpreted as indices into the first vector. The
    result vector is constructed by taking the elements from the first input
    vector from the indices indicated by the elements of the second vector.

    ```
    %new_vec = cir.vec.shuffle.dynamic %vec : !cir.vector<4 x !s32i>, %indices
        : !cir.vector<4 x !s32i>
    ```
  }];

  let arguments = (ins CIR_VectorType:$vec, CIR_VectorOfIntType:$indices);
  let results = (outs CIR_VectorType:$result);
  let assemblyFormat = [{
    $vec `:` qualified(type($vec)) `,` $indices `:` qualified(type($indices))
    attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecTernaryOp
//===----------------------------------------------------------------------===//

def CIR_VecTernaryOp : CIR_Op<"vec.ternary", [
  Pure, AllTypesMatch<["result", "lhs", "rhs"]>
]> {
  let summary = "The `cond ? a : b` ternary operator for vector types";
  let description = [{
    The `cir.vec.ternary` operation represents the C/C++ ternary operator,
    `?:`, for vector types, which does a `select` on individual elements of the
    vectors. Unlike a regular `?:` operator, there is no short circuiting. All
    three arguments are always evaluated.  Because there is no short
    circuiting, there are no regions in this operation, unlike cir.ternary.

    The first argument is a vector of integral type. The second and third
    arguments are vectors of the same type and have the same number of elements
    as the first argument.

    The result is a vector of the same type as the second and third arguments.
    Each element of the result is `(bool)a[n] ? b[n] : c[n]`.
  }];

  let arguments = (ins
    CIR_VectorOfIntOrBoolType:$cond,
    CIR_VectorType:$lhs,
    CIR_VectorType:$rhs
  );

  let results = (outs CIR_VectorType:$result);
  let assemblyFormat = [{
    `(` $cond `,` $lhs`,` $rhs `)` `:` qualified(type($cond)) `,`
    qualified(type($lhs)) attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// VecSplatOp
//===----------------------------------------------------------------------===//

def CIR_VecSplatOp : CIR_Op<"vec.splat", [
  Pure,
  TypesMatchWith<"type of 'value' matches element type of 'result'",
    "result", "value",
    "mlir::isa<cir::VectorType>($_self) "
    "? mlir::cast<cir::VectorType>($_self).getElementType() "
    ": mlir::cast<cir::MatrixType>($_self).getElementType()">
]> {
  let summary = "Convert a scalar into a vector or matrix";
  let description = [{
    The `cir.vec.splat` operation creates a vector or matrix value from a
    scalar value. All elements of the result have the same value, that of the
    given scalar.

    It's a separate operation from `cir.vec.create` because more
    efficient LLVM IR can be generated for it, and because some optimization and
    analysis passes can benefit from knowing that all elements of the vector
    have the same value.

    ```
    %value = cir.const #cir.int<3> : !s32i
    %value_vec = cir.vec.splat %value : !s32i, !cir.vector<4 x !s32i>
    %value_mat = cir.vec.splat %value : !s32i, !cir.matrix<2 x 2 x !s32i>
    ```
  }];

  let arguments = (ins CIR_VectorElementType:$value);
  let results = (outs CIR_AnyVectorOrMatrixType:$result);

  let assemblyFormat = [{
    $value `:` type($value) `,` qualified(type($result)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// MatrixExtractOp
//===----------------------------------------------------------------------===//

def CIR_MatrixExtractOp : CIR_Op<"matrix.extract", [
  Pure,
  TypesMatchWith<"type of 'result' matches element type of 'matrix'",
    "matrix", "result", "mlir::cast<cir::MatrixType>($_self).getElementType()">,
  AllTypesMatch<["rowIdx", "columnIdx"]>
]> {
  let summary = "Extract one element from a matrix object";
  let description = [{
    The `cir.matrix.extract` operation extracts the element at the given row 
    and column indices from a matrix object.

    ```
    %rowIdx = cir.const #cir.int<1> : !u64i
    %columnIdx = cir.const #cir.int<2> : !u64i
    %element = cir.matrix.extract %matrix[%rowIdx : !u64i] [%columnIdx : !u64i] 
      : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let arguments = (ins 
    CIR_MatrixType:$matrix,
    CIR_AnyFundamentalIntType:$rowIdx,
    CIR_AnyFundamentalIntType:$columnIdx
  );

  let results = (outs CIR_MatrixElementType:$result);

  let assemblyFormat = [{
    $matrix
    `[` $rowIdx `:` type($rowIdx) `]` `[` $columnIdx `:` type($columnIdx) `]`
    attr-dict `:` qualified(type($matrix))
  }];
}

//===----------------------------------------------------------------------===//
// MatrixExtractRowOp
//===----------------------------------------------------------------------===//

def CIR_MatrixExtractRowOp : CIR_Op<"matrix.extract_row", [
  Pure,
  TypesMatchWith<
    "type of 'result' matches vector type with same element type of 'matrix' "
    "and size equals to num columns",
    "matrix", "result",
    "cir::VectorType::getFixed("
      "mlir::cast<cir::MatrixType>($_self).getElementType(),"
      "mlir::cast<cir::MatrixType>($_self).getNumColumns()"
    ")">
]> {
  let summary = "Extract a row from a matrix object";
  let description = [{
    The `cir.matrix.extract_row` operation extracts a row from from a matrix
    object using a row index.

    ```
    %rowIdx = cir.const #cir.int<1> : !u64i
    %row = cir.matrix.extract_row %matrix[%rowIdx : !u64i]
      : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let arguments = (ins 
    CIR_MatrixType:$matrix,
    CIR_AnyFundamentalIntType:$rowIdx
  );

  let results = (outs CIR_AnyVectorType:$result);

  let assemblyFormat = [{
    $matrix
    `[` $rowIdx `:` type($rowIdx) `]`
    attr-dict `:` qualified(type($matrix))
  }];
}

//===----------------------------------------------------------------------===//
// MatrixInsertOp
//===----------------------------------------------------------------------===//

def CIR_MatrixInsertOp : CIR_Op<"matrix.insert", [
  Pure,
  AllTypesMatch<["matrix", "result"]>,
  TypesMatchWith<"type of 'value' matches element type of 'matrix'",
    "matrix", "value", "mlir::cast<cir::MatrixType>($_self).getElementType()">,
  AllTypesMatch<["rowIdx", "columnIdx"]>
]> {
  let summary = "Insert one element into a matrix object";
  let description = [{
    The `cir.matrix.insert` operation returns a copy of a matrix object with
    the element at the given row and column indices replaced by `value`.

    ```
    %rowIdx = cir.const #cir.int<1> : !u64i
    %columnIdx = cir.const #cir.int<2> : !u64i
    %new = cir.matrix.insert %value, %matrix[%rowIdx : !u64i] [ %columnIdx : !u64i]
      : !cir.matrix<3 x 3 x !cir.float>
    ```
  }];

  let arguments = (ins
    CIR_MatrixElementType:$value,
    CIR_MatrixType:$matrix,
    CIR_AnyFundamentalIntType:$rowIdx,
    CIR_AnyFundamentalIntType:$columnIdx
  );

  let results = (outs CIR_MatrixType:$result);

  let assemblyFormat = [{
    $value `,` $matrix
    `[` $rowIdx `:` type($rowIdx) `]` `[` $columnIdx `:` type($columnIdx) `]`
    attr-dict `:` qualified(type($matrix))
  }];
}

//===----------------------------------------------------------------------===//
// MatrixColumnMajorLoadOp
//===----------------------------------------------------------------------===//

def CIR_MatrixColumnMajorLoadOp : CIR_Op<"matrix.column_major_load", [
  DeclareOpInterfaceMethods<PromotableMemOpInterface>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Matrix column major load";
  let description = [{
    The `cir.matrix.column_major_load` operation provides a representation for
    the `__builtin_matrix_column_major_load` builtin and corresponds to the
    `llvm.matrix.column.major.load` intrinsic in LLVM IR.

    This operation performs a load of any matrix type with a stride to compute
    the start address of the different columns.

    The `stride` argument is the column stride which much be greater than or equal 
    to `row`, giving the following 2x3 matrix `[[1, 2, 3], [4, 5, 6]]` with a 
    stride of 2, the result matrix will be `[[1, 3, 5], [2, 4, 6]]`.

    ```
    %result = cir.matrix.column_major_load %ptr : <!cir.float>, %stride : !u64i, 
      !cir.matrix<2 x 3 x !cir.float>

    %result = cir.matrix.column_major_load %ptr : <!cir.double>, %stride : !u64i,
      !cir.matrix<5 x 5 x !cir.double>

    %result = cir.matrix.column_major_load %ptr : <!cir.double>, %stride : !u64i
      volatile, !cir.matrix<5 x 5 x !cir.double>
    ```
  }];

  let arguments = (ins
    Arg<CIR_PointerType, "the address to load from">:$value,
    CIR_IntType:$stride,
    UnitAttr:$is_volatile
  );

  let results = (outs CIR_MatrixType:$result);

  let assemblyFormat = [{
    $value `:` type($value) `,`
    $stride `:` type($stride)
    (`volatile` $is_volatile^)?
    `,` qualified(type($result)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// MatrixMultiplyOp
//===----------------------------------------------------------------------===//

def CIR_MatrixMultiplyOp : CIR_Op<"matrix.multiply", [
  Pure,
  AllMatchSameOperatorTrait<["lhs", "rhs", "result"],
    "::mlir::cast<cir::MatrixType>($_self.getType()).getElementType()",
    "element type">,
  PredOpTrait<"left operand column count matches right operand row count",
    CPred<"::mlir::cast<cir::MatrixType>($_op.getOperand(0).getType())"
          ".getNumColumns() == "
          "::mlir::cast<cir::MatrixType>($_op.getOperand(1).getType())"
          ".getNumRows()">>,
  PredOpTrait<"result is left operand rows by right operand columns",
    CPred<"::mlir::cast<cir::MatrixType>($_op.getResult(0).getType())"
          ".getNumRows() == "
          "::mlir::cast<cir::MatrixType>($_op.getOperand(0).getType())"
          ".getNumRows() && "
          "::mlir::cast<cir::MatrixType>($_op.getResult(0).getType())"
          ".getNumColumns() == "
          "::mlir::cast<cir::MatrixType>($_op.getOperand(1).getType())"
          ".getNumColumns()">>
]> {
  let summary = "Matrix multiplication";
  let description = [{
    The `cir.matrix.multiply` operation multiplies two matrices and
    corresponds to the `llvm.matrix.multiply` intrinsic in LLVM IR.

    The left-hand operand must have dimensions `M x K`, the right-hand operand
    `K x N`, and the result `M x N`. All three must share an element type.

    ```
    %res = cir.matrix.multiply %lhs, %rhs
        : (!cir.matrix<2 x 3 x !cir.float>, !cir.matrix<3 x 4 x !cir.float>)
        -> !cir.matrix<2 x 4 x !cir.float>
    ```
  }];

  let arguments = (ins CIR_MatrixType:$lhs, CIR_MatrixType:$rhs);
  let results = (outs CIR_MatrixType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict
    `:` `(` qualified(type($lhs)) `,` qualified(type($rhs)) `)`
    `->` qualified(type($result))
  }];

}

//===----------------------------------------------------------------------===//
// MatrixColumnMajorStoreOp
//===----------------------------------------------------------------------===//

def CIR_MatrixColumnMajorStoreOp : CIR_Op<"matrix.column_major_store", [
  DeclareOpInterfaceMethods<PromotableMemOpInterface>,
]> {
  let summary = "Matrix column major store";
  let description = [{
    The `cir.matrix.column_major_store` operation provides a representation for
    the `__builtin_matrix_column_major_store` builtin and corresponds to the
    `llvm.matrix.column.major.store` intrinsic in LLVM IR.

    This operation performs a store of data from matrix type with a stride to
    compute the start address of the different columns.

    The `stride` argument is the column stride which much be greater than or equal 
    to `row`, giving the following 2x3 matrix `[[1, 2, 3], [4, 5, 6]]` with a 
    stride of 2, the stored data will be `[1, 3, 5, 2, 4, 6]`.

    ```
    cir.matrix.column_major_store %matrix : <3 x 3 x !cir.float>, 
      %data : <!cir.float>, %stribe : !u64i
    ```
  }];

  let arguments = (ins
    CIR_MatrixType:$matrix,
    Arg<CIR_PointerType, "the address to store the value", [MemWrite]>:$value,
    CIR_IntType:$stride,
    UnitAttr:$is_volatile
  );

  let assemblyFormat = [{
    $matrix `:` type($matrix) `,`
    $value `:` type($value) `,`
    $stride `:` type($stride)
    (`volatile` $is_volatile^)?
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// MatrixTransposeOp
//===----------------------------------------------------------------------===//

def CIR_MatrixTransposeOp : CIR_Op<"matrix.transpose", [
  Pure,
]> {
  let summary = "Matrix transpose";
  let description = [{
    The `cir.matrix.transpose` operation provides a representation for the
    `__builtin_matrix_transpose` builtin and corresponds to the
    `llvm.matrix.transpose` intrinsic in LLVM IR.

    This operation performs transposition to switch the row and column
    indices of the matrix and returns the transposed matrix,

    ```
    %result = cir.matrix.transpose %value : <3 x 2 x !cir.float>, 
        !cir.matrix<2 x 3 x !cir.float>
    ```
  }];

  let arguments = (ins CIR_MatrixType:$value);
  let results = (outs CIR_MatrixType:$result);

  let assemblyFormat = [{
    $value `:` type($value) `,` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// BaseClassAddrOp & DerivedClassAddrOp
//===----------------------------------------------------------------------===//

class CIR_ClassCastOp<string mnemonic> : CIR_Op<mnemonic, [Pure]> {
  let arguments = (ins
    CIR_PointerType:$src_addr,
    IndexAttr:$offset,
    UnitAttr:$assume_not_null
  );

  let results = (outs Res<CIR_PointerType, "">:$result);

  let assemblyFormat = [{
      (`nonnull` $assume_not_null^)?
      $src_addr ` ` `[` $offset `]`
      `:` qualified(type($src_addr)) `->` qualified(type($result))
      attr-dict
  }];

  let hasVerifier = 1;
}

def CIR_BaseClassAddrOp : CIR_ClassCastOp<"base_class_addr"> {
  let summary = "Get the base class address for a class/struct";
  let description = [{
    The `cir.base_class_addr` operaration gets the address of a particular
    non-virtual base class given a derived class pointer. The offset in bytes
    of the base class must be passed in, since it is easier for the front end
    to calculate that than the MLIR passes. The operation contains a flag for
    whether or not the operand may be nullptr. That depends on the context and
    cannot be known by the operation, and that information affects how the
    operation is lowered.

    The validity of the relationship of derived and base cannot yet be verified.
    If the target class is not a valid base class for the object, the behavior
    is undefined.

    Example:
    ```c++
    struct Base { };
    struct Derived : Base { };
    Derived d;
    Base& b = d;
    ```
    will generate
    ```
    %3 = cir.base_class_addr nonnull %1 [0] : !cir.ptr<!rec_Derived> -> !cir.ptr<!rec_Base>
    ```
  }];
}

def CIR_DerivedClassAddrOp : CIR_ClassCastOp<"derived_class_addr"> {
  let summary = "Get the derived class address for a class/struct";
  let description = [{
    The `cir.derived_class_addr` operaration gets the address of a particular
    derived class given a non-virtual base class pointer. The offset in bytes
    of the base class must be passed in, similar to `cir.base_class_addr`, but
    going into the other direction. This means lowering to a negative offset.

    The operation contains a flag for whether or not the operand may be nullptr.
    That depends on the context and cannot be known by the operation, and that
    information affects how the operation is lowered.

    The validity of the relationship of derived and base cannot yet be verified.
    If the target class is not a valid derived class for the object, the
    behavior is undefined.

    Example:
    ```c++
    class A {};
    class B : public A {};

    B *getAsB(A *a) {
      return static_cast<B*>(a);
    }
    ```

    leads to
    ```
      %2 = cir.load %0 : !cir.ptr<!cir.ptr<!rec_A>>, !cir.ptr<!rec_A>
      %3 = cir.derived_class_addr %2 [0] : !cir.ptr<!rec_A> -> !cir.ptr<!rec_B>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// BaseDataMemberOp & DerivedDataMemberOp
//===----------------------------------------------------------------------===//

def CIR_BaseDataMemberOp : CIR_Op<"base_data_member", [Pure]> {
  let summary =
    "Cast a derived class data member pointer to a base class data member "
    "pointer";
  let description = [{
    The `cir.base_data_member` operation casts a data member pointer of type
    `T Derived::*` to a data member pointer of type `T Base::*`, where `Base`
    is an accessible non-ambiguous non-virtual base class of `Derived`.

    The `offset` parameter gives the offset in bytes of the `Base` base class
    subobject within a `Derived` object.
  }];

  let arguments = (ins CIR_DataMemberType:$src, IndexAttr:$offset);
  let results = (outs CIR_DataMemberType:$result);

  let assemblyFormat = [{
    $src `[` $offset `]` `:` qualified(type($src)) `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;  
}

def CIR_DerivedDataMemberOp : CIR_Op<"derived_data_member", [Pure]> {
  let summary =
    "Cast a base class data member pointer to a derived class data member "
    "pointer";
  let description = [{
    The `cir.derived_data_member` operation casts a data member pointer of type
    `T Base::*` to a data member pointer of type `T Derived::*`, where `Base`
    is an accessible non-ambiguous non-virtual base class of `Derived`.

    The `offset` parameter gives the offset in bytes of the `Base` base class
    subobject within a `Derived` object.
  }];

  let arguments = (ins CIR_DataMemberType:$src, IndexAttr:$offset);
  let results = (outs CIR_DataMemberType:$result);

  let assemblyFormat = [{
    $src `[` $offset `]` `:` qualified(type($src)) `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;  
}

//===----------------------------------------------------------------------===//
// BaseMethodOp & DerivedMethodOp
//===----------------------------------------------------------------------===//

def CIR_BaseMethodOp : CIR_Op<"base_method", [Pure]> {
  let summary = [{
    Cast a derived class pointer-to-member-function to a base class
    pointer-to-member-function
  }];
  let description = [{
    The `cir.base_method` operation casts a pointer-to-member-function of type
    `Ret (Derived::*)(Args)` to a pointer-to-member-function of type
    `Ret (Base::*)(Args)`, where `Base` is a non-virtual base class of
    `Derived`.

    The `offset` parameter gives the offset in bytes of the `Base` base class
    subobject within a `Derived` object.

    Example:

    ```
    %1 = cir.base_method %0 [16] : !cir.method<!cir.func<(!s32i)> in !rec_Derived> -> !cir.method<!cir.func<(!s32i)> in !rec_Base>
    ```
  }];

  let arguments = (ins CIR_MethodType:$src, IndexAttr:$offset);
  let results = (outs CIR_MethodType:$result);

  let assemblyFormat = [{
    $src `[` $offset `]` `:` qualified(type($src))
         `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;  
}

def CIR_DerivedMethodOp : CIR_Op<"derived_method", [Pure]> {
  let summary = [{
    Cast a base class pointer-to-member-function to a derived class
    pointer-to-member-function
  }];
  let description = [{
    The `cir.derived_method` operation casts a pointer-to-member-function of
    type `Ret (Base::*)(Args)` to a pointer-to-member-function of type
    `Ret (Derived::*)(Args)`, where `Base` is a non-virtual base class of
    `Derived`.

    The `offset` parameter gives the offset in bytes of the `Base` base class
    subobject within a `Derived` object.

    Example:

    ```
    %1 = cir.derived_method %0 [16] : !cir.method<!cir.func<(!s32i)> in !rec_Base> -> !cir.method<!cir.func<(!s32i)> in !rec_Derived>
    ```
  }];

  let arguments = (ins CIR_MethodType:$src, IndexAttr:$offset);
  let results = (outs CIR_MethodType:$result);

  let assemblyFormat = [{
    $src `[` $offset `]` `:` qualified(type($src))
         `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
  let hasCXXABILowering = true;  
}

//===----------------------------------------------------------------------===//
// ComplexCreateOp
//===----------------------------------------------------------------------===//

def CIR_ComplexCreateOp : CIR_Op<"complex.create", [Pure, SameTypeOperands]> {
  let summary = "Create a complex value from its real and imaginary parts";
  let description = [{
    The `cir.complex.create` operation takes two operands that represent the
    real and imaginary part of a complex number, and yields the complex number.

    ```
    %0 = cir.const #cir.fp<1.000000e+00> : !cir.double
    %1 = cir.const #cir.fp<2.000000e+00> : !cir.double
    %2 = cir.complex.create %0, %1 : !cir.double -> !cir.complex<!cir.double>
    ```
  }];

  let results = (outs CIR_ComplexType:$result);
  let arguments = (ins
    CIR_AnyIntOrFloatType:$real,
    CIR_AnyIntOrFloatType:$imag
  );

  let assemblyFormat = [{
    $real `,` $imag
    `:` qualified(type($real)) `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// ComplexRealOp and ComplexImagOp
//===----------------------------------------------------------------------===//

class CIR_ComplexPartOp<string mnemonic> : CIR_Op<mnemonic, [Pure]> {
  let results = (outs CIR_AnyIntOrBoolOrFloatType:$result);
  let arguments = (ins CIR_AnyComplexOrIntOrBoolOrFloatType:$operand);

  let assemblyFormat = [{
    $operand `:` qualified(type($operand)) `->` qualified(type($result))
    attr-dict
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
}

def CIR_ComplexRealOp : CIR_ComplexPartOp<"complex.real"> {
  let summary = "Extract the real part of a complex value";
  let description = [{
    `cir.complex.real` operation takes an operand of `!cir.complex`, `cir.int`,
    `!cir.bool` or `!cir.float`. If the operand is `!cir.complex`, the real
    part of it will be returned, otherwise the value returned unmodified.

    Example:

    ```
    %real = cir.complex.real %complex : !cir.complex<!cir.float> -> !cir.float
    %real = cir.complex.real %scalar : !cir.float -> !cir.float
    ```
  }];
}

def CIR_ComplexImagOp : CIR_ComplexPartOp<"complex.imag"> {
  let summary = "Extract the imaginary part of a complex value";
  let description = [{
    `cir.complex.imag` operation takes an operand of `!cir.complex`, `!cir.int`
    `!cir.bool` or `!cir.float`. If the operand is `!cir.complex`, the imag
    part of it will be returned, otherwise a zero value will be returned.

    Example:

    ```
    %imag = cir.complex.imag %complex : !cir.complex<!cir.float> -> !cir.float
    %imag = cir.complex.imag %scalar : !cir.float -> !cir.float
    ```
  }];
}

//===----------------------------------------------------------------------===//
// ComplexRealPtrOp and ComplexImagPtrOp
//===----------------------------------------------------------------------===//

class CIR_ComplexPartPtrOp<string mnemonic> : CIR_Op<mnemonic, [Pure]> {
  let arguments = (ins CIR_PtrToComplexType:$operand);
  let results = (outs CIR_PtrToIntOrFloatType:$result);

  let assemblyFormat = [{
    $operand `:`
    qualified(type($operand)) `->` qualified(type($result)) attr-dict
  }];

  let hasVerifier = 1;
}

def CIR_ComplexRealPtrOp : CIR_ComplexPartPtrOp<"complex.real_ptr"> {
  let summary = "Derive a pointer to the real part of a complex value";
  let description = [{
    `cir.complex.real_ptr` operation takes a pointer operand that points to a
    complex value of type `!cir.complex` and yields a pointer to the real part
    of the operand.

    Example:

    ```
    %1 = cir.complex.real_ptr %0 : !cir.ptr<!cir.complex<!cir.double>>
      -> !cir.ptr<!cir.double>
    ```
  }];
}

def CIR_ComplexImagPtrOp : CIR_ComplexPartPtrOp<"complex.imag_ptr"> {
  let summary = "Derive a pointer to the imaginary part of a complex value";
  let description = [{
    `cir.complex.imag_ptr` operation takes a pointer operand that points to a
    complex value of type `!cir.complex` and yields a pointer to the imaginary
    part of the operand.

    Example:

    ```
    %1 = cir.complex.imag_ptr %0 : !cir.ptr<!cir.complex<!cir.double>>
      -> !cir.ptr<!cir.double>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Complex binary operations
//===----------------------------------------------------------------------===//

class CIR_ComplexBinOp<string mnemonic>
    : CIR_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins CIR_ComplexOfIntType:$lhs, CIR_ComplexOfIntType:$rhs);
  let results = (outs CIR_ComplexOfIntType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `:` qualified(type($result)) attr-dict
  }];
}

def CIR_ComplexAddOp : CIR_ComplexBinOp<"complex.add"> {
  let summary = "Complex addition";
  let description = [{
    The `cir.complex.add` operation takes two complex numbers and returns
    their sum.

    Example:

    ```
    %2 = cir.complex.add %0, %1 : !cir.complex<s32i>
    ```
  }];
}

def CIR_ComplexSubOp : CIR_ComplexBinOp<"complex.sub"> {
  let summary = "Complex subtraction";
  let description = [{
    The `cir.complex.sub` operation takes two complex numbers and returns
    their difference.

    Example:

    ```
    %2 = cir.complex.sub %0, %1 : !cir.complex<s32i>
    ```
  }];
}

def CIR_ComplexMulOp : CIR_ComplexBinOp<"complex.mul"> {
  let summary = "Complex multiplication";
  let description = [{
    The `cir.complex.mul` operation takes two complex numbers and returns
    their product.

    Example:

    ```
    %2 = cir.complex.mul %0, %1 : !cir.complex<s32i>
    ```
  }];

  let hasLLVMLowering = false;
}

def CIR_ComplexDivOp : CIR_ComplexBinOp<"complex.div"> {
  let summary = "Complex division";
  let description = [{
    The `cir.complex.div` operation takes two complex numbers and returns
    their quotient.

    Example:

    ```
    %2 = cir.complex.div %0, %1 : !cir.complex<s32i>
    ```
  }];

  let hasLLVMLowering = false;
}

class CIR_ComplexFPBinOp<string mnemonic>
    : CIR_FenvOp<mnemonic, [SameOperandsAndResultType]> {
  let prepend arguments = (ins
    CIR_ComplexOfFloatType:$lhs,
    CIR_ComplexOfFloatType:$rhs
  );

  let results = (outs CIR_ComplexOfFloatType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `:` qualified(type($result)) (`fenv` `` $fenv^)? attr-dict
  }];
}

def CIR_ComplexFAddOp : CIR_ComplexFPBinOp<"complex.fadd"> {
  let summary = "Complex addition";
  let description = [{
    The `cir.complex.fadd` operation takes two complex numbers and returns
    their sum.

    Example:

    ```
    %2 = cir.complex.fadd %0, %1 : !cir.complex<!cir.float>
    ```
  }];
}

def CIR_ComplexFSubOp : CIR_ComplexFPBinOp<"complex.fsub"> {
  let summary = "Complex subtraction";
  let description = [{
    The `cir.complex.fsub` operation takes two complex numbers and returns
    their difference.

    Example:

    ```
    %2 = cir.complex.fsub %0, %1 : !cir.complex<!cir.float>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// Complex binary operations with range
//===----------------------------------------------------------------------===//

def CIR_ComplexRangeKind : CIR_I32Enum<
  "ComplexRangeKind", "complex multiplication and division implementation", [
    I32EnumCase<"Full", 0, "full">,
    I32EnumCase<"Improved", 1, "improved">,
    I32EnumCase<"Promoted", 2, "promoted">,
    I32EnumCase<"Basic", 3, "basic">,
]>;

def CIR_ComplexRangeKindAttr
    : CIR_EnumAttr<CIR_ComplexRangeKind, "complex_range">;

class CIR_ComplexRangeBinOp<string mnemonic>
    : CIR_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins
    CIR_ComplexOfFloatType:$lhs,
    CIR_ComplexOfFloatType:$rhs,
    CIR_ComplexRangeKindAttr:$range
  );

  let results = (outs CIR_ComplexOfFloatType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `range` `(` enum($range) `)` `:` qualified(type($result))
    attr-dict
  }];

  let hasLLVMLowering = false;
}

def CIR_ComplexFMulOp : CIR_ComplexRangeBinOp<"complex.fmul"> {
  let summary = "Complex multiplication";
  let description = [{
    The `cir.complex.mul` operation takes two complex numbers and returns
    their product.

    The `range` attribute specifies the algorithm to be used when the operation 
    is lowered to the LLVM dialect. For multiplication, 'improved', 'promoted',
    and 'basic' are all handled equivalently, producing the algebraic formula with no
    special handling for NaN value. If 'full' is used, a runtime-library
    function is called if one of the intermediate calculations produced
    a NaN value.

    Example:

    ```
    %2 = cir.complex.fmul %0, %1 range(basic) : !cir.complex<!cir.float>
    %2 = cir.complex.fmul %0, %1 range(full) : !cir.complex<!cir.float>
    ```
  }];
}

def CIR_ComplexFDivOp : CIR_ComplexRangeBinOp<"complex.fdiv"> {
  let summary = "Complex division";
  let description = [{
    The `cir.complex.div` operation takes two complex numbers and returns
    their quotient.

    The `range` attribute specifies the algorithm to be used when the operation 
    is lowered to the LLVM dialect. For division, 'improved' produces Smith's algorithms
    for Complex division with no additional handling for NaN values. If 'promoted'
    is used, the values are promoted to a higher precision type, if possible,
    and the calculation is performed using the algebraic formula, with
    no additional handling for NaN values. We fall back on Smith's algorithm
    when the target doesn't support a higher precision type. If 'full' is used,
    a runtime-library function is called if one of the intermediate
    calculations produced a NaN value. and for 'basic' algebraic formula with
    no additional handling for the NaN value will be used. For integers types
    `range` attribute will be ignored.

    Example:

    ```
    %2 = cir.complex.fdiv %0, %1 range(basic) : !cir.complex<!cir.float>
    %2 = cir.complex.fdiv %0, %1 range(full) : !cir.complex<!cir.float>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// ComplexConjOp
//===----------------------------------------------------------------------===//

def CIR_ComplexConjOp
    : CIR_Op<"complex.conj", [Pure, SameOperandsAndResultType]> {
  let summary = "Complex conjugate";
  let description = [{
    The `cir.complex.conj` operation takes a complex number and returns its
    complex conjugate, which is formed by negating the imaginary part.

    Example:

    ```
    %1 = cir.complex.conj %0 : !cir.complex<!cir.float>
    ```
  }];

  let arguments = (ins CIR_ComplexType:$operand);
  let results = (outs CIR_ComplexType:$result);

  let assemblyFormat = [{
    $operand `:` qualified(type($operand)) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Bit Manipulation Operations
//===----------------------------------------------------------------------===//

class CIR_BitOpBase<string mnemonic, TypeConstraint operandTy>
    : CIR_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins operandTy:$input);
  let results = (outs operandTy:$result);

  let assemblyFormat = [{
    $input `:` type($result) attr-dict
  }];

  let hasFolder = 1;
}

class CIR_BitZeroCountOpBase<string mnemonic, TypeConstraint operandTy>
    : CIR_BitOpBase<mnemonic, operandTy> {
  let arguments = (ins operandTy:$input, UnitAttr:$poison_zero);

  let assemblyFormat = [{
    $input (`poison_zero` $poison_zero^)?
    `:` type($result) attr-dict
  }];

  let llvmOpProps = (ins "is_zero_poison":$poison_zero);
}

def CIR_BitClrsbOp : CIR_BitOpBase<"clrsb", CIR_SIntOfWidths<[32, 64]>> {
  let summary = "Get the number of leading redundant sign bits in the input";
  let description = [{
    Compute the number of leading redundant sign bits in the input integer.

    The input integer must be a signed integer. The most significant bit of the
    input integer is the sign bit. The `cir.clrsb` operation returns the number
    of consecutive bits following the sign bit that are identical to the sign
    bit.

    The bit width of the input integer must be either 32 or 64.

    Examples:

    ```
    // %0 = 0b1101_1110_1010_1101_1011_1110_1110_1111
    %0 = cir.const #cir.int<3735928559> : !s32i
    // %1 will be 1 because there is 1 bit following the most significant bit
    // that is identical to it.
    %1 = cir.clrsb %0 : !s32i

    // %2 = 1, 0b0000_0000_0000_0000_0000_0000_0000_0001
    %2 = cir.const #cir.int<1> : !s32i
    // %3 will be 30 because there are 30 consecutive bits following the sign
    // bit that are identical to the sign bit.
    %3 = cir.clrsb %2 : !s32i
    ```
  }];
}

def CIR_BitClzOp : CIR_BitZeroCountOpBase<"clz",
  CIR_ScalarOrVectorOf<CIR_AnyUIntType>
> {
  let summary = "Get the number of leading 0-bits in the input";
  let description = [{
    Compute the number of leading 0-bits in the input.

    The input must be an unsigned integer or a vector of unsigned integers. The
    `cir.clz` operation returns the number of consecutive 0-bits at the most
    significant bit position in the input.

    If the `poison_zero` attribute is present, this operation will have
    undefined behavior if the input value is 0.

    Example:

    ```
    // %0 = 0b0000_0000_0000_0000_0000_0000_0000_1000
    %0 = cir.const #cir.int<8> : !u32i
    // %1 will be 28
    %1 = cir.clz %0 poison_zero : !u32i
    ```
  }];

  let llvmOp = "CountLeadingZerosOp";
}

def CIR_BitCtzOp : CIR_BitZeroCountOpBase<"ctz",
  CIR_ScalarOrVectorOf<CIR_AnyUIntType>
> {
  let summary = "Get the number of trailing 0-bits in the input";
  let description = [{
    Compute the number of trailing 0-bits in the input.

    The input must be an unsigned integer or a vector of unsigned integers. The
    `cir.ctz` operation counts the number of consecutive 0-bits starting from
    the least significant bit.

    If the `poison_zero` attribute is present, this operation will have
    undefined behavior if the input value is 0.

    Example:

    ```
    // %0 = 0b1000
    %0 = cir.const #cir.int<8> : !u32i
    // %1 will be 3
    %1 = cir.ctz %0 poison_zero : !u32i
    ```
  }];

  let llvmOp = "CountTrailingZerosOp";
}

def CIR_BitFfsOp : CIR_BitOpBase<"ffs", CIR_SIntOfWidths<[32, 64]>> {
  let summary = "Get the position of the least significant 1-bit in input";
  let description = [{
    Compute the 1-based position of the least significant 1-bit of the input.

    The input integer must be a signed integer. The `cir.ffs` operation returns
    one plus the index of the least significant 1-bit of the input signed
    integer. If the input integer is 0, `cir.ffs` yields 0.

    Example:

    ```
    !s32i = !cir.int<s, 32>

    // %0 = 0x0010_1000
    %0 = cir.const #cir.int<40> : !s32i
    // #1 will be 4 since the 4th least significant bit is 1.
    %1 = cir.ffs %0 : !s32i
    ```
  }];
}

def CIR_BitParityOp : CIR_BitOpBase<"parity", CIR_UIntOfWidths<[32, 64]>> {
  let summary = "Get the parity of input";
  let description = [{
    Compute the parity of the input. The parity of an integer is the number of
    1-bits in it modulo 2.

    The input must be an unsigned integer.

    Example:

    ```
    // %0 = 0x0110_1000
    %0 = cir.const #cir.int<104> : !u32i
    // %1 will be 1 since there are three 1-bits in %0
    %1 = cir.parity %0 : !u32i
    ```
  }];
}

def CIR_BitPopcountOp : CIR_BitOpBase<"popcount", CIR_AnyUIntType > {
  let summary = "Get the number of 1-bits in input";
  let description = [{
    Compute the number of 1-bits in the input.

    The input must be an unsigned integer.

    Example:

    ```
    // %0 = 0x0110_1000
    %0 = cir.const #cir.int<104> : !u32i
    // %1 will be 3 since there are 3 1-bits in %0
    %1 = cir.popcount %0 : !u32i
    ```
  }];

  let llvmOp = "CtPopOp";
}

def CIR_BitReverseOp : CIR_BitOpBase<"bitreverse",
  CIR_UIntOfWidths<[8, 16, 32, 64]>
> {
  let summary = "Reverse the bit pattern of the operand integer";
  let description = [{
    The `cir.bitreverse` operation reverses the bits of the operand integer. Its
    only argument must be of unsigned integer types of width 8, 16, 32, or 64.

    Example:

    ```
    %1 = cir.bitreverse %0: !u32i
    ```
  }];
  
  let append traits = [Involution];

  let llvmOp = "BitReverseOp";
}

def CIR_ByteSwapOp : CIR_BitOpBase<"byte_swap",
  CIR_UIntMultipleOf16
> {
  let summary = "Reverse the bytes in the object representation of the operand";
  let description = [{
    The `cir.byte_swap` operation takes an integer as operand, reverse the bytes
    in the object representation of the operand integer, and returns the result.

    The operand integer must be an unsigned integer whose width is a multiple of
    16 bits (e.g. 16, 32, 64, 128, or a wider `_BitInt`).

    Example:

    ```
    // %0 = 0x12345678
    %0 = cir.const #cir.int<305419896> : !u32i

    // %1 should be 0x78563412
    %1 = cir.byte_swap %0 : !u32i
    ```
  }];
  
  let append traits = [Involution];

  let llvmOp = "ByteSwapOp";
}

//===----------------------------------------------------------------------===//
// RotateOp
//===----------------------------------------------------------------------===//

def CIR_RotateOp : CIR_Op<"rotate", [Pure, SameOperandsAndResultType]> {
  let summary = "Rotate the bits in the operand integer";
  let description = [{
    The `cir.rotate` rotates the bits in `input` by the given amount `amount`.
    The rotate direction is specified by the `left` and `right` keyword.

    `input` must be an unsigned integer and its width must be either 8, 16, 32,
    or 64. The types of `input`, `amount`, and the result must all match.

    Example:

    ```
    %r = cir.rotate left %0, %1 : !u32i
    %r = cir.rotate right %0, %1 : !u32i
    ```
  }];

  let results = (outs CIR_IntType:$result);
  let arguments = (ins
    CIR_UIntOfWidths<[8, 16, 32, 64]>:$input,
    CIR_IntType:$amount,
    UnitAttr:$rotateLeft
  );

  let assemblyFormat = [{
    (`left` $rotateLeft^) : (`right`)?
    $input `,` $amount `:` type($result) attr-dict
  }];

  let extraClassDeclaration = [{
    bool isRotateLeft() { return getRotateLeft(); }
    bool isRotateRight() { return !getRotateLeft(); }
  }];

  let hasFolder = 1;
}

//===----------------------------------------------------------------------===//
// Funnel Shift Operations
//===----------------------------------------------------------------------===//

// Concatenate `a` and `b`, shift by `c`, and return one half of the doubled
// width. All operands and the result share an integer or vector-of-integer
// type.
class CIR_FunnelShiftOp<string mnemonic, string llvmOpName>
    : CIR_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let arguments = (ins
    CIR_AnyIntOrVecOfIntType:$a,
    CIR_AnyIntOrVecOfIntType:$b,
    CIR_AnyIntOrVecOfIntType:$c
  );

  let results = (outs CIR_AnyIntOrVecOfIntType:$result);

  let assemblyFormat = "$a `,` $b `,` $c `:` type($a) attr-dict";

  let llvmOp = llvmOpName;
}

def CIR_FshlOp : CIR_FunnelShiftOp<"fshl", "FshlOp"> {
  let summary = "Funnel shift left";
  let description = [{
    The `cir.fshl` operation concatenates `a` and `b` (with `a` in the high
    half), shifts the concatenation left by `c` bit positions, and returns the
    high half of the result. The shift amount is treated modulo the bitwidth
    of the operands.

    All operands and the result must have the same integer type or
    vector-of-integer type.

    Example:

    ```
    %r = cir.fshl %a, %b, %c : !u32i
    %v = cir.fshl %va, %vb, %vc : !cir.vector<4 x !s32i>
    ```
  }];
}

def CIR_FshrOp : CIR_FunnelShiftOp<"fshr", "FshrOp"> {
  let summary = "Funnel shift right";
  let description = [{
    The `cir.fshr` operation concatenates `a` and `b` (with `a` in the high
    half), shifts the concatenation right by `c` bit positions, and returns
    the low half of the result. The shift amount is treated modulo the bitwidth
    of the operands.

    All operands and the result must have the same integer type or
    vector-of-integer type.

    Example:

    ```
    %r = cir.fshr %a, %b, %c : !u32i
    %v = cir.fshr %va, %vb, %vc : !cir.vector<4 x !s32i>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// FPClass Test Flags
//===----------------------------------------------------------------------===//

// Individual floating-point classes, one per bit (positions 0-9), matching
// LLVM's `FPClassTest` bit layout (`llvm/ADT/FloatingPointMode.h`).  Modeled
// as a bit-enum so `__builtin_isfpclass` can pass any combination of bits.
def FPClass_None     : I32BitEnumCaseNone<"None", "fcNone">;
def FPClass_SNan     : I32BitEnumCaseBit<"SignalingNaN", 0, "fcSNan">;
def FPClass_QNan     : I32BitEnumCaseBit<"QuietNaN", 1, "fcQNan">;
def FPClass_NegInf   : I32BitEnumCaseBit<"NegativeInfinity", 2, "fcNegInf">;
def FPClass_NegNorm  : I32BitEnumCaseBit<"NegativeNormal", 3, "fcNegNormal">;
def FPClass_NegSub   : I32BitEnumCaseBit<"NegativeSubnormal", 4,
                                             "fcNegSubnormal">;
def FPClass_NegZero  : I32BitEnumCaseBit<"NegativeZero", 5, "fcNegZero">;
def FPClass_PosZero  : I32BitEnumCaseBit<"PositiveZero", 6, "fcPosZero">;
def FPClass_PosSub   : I32BitEnumCaseBit<"PositiveSubnormal", 7,
                                             "fcPosSubnormal">;
def FPClass_PosNorm  : I32BitEnumCaseBit<"PositiveNormal", 8, "fcPosNormal">;
def FPClass_PosInf   : I32BitEnumCaseBit<"PositiveInfinity", 9, "fcPosInf">;

// Composite groups (aliases for combinations of the individual classes).
def FPClass_Nan      : BitEnumCaseGroup<"Nan",
    [FPClass_SNan, FPClass_QNan], "fcNan">;
def FPClass_Inf      : BitEnumCaseGroup<"Infinity",
    [FPClass_NegInf, FPClass_PosInf], "fcInf">;
def FPClass_Norm     : BitEnumCaseGroup<"Normal",
    [FPClass_NegNorm, FPClass_PosNorm], "fcNormal">;
def FPClass_Sub      : BitEnumCaseGroup<"Subnormal",
    [FPClass_NegSub, FPClass_PosSub], "fcSubnormal">;
def FPClass_Zero     : BitEnumCaseGroup<"Zero",
    [FPClass_NegZero, FPClass_PosZero], "fcZero">;
def FPClass_PosFin   : BitEnumCaseGroup<"PositiveFinite",
    [FPClass_PosNorm, FPClass_PosSub, FPClass_PosZero], "fcPosFinite">;
def FPClass_NegFin   : BitEnumCaseGroup<"NegativeFinite",
    [FPClass_NegNorm, FPClass_NegSub, FPClass_NegZero], "fcNegFinite">;
def FPClass_Fin      : BitEnumCaseGroup<"Finite",
    [FPClass_PosFin, FPClass_NegFin], "fcFinite">;
def FPClass_Pos      : BitEnumCaseGroup<"Positive",
    [FPClass_PosFin, FPClass_PosInf], "fcPositive">;
def FPClass_Neg      : BitEnumCaseGroup<"Negative",
    [FPClass_NegFin, FPClass_NegInf], "fcNegative">;
def FPClass_All      : BitEnumCaseGroup<"All",
    [FPClass_Nan, FPClass_Inf, FPClass_Fin], "fcAllFlags">;

def FPClassTestEnum
    : CIR_I32BitEnum<"FPClassTest", "floating-point class test flags", [
  FPClass_None, FPClass_SNan, FPClass_QNan, FPClass_NegInf, FPClass_NegNorm,
  FPClass_NegSub, FPClass_NegZero, FPClass_PosZero, FPClass_PosSub,
  FPClass_PosNorm, FPClass_PosInf, FPClass_Nan, FPClass_Inf, FPClass_Norm,
  FPClass_Sub, FPClass_Zero, FPClass_PosFin, FPClass_NegFin, FPClass_Fin,
  FPClass_Pos, FPClass_Neg, FPClass_All]> {
  let printBitEnumPrimaryGroups = 1;
}

def CIR_FPClassTestAttr : CIR_EnumAttr<FPClassTestEnum, "fp_class">;

def CIR_IsFPClassOp : CIR_Op<"is_fp_class", [Pure]> {
  let summary = "Corresponding to the `__builtin_fpclassify` builtin function in clang";

  let description = [{
    The `cir.is_fp_class` operation takes a floating-point value as its first
    argument and a bitfield of flags as its second argument. The operation
    returns a boolean value indicating whether the floating-point value
    satisfies the given flags.

    The flags must be a compile time constant and the values are:

    | Bit # | floating-point class |
    | ----- | -------------------- |
    |  0    | Signaling NaN        |
    |  1    | Quiet NaN            |
    |  2    | Negative infinity    |
    |  3    | Negative normal      |
    |  4    | Negative subnormal   |
    |  5    | Negative zero        |
    |  6    | Positive zero        |
    |  7    | Positive subnormal   |
    |  8    | Positive normal      |
    |  9    | Positive infinity    |
  }];

  let arguments = (ins CIR_AnyFloatType:$src,
                       CIR_FPClassTestAttr:$flags);
  let results = (outs CIR_BoolType:$result);
  let assemblyFormat = [{
    $src `,` enum($flags) `:` functional-type($src, $result) attr-dict
  }];

  let llvmOp = "IsFPClass";
  let llvmOpProps = (ins "bit":$flags);
}

//===----------------------------------------------------------------------===//
// Assume Operations
//===----------------------------------------------------------------------===//

def CIR_AssumeBundleKind : CIR_I32Enum<
  "AssumeBundleKind", "kind of cir.assume operand bundle", [
  I32EnumCase<"None", 0>,
  I32EnumCase<"Align", 1, "align">,
  I32EnumCase<"SeparateStorage", 2, "separate_storage">,
  I32EnumCase<"Dereferenceable", 3, "dereferenceable">
]>;

def CIR_AssumeBundleKindAttr
    : CIR_EnumAttr<CIR_AssumeBundleKind, "assume_bundle">;

def CIR_AssumeOp : CIR_Op<"assume"> {
  let summary = "Tell the optimizer that a boolean value is true";
  let description = [{
    The `cir.assume` operation takes a single boolean predicate as its first
    argument and does not have any results. The operation tells the optimizer
    that the predicate is always true.

    An optional operand bundle carries additional assumption metadata,
    mirroring MLIR LLVM dialect's `llvm.assume` operand bundles
    (`mlir/include/mlir/Dialect/LLVMIR/LLVMIntrinsicOps.td`).  The bundle
    kind is a `AssumeBundleKind` enum; bundle operands follow the kind
    keyword in the assembly form.  For example,
    `__builtin_assume_dereferenceable(p, n)` lowers to
    `cir.assume %true dereferenceable(%p, %n : !cir.ptr<!void>, !u64i)
    : !cir.bool`, which in turn lowers to
    `call void @llvm.assume(i1 true) [ "dereferenceable"(ptr, i64) ]`.

    This operation corresponds to the `__assume` / `__builtin_assume`
    builtins (no bundle), as well as `__builtin_assume_aligned`
    (`align` bundle), `__builtin_assume_separate_storage`
    (`separate_storage` bundle), and `__builtin_assume_dereferenceable`
    (`dereferenceable` bundle).
  }];

  let arguments = (ins
    CIR_BoolType:$predicate,
    DefaultValuedAttr<CIR_AssumeBundleKindAttr,
                      "::cir::AssumeBundleKind::None">:$bundle_kind,
    Variadic<CIR_AnyType>:$bundle_args
  );

  let assemblyFormat = [{
    $predicate custom<AssumeBundle>($bundle_kind, $bundle_args,
                                    type($bundle_args))
    `:` type($predicate) attr-dict
  }];

  let hasVerifier = 1;
}


//===----------------------------------------------------------------------===//
// Annotation operations
//===----------------------------------------------------------------------===//

def CIR_VarAnnotationOp : CIR_Op<"var_annotation"> {
  let summary = "Annotate the storage of a local variable or parameter";
  let description = [{
    Attaches an `annotate` attribute to the local variable or parameter stored
    at `addr`. Corresponds to `llvm.var.annotation`.

    ```
    cir.var_annotation %0 [#cir.annotation<"on_local", [7 : i32]>]
        : !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins CIR_PointerType:$addr,
                       CIR_AnnotationAttr:$annotation);

  let assemblyFormat = [{
    $addr ` ` `[` qualified($annotation) `]` `:` qualified(type($addr))
    attr-dict
  }];
  let customLLVMLoweringConstructorDecl = LoweringBuilders<(
      ins "LLVMAnnotationGlobals &":$annotationGlobals)>;
}

def CIR_PtrAnnotationOp : CIR_Op<"ptr_annotation", [
  AllTypesMatch<["addr", "result"]>
]> {
  let summary = "Annotate a pointer to a record field";
  let description = [{
    Returns `addr` annotated with the `annotate` attribute of a record field;
    accesses to the field use the result. Corresponds to `llvm.ptr.annotation`.

    ```
    %1 = cir.ptr_annotation %0 [#cir.annotation<"on_field">] : !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins CIR_PointerType:$addr,
                       CIR_AnnotationAttr:$annotation);
  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    $addr ` ` `[` qualified($annotation) `]` `:` qualified(type($addr))
    attr-dict
  }];
  let customLLVMLoweringConstructorDecl = LoweringBuilders<(
      ins "LLVMAnnotationGlobals &":$annotationGlobals)>;
}

def CIR_AnnotationOp : CIR_Op<"annotation", [
  AllTypesMatch<["value", "result"]>
]> {
  let summary = "Annotate an integer value";
  let description = [{
    Returns `value` annotated with a string, as `__builtin_annotation` does.
    The annotation takes no arguments. Corresponds to `llvm.annotation`.

    ```
    %1 = cir.annotation %0 [#cir.annotation<"on_builtin">] : !s32i
    ```
  }];

  let arguments = (ins CIR_AnyIntType:$value,
                       CIR_AnnotationAttr:$annotation);
  let results = (outs CIR_AnyIntType:$result);

  let assemblyFormat = [{
    $value ` ` `[` qualified($annotation) `]` `:` type($value) attr-dict
  }];

  let hasVerifier = 1;
  let customLLVMLoweringConstructorDecl = LoweringBuilders<(
      ins "LLVMAnnotationGlobals &":$annotationGlobals)>;
}
//===----------------------------------------------------------------------===//
// Branch Probability Operations
//===----------------------------------------------------------------------===//

def CIR_ExpectOp : CIR_Op<"expect", [
  Pure, AllTypesMatch<["result", "val", "expected"]>
]> {
  let summary = "Tell the optimizer that two values are likely to be equal.";
  let description = [{
    The `cir.expect` operation may take 2 or 3 arguments.

    When the argument `prob` is missing, this operation effectively models the
    `__builtin_expect` builtin function. It tells the optimizer that `val` and
    `expected` are likely to be equal.

    When the argument `prob` is present, this operation effectively models the
    `__builtin_expect_with_probability` builtin function. It tells the
    optimizer that `val` and `expected` are equal to each other with a certain
    probability.

    `val` and `expected` must be integers and their types must match.

    The result of this operation is always equal to `val`.
  }];

  let arguments = (ins
    CIR_AnyFundamentalIntType:$val,
    CIR_AnyFundamentalIntType:$expected,
    OptionalAttr<F64Attr>:$prob
  );

  let results = (outs CIR_AnyFundamentalIntType:$result);

  let assemblyFormat = [{
    `(` $val`,` $expected (`,` $prob^)? `)` `:` type($val) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// PrefetchOp
//===----------------------------------------------------------------------===//

def CIR_PrefetchOp : CIR_Op<"prefetch"> {
  let summary = "Prefetch operation";
  let description = [{
    The `cir.prefetch` operation is a hint to the code generator to insert a
    prefetch instruction if supported; otherwise, it is a noop. Prefetches
    have no effect on the behavior of the program but can change its
    performance characteristics.

    ```
    cir.prefetch(%0 : !cir.ptr<!void>) locality(1) write
    ```

    $locality is a temporal locality specifier ranging from (0) - no locality,
    to (3) - extremely local, keep in cache. If $locality is not present, the
    default value is 3.
    
    $isWrite specifies whether the prefetch is for a 'read' or 'write'. If
    $isWrite is not specified, it means that prefetch is prepared for 'read'.
  }];

  let arguments = (ins CIR_VoidPtrType:$addr,
      DefaultValuedAttr<ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<3>]>,
                        "3">:$locality,
      UnitAttr:$isWrite);

  let assemblyFormat = [{
        (`write` $isWrite^) : (`read`)?
        `locality` `(` $locality `)`
        $addr `:` qualified(type($addr))
        attr-dict
    }];
}

//===----------------------------------------------------------------------===//
// ClearCacheOp
//===----------------------------------------------------------------------===//

def CIR_ClearCacheOp : CIR_Op<"clear_cache", [
  AllTypesMatch<["begin", "end"]>
]> {
  let summary = "Clear the processor's instruction cache if required.";
  let description = [{
    The `cir.clear_cache` operation provides a representation for the
    `__builtin__clear_cache` builtin and corresponds to the
    `llvm.clear_cache` intrinsic in LLVM IR.

    This operation ensures visibility of modifications in the specified
    range to the execution unit of the processor. On targets with
    non-unified instruction and data cache, the implementation flushes
    the instruction cache.

    On platforms with coherent instruction and data caches (e.g., x86),
    this intrinsic is a nop. On platforms with non-coherent instruction
    and data cache (e.g., ARM, MIPS), the operation will be lowered
    either to appropriate instructions or a system call, if cache
    flushing requires special privileges.

    The default behavior is to emit a call to `__clear_cache` from the
    runtime library.

    This operation does not empty the instruction pipeline. Modifications
    of the current function are outside the scope of the operation.
  }];

  let arguments = (ins CIR_VoidPtrType:$begin, CIR_VoidPtrType:$end);
  let assemblyFormat = [{
    $begin `,` $end `:` qualified(type($begin))
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// ObjSizeOp
//===----------------------------------------------------------------------===//

def CIR_ObjSizeOp : CIR_Op<"objsize", [Pure]> {
  let summary = "Implements the llvm.objsize builtin";
  let description = [{
    The `cir.objsize` operation is designed to provide information to the
    optimizer to determine whether a) an operation (like memcpy) will
    overflow a buffer that corresponds to an object, or b) that a runtime
    check for overflow isn’t necessary. An object in this context means an
    allocation of a specific class, structure, array, or other object.

    When the `min` attribute is present, the operation returns the minimum
    guaranteed accessible size. When absent (max mode), it returns the maximum
    possible object size. Corresponds to `llvm.objectsize`'s `min` argument.

    The `dynamic` attribute determines if the value should be evaluated at
    runtime. Corresponds to `llvm.objectsize`'s `dynamic` argument.

    The `nullunknown` attribute controls how null pointers are handled. When
    present, null pointers are treated as having unknown size. When absent,
    null pointers are treated as having 0 size (in min mode) or -1 size
    (in max mode). Corresponds to `llvm.objectsize`'s `nullunknown` argument.

    Example:

    ```
    %size = cir.objsize min %ptr : !cir.ptr<!s32i> -> !u64i
    %dsize = cir.objsize max dynamic %ptr : !cir.ptr<!s32i> -> !u64i
    %nsize = cir.objsize min nullunknown %ptr : !cir.ptr<!s32i> -> !u64i
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$ptr,
    UnitAttr:$min,
    UnitAttr:$nullunknown,
    UnitAttr:$dynamic
  );

  let results = (outs CIR_AnyFundamentalIntType:$result);

  let assemblyFormat = [{
      (`min` $min^) : (`max`)?
      (`nullunknown` $nullunknown^)?
      (`dynamic` $dynamic^)?
      $ptr `:` qualified(type($ptr)) `->` qualified(type($result)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// PtrDiffOp
//===----------------------------------------------------------------------===//

def CIR_PtrDiffOp : CIR_Op<"ptr_diff", [Pure, SameTypeOperands]> {
  let summary = "Pointer subtraction arithmetic";
  let description = [{
    The cir.ptr_diff operation computes the difference between two pointers that
    have the same element type.

    The result reflects the ABI-defined size of the pointed-to type. For example,
    subtracting two !cir.ptr<!u64i> values may yield 1, representing an 8-byte
    difference. In contrast, for pointers to void or function types, a result of
    8 corresponds to an 8-byte difference.

    For pointers to types whose size are not aligned with the target data
    layout, the size is generally rounded to the next power of 2 bits. For
    example, subtracting two !cir.ptr<!s24i> values for the _BitInt(24) type may
    yield 1, representing a 4-byte difference (as opposed to a 3-byte
    difference).

    Example:

    ```
    %7 = cir.ptr_diff %0, %1 : !cir.ptr<!u64i> -> !u64i
    ```
  }];

  let arguments = (ins CIR_PointerType:$lhs, CIR_PointerType:$rhs);
  let results = (outs CIR_AnyFundamentalIntType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs  `:` qualified(type($lhs)) `->` qualified(type($result)) 
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Floating Point Ops
//===----------------------------------------------------------------------===//

// The optional `fenv` attribute describes constraints on the floating-point
// handling of the operation.
class CIR_UnaryFPToFPBuiltinOp<string mnemonic, string llvmOpName>
    : CIR_FenvOp<mnemonic, [SameOperandsAndResultType]> {
  let prepend arguments = (ins CIR_AnyFloatOrVecOfFloatType:$src);
  let results = (outs CIR_AnyFloatOrVecOfFloatType:$result);

  let assemblyFormat = "$src `:` type($src) (`fenv` `` $fenv^)? attr-dict";

  let builders = [
    OpBuilder<(ins "mlir::Value":$src), [{
      build($_builder, $_state, src, cir::FenvAttr{});
    }]>
  ];

  let llvmOp = llvmOpName;
  let constrainedLLVMIntrinsic = mnemonic;
}

def CIR_SqrtOp : CIR_UnaryFPToFPBuiltinOp<"sqrt", "SqrtOp"> {
  let summary = "Floating-point square root operation";
  
  let description = [{
    Computes the square root of a floating-point value or vector.

    The input must be either:
      • a floating-point scalar type, or
      • a vector whose element type is floating-point.

    The result type must match the input type exactly.

    Examples:
      // scalar
      %r = cir.sqrt %x : !cir.fp64

      // vector
      %v = cir.sqrt %vec : !cir.vector<!cir.fp32 x 4>
  }];
}

def CIR_ACosOp : CIR_UnaryFPToFPBuiltinOp<"acos", "ACosOp"> {
  let summary = "Computes the arcus cosine of the specified value";
  let description = [{
    `cir.acos`computes the arcus cosine of a given value and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_ASinOp : CIR_UnaryFPToFPBuiltinOp<"asin", "ASinOp"> {
  let summary = "Computes the arcus sine of the specified value";
  let description = [{
    `cir.asin`computes the arcus sine of a given value and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_ATanOp : CIR_UnaryFPToFPBuiltinOp<"atan", "ATanOp"> {
  let summary = "Computes the floating-point arcus tangent value";
  let description = [{
    `cir.atan` computes the arcus tangent of a floating-point operand
    and returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_CeilOp : CIR_UnaryFPToFPBuiltinOp<"ceil", "FCeilOp"> {
  let summary = "Computes the ceiling of the specified value";
  let description = [{
    `cir.ceil` computes the ceiling of a given value and returns a result
    of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_CosOp : CIR_UnaryFPToFPBuiltinOp<"cos", "CosOp"> {
  let summary = "Computes the floating-point cosine value";
  let description = [{
    `cir.cos` computes the cosine of a floating-point operand and returns
    a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_CoshOp : CIR_UnaryFPToFPBuiltinOp<"cosh", "CoshOp"> {
  let summary = "Computes the floating-point hyperbolic cosine value";
  let description = [{
    `cir.cosh` computes the hyperbolic cosine of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_ExpOp : CIR_UnaryFPToFPBuiltinOp<"exp", "ExpOp"> {
  let summary = "Computes the floating-point base-e exponential value";
  let description = [{
    `cir.exp` computes the exponential of a floating-point operand and returns
    a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_Exp10Op : CIR_UnaryFPToFPBuiltinOp<"exp10", "Exp10Op"> {
  let summary = "Computes the floating-point base-10 exponential value";
  let description = [{
    `cir.exp10` computes the base-10 exponential of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  // LLVM has no constrained exp10 intrinsic, so the op cannot carry an FP
  // environment; CIRGen calls the library function instead.
  let constrainedLLVMIntrinsic = "";
  let hasVerifier = 1;
}

def CIR_Exp2Op : CIR_UnaryFPToFPBuiltinOp<"exp2", "Exp2Op"> {
  let summary = "Computes the floating-point base-2 exponential value";
  let description = [{
    `cir.exp2` computes the base-2 exponential of a floating-point operand and
     returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_LogOp : CIR_UnaryFPToFPBuiltinOp<"log", "LogOp"> {
  let summary = "Computes the floating-point natural logarithm";
  let description = [{
    `cir.log` computes the natural logarithm of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_Log10Op : CIR_UnaryFPToFPBuiltinOp<"log10", "Log10Op"> {
  let summary = "Computes the floating-point base-10 logarithm";
  let description = [{
    `cir.log10` computes the base-10 logarithm of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_Log2Op : CIR_UnaryFPToFPBuiltinOp<"log2", "Log2Op"> {
  let summary = "Computes the floating-point base-2 logarithm";
  let description = [{
    `cir.log2` computes the base-2 logarithm of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_NearbyintOp : CIR_UnaryFPToFPBuiltinOp<"nearbyint", "NearbyintOp"> {
  let summary = "Rounds floating-point value to nearest integer";
  let description = [{
    `cir.nearbyint` rounds a floating-point operand to the nearest integer value
    and returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_RintOp : CIR_UnaryFPToFPBuiltinOp<"rint", "RintOp"> {
  let summary = "Rounds floating-point value to nearest integer";
  let description = [{
    `cir.rint` rounds a floating-point operand to the nearest integer value
    and returns a result of the same type.

    This operation does not set `errno`. Unlike `cir.nearbyint`, this operation
    may raise the `FE_INEXACT` exception if the input value is not an exact
    integer, but this is not guaranteed to happen.
  }];
}

def CIR_RoundOp : CIR_UnaryFPToFPBuiltinOp<"round", "RoundOp"> {
  let summary = "Rounds floating-point value to nearest integer";
  let description = [{
    `cir.round` rounds a floating-point operand to the nearest integer value
    and returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_RoundEvenOp : CIR_UnaryFPToFPBuiltinOp<"roundeven", "RoundEvenOp"> {
  let summary = "Rounds floating-point value to nearest integer, ties to even";
  let description = [{
    `cir.roundeven` rounds a floating-point operand to the nearest integer
    value, with ties rounding to even (banker's rounding).

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_SinOp : CIR_UnaryFPToFPBuiltinOp<"sin", "SinOp"> {
  let summary = "Computes the floating-point sine";
  let description = [{
    `cir.sin` computes the sine of a floating-point operand and returns
    a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_SinhOp : CIR_UnaryFPToFPBuiltinOp<"sinh", "SinhOp"> {
  let summary = "Computes the floating-point hyperbolic sine";
  let description = [{
    `cir.sinh` computes the hyperbolic sine of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_TanOp : CIR_UnaryFPToFPBuiltinOp<"tan", "TanOp"> {
  let summary = "Computes the floating-point tangent";
  let description = [{
    `cir.tan` computes the tangent of a floating-point operand and returns
    a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_TanhOp : CIR_UnaryFPToFPBuiltinOp<"tanh", "TanhOp"> {
  let summary = "Computes the floating-point hyperbolic tangent";
  let description = [{
    `cir.tanh` computes the hyperbolic tangent of a floating-point operand and
    returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];
}

def CIR_TruncOp : CIR_UnaryFPToFPBuiltinOp<"trunc", "FTruncOp"> {
  let summary = "Truncates floating-point value to integer";
  let description = [{
    `cir.trunc` truncates a floating-point operand to an integer value
    and returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_FAbsOp : CIR_UnaryFPToFPBuiltinOp<"fabs", "FAbsOp"> {
  let summary = "Computes the floating-point absolute value";
  let description = [{
    `cir.fabs` computes the absolute value of a floating-point operand
    and returns a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.
  }];

  // fabs is exact and does not raise exceptions, so it is always lowered to
  // the plain llvm.fabs intrinsic.
  let constrainedLLVMIntrinsic = "";
}

def CIR_AbsOp : CIR_Op<"abs", [Pure, SameOperandsAndResultType]> {
  let summary = "Computes the absolute value of a signed integer";
  let description = [{
    `cir.abs` computes the absolute value of a signed integer or vector
    of signed integers.

    The `min_is_poison` attribute indicates whether the result value is a
    poison value if the argument is statically or dynamically the minimum
    value for the type.

    Example:

    ```
      %0 = cir.const #cir.int<-42> : s32i
      %1 = cir.abs %0 min_is_poison : s32i
      %2 = cir.abs %3 : !cir.vector<!s32i x 4>
    ```
  }];

  let arguments = (ins
    CIR_AnySIntOrVecOfSIntType:$src,
    UnitAttr:$min_is_poison
  );

  let results = (outs CIR_AnySIntOrVecOfSIntType:$result);

  let assemblyFormat = "$src ( `min_is_poison` $min_is_poison^ )? `:` type($src) attr-dict";

  let llvmOp = "AbsOp";
  let llvmOpProps = (ins "is_int_min_poison":$min_is_poison);
}

def CIR_FloorOp : CIR_UnaryFPToFPBuiltinOp<"floor", "FFloorOp"> {
  let summary = "Computes the floating-point floor value";
  let description = [{
    `cir.floor` computes the floor of a floating-point operand and returns
    a result of the same type.

    Floating-point exceptions are ignored, and it does not set `errno`.

    Example:

    ```
    // $x : !cir.double
    %y = cir.floor %x : !cir.double
    ```
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

class CIR_UnaryFPToIntBuiltinOp<string mnemonic, string llvmOpName>
    : CIR_FenvOp<mnemonic> {
  let prepend arguments = (ins CIR_AnyFloatType:$src);
  let results = (outs CIR_IntType:$result);

  let summary = [{
    Builtin function that takes a floating-point value as input and produces an
    integral value as output.
  }];

  let assemblyFormat = [{
    $src `:` type($src) `->` type($result)
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$result, "mlir::Value":$src), [{
      build($_builder, $_state, result, src, cir::FenvAttr{});
    }]>
  ];

  let llvmOp = llvmOpName;
  let constrainedLLVMIntrinsic = mnemonic;
}

def CIR_LroundOp : CIR_UnaryFPToIntBuiltinOp<"lround", "LroundOp"> {
  let summary = "Rounds floating-point to long integer";
  let description = [{
    `cir.lround` rounds a floating-point value to the nearest integer value,
    rounding halfway cases away from zero, and returns the result as a `long`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_LlroundOp : CIR_UnaryFPToIntBuiltinOp<"llround", "LlroundOp"> {
  let summary = "Rounds floating-point to long long integer";
  let description = [{
    `cir.llround` rounds a floating-point value to the nearest integer value,
    rounding halfway cases away from zero, and returns the result as a
    `long long`.
  }];

  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_LrintOp : CIR_UnaryFPToIntBuiltinOp<"lrint", "LrintOp"> {
  let summary = "Rounds floating-point to long integer using current rounding mode";
  let description = [{
    `cir.lrint` rounds a floating-point value to the nearest integer value
    using the current rounding mode and returns the result as a `long`.
  }];
}

def CIR_LlrintOp : CIR_UnaryFPToIntBuiltinOp<"llrint", "LlrintOp"> {
  let summary = "Rounds floating-point to long long integer using current rounding mode";
  let description = [{
    `cir.llrint` rounds a floating-point value to the nearest integer value
    using the current rounding mode and returns the result as a `long long`.
  }];
}

class CIR_BinaryFPToFPBuiltinOp<string mnemonic, string llvmOpName>
    : CIR_FenvOp<mnemonic, [SameOperandsAndResultType]> {
  let summary = [{
    libc builtin equivalent ignoring floating-point exceptions and errno.
  }];

  let prepend arguments = (ins
    CIR_AnyFloatOrVecOfFloatType:$lhs,
    CIR_AnyFloatOrVecOfFloatType:$rhs
  );

  let results = (outs  CIR_AnyFloatOrVecOfFloatType:$result);

  let assemblyFormat = [{
    $lhs `,` $rhs `:` qualified(type($lhs))
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$lhs, "mlir::Value":$rhs), [{
      build($_builder, $_state, lhs, rhs, cir::FenvAttr{});
    }]>
  ];

  let llvmOp = llvmOpName;
}

def CIR_CopysignOp : CIR_BinaryFPToFPBuiltinOp<"copysign", "CopySignOp"> {
  let summary = "Copies the sign of a floating-point value";
  let description = [{
    `cir.copysign` returns a value with the magnitude of the first operand
    and the sign of the second operand.
  }];

  // copysign is exact and does not raise exceptions, so it is always lowered
  // to the plain llvm.copysign intrinsic.
}

def CIR_FMaxNumOp : CIR_BinaryFPToFPBuiltinOp<"fmaxnum", "MaxNumOp"> {
  let summary = "Returns the larger of two floating-point values";
  let description = [{
    `cir.fmaxnum` returns the larger of its two operands. If one operand is
    NaN, the other operand is returned.
  }];
  // Needs custom lowering for FastmathFlags::nsz.
  let llvmOp = "";
}

def CIR_FMaximumOp : CIR_BinaryFPToFPBuiltinOp<"fmaximum", "MaximumOp"> {
  let summary = "Returns the larger of two floating-point values (IEEE 754-2019)";
  let description = [{
    `cir.fmaximum` returns the larger of its two operands according to
    IEEE 754-2019 semantics. If either operand is NaN, NaN is returned.
  }];

  let constrainedLLVMIntrinsic = "maximum";
  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_FMinNumOp : CIR_BinaryFPToFPBuiltinOp<"fminnum", "MinNumOp"> {
  let summary = "Returns the smaller of two floating-point values";
  let description = [{
    `cir.fminnum` returns the smaller of its two operands. If one operand is
    NaN, the other operand is returned.
  }];
  // Needs custom lowering for FastmathFlags::nsz.
  let llvmOp = "";
}

def CIR_FMinimumOp : CIR_BinaryFPToFPBuiltinOp<"fminimum", "MinimumOp"> {
  let summary = "Returns the smaller of two floating-point values (IEEE 754-2019)";
  let description = [{
    `cir.fminimum` returns the smaller of its two operands according to
    IEEE 754-2019 semantics. If either operand is NaN, NaN is returned.
  }];

  let constrainedLLVMIntrinsic = "minimum";
  let constrainedLLVMIntrinsicHasRoundingMode = 0;
}

def CIR_FModOp : CIR_BinaryFPToFPBuiltinOp<"fmod", "FRemOp"> {
  let summary = "Computes the floating-point remainder";
  let description = [{
    `cir.fmod` computes the floating-point remainder of dividing the first
    operand by the second operand.
  }];

  // fmod maps to the constrained frem intrinsic.
  let constrainedLLVMIntrinsic = "frem";
}

def CIR_PowOp : CIR_BinaryFPToFPBuiltinOp<"pow", "PowOp"> {
  let summary = "Computes the power of a floating-point value";
  let description = [{
    `cir.pow` computes the first operand raised to the power of the second
    operand.
  }];

  let constrainedLLVMIntrinsic = "pow";
}

def CIR_ATan2Op : CIR_BinaryFPToFPBuiltinOp<"atan2", "ATan2Op"> {
  let summary = "Computes the arc tangent of y/x";
  let description = [{
    `cir.atan2` computes the arc tangent of the first operand divided by the
    second operand, using the signs of both to determine the quadrant.
  }];

  let constrainedLLVMIntrinsic = "atan2";
}

def CIR_LdexpOp : CIR_FenvOp<"ldexp", [AllTypesMatch<["src", "result"]>]> {
  let summary = "Multiplies a floating-point value by an integral power of two";
  let description = [{
    `cir.ldexp` computes `src * 2^exp`.

    Lowers to `llvm.ldexp`, or to `llvm.experimental.constrained.ldexp` when
    the `fenv` attribute is present.

    Example:
      %r = cir.ldexp %x, %e : !cir.float, !s32i
  }];

  let prepend arguments = (ins
    CIR_AnyFloatOrVecOfFloatType:$src,
    CIR_AnyIntOrVecOfIntType:$exp
  );

  let results = (outs CIR_AnyFloatOrVecOfFloatType:$result);

  let assemblyFormat = [{
    $src `,` $exp `:` qualified(type($src)) `,` qualified(type($exp))
    (`fenv` `` $fenv^)? attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Value":$src, "mlir::Value":$exp), [{
      build($_builder, $_state, src, exp, cir::FenvAttr{});
    }]>
  ];

  let hasVerifier = 1;

  let llvmOp = "LoadExpOp";
  let constrainedLLVMIntrinsic = "ldexp";
}

def CIR_FrexpOp : CIR_Op<"frexp", [Pure]> {
  let summary = "Decomposes a floating-point value into significand and exponent";
  let description = [{
    `cir.frexp` splits a floating-point value into a normalized significand
    (in the range [0.5, 1.0)) and an integral power-of-two exponent, such
    that `src = significand * 2^exp`.  Returns both as separate results.

    Lowers to `llvm.frexp`.

    Example:
      %sig, %exp = cir.frexp %x : !cir.float -> !cir.float, !s32i
  }];

  let arguments = (ins CIR_AnyFloatType:$src);
  let results = (outs CIR_AnyFloatType:$result, CIR_AnyIntType:$exp);

  let assemblyFormat = [{
    $src `:` type($src) `->` type($result) `,` type($exp) attr-dict
  }];
}

def CIR_ModfOp : CIR_Op<"modf", [Pure]> {
  let summary = "Decomposes a floating-point value into fractional and integral parts";
  let description = [{
    `cir.modf` splits a floating-point value into its fractional and integral
    parts.  Both parts have the same sign as the input.

    Lowers to `llvm.modf`.

    Example:
      %frac, %intpart = cir.modf %x : !cir.float -> !cir.float, !cir.float
  }];

  let arguments = (ins CIR_AnyFloatType:$src);
  let results = (outs CIR_AnyFloatType:$fractional, CIR_AnyFloatType:$integral);

  let assemblyFormat = [{
    $src `:` type($src) `->` type($fractional) `,` type($integral) attr-dict
  }];
}

// The optional `fastmath_flags` attribute holds the fast-math flags of the
// operation.
class CIR_TernaryFPToFPBuiltinOp<string mnemonic, string llvmOpName>
    : CIR_FenvOp<mnemonic, [SameOperandsAndResultType]> {
  let prepend arguments = (ins
    CIR_AnyFloatOrVecOfFloatType:$a,
    CIR_AnyFloatOrVecOfFloatType:$b,
    CIR_AnyFloatOrVecOfFloatType:$c
  );
  let append arguments = (ins
    OptionalAttr<CIR_FastMathFlagsAttr>:$fastmath_flags
  );

  let results = (outs CIR_AnyFloatOrVecOfFloatType:$result);

  let assemblyFormat = [{
    $a `,` $b `,` $c `:` type($a) (`fenv` `` $fenv^)? prop-dict attr-dict
  }];

  let builders = [
    OpBuilder<(ins "mlir::Type":$result, "mlir::Value":$a, "mlir::Value":$b,
                   "mlir::Value":$c), [{
      build($_builder, $_state, result, a, b, c, cir::FenvAttr{},
            cir::FastMathFlagsAttr{});
    }]>
  ];

  let llvmOp = llvmOpName;
  let constrainedLLVMIntrinsic = mnemonic;
}

def CIR_FMAOp : CIR_TernaryFPToFPBuiltinOp<"fma", "FMAOp"> {
  let summary = "Fused Multiply-Add operation";
  
  let description = [{
    Computes the fused multiply-add of three floating-point values or vector.

    The inputs must be either:
      • floating-point scalar types, or
      • vectors whose element type is floating-point.

    The result type must match the input type exactly.

    Examples:
      // scalar
      %r = cir.fma %a, %b, %c : !cir.float

      // vector
      %v = cir.fma %a, %b, %c : !cir.vector<4 x !cir.float>
  }];
}

def CIR_FMulAddOp : CIR_TernaryFPToFPBuiltinOp<"fmuladd", "FMulAddOp"> {
  let summary = "Contractable fused multiply-add operation";

  let description = [{
    Computes `(a * b) + c`, allowing the multiply and add to be fused (or not)
    into a single rounding step at the target's discretion. It lowers to the
    `llvm.fmuladd` intrinsic (or its constrained variant when an `fenv`
    attribute is present).

    Unlike `cir.fma`, which maps to `llvm.fma` and guarantees a single
    rounding, `cir.fmuladd` expresses the FP-contraction relaxation used for
    `a * b + c` under `-ffp-contract=on` / `fast`, where the backend is free to
    emit either a fused or an unfused sequence.

    The inputs must be either:
      • floating-point scalar types, or
      • vectors whose element type is floating-point.

    The result type must match the input type exactly.

    Examples:
      // scalar
      %r = cir.fmuladd %a, %b, %c : !cir.float

      // vector
      %v = cir.fmuladd %a, %b, %c : !cir.vector<4 x !cir.float>
  }];
}

//===----------------------------------------------------------------------===//
// Variadic Operations
//===----------------------------------------------------------------------===//

class CIR_VAOp<string mnemonic> : CIR_Op<mnemonic> {
  let arguments = (ins CIR_PointerType:$arg_list);

  let assemblyFormat = [{
    $arg_list attr-dict `:` type(operands)
  }];
}

def CIR_VAStartOp : CIR_VAOp<"va_start"> {
  let summary = "Starts a variable argument list";
  let description = [{
    The cir.va_start operation models the C/C++ va_start macro by
    initializing a variable argument list at the given va_list storage
    location.

    The operand must be a pointer to the target's `va_list` representation.
    This operation has no results and produces its effect by mutating the
    storage referenced by the pointer operand.

    Each `cir.va_start` must be paired with a corresponding `cir.va_end`
    on the same logical `va_list` object along all control-flow paths. After
    `cir.va_end`, the `va_list` must not be accessed unless reinitialized
    with another `cir.va_start`.

    Lowering maps this to the LLVM intrinsic `llvm.va_start`, passing the
    appropriately decayed pointer to the underlying `va_list` storage.

    Example:

    ```
    // %args : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
    %p = cir.cast array_to_ptrdecay %args
          : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>)
          -> !cir.ptr<!rec___va_list_tag>
    cir.va_start %p : !cir.ptr<!rec___va_list_tag>
    ```
  }];
}

def CIR_VAEndOp : CIR_VAOp<"va_end"> {
  let summary = "Ends a variable argument list";
  let description = [{
    The `cir.va_end` operation models the C/C++ va_end macro by finalizing
    and cleaning up a variable argument list previously initialized with
    `cir.va_start`.

    The operand must be a pointer to the target's `va_list` representation.
    This operation has no results and produces its effect by mutating the
    storage referenced by the pointer operand.

    `cir.va_end` must only be called after a matching `cir.va_start` on the
    same `va_list` along all control-flow paths. After `cir.va_end`, the
    `va_list` is invalid and must not be accessed unless reinitialized.

    Lowering typically maps this to the LLVM intrinsic `llvm.va_end`,
    passing the appropriately decayed pointer to the underlying `va_list`
    storage.

    Example:
    ```
    // %args : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
    %p = cir.cast array_to_ptrdecay %args
          : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
          -> !cir.ptr<!rec___va_list_tag>
    cir.va_end %p : !cir.ptr<!rec___va_list_tag>
    ```
  }];
}

def CIR_VACopyOp : CIR_Op<"va_copy"> {
  let summary = "Copied a variable argument list";
  let description = [{
    The `cir.copy` operation models the C/C++ va_copy macro.
    The variable argument list passed as the `$src_list` is copied to an
    unitialized `va_list` in the destination operand. The next argument that
    can be extracted from the copied list is the same as the next argument in
    the source list. The copied list must be destroyed with `va_end`.

    Example:

    ```
    // %args : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
    %p = cir.cast array_to_ptrdecay %args
          : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
          -> !cir.ptr<!rec___va_list_tag>
    cir.va_copy %p to %dst
          : (!cir.ptr<!rec___va_list_tag>, !cir.ptr<!rec___va_list_tag>)
    ```
  }];

  let arguments = (ins
    CIR_PointerType:$dst_list,
    CIR_PointerType:$src_list
  );

  let assemblyFormat = [{
    $src_list `to` $dst_list attr-dict `:` type(operands)
  }];
}

def CIR_VAArgOp : CIR_Op<"va_arg"> {
  let summary = "Fetches next variadic element as a given type";
  let description = [{
    The `cir.va_arg` operation models the C/C++ `va_arg` macro by reading the
    next argument from an active variable argument list and producing it as a
    value of a specified result type.

    The operand must be a pointer to the target's `va_list` representation.
    The operation advances the `va_list` state as a side effect and returns
    the fetched value as the result, whose type is chosen by the user of the
    operation.

    A `cir.va_arg` must only be used on a `va_list` that has been initialized
    with `cir.va.start` and not yet finalized by `cir.va.end`. The semantics
    (including alignment and promotion rules) follow the platform ABI; the
    frontend is responsible for providing a `va_list` pointer that matches the
    target representation.

    Example:
    ```
    // %args : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
    %p = cir.cast array_to_ptrdecay %args
            : !cir.ptr<!cir.array<!rec___va_list_tag x 1>>
            -> !cir.ptr<!rec___va_list_tag>
    cir.va.start %p : !cir.ptr<!rec___va_list_tag>

    // Fetch an `int` from the vararg list.
    %v = cir.va_arg %p : (!cir.ptr<!rec___va_list_tag>) -> !s32i

    cir.va.end %p : !cir.ptr<!rec___va_list_tag>
    ```
  }];

  let arguments = (ins CIR_PointerType:$arg_list);
  let results = (outs CIR_AnyType:$result);

  let assemblyFormat = [{
    $arg_list attr-dict `:` functional-type(operands, $result)
  }];
}

//===----------------------------------------------------------------------===//
// ThrowOpBase
//===----------------------------------------------------------------------===//

// Common base class shared by `cir.throw` and its EH counterpart
// `cir.try_throw`. Both operations carry the same operands and attributes
// (an optional exception pointer, an optional RTTI symbol and an optional
// destructor symbol) and use the same verifier logic; subclasses contribute
// any additional traits, successors and assembly format pieces.
class CIR_ThrowOpBase<string mnemonic, list<Trait> traits = []>
    : CIR_Op<mnemonic, traits> {
  let arguments = (ins
    Optional<CIR_PointerType>:$exception_ptr,
    OptionalAttr<FlatSymbolRefAttr>:$type_info,
    OptionalAttr<FlatSymbolRefAttr>:$dtor
  );

  let extraClassDeclaration = [{
    bool rethrows() { return getNumOperands() == 0; }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ThrowOp
//===----------------------------------------------------------------------===//

def CIR_ThrowOp : CIR_ThrowOpBase<"throw"> {
  let summary = "(Re)Throws an exception";
  let description = [{
    This operation is equivalent to either __cxa_throw or __cxa_rethrow,
    depending on the arguments.

    The absense of arguments for `cir.throw` means it rethrows.

    For the no-rethrow version, it must have at least two operands, the RTTI
    information, a pointer to the exception object (likely allocated via
    `cir.alloc_exception`) and finally an optional dtor, which might run as
    part of this operation.

    Example:

    ```
    // re-throw;
    cir.throw

    // if (b == 0)
    //   throw "Division by zero condition!";

    // Type info for char const*
    cir.global "private" constant external @_ZTIPKc : !cir.ptr<!u8i>
    cir.if %cond {
      %exception_addr = cir.alloc_exception 8 -> !cir.ptr<!void>
      ...
      // Store string addr for "Division by zero condition!"
      cir.store %string_addr, %exception_addr : !cir.ptr<!s8i>,
        !cir.ptr<!cir.ptr<!s8i>>
      cir.throw %exception_addr : !cir.ptr<!cir.ptr<!u8i>>,
        @_ZTIPKc
    ```
  }];

  let assemblyFormat = [{
    ($exception_ptr^ `:` type($exception_ptr))?
    (`,` $type_info^)?
    (`,` $dtor^)?
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// TryThrowOp
//===----------------------------------------------------------------------===//

def CIR_TryThrowOp : CIR_ThrowOpBase<"try_throw", [Terminator]> {
  let summary = "throw an exception with an unwind destination";
  let description = [{
    Similar to `cir.throw` but acts as a terminator with two destination
    blocks: a `normalDest` that should contain a `cir.unreachable`
    operation (since a throw never returns) and an `unwindDest` that
    receives control when the throw needs to unwind through an enclosing
    cleanup or catch handler. This is the EH counterpart of `cir.throw`,
    analogous to how `cir.try_call` is the EH counterpart of `cir.call`.

    Like `cir.throw`, the absence of operands means rethrow. With operands,
    it carries the same exception pointer, type info, and optional
    destructor as `cir.throw`.

    This operation is produced by the FlattenCFG pass for `cir.throw`
    operations that appear inside a cleanup scope or try region. It is
    later lowered by the EHABI lowering pass to a `cir.try_call` of
    `__cxa_throw` (or `__cxa_rethrow`).

    Example:

    ```
    cir.try_throw %exception_addr : !cir.ptr<!s32i>, @_ZTIi
        ^normalDest, ^unwindDest
    ^normalDest:
      cir.unreachable
    ^unwindDest:
      ...
    ```
  }];

  let successors = (successor
    AnySuccessor:$normalDest,
    AnySuccessor:$unwindDest
  );

  let assemblyFormat = [{
    ($exception_ptr^ `:` type($exception_ptr))?
    (`,` $type_info^)?
    (`,` $dtor^)?
    $normalDest `,` $unwindDest
    attr-dict
  }];

  // The EHABI lowering pass replaces every cir.try_throw with a cir.try_call
  // of __cxa_throw / __cxa_rethrow before the LLVM lowering runs, so no
  // direct LLVM lowering pattern is needed for this op.
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// AllocExceptionOp
//===----------------------------------------------------------------------===//

def CIR_AllocExceptionOp : CIR_Op<"alloc.exception"> {
  let summary = "Allocates an exception according to Itanium ABI";
  let description = [{
    Implements a slightly higher level __cxa_allocate_exception:

    `void *__cxa_allocate_exception(size_t thrown_size);`

    If the operation fails, the program terminates rather than throw.

    Example:

    ```
    // if (b == 0) {
    //   ...
    //   throw "...";
    cir.if %10 {
        %11 = cir.alloc_exception 8 -> !cir.ptr<!void>
        ... // store exception content into %11
        cir.throw %11 : !cir.ptr<!cir.ptr<!u8i>>, ...
    ```
  }];

  let arguments = (ins I64Attr:$size);
  let results = (outs Res<CIR_PointerType, "", [MemAlloc<DefaultResource>]>:$addr);

  let assemblyFormat = [{
    $size `->` qualified(type($addr)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// TryOp
//===----------------------------------------------------------------------===//

def CIR_TryOp : CIR_RegionBranchOpBase<"try", [
  RecursivelySpeculatable, AutomaticAllocationScope
]> {
  let summary = "C++ try block";
  let description = [{
    Holds the lexical scope of `try {}`. Note that resources used on catch
    clauses are usually allocated in the same parent as `cir.try`.

    `cleanup`: indicates that there are cleanups that must be performed
    when exiting the try region via exception, even if the exception is not
    caught.

    Each catch handler region and unwind region receives a `!cir.eh_token`
    argument representing the inflight exception. The first operation in a
    catch handler region must be a `cir.begin_catch` operation. This must
    be followed by a `cir.cleanup.scope` operation, with the `cir.end_catch`
    operation in its cleanup region. The catch handling code will be emitted
    into the body of the cleanup scope. This ensures that all paths out of the
    catch handler will execute the end_catch operation.

    A `cir.try` operation may instead have a `filter` handler paired with an
    `unexpected` handler, which together implement the dynamic exception
    specification of the enclosing function. The `filter` handler lists the
    permitted type info symbols and holds the path taken when the in-flight
    exception is permitted, which is a `cir.resume` that continues unwinding
    to the caller. The `unexpected` handler holds the path taken when the
    specification is violated, which is a `cir.eh.unexpected`. An empty
    permitted type list represents `throw()`, which permits nothing, so the
    filter handler region holds a `cir.unreachable` instead. Like `unwind`,
    and unlike a catch handler, neither region begins with `cir.begin_catch`.

    The two handlers must appear together, with the filter first, and must be
    the only handlers on the operation. The try operation created for an
    exception specification wraps the entire function body, and each try
    statement written in the source becomes a separate `cir.try` operation
    nested inside it.

    Example:

    ```
    cir.try {
      cir.call exception @function() : () -> ()
      cir.yield
    } catch [type #cir.global_view<@_ZTIPf> : !cir.ptr<!u8i>] (%eh_token : !cir.eh_token) {
      %catch_token, %exn_ptr = cir.begin_catch %eh_token
        : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!cir.float>)
      cir.cleanup.scope {
        ...
        cir.yield
      } cleanup eh {
        cir.end_catch %catch_token : !cir.catch_token
        cir.yield
      }
      cir.yield
    } unwind (%eh_token : !cir.eh_token) {
      cir.resume %eh_token : !cir.eh_token
    }
    ```

    Example of a `void f() throw(int)` exception specification:

    ```
    cir.try {
      cir.call exception @function() : () -> ()
      cir.yield
    } filter [#cir.global_view<@_ZTIi> : !cir.ptr<!u8i>]
        (%eh_token : !cir.eh_token) {
      cir.resume %eh_token : !cir.eh_token
    } unexpected (%eh_token.1 : !cir.eh_token) {
      cir.eh.unexpected %eh_token.1 : !cir.eh_token
    }
    ```
  }];

  let arguments = (ins
    UnitAttr:$cleanup,
    DefaultValuedAttr<CIR_TryHandlerArrayAttr, "{}">:$handler_types
  );

  let regions = (region
    AnyRegion:$try_region,
    VariadicRegion<AnyRegion>:$handler_regions
  );

  let assemblyFormat = [{
    (`cleanup` $cleanup^)?
    $try_region
    custom<TryHandlerRegions>($handler_regions, $handler_types)
    attr-dict
  }];

  let builders = [
    OpBuilder<(ins
      "llvm::function_ref<void(mlir::OpBuilder &, "
        "mlir::Location)>":$tryBuilder,
      "llvm::function_ref<void(mlir::OpBuilder &, mlir::Location, "
        "mlir::OperationState &)>":$handlersBuilder),
    [{
      assert(tryBuilder && "expected builder callback for 'cir.try' body");
      assert(handlersBuilder
        && "expected builder callback for 'handlers' body");

      OpBuilder::InsertionGuard guard($_builder);

      // Try body region
      mlir::Region *tryBodyRegion = $_state.addRegion();

      // Create try body region and set insertion point
      $_builder.createBlock(tryBodyRegion);
      tryBuilder($_builder, $_state.location);
      handlersBuilder($_builder, $_state.location, $_state);
    }]>
  ];

  let hasRegionVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// CatchParamOp
//===----------------------------------------------------------------------===//

def CIR_CatchParamOp : CIR_Op<"catch_param", [HasParent<"TryOp">]> {
  let summary = "Represents the catch clause formal parameter";
  let description = [{
    The `cir.catch_param` is used to retrieve the exception object inside
    the handler regions of `cir.try`.

    This operation is used only before the CFG flatterning pass.

    Example:

    ```
    %exception = cir.catch_param : !cir.ptr<!void>
    ```
  }];

  let results = (outs Optional<CIR_AnyType>:$param);
  let assemblyFormat = [{
    (`:` qualified(type($param))^)?
    attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Exception related: EhInflightOp
//===----------------------------------------------------------------------===//

def CIR_EhInflightOp : CIR_Op<"eh.inflight_exception"> {
  let summary = "Materialize the catch clause formal parameter";
  let description = [{
    `cir.eh.inflight_exception` returns two values:
      - `exception_ptr`: The exception pointer for the inflight exception
      - `type_id`: the type info index for the exception type
    This operation is expected to be the first operation in the unwind
    destination basic blocks of a `cir.try_call` operation.

    The `cleanup` attribute indicates that clean up code must be run before the
    values produced by this operation are used to dispatch the exception. This
    cleanup code must be executed even if the exception is not caught.
    This helps CIR to pass down more accurate information for LLVM lowering
    to landingpads.

    The `catch_all` attribute indicates that a catch-all handler exists for
    the exception being dispatched. When lowered to LLVM IR, this results in
    a `catch ptr null` clause on the landing pad. When `catch_all` is present
    alongside typed catches, the landing pad will contain both the typed catch
    clauses and a trailing `catch ptr null`.

    The `filter_type_list` attribute lists the type info symbols permitted by
    the dynamic exception specification of the enclosing function. It lowers to
    the `filter` clause of the LLVM IR landingpad instruction. An empty list is
    distinct from an absent one: it represents `throw()` and lowers to a
    zero-length filter clause, which the personality routine treats as
    permitting nothing. Since the exception specification encloses the whole
    function body, the filter clause always comes after any catch clauses, and
    it terminates the clause list in the same way that `catch_all` does.

    Example:

    ```
    %exception_ptr, %type_id = cir.eh.inflight_exception
    %exception_ptr, %type_id = cir.eh.inflight_exception [@_ZTIi, @_ZTIPKc]
    %exception_ptr, %type_id = cir.eh.inflight_exception cleanup
    %exception_ptr, %type_id = cir.eh.inflight_exception catch_all [@_ZTIi]
    %exception_ptr, %type_id = cir.eh.inflight_exception filter [@_ZTIi]
    %exception_ptr, %type_id = cir.eh.inflight_exception [@_ZTIi] filter []
    ```
  }];

  let arguments = (ins UnitAttr:$cleanup,
                       UnitAttr:$catch_all,
                       OptionalAttr<FlatSymbolRefArrayAttr>:$catch_type_list,
                       OptionalAttr<FlatSymbolRefArrayAttr>:$filter_type_list);
  let results = (outs CIR_VoidPtrType:$exception_ptr, CIR_UInt32:$type_id);
  let assemblyFormat = [{
    (`cleanup` $cleanup^)?
    (`catch_all` $catch_all^)?
    ($catch_type_list^)?
    (`filter` $filter_type_list^)?
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Exception related: EhTypeIdOp
//===----------------------------------------------------------------------===//

def CIR_EhTypeIdOp : CIR_Op<"eh.typeid",
  [Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>]> {
  let summary = "Compute exception type id from its global type symbol";
  let description = [{
    Returns the exception type id for a given global symbol representing
    a type.

    Example:
    ```
    %type_id = cir.eh.typeid @_ZTIi
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$type_sym);
  let results = (outs CIR_UInt32:$type_id);
  let assemblyFormat = [{
    $type_sym attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Exception related: EhSetjmpOp
//===----------------------------------------------------------------------===//

def CIR_EhSetjmpOp : CIR_Op<"eh.setjmp"> {
  let summary = "CIR setjmp operation";
  let description = [{
    Saves call-site information (e.g., stack pointer, instruction pointer, 
    signal mask, and other registers) in memory at `env` for use by longjmp(). 
    In this case, setjmp() returns 0. Following a successful longjmp(),
    execution proceeds from cir.eh.setjmp with the operation yielding a 
    non-zero value.

    Examples:
    ```
      %0 = cir.eh.setjmp %arg0 : (!cir.ptr<!cir.void>) -> !s32i
    ```
  }];
  let arguments = (ins CIR_PointerType:$env);

  let results = (outs CIR_SInt32:$res);

  let assemblyFormat = [{
      $env `:` functional-type($env, results) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Exception related: EhLongjmpOp
//===----------------------------------------------------------------------===//

def CIR_EhLongjmpOp : CIR_Op<"eh.longjmp"> {
  let summary = "CIR longjmp operation";
  let description = [{
    Restore the environment (e.g., stack pointer, instruction pointer,
    signal mask, and other registers) at the time of setjmp() call, by using
    the information saved in `env` by setjmp().

    Examples:
    ```
      cir.eh.longjmp %arg0 : !cir.ptr<!cir.void>
    ```
  }];

  let arguments = (ins CIR_PointerType:$env);

  let assemblyFormat = [{
      $env `:` qualified(type($env)) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// Flattened EH Operations: EhInitiateOp
//===----------------------------------------------------------------------===//

def CIR_EhInitiateOp : CIR_Op<"eh.initiate"> {
  let summary = "Initiate exception handling in flattened CIR";
  let description = [{
    `cir.eh.initiate` is the first operation in the unwind destination of a
    `cir.try_call` operation after CFG flattening. It returns an opaque
    `!cir.eh_token` that represents the in-flight exception.

    The `cleanup` attribute indicates that cleanup code must be executed before
    the exception is dispatched to any handlers. When present, the operation
    will be followed by cleanup code before branching to a `cir.eh.dispatch`
    operation.

    The returned token is passed to `cir.begin_cleanup`, `cir.begin_catch`,
    or `cir.eh.dispatch` operations.

    Example:

    ```
    ^unwind:
      %eh_token = cir.eh.initiate : !cir.eh_token
      cir.br ^dispatch(%eh_token : !cir.eh_token)

    ^unwind_with_cleanup:
      %eh_token = cir.eh.initiate cleanup : !cir.eh_token
      cir.br ^cleanup(%eh_token : !cir.eh_token)
    ```
  }];

  let arguments = (ins UnitAttr:$cleanup);
  let results = (outs CIR_EhTokenType:$eh_token);
  let assemblyFormat = [{
    (`cleanup` $cleanup^)? `:` type($eh_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Flattened EH Operations: EhTerminateOp
//===----------------------------------------------------------------------===//

def CIR_EhTerminateOp : CIR_Op<"eh.terminate", [
  Terminator
]> {
  let summary = "Terminate due to an exception that must not escape";
  let description = [{
    `cir.eh.terminate` terminates program execution when an exception reaches a
    point from which the C++ standard does not allow it to propagate, and
    requires `std::terminate()` to be called instead. That happens when an
    exception is thrown while executing cleanup code during unwinding, and when
    an exception tries to escape a function that cannot throw.

    This operation takes an `!cir.eh_token` and acts as a terminator. In
    high-level CIR it appears as the only operation in the catch-all handler
    region of the `cir.try` that wraps the body of a function that cannot
    throw, where the token comes from the handler region's block argument. The
    handler is a catch-all because such a function terminates on any escaping
    exception, and it has no `cir.begin_catch` because the runtime helper this
    operation lowers to performs the catch. After CFG flattening the token
    comes from a `cir.eh.initiate` operation; flattening also produces this
    operation for throwing calls found in EH cleanup regions.

    During EH ABI lowering, this is replaced with target-specific termination
    code. For the Itanium ABI, the `cir.eh.initiate` is lowered to
    `cir.eh.inflight_exception` (producing an exception pointer), and the
    `cir.eh.terminate` becomes a call to `__clang_call_terminate` with that
    pointer, followed by an unreachable operation.

    Example:

    ```
    cir.try {
      ...
    } catch all (%eh_token : !cir.eh_token) {
      cir.eh.terminate %eh_token : !cir.eh_token
    }
    ```

    And after CFG flattening:

    ```
    ^terminate_unwind:
      %eh_token = cir.eh.initiate : !cir.eh_token
      cir.eh.terminate %eh_token : !cir.eh_token
    ```
  }];

  let arguments = (ins CIR_EhTokenType:$eh_token);
  let assemblyFormat = [{
    $eh_token `:` type($eh_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Exception related: EhUnexpectedOp
//===----------------------------------------------------------------------===//

def CIR_EhUnexpectedOp : CIR_Op<"eh.unexpected", [
  Terminator
]> {
  let summary = "Handle an exception that violates an exception specification";
  let description = [{
    `cir.eh.unexpected` signals that the in-flight exception violated the
    dynamic exception specification of the enclosing function, and that
    `std::unexpected()` must be called. The C++ standard requires this when an
    exception that the specification does not permit tries to escape the
    function.

    This operation takes a `!cir.eh_token` and acts as a terminator. In
    high-level CIR it is the only operation in the `unexpected` handler region
    of a `cir.try` operation, where the token comes from the handler region's
    block argument. After CFG flattening the token comes from a
    `cir.eh.initiate` operation.

    Like `cir.eh.terminate`, this operation is ABI-agnostic. During EH ABI
    lowering it is replaced with target-specific code. For the Itanium ABI it
    becomes a call to `__cxa_call_unexpected` with the exception pointer,
    followed by an unreachable operation.

    Example:

    ```
    ^unexpected:
      %eh_token = cir.eh.initiate : !cir.eh_token
      cir.eh.unexpected %eh_token : !cir.eh_token
    ```
  }];

  let arguments = (ins CIR_EhTokenType:$eh_token);
  let assemblyFormat = [{
    $eh_token `:` type($eh_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Flattened EH Operations: EhDispatchOp
//===----------------------------------------------------------------------===//

def CIR_EhDispatchOp : CIR_Op<"eh.dispatch", [
  Terminator
]> {
  let summary = "Dispatch to exception handlers based on exception type";

  let description = [{
    `cir.eh.dispatch` is a terminator operation that dispatches control flow
    based on the type of the in-flight exception. It takes an `!cir.eh_token`
    as input and branches to an eh handler block based on the exception type.

    The operation contains a list of handlers specified as type-block pairs,
    plus either a `catch_all` handler or an `unwind` handler, which continues
    unwinding if no catch handler matches. Exactly one of `catch_all` or
    `unwind` must be present.

    When the type of the in-flight exception matches a type handler, control
    is transfered to the corresponding block with the eh_token as an argument.
    The `catch_all` handler, if present, catches any exception not matched by
    another type handler. The `unwind` handler is used when no handler is
    matched.

    A handler may also be a `filter`, which carries the list of type info
    symbols permitted by the dynamic exception specification of the enclosing
    function. A `filter` handler has the *opposite* polarity from a `catch`
    handler: its destination is taken when the in-flight exception is **not**
    one of the listed types. The polarity comes from the Itanium personality
    routine, which reports a filter failure by selecting the filter clause of
    the landing pad. A `filter` handler therefore does not take the place of
    the default destination, and a dispatch that has one always also has an
    `unwind` handler, whose destination is taken when the exception is
    permitted. A dispatch has at most one `filter` handler.

    Example:

    ```
    cir.eh.dispatch %eh_token : !cir.eh_token [
      catch (#cir.global_view<@_ZTIi> : !cir.ptr<!u8i>) : ^catch_int,
      catch (#cir.global_view<@_ZTIPKc> : !cir.ptr<!u8i>) : ^catch_str,
      catch_all : ^catch_all
    ]

    cir.eh.dispatch %eh_token : !cir.eh_token [
      catch (#cir.global_view<type @_ZTIi> : !cir.ptr<!u8i>) : ^catch_int,
      unwind : ^continue_unwind
    ]

    cir.eh.dispatch %eh_token : !cir.eh_token [
      filter(#cir.global_view<@_ZTIi> : !cir.ptr<!u8i>)
          : ^specification_violated,
      unwind : ^exception_permitted
    ]
    ```
  }];

  let arguments = (ins
    CIR_EhTokenType:$eh_token,
    OptionalAttr<ArrayAttr>:$catch_types,
    UnitAttr:$default_is_catch_all
  );

  let successors = (successor
     AnySuccessor:$default_destination,
     VariadicSuccessor<AnySuccessor>:$catch_destinations
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    $eh_token `:` type($eh_token)
    custom<EhDispatchDestinations>($catch_types, $catch_destinations,
                                   $default_destination, $default_is_catch_all)
    attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Flattened EH Operations: BeginCleanupOp
//===----------------------------------------------------------------------===//

def CIR_BeginCleanupOp : CIR_Op<"begin_cleanup"> {
  let summary = "Begin a cleanup block during exception unwinding";
  let description = [{
    `cir.begin_cleanup` marks the beginning of a cleanup handler during
    exception unwinding. It takes a `!cir.eh_token` and returns a
    `!cir.cleanup_token` that must be passed to the corresponding
    `cir.end_cleanup` operation.

    The cleanup code between `cir.begin_cleanup` and `cir.end_cleanup` will be
    executed during exception unwinding before control is transferred to
    the exception dispatcher.

    Example:

    ```
    ^cleanup(%eh_token : !cir.eh_token):
      %cleanup_token = cir.begin_cleanup %eh_token : !cir.eh_token
                                                   -> !cir.cleanup_token
      cir.call @destructor() : () -> ()
      cir.end_cleanup %cleanup_token : !cir.cleanup_token
      cir.br ^dispatch(%eh_token : !cir.eh_token)
    ```
  }];

  let arguments = (ins CIR_EhTokenType:$eh_token);
  let results = (outs CIR_CleanupTokenType:$cleanup_token);
  let assemblyFormat = [{
    $eh_token `:` type($eh_token) `->` type($cleanup_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// Flattened EH Operations: EndCleanupOp
//===----------------------------------------------------------------------===//

def CIR_EndCleanupOp : CIR_Op<"end_cleanup"> {
  let summary = "End a cleanup block during exception unwinding";
  let description = [{
    `cir.end_cleanup` marks the end of a cleanup block during exception
    unwinding. It takes the `!cir.cleanup_token` returned by the corresponding
    `cir.begin_cleanup` operation.

    After the cleanup is complete, control typically transfers to either a
    catch dispatch block or continues unwinding via `cir.resume`.

    Example:

    ```
    ^cleanup(%eh_token : !cir.eh_token):
      %cleanup_token = cir.begin_cleanup %eh_token : !cir.eh_token
                                                   -> !cir.cleanup_token
      cir.call @destructor() : () -> ()
      cir.end_cleanup %cleanup_token : !cir.cleanup_token
      cir.br ^dispatch(%eh_token : !cir.eh_token)
    ```
  }];

  let arguments = (ins CIR_CleanupTokenType:$cleanup_token);
  let assemblyFormat = [{
    $cleanup_token `:` type($cleanup_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// EH Operations: BeginCatchOp
//===----------------------------------------------------------------------===//

def CIR_BeginCatchOp : CIR_Op<"begin_catch"> {
  let summary = "Begin a catch handler";
  let description = [{
    `cir.begin_catch` marks the beginning of a catch handler. It takes a
    `!cir.eh_token` representing the inflight exception and returns a
    `!cir.catch_token` along with a pointer to the exception object.

    The catch token must be passed to the corresponding `cir.end_catch`
    operation. The exception pointer points to the caught exception object
    and can be used to access the exception value.

    For `catch(...)` (catch all), the exception pointer type is
    `!cir.ptr<!void>`.

    In the high-level CIR representation, this operation appears as the
    first operation in a catch handler region of a `cir.try` operation,
    taking the region's `!cir.eh_token` argument. In the flattened CIR
    representation, it appears in a catch block, taking the block's
    `!cir.eh_token` argument.

    Example:

    ```
    // High-level form (inside cir.try catch handler region):
    } catch [type #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>] (%eh_token : !cir.eh_token) {
      %catch_token, %exn_ptr = cir.begin_catch %eh_token
        : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!s32i>)
      cir.cleanup.scope {
        // Handle exception...
        cir.yield
      } cleanup eh {
        cir.end_catch %catch_token : !cir.catch_token
        cir.yield
      }
      cir.yield
    }

    // Flattened form (inside a catch block):
    ^catch_int(%eh_token : !cir.eh_token):
      %catch_token, %exn_ptr = cir.begin_catch %eh_token
        : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!s32i>)
      // Handle exception...
      cir.end_catch %catch_token : !cir.catch_token
      cir.br ^continue
    ```
  }];

  let arguments = (ins CIR_EhTokenType:$eh_token);
  let results = (outs CIR_CatchTokenType:$catch_token,
                      CIR_PointerType:$exn_ptr);

  let assemblyFormat = [{
    $eh_token `:` type($eh_token) `->` `(` type($catch_token) `,`
       qualified(type($exn_ptr)) `)` attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// EH Operations: EndCatchOp
//===----------------------------------------------------------------------===//

def CIR_EndCatchOp : CIR_Op<"end_catch"> {
  let summary = "End a catch handler";
  let description = [{
    `cir.end_catch` marks the end of a catch handler. It takes the
    `!cir.catch_token` returned by the corresponding `cir.begin_catch`
    operation.

    In the high-level CIR representation, this operation appears inside
    the cleanup region of the `cir.cleanup.scope` that follows
    `cir.begin_catch` in a catch handler region. In the flattened CIR
    representation, it appears at the end of a path that exits the catch
    handler.

    Example:

    ```
    // High-level form (inside cir.try catch handler region):
    } catch [type #cir.global_view<@_ZTIi> : !cir.ptr<!u8i>] (%eh_token : !cir.eh_token) {
      %catch_token, %exn_ptr = cir.begin_catch %eh_token
        : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!s32i>)
      cir.cleanup.scope {
        // Handle exception...
        cir.yield
      } cleanup eh {
        cir.end_catch %catch_token : !cir.catch_token
        cir.yield
      }
    }

    // Flattened form:
    ^catch_int(%eh_token : !cir.eh_token):
      %catch_token, %exn_ptr = cir.begin_catch %eh_token
        : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!s32i>)
      // Handle exception...
      cir.end_catch %catch_token : !cir.catch_token
      cir.br ^continue
    ```
  }];

  let arguments = (ins CIR_CatchTokenType:$catch_token);
  let assemblyFormat = [{
    $catch_token `:` type($catch_token) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// EH Operations: InitCatchParamOp
//===----------------------------------------------------------------------===//

def CIR_InitCatchKind : CIR_I32Enum<
  "InitCatchKind", "", [
    I32EnumCase<"Reference", 0, "reference">,
    I32EnumCase<"Pointer", 1, "pointer">,
    I32EnumCase<"Scalar", 2, "scalar">,
    I32EnumCase<"Objc", 3, "objc">,
    I32EnumCase<"TrivialCopy", 4, "trivial_copy">,
    I32EnumCase<"NonTrivialCopy", 5, "non_trivial_copy">,
    I32EnumCase<"ReferenceToPointer", 6, "reference_to_pointer">,
    I32EnumCase<"ReferenceToRecordPointer", 7, "reference_to_record_pointer">,
]>;

def CIR_InitCatchKindAttr : CIR_EnumAttr<CIR_InitCatchKind, "init_catch">;

def CIR_InitCatchParamOp : CIR_Op<"init_catch_param"> {
  let summary = "Initialize a catch parameter from the exception pointer";
  let description = [{
    `cir.init_catch_param` represents copying or otherwise materializing the
    caught exception object into the local catch parameter variable. It takes
    the exception pointer returned by `cir.begin_catch` and the address of
    the alloca created for the catch parameter, and has no result.

    This operation is target-independent. It is replaced during EHABI
    lowering with the appropriate target/ABI-specific sequence (for example,
    the Itanium C++ ABI may emit a load and store for scalar/pointer catch
    types, an aggregate copy for record types, or a call to a copy
    constructor when one is required).

    A catch parameter that is a reference to a pointer uses the
    `reference_to_record_pointer` kind when the pointer's source-level pointee
    type is a record (class, struct, or union), and `reference_to_pointer`
    otherwise. A reference to any other type uses `reference`.

    A `reference_to_pointer` or `non_trivial_copy` operation requires its catch
    handler to start with a `cir.construct_catch_param` of the same kind on the
    same parameter. When the handler starts with a `cir.construct_catch_param`
    on the parameter of the operation, the two must have the same kind.

    Example:

    ```
    %catch_token, %exn_ptr = cir.begin_catch %eh_token
      : !cir.eh_token -> (!cir.catch_token, !cir.ptr<!void>)
    %param_addr = cir.alloca "e" align(4) init : !cir.ptr<!s32i>
    cir.init_catch_param %exn_ptr to %param_addr
      : !cir.ptr<!void>, !cir.ptr<!s32i>
    ```
  }];

  let arguments = (ins
      CIR_PointerType:$exn_ptr,
      CIR_PointerType:$param_addr,
      CIR_InitCatchKindAttr:$kind
  );

  let assemblyFormat = [{
    enum($kind) $exn_ptr `to` $param_addr `:`
      qualified(type($exn_ptr)) `,` qualified(type($param_addr)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// EH Operations: ConstructCatchParamOp
//===----------------------------------------------------------------------===//

def CIR_ConstructCatchParamOp : CIR_Op<"construct_catch_param", [
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
  ]> {
  let summary = "Construct a catch parameter from the in-flight exception";
  let description = [{
    `cir.construct_catch_param` abstractly represents the target-specific work
    that must be performed before `cir.begin_catch` to bind the in-flight
    exception object to the local alloca used for the catch parameter.

    For example: for non-pointer, non-reference catch parameters whose type has
    a non-trivial copy constructor, the Itanium C++ ABI requires
    calling `__cxa_get_exception_ptr` to obtain the adjusted exception pointer
    and then invoking the catch parameter's copy constructor to create a local
    copy of the object before `__cxa_begin_catch` is invoked.

    This operation takes a `!cir.eh_token` that represents the in-flight
    exception and the alloca value for the catch parameter. The optional
    `copy_fn` attribute, present for `non_trivial_copy`, is a flat symbol
    reference to a `cir.func` thunk that copies the exception object to a
    local alloca value. For `reference_to_pointer`, the operation binds the
    reference to the exception object itself.

    This operation is replaced with a target-specific representation during
    the EHABI lowering pass. For some targets, such as the Microsoft ABI,
    this operation is a no-op and is simply erased during lowering.

    Example:

    ```
    cir.construct_catch_param non_trivial_copy %eh_token to %param_addr
      using @__clang_cir_catch_init_T : !cir.ptr<!rec_T>
    ```
  }];

  let arguments = (ins
      CIR_EhTokenType:$eh_token,
      CIR_PointerType:$param_addr,
      CIR_InitCatchKindAttr:$kind,
      OptionalAttr<FlatSymbolRefAttr>:$copy_fn
  );

  let assemblyFormat = [{
    enum($kind) $eh_token `to` $param_addr `using` ($copy_fn^)? `:`
      qualified(type($param_addr)) attr-dict
  }];

  let hasVerifier = 1;
  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// TokenNoneOp
//===----------------------------------------------------------------------===//

def CIR_TokenNoneOp : CIR_Op<"token.none", [
  Pure, TokenProducerTrait
]> {
  let summary = "Produces an empty token value.";
  let description = [{
    Produces a `none` token value, mirroring LLVM IR's `none` token
    literal. Lowers to `llvm::ConstantTokenNone`.
  }];

  let results = (outs Token:$result);
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// Atomic operations
//===----------------------------------------------------------------------===//

def CIR_AtomicFetchKind : CIR_I32Enum<
  "AtomicFetchKind", "Binary opcode for atomic fetch-and-update operations", [
    I32EnumCase<"Add", 0, "add">,
    I32EnumCase<"Sub", 1, "sub">,
    I32EnumCase<"And", 2, "and">,
    I32EnumCase<"Xor", 3, "xor">,
    I32EnumCase<"Or", 4, "or">,
    I32EnumCase<"Nand", 5, "nand">,
    I32EnumCase<"Max", 6, "max">,
    I32EnumCase<"Min", 7, "min">,
    I32EnumCase<"UIncWrap", 8, "uinc_wrap">,
    I32EnumCase<"UDecWrap", 9, "udec_wrap">,
    // The primary difference between Max, Maximum, and MaximumNum is primarily
    // about how they handle floating-point inputs. See the description of the
    // CIR_AtomicFetchOp for more information.
    I32EnumCase<"Maximum", 10, "maximum">,
    I32EnumCase<"Minimum", 11, "minimum">,
    I32EnumCase<"MaximumNum", 12, "maximum_num">,
    I32EnumCase<"MinimumNum", 13, "minimum_num">
]>;

def CIR_AtomicFetchKindAttr
    : CIR_EnumAttr<CIR_AtomicFetchKind, "atomic_fetch">;

def CIR_AtomicFetchOp : CIR_Op<"atomic.fetch", [
  AllTypesMatch<["result", "val"]>,
  TypesMatchWith<"type of 'val' must match the pointee type of 'ptr'",
    "ptr", "val", "mlir::cast<cir::PointerType>($_self).getPointee()">
]> {
  let summary = "Atomic fetch-and-update operation";
  let description = [{
    C/C++ atomic fetch-and-update operation. This operation implements the C/C++
    builtin functions `__atomic_<binop>_fetch`, `__atomic_fetch_<binop>`, and
    `__c11_atomic_fetch_<binop>`, where `<binop>` is one of the following binary
    opcodes: `add`, `sub`, `and`, `xor`, `or`, `nand`, `max`, `min`,
    `uinc_wrap`, `udec_wrap`, `maximum`, `minimum`, `maximum_num`, and
    `minimum_num`.

    This operation takes 2 arguments: a pointer `ptr` and a value `val`. The
    type of `val` must match the pointee type of `ptr`. If the binary operation
    is `add`, `sub`, `max`, or `min`, the type of `val` may be an integer type,
    a floating-point type, or a vector of floating-point type. Otherwise, `val`
    must be an integer.

    This operation atomically loads the value from `ptr`, performs the binary
    operation as indicated by `binop` on the loaded value and `val`, and stores
    the result back to `ptr`. If the `fetch_first` flag is present, the result
    of this operation is the old value loaded from `ptr` before the binary
    operation. Otherwise, the result of this operation is the result of the
    binary operation.

    The primary difference between `max`, `maximum`, and `maximum_num` is how
    they handle floating-point inputs:

    - `max` on floating-point inputs corresponds to the `atomicrmw fmax` LLVM
      instruction.
    - `maximum` corresponds to the `atomicrmw fmaximum` LLVM instruction.
    - `maximum_num` corresponds to the `atomicrmw fmaximumnum` LLVM instruction.

    Similar rules apply to `min`, `minimum`, and `minimum_num`. See the
    reference for the LLVM instruction `atomicrmw` for more information.

    The operation `maximum`, `minimum`, `maximum_num`, and `minimum_num` only
    accept floating-point inputs.

    Example:
    %res = cir.atomic.fetch add seq_cst %ptr, %val
        : (!cir.ptr<!s32i>, !s32i) -> !s32i
  }];
  let results = (outs CIR_AnyIntOrFloatOrVecOfFloatType:$result);
  let arguments = (ins
    Arg<CIR_PtrToIntOrFloatOrVecOfFloatType, "", [MemRead, MemWrite]>:$ptr,
    CIR_AnyIntOrFloatOrVecOfFloatType:$val,
    CIR_AtomicFetchKindAttr:$binop,
    Arg<CIR_MemOrderAttr, "memory order">:$mem_order,
    Arg<CIR_SyncScopeKindAttr, "synchronization scope">:$sync_scope,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile,
    UnitAttr:$fetch_first
  );

  let assemblyFormat = [{
    enum($binop) enum($mem_order)
    `syncscope` `(` enum($sync_scope) `)`
    (`fetch_first` $fetch_first^)?
    $ptr `,` $val
    (`align` `(` $alignment^ `)`)?
    (`volatile` $is_volatile^)?
    `:` `(` qualified(type($ptr)) `,` qualified(type($val)) `)`
    `->` type($result) attr-dict
  }];

  let hasVerifier = 1;

  let extraLLVMLoweringPatternDecl = [{
    mlir::Value buildPostOp(cir::AtomicFetchOp op, OpAdaptor adaptor,
                            mlir::ConversionPatternRewriter &rewriter,
                            mlir::Value rmwVal, bool isInt) const;

    mlir::Value buildMinMaxPostOp(cir::AtomicFetchOp op, OpAdaptor adaptor,
                                  mlir::ConversionPatternRewriter &rewriter,
                                  mlir::Value rmwVal, bool isInt,
                                  bool isSigned) const;
  }];
}

def CIR_AtomicXchgOp : CIR_Op<"atomic.xchg", [
  AllTypesMatch<["result", "val"]>,
  TypesMatchWith<"type of 'val' must match the pointee type of 'ptr'",
    "ptr", "val", "mlir::cast<cir::PointerType>($_self).getPointee()">
]> {
  let summary = "Atomic exchange";
  let description = [{
    C/C++ atomic exchange operation. This operation implements the C/C++
    builtin function `__atomic_exchange`, `__atomic_exchange_n`, and
    `__c11_atomic_exchange`.

    This operation takes two arguments: a pointer `ptr` and a value `val`. The
    operation atomically replaces the value of the object pointed-to by `ptr`
    with `val`, and returns the original value of the object.

    Example:

    ```
    %res = cir.atomic.xchg seq_cst %ptr, %val : !cir.ptr<!u64i> -> !u64i
    ```
  }];

  let results = (outs CIR_AnyType:$result);
  let arguments = (ins
    Arg<CIR_PointerType, "", [MemRead, MemWrite]>:$ptr,
    CIR_AnyType:$val,
    Arg<CIR_MemOrderAttr, "memory order">:$mem_order,
    CIR_SyncScopeKindAttr:$sync_scope,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile
  );

  let assemblyFormat = [{
    enum($mem_order)
    `syncscope` `(` enum($sync_scope) `)`
    (`volatile` $is_volatile^)?
    $ptr `,` $val
    (`align` `(` $alignment^ `)`)?
    `:` functional-type(operands, results) attr-dict
  }];
}

def CIR_AtomicCmpXchgOp : CIR_Op<"atomic.cmpxchg", [
  AllTypesMatch<["old", "expected", "desired"]>,
  TypesMatchWith<"type of 'expected' must match the pointee type of 'ptr'",
    "ptr", "expected", "mlir::cast<cir::PointerType>($_self).getPointee()">,
  TypesMatchWith<"type of 'desired' must match the pointee type of 'ptr'",
    "ptr", "desired", "mlir::cast<cir::PointerType>($_self).getPointee()">
]> {
  let summary = "Atomic compare and exchange";
  let description = [{
    C/C++ atomic compare and exchange operation. Implements builtins like
    `__atomic_compare_exchange_n` and `__atomic_compare_exchange`.

    This operation takes three arguments: a pointer `ptr` and two values
    `expected` and `desired`. This operation compares the value of the object
    pointed-to by `ptr` with `expected`, and if they are equal, it sets the
    value of the object to `desired`.

    The `succ_order` attribute gives the memory order of this atomic operation
    when the exchange takes place. The `fail_order` attribute gives the memory
    order of this atomic operation when the exchange does not take place.

    The `sync_scope` attribute specifies the synchronization scope for this
    atomic operation.

    The `weak` attribute is a boolean flag that indicates whether this is a
    "weak" compare-and-exchange operation. A weak compare-and-exchange operation
    allows "spurious failures", meaning that be treated as if the comparison
    failed and not exchange values even if `*ptr` and `expected` indeed compare
    equal.
    
    The type of `expected` and `desired` must be the same. The pointee type of
    `ptr` must be the same as the type of `expected` and `desired`.

    This operation has two results. The first result `old` gives the old value
    of the object pointed-to by `ptr`, regardless of whether the exchange
    actually took place. The second result `success` is a boolean flag
    indicating whether the exchange actually took place.

    Example:

    ```
    %old, %success = cir.atomic.cmpxchg weak success(seq_cst) failure(acquire)
        syncscope(system) %ptr, %expected, %desired
        : (!cir.ptr<!u64i>, !u64i, !u64i) -> (!u64i, !cir.bool)
    ```
  }];
  let results = (outs CIR_AnyType:$old, CIR_BoolType:$success);
  let arguments = (ins Arg<CIR_PointerType, "", [MemRead, MemWrite]>:$ptr,
                       CIR_AnyType:$expected,
                       CIR_AnyType:$desired,
                       Arg<CIR_MemOrderAttr, "success memory order">:$succ_order,
                       Arg<CIR_MemOrderAttr, "failure memory order">:$fail_order,
                       CIR_SyncScopeKindAttr:$sync_scope,
                       OptionalAttr<CIR_AlignmentAttr>:$alignment,
                       UnitAttr:$weak,
                       UnitAttr:$is_volatile);

  let assemblyFormat = [{
    (`weak` $weak^)?
    `success` `(` enum($succ_order) `)` `failure` `(` enum($fail_order) `)`
    `syncscope` `(` enum($sync_scope) `)`
    $ptr `,` $expected `,` $desired
    (`align` `(` $alignment^ `)`)?
    (`volatile` $is_volatile^)?
    `:` functional-type(operands, results) attr-dict
  }];
}

def CIR_AtomicTestAndSetOp : CIR_Op<"atomic.test_and_set"> {
  let summary = "Atomic test and set";
  let description = [{
    C/C++ atomic test and set operation. Implements the builtin function
    `__atomic_test_and_set`.

    The operation takes as its only operand a pointer to an 8-bit signed
    integer. The operation atomically set the integer to an implementation-
    defined non-zero "set" value. The result of the operation is a boolean value
    indicating whether the previous value of the integer was the "set" value.

    Example:
    ```
      %res = cir.atomic.test_and_set seq_cst %ptr : !cir.ptr<!s8i> -> !cir.bool
    ```
  }];

  let arguments = (ins
    Arg<CIR_PtrToType<CIR_SInt8>, "", [MemRead, MemWrite]>:$ptr,
    Arg<CIR_MemOrderAttr, "memory order">:$mem_order,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile
  );

  let results = (outs CIR_BoolType:$result);

  let assemblyFormat = [{
    enum($mem_order) $ptr
    (`align` `(` $alignment^ `)`)?
    (`volatile` $is_volatile^)?
    `:` qualified(type($ptr)) `->` qualified(type($result)) attr-dict
  }];
}

def CIR_AtomicClearOp : CIR_Op<"atomic.clear"> {
  let summary = "Atomic clear";
  let description = [{
    C/C++ atomic clear operation. Implements the builtin function
    `__atomic_clear`.

    The operation takes as its only operand a pointer to an 8-bit signed
    integer. The operation atomically sets the integer to zero.

    Example:
    ```
      cir.atomic.clear seq_cst %ptr : !cir.ptr<!s8i>
    ```
  }];

  let arguments = (ins
    Arg<CIR_PtrToType<CIR_SInt8>, "", [MemRead, MemWrite]>:$ptr,
    Arg<CIR_MemOrderAttr, "memory order">:$mem_order,
    OptionalAttr<CIR_AlignmentAttr>:$alignment,
    UnitAttr:$is_volatile
  );

  let assemblyFormat = [{
    enum($mem_order) $ptr
    (`align` `(` $alignment^ `)`)?
    (`volatile` $is_volatile^)?
    `:` qualified(type($ptr)) attr-dict
  }];
}

def CIR_AtomicFenceOp : CIR_Op<"atomic.fence"> {
  let summary = "Atomic thread fence";
  let description = [{
    C/C++ Atomic thread fence synchronization primitive. Implements the builtin
    `__atomic_thread_fence` which enforces memory ordering constraints across
    threads within the specified synchronization scope.

    This handles all variations including:
      - `__atomic_thread_fence`
      - `__atomic_signal_fence`
      - `__c11_atomic_thread_fence`
      - `__c11_atomic_signal_fence`

    Example:
    ```
      cir.atomic.fence syncscope(system) seq_cst
      cir.atomic.fence syncscope(single_thread) seq_cst
    ```
  }];

  let arguments = (ins
    Arg<CIR_MemOrderAttr, "memory order">:$ordering,
    OptionalAttr<CIR_SyncScopeKindAttr>:$syncscope
  );

  let assemblyFormat = [{
    (`syncscope` `(` enum($syncscope)^ `)`)? enum($ordering) attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// BlockAddressOp
//===----------------------------------------------------------------------===//

def CIR_BlockAddressOp : CIR_Op<"block_address", [Pure]> {
  let summary = "Get the address of a cir.label within a function";
  let description = [{
    The `cir.blockaddress` operation takes a function name and a label and
    produces a pointer value that represents the address of that cir.label
    within the specified function.

    This operation models GCC's "labels as values" extension (`&&label`), which
    allows taking the address of a local label and using it as a computed
    jump target (e.g., with `goto *addr;`).

    Example:
    ```
    %1 = cir.alloca "ptr" align(8) init : !cir.ptr<!cir.ptr<!void>>
    %addr = cir.block_address <@c, "label1"> : !cir.ptr<!cir.void>
    cir.store align(8) %addr, %1 : !cir.ptr<!void>, !cir.ptr<!cir.ptr<!void>>
    cir.br ^bb1
   ^bb1:
    cir.label "label"
    ```
  }];

  let arguments = (ins CIR_BlockAddrInfoAttr:$block_addr_info);
  let results = (outs CIR_VoidPtrType:$addr);
  let assemblyFormat = [{
    $block_addr_info `:` qualified(type($addr)) attr-dict
  }];

  let customLLVMLoweringConstructorDecl =
    LoweringBuilders<(ins "LLVMBlockAddressInfo &":$blockInfoAddr)>;
}

//===----------------------------------------------------------------------===//
// CpuIdOp
//===----------------------------------------------------------------------===//

def CIR_CpuIdOp : CIR_Op<"cpuid"> {
  let summary = "Get information about the CPU";
  let description = [{
    The `cir.cpuid` operation retrieves different types of CPU information and
    stores it in an array of 4 integers.

    This operation takes 3 arguments: `cpu_info`, a pointer to an array of 4
    integers; `function_id`, an integer determining what type of information to
    be retrieved (for instance, basic information, processor information and
    features, or cache/TLB information); and `sub_function_id`, an integer that
    adds more detail about what information is requested.

    As a result, the array of 4 integers is filled with the requested
    information.

    Example:

    ```
    cir.cpuid %cpui_info, %function_id, %sub_function_id : (!cir.ptr<!s32i>,
        !s32i, !s32i)
    ```
  }];

  let arguments = (ins
    Arg<CIR_PtrToType<CIR_SInt32>, "array address", [MemWrite]>:$cpu_info,
    CIR_SInt32:$function_id,
    CIR_SInt32:$sub_function_id
  );

  let assemblyFormat = [{
    $cpu_info`,` $function_id`,` $sub_function_id `:`
        qualified(type($cpu_info)) `,`
        type($function_id) `,`
        type($sub_function_id) attr-dict
    }];
}

//===----------------------------------------------------------------------===//
// MemChrOp
//===----------------------------------------------------------------------===//

def CIR_MemChrOp : CIR_Op<"libc.memchr",
    [AllTypesMatch<["src", "result"]>]> {
  let summary = "libc's `memchr`";
  let description = [{
    Search for `pattern` in data range from `src` to `src` + `len`.
    `len` provides a bound to the search in `src`. `result` is a pointer to
    found `pattern` or a null pointer.

    `pattern` has the width of the target int and `len` has the width of
    the target size_t. The module records these widths as
    `cir.int_type_width` and `cir.size_type_width`, each a signless i32
    holding a fundamental integer width, and the verifier checks the
    operands against them. `src` must be a void pointer in the default
    address space and `result` has the same type as `src`.

    Examples:

    ```
    %p = cir.libc.memchr(%src, %pattern, %len) : !cir.ptr<!void>, !s32i, !u64i
    ```
  }];

  let arguments = (ins
    Arg<CIR_VoidPtrType, "", [MemRead]>:$src,
    CIR_AnyFundamentalSIntType:$pattern,
    CIR_AnyFundamentalUIntType:$len
  );

  let results = (outs CIR_VoidPtrType:$result);

  let assemblyFormat = [{
    `(` $src `,` $pattern `,` $len `)` attr-dict
    `:` qualified(type($src)) `,` qualified(type($pattern)) `,`
    qualified(type($len))
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// OffloadPrintfOp
//===----------------------------------------------------------------------===//

def CIR_OffloadPrintfOp : CIR_Op<"offload.printf"> {
  let summary = "Device-side printf";
  let description = [{
    Represents a call to `printf` in device code. The target is responsible for
    the appropriate lowering.

    `format` is the format string and `args` are the remaining arguments,
    after the language's default argument promotions. `result` is the value
    `printf` returns on the target, which follows the target's conventions
    rather than C's.

    Like the GPU dialect's `gpu.printf`, the op represents a device printf
    independently of the target, and each target expands it when lowering.
    Unlike `gpu.printf`, it must represent any call to C `printf`, so:

    - `format` is a value rather than an attribute, as the format string need
      not be a constant.
    - `args` may also be pointers, such as strings printed with `%s`,
      pointers to data members, and vectors.
    - The op returns the result of `printf`.
    - The op has no memory effect annotations, as printing may read memory
      through `format` and `args`.

    Example:

    ```
    %r = cir.offload.printf(%fmt, %v) : (!cir.ptr<!s8i>, !s32i) -> !s32i
    ```
  }];

  let arguments = (ins
    CIR_PtrToChar8Type:$format,
    Variadic<AnyTypeOf<[CIR_AnyIntType, CIR_AnyFloatType, CIR_AnyPtrType,
                        CIR_AnyDataMemberType, CIR_AnyVectorType]>>:$args
  );

  let results = (outs CIR_SInt32:$result);

  let assemblyFormat = [{
    `(` $format (`,` $args^)? `)` attr-dict `:` functional-type(operands, results)
  }];
}

//===----------------------------------------------------------------------===//
// OffloadLaunchOp
//===----------------------------------------------------------------------===//

def CIR_OffloadLaunchOp : CIR_Op<"offload.launch", [
  CallOpInterface,
  DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Host launch of a device kernel";
  let description = [{
    Launches a device kernel from host code in a linked offload container.
    `kernels` holds one reference per device module, all copies of the same
    kernel. The host stub that performs the launch at runtime is kept in the
    container's runtime module until cir-offload-lower.

    `grid` and `block` are the `dim3` values, `shared_mem` the dynamic shared
    memory size in bytes and `stream` the stream. `args` are passed to the
    kernel parameters.

    The op is a call to the first kernel in `kernels`, so interprocedural
    analyses see the launch arguments flow into the kernel parameters. The
    launch geometry is not a kernel argument.

    Example:

    ```mlir
    cir.offload.launch [@cir.device.0::@_Z1kPi]
        grid(%g : !rec_dim3) block(%b : !rec_dim3)
        shared_mem(%m : !u64i) stream(%s : !cir.ptr<!rec_cudaStream>)
        args(%p : !cir.ptr<!s32i>)
    ```
  }];

  let arguments = (ins
    SymbolRefArrayAttr:$kernels,
    CIR_AnyType:$grid,
    CIR_AnyType:$block,
    CIR_AnyIntType:$shared_mem,
    CIR_AnyPtrType:$stream,
    Variadic<CIR_AnyType>:$args
  );

  let assemblyFormat = [{
    $kernels
    `grid` `(` $grid `:` type($grid) `)`
    `block` `(` $block `:` type($block) `)`
    `shared_mem` `(` $shared_mem `:` type($shared_mem) `)`
    `stream` `(` $stream `:` qualified(type($stream)) `)`
    (`args` `(` $args^ `:` type($args) `)`)?
    attr-dict
  }];

  let extraClassDeclaration = [{
    mlir::OperandRange getArgOperands() { return getArgs(); }
    mlir::MutableOperandRange getArgOperandsMutable() {
      return getArgsMutable();
    }
    mlir::CallInterfaceCallable getCallableForCallee() {
      return mlir::cast<mlir::SymbolRefAttr>(getKernels()[0]);
    }
    void setCalleeFromCallable(mlir::CallInterfaceCallable callee);

    // A launch carries no argument or result attributes.
    mlir::ArrayAttr getArgAttrsAttr() { return {}; }
    mlir::ArrayAttr getResAttrsAttr() { return {}; }
    void setArgAttrsAttr(mlir::ArrayAttr) {}
    void setResAttrsAttr(mlir::ArrayAttr) {}
    mlir::Attribute removeArgAttrsAttr() { return {}; }
    mlir::Attribute removeResAttrsAttr() { return {}; }
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// OffloadAllocOp and OffloadFreeOp
//===----------------------------------------------------------------------===//

def CIR_OffloadAllocOp : CIR_Op<"offload.alloc", [MemoryEffects<[MemWrite]>]> {
  let summary = "Host allocation of device memory";
  let description = [{
    Allocates `size` bytes of device memory from host code, as `cudaMalloc`
    and `hipMalloc` do. `ptr` is the new allocation, distinct from every
    other allocation. `status` is the runtime error code.

    The op also writes runtime state, so it is never erased as dead.

    Example:

    ```mlir
    %p, %err = cir.offload.alloc %n : !u64i -> (!cir.ptr<!void>, !u32i)
    ```
  }];

  let arguments = (ins CIR_AnyIntType:$size);
  let results = (outs Res<CIR_PointerType, "", [MemAlloc<DefaultResource>]>:$ptr,
                      CIR_AnyIntType:$status);

  let assemblyFormat = [{
    $size `:` type($size) `->` `(` qualified(type($ptr)) `,` type($status) `)`
    attr-dict
  }];

  let hasLLVMLowering = false;
}

def CIR_OffloadFreeOp : CIR_Op<"offload.free"> {
  let summary = "Host release of device memory";
  let description = [{
    Releases device memory from host code, as `cudaFree` and `hipFree` do.
    `status` is the runtime error code.

    Example:

    ```mlir
    %err = cir.offload.free %p : !cir.ptr<!void> -> !u32i
    ```
  }];

  let arguments = (ins Arg<CIR_PointerType, "", [MemFree<DefaultResource>]>:$ptr);
  let results = (outs CIR_AnyIntType:$status);

  let assemblyFormat = [{
    $ptr `:` qualified(type($ptr)) `->` type($status) attr-dict
  }];

  let hasLLVMLowering = false;
}

//===----------------------------------------------------------------------===//
// LaunderOp
//===----------------------------------------------------------------------===//

def CIR_LaunderOp : CIR_Op<"launder", [SameOperandsAndResultType]> {
  let summary = "Launder operation";
  let description = [{
    This operation represents a call to 'launder' in C++,
    which acts as an optimization boundary that breaks type invariance.

  Example:
  ```
    %0 = cir.alloca "" align(8) : !cir.ptr<!cir.ptr<!rec_S>>
    %1 = cir.load align(8) %1 : !cir.ptr<!cir.ptr<!rec_S>>, !cir.ptr<!rec_S>
    %2 = cir.launder(%1) : !cir.ptr<!rec_S>
  ```
  }];

  let arguments = (ins CIR_PointerType:$arg);
  let results = (outs CIR_PointerType:$result);

  let assemblyFormat = [{
    $arg `:` qualified(type($result)) attr-dict
  }];

  let llvmOp = "LaunderInvariantGroupOp";
}

//===----------------------------------------------------------------------===//
// ClearPaddingOp
//===----------------------------------------------------------------------===//

def CIR_ClearPaddingOp : CIR_Op<"clear_padding", []> {
  let summary = "Clear Padding Operation";
  let description = [{
    This operation represents a `__builtin_clear_padding` call, which sets all
    padding bits in the pointee `arg` to zero. The `arg`'s alignment is also
    stored in this operation so we can properly emit the stores/loads later.

    Offsets into the variable are stored as an `OffsetPairAttr`.

    During LLVM-IR lowering, this is converted into `getelementptr` and `store`
    operations.

    Example:

    ```
    cir.clear_padding(align(1) %1,
                      [#cir.offset_pair<0, 2>, #cir.offset_pair<6, 8>])
                      : <rec_Type> -> ()
    ```
  }];

  let arguments = (ins
      Arg<CIR_PointerType, "", [MemWrite]> : $arg,
      CIR_AlignmentAttr:$alignment,
      CIR_TypedArrayAttrBase<CIR_OffsetPairAttr,
                             "array of padding locations">:$padding
      );

  let assemblyFormat = [{
    `(` `align` `(` $alignment `)` $arg `,`
        $padding `)` `:` type($arg) `->` `(` `)` attr-dict
  }];
}

include "clang/CIR/Dialect/IR/CIRStdOps.td"

#endif // CLANG_CIR_DIALECT_IR_CIROPS_TD
