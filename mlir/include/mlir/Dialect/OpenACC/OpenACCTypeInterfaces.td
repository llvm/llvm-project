//===-- OpenACCTypeInterfaces.td - OpenACC type interfaces ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef OPENACC_TYPE_INTERFACES
#define OPENACC_TYPE_INTERFACES

include "mlir/IR/OpBase.td"

def OpenACC_PointerLikeTypeInterface : TypeInterface<"PointerLikeType"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    This is a minimal interface to interact with acc dialect data clause
    operations to represent an OpenACC variable. The reason for its existence
    is to create a minimal contract between a source dialect and the acc
    dialect - and it works on the basis that this is a pointer that can
    be mapped to device memory. This exists for the following reasons:
    - Many dialects choose to represent their variables as pointers.
      Specifically locals are created with some form of `alloca` and globals
      are referred through by their address.
    - Eventually all such pointers end up as LLVM pointers along with LLVM
      types whose size is computable. This is the minimal information needed
      to map a variable.
    - The OpenACC spec describes reference counters in terms of memory
      addressability. In 2.6.7. It says: "A structured reference counter
      is incremented when entering each data or compute region that contain
      an explicit data clause or implicitly-determined data attributes for
      that section of memory". This implies addressability of memory.
    - Attach semantics (2.6.8 attachment counter) are specified using
      "address" terminology: "The attachment counter for a pointer is set to
      one whenever the pointer is attached to new target address, and
      incremented whenever an attach action for that pointer is performed for
      the same target address."
  }];

  // By convention, any of the pointer types associated with this interface
  // will need to provide getElementType.
  let methods = [
    InterfaceMethod<
      /*description=*/[{
        Returns the pointee type or null if the pointer has no pointee type
      }],
      /*retTy=*/"::mlir::Type",
      /*methodName=*/"getElementType"
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns the type category of the pointee. The `var` is provided because
        a dialect's type system may be incomplete. For example, consider a
        dialect which computes interior pointers - so a float array element
        may be represented as `ptr<f32>`. The type system says the pointee
        is `f32` but this is not a scalar from the point-of-view of OpenACC.
        It is an array element and thus the appropriate type category is
        "array" - therefore being able to look up how a variable is computed
        is important for a complete type determination.
        The `varType` is provided in cases where a dialect's type system
        erased the target type.
      }],
      /*retTy=*/"::mlir::acc::VariableTypeCategory",
      /*methodName=*/"getPointeeTypeCategory",
      /*args=*/(ins "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$varPtr,
                    "::mlir::Type":$varType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::acc::VariableTypeCategory::uncategorized;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates allocation operations for the pointer-like type. It will create
        an allocate operation that produces memory space for an instance of the
        current type.

        The `varName` parameter is optional and can be used to provide a name
        for the allocated variable. When provided, it must be used by the
        implementation; and if the implementing dialect does not have its own
        way to save it, the discardable `acc.var_name` attribute from the acc
        dialect will be used.

        If the current type is represented in a way that it does not capture
        the pointee type, `varType` must be passed in to provide the necessary
        type information.

        The `originalVar` parameter is optional but enables support for dynamic
        types (e.g., dynamic memrefs). When provided, implementations can extract
        runtime dimension information from the original variable to create
        allocations with matching dynamic sizes. When generating recipe bodies,
        `originalVar` should be the block argument representing the original
        variable in the recipe region.

        The `needsFree` output parameter indicates whether the allocated memory
        requires explicit deallocation. Implementations should set this to true
        for heap allocations that need a matching deallocation operation (e.g.,
        alloc) and false for stack-based allocations (e.g., alloca). During
        recipe generation, this determines whether a destroy region is created.

        Returns a Value representing the result of the allocation. If no value
        is returned, it means the allocation was not successfully generated.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"genAllocate",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::llvm::StringRef":$varName,
                    "::mlir::Type":$varType,
                    "::mlir::Value":$originalVar,
                    "bool &":$needsFree),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates deallocation operations for the pointer-like type.

        The `varToFree` parameter is required and must represent an instance
        that was previously allocated. When generating recipe bodies, this
        should be the block argument representing the private variable in the
        destroy region.

        The `allocRes` parameter is optional and provides the result of the
        corresponding allocation from the init region. This allows implementations
        to inspect the allocation operation to determine the appropriate
        deallocation strategy. This is necessary because in recipe generation,
        the allocation and deallocation occur in separate regions. Dialects that
        use only one allocation type or can determine deallocation from type
        information alone may ignore this parameter.

        The `varType` parameter must be provided if the current type does not
        capture the pointee type information. No deallocation is generated for
        stack-based allocations (e.g., alloca).

        Returns true if deallocation was successfully generated or determined to
        be unnecessary, false otherwise.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"genFree",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$varToFree,
                    "::mlir::Value":$allocRes,
                    "::mlir::Type":$varType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates copy operations for the pointer-like type. It copies the memory
        from the source to the destination. Typically used to initialize one
        variable of this type from another.

        The `destination` and `source` parameters represent the target and source
        instances respectively. If the current type is represented in a way that it
        does not capture the pointee type, `varType` must be passed in to provide
        the necessary type information.

        Returns true if copy was successfully generated, false otherwise.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"genCopy",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$destination,
                    "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$source,
                    "::mlir::Type":$varType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates a load operation from the pointer-like type. This dereferences
        the pointer and returns the loaded value.

        The `srcPtr` parameter is the pointer to load from. If the current type is
        represented in a way that it does not capture the pointee type, `valueType`
        must be passed in to provide the necessary type information.

        Returns the loaded value, or an empty Value if load generation failed.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"genLoad",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$srcPtr,
                    "::mlir::Type":$valueType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates a store operation to the pointer-like type. This stores a value
        to the memory location pointed to by the pointer.

        The `destPtr` parameter is the pointer to store to. The `valueToStore`
        parameter is the value to be stored. The type information is derived from
        the valueToStore parameter itself.

        Returns true if store was successfully generated, false otherwise.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"genStore",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::Value":$valueToStore,
                    "::mlir::TypedValue<::mlir::acc::PointerLikeType>":$destPtr),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates a cast from `value` to `resultType` when the implementing
        pointer-like type can emit a lowering for that conversion.

        This is intentionally a single operation (rather than separate
        "cast to" / "cast from" hooks): the source type is always
        `value.getType()` and the destination is always `resultType`.

        Call sites typically dispatch on the `PointerLikeType` that owns the
        conversion: use the source value's type when casting *from* a
        pointer-like representation.

        Returns the cast result on success, or an empty value if the cast is
        unsupported (callers may then try the other endpoint's interface or
        apply their own fallback).
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"genCast",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::Value":$value,
                    "::mlir::Type":$resultType),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Return this type as an equivalent MemRef type when convertible.
      }],
      /*retTy=*/"::mlir::MemRefType",
      /*methodName=*/"getAsMemRefType",
      /*args=*/(ins "::mlir::ModuleOp":$module),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if the pointer points to device data. `symbolTables`, when
        non-null, caches symbol lookups (e.g. of referenced globals) across
        repeated queries.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isDeviceAccessible",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::SymbolTableCollection *":$symbolTables),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if the pointer points to memory that is residing in the
        current device. This is a subset of `isDeviceAccessible`: memory that
        is accessible from the device but is physically shared with the host
        (and so may migrate on demand) is accessible but not in guaranteed to
        be in device memory, and therefore must still be mapped or attached
        rather than treated as already resident.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isInDeviceMemory",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::SymbolTableCollection *":$symbolTables),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::cast<::mlir::acc::PointerLikeType>($_type)
            .isDeviceAccessible(var, symbolTables);
      }]
    >,
  ];
}

def OpenACC_MappableTypeInterface : TypeInterface<"MappableType"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    This interface is a richer contract than being a pointer-like type
    and can be used in conjunction with it.
    It should be attached to types that a source dialect considers to
    be variables. And unlike pointer-like type, it can be attached to variables
    which the source dialect does not represent through the use of memory.
    The richer API allows for post-frontend type-based semantics to be
    applied such as generating recipes or extracting array bounds.
  }];

  let methods = [
    InterfaceMethod<
      /*description=*/[{
        Returns the pointer to the `var` if recoverable (such as in cases
        where the current operation is a load from a memory slot).
      }],
      /*retTy=*/"::mlir::TypedValue<::mlir::acc::PointerLikeType>",
      /*methodName=*/"getVarPtr",
      /*args=*/(ins "::mlir::Value":$var),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        if (auto ptr = mlir::dyn_cast<mlir::TypedValue<mlir::acc::PointerLikeType>>(
              var))
          return ptr;
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns the size in bytes when computable. If this is an array-like
        type, avoiding passing `accBounds` ensures a computation of the size
        of whole type.
      }],
      /*retTy=*/"::std::optional<::llvm::TypeSize>",
      /*methodName=*/"getSizeInBytes",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::ValueRange":$accBounds,
                    "const ::mlir::DataLayout &":$dataLayout),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        // Bounds operations are typically created for array types. In the
        // generic implementation, it is not straightforward to distinguish
        // between array types and ensure the size and offset take into account
        // just the slice requested. Thus return not-computable for now.
        if (!accBounds.empty())
          return {};
        return {dataLayout.getTypeSize($_type)};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns the offset in bytes when computable.
      }],
      /*retTy=*/"::std::optional<::int64_t>",
      /*methodName=*/"getOffsetInBytes",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::ValueRange":$accBounds,
                    "const ::mlir::DataLayout &":$dataLayout),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        // Bounds operations are typically created for array types. In the
        // generic implementation, it is not straightforward to distinguish
        // between array types and ensure the size and offset take into account
        // just the slice requested. Thus return not-computable for now.
        if (!accBounds.empty())
          return {};

        // If the type size is computable, it means it is trivial. Assume
        // offset of 0.
        if (::mlir::cast<::mlir::acc::MappableType>($_type).getSizeInBytes(
              var, accBounds, dataLayout).has_value()) {
          return {0};
        }

        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if the dimensions of this type are not known. This occurs
        when the MLIR type does not encode dimensional information and there is
        no associated descriptor or metadata in the current entity that would
        make this information extractable. For example, an opaque pointer type
        pointing to an array without dimension information would have unknown
        dimensions.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"hasUnknownDimensions"
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns explicit `acc.bounds` operations that envelop the whole
        data structure. These operations are inserted using the provided builder
        at the location set before calling this API.
      }],
      /*retTy=*/"::llvm::SmallVector<::mlir::Value>",
      /*methodName=*/"generateAccBounds",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::OpBuilder &":$builder),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns the OpenACC type category.
      }],
      /*retTy=*/"::mlir::acc::VariableTypeCategory",
      /*methodName=*/"getTypeCategory",
      /*args=*/(ins "::mlir::Value":$var),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::acc::VariableTypeCategory::uncategorized;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Produces a `VariableInfo` for a host variable. This enables passing
        language-specific metadata (that is not captured in the type system)
        to recipe code-generation helpers such as `generatePrivateInit`,
        `generateCopy`, and `generatePrivateDestroy`.

        The `var` is the host variable from which to extract information.
        Implementations may use `getDefiningOp()` on this value.

        The default implementation returns a null `VariableInfo`.
      }],
      /*retTy=*/"::mlir::acc::VariableInfoAttr",
      /*methodName=*/"genPrivateVariableInfo",
      /*args=*/(ins "::mlir::TypedValue<::mlir::acc::MappableType>":$var),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::acc::VariableInfoAttr();
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates the operations that would be normally placed in a recipe's
        init region. It inserts at the builder's current location.
        It can be used either to directly "inline" the init region
        or if the caller sets the insertion point to inside a recipe body,
        it fills it in. This does not generate the `acc.yield` that normally
        would terminate a recipe.

        The `extents` are optional and can be empty - it is only when a
        slice of the private variable needs allocation.
        The `initVal` can be empty - it is primarily needed for reductions
        to ensure the variable is also initialized with appropriate value.

        The `varInfo` carries language-specific metadata about the original
        host variable (produced by `genPrivateVariableInfo`). Implementations
        can `dyn_cast` to their language-specific subclass.

        The `needsDestroy` out-parameter is set by implementations to indicate
        that destruction code must be generated after the returned private
        variable usages, typically in the destroy region of recipe operations
        (for example, when heap allocations or temporaries requiring cleanup
        are created during initialization). `destroyValues` may be populated
        with additional values that must be preserved from initialization and
        passed to `generatePrivateDestroy`. This is useful when cleanup cannot
        be derived from the potentially mutable privatized value.

        Implementations that want certain ops to carry the correct variable name
        post materialization should attach `getVarNamePlaceholder()` as the
        `acc.var_name` attribute to those ops. `ACCRecipeMaterialization` will
        replace the placeholder with the actual variable name when inlining the
        recipe.

        If the return value is empty, it means that recipe body was not
        successfully generated.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"generatePrivateInit",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::MappableType>":$var,
                    "::llvm::StringRef":$varName,
                    "::mlir::ValueRange":$extents,
                    "::mlir::Value":$initVal,
                    "::mlir::acc::VariableInfoAttr":$varInfo,
                    "bool &":$needsDestroy,
                    "::llvm::SmallVectorImpl<::mlir::Value> &":$destroyValues),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return {};
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates copy operations from one mappable variable to another.
        Typically used to implement firstprivate initialization.

        The `varInfo` carries language-specific metadata about the original
        host variable (produced by `genPrivateVariableInfo`). Implementations
        can `dyn_cast` to their language-specific subclass.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"generateCopy",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::MappableType>":$from,
                    "::mlir::TypedValue<::mlir::acc::MappableType>":$to,
                    "::mlir::ValueRange":$bounds,
                    "::mlir::acc::VariableInfoAttr":$varInfo),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
      }],
      /*retTy=*/"bool",
      /*methodName=*/"generateCombiner",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::TypedValue<::mlir::acc::MappableType>":$dest,
                    "::mlir::TypedValue<::mlir::acc::MappableType>":$source,
                    "::mlir::ValueRange":$bounds,
                    "::mlir::acc::ReductionOperator":$op,
                    "::mlir::Attribute":$fastmathFlags),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Generates destruction operations for a privatized value previously
        produced by `generatePrivateInit`. This is typically inserted in a
        recipe's destroy region, after all uses of the privatized value.

        The `privatized` value is the primary SSA value yielded by the init
        region (and passed as the privatized argument to the destroy region).
        `destroyValues` contains any additional values yielded by init
        specifically for destruction.
        Implementations should free heap-allocated storage or perform any
        cleanup required for the given type. If no destruction is required,
        this function should be a no-op and return `true`.

        The `bounds` must be passed when only a section of the variable was
        privatized.

        The `varInfo` carries language-specific metadata about the original
        host variable (produced by `genPrivateVariableInfo`). Implementations
        can `dyn_cast` to their language-specific subclass.

        Returns true if destruction was successfully generated or deemed not
        necessary, false otherwise.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"generatePrivateDestroy",
      /*args=*/(ins "::mlir::OpBuilder &":$builder,
                    "::mlir::Location":$loc,
                    "::mlir::Value":$privatized,
                    "::mlir::ValueRange":$destroyValues,
                    "::mlir::ValueRange":$extents,
                    "::mlir::acc::VariableInfoAttr":$varInfo),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return true;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if the variable represents device data. `symbolTables`,
        when non-null, caches symbol lookups (e.g. of referenced globals)
        across repeated queries.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isDeviceAccessible",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::SymbolTableCollection *":$symbolTables),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return false;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if the pointer points to memory that is residing in the
        current device. This is a subset of `isDeviceAccessible`: memory that
        is accessible from the device but is physically shared with the host
        (and so may migrate on demand) is accessible but not in guaranteed to
        be in device memory, and therefore must still be mapped or attached
        rather than treated as already resident.
      }],
      /*retTy=*/"bool",
      /*methodName=*/"isInDeviceMemory",
      /*args=*/(ins "::mlir::Value":$var,
                    "::mlir::SymbolTableCollection *":$symbolTables),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::cast<::mlir::acc::MappableType>($_type)
            .isDeviceAccessible(var, symbolTables);
      }]
    >,
  ];
}

def OpenACC_ReducibleTypeInterface : TypeInterface<"ReducibleType"> {
  let cppNamespace = "::mlir::acc";

  let description = [{
    This interface should be attached to value types that can participate in
    OpenACC reductions. For PointerLikeType types, attach this interface to the
    pointee type rather than the pointer type itself.
  }];

  let methods = [
    InterfaceMethod<
      /*description=*/[{
        Returns the `arith::AtomicRMWKind` corresponding to the given OpenACC
        reduction operator for this type. Returns `std::nullopt` if the
        reduction operator is not valid for this type.

        For example:
        - Integer types typically map `AccAdd` to `arith::AtomicRMWKind::addi`
        - Float types typically map `AccAdd` to `arith::AtomicRMWKind::addf`
        - Boolean/logical types map `AccLand` to `arith::AtomicRMWKind::andi`
        - A float type would return `std::nullopt` for `AccLand`
      }],
      /*retTy=*/"::std::optional<::mlir::arith::AtomicRMWKind>",
      /*methodName=*/"getAtomicRMWKind",
      /*args=*/(ins "::mlir::acc::ReductionOperator":$redOp)
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns the OpenACC reduction operator that corresponds to the
        operation `op` when it combines values of this type, or
        `std::nullopt` if `op` is not a recognized reduction combiner for this
        type.

        This is useful for types whose combiners cannot be expressed with an
        `arith::AtomicRMWKind` (for example Fortran logical `.eqv.` and
        `.neqv.`). The default implementation returns `std::nullopt`.
      }],
      /*retTy=*/"::std::optional<::mlir::acc::ReductionOperator>",
      /*methodName=*/"getReductionOperator",
      /*args=*/(ins "::mlir::Operation *":$op),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::std::nullopt;
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Creates and returns the identity (neutral) value for a reduction with
        operator `redOp` on this type, or returns a null `Value` if the
        operator is not supported for this type.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"createIdentityValue",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::acc::ReductionOperator":$redOp),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::Value();
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Creates and returns the value obtained by combining `lhs` and `rhs`
        (both of this type) with the reduction operator `redOp`, or returns a
        null `Value` if the operator is not supported for this type.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"createReductionCombiner",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$lhs, "::mlir::Value":$rhs,
                    "::mlir::acc::ReductionOperator":$redOp),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::Value();
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Converts `val` of this type to a builtin integer or float value on
        which a reduction using `loweredKind` (for example, `gpu.all_reduce`)
        can be performed, applying any operator-specific pre-transformation.
        Sets `loweredKind` and returns the converted value, or returns a null
        `Value` if `redOp` is not supported for this type.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"convertToReductionType",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$val,
                    "::mlir::acc::ReductionOperator":$redOp,
                    "::mlir::arith::AtomicRMWKind &":$loweredKind),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::Value();
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Converts `val` produced by a reduction on the lowered type returned by
        `convertToReductionType` back to this type, applying any
        operator-specific post-transformation. Returns a null `Value` if
        `redOp` is not supported for this type.
      }],
      /*retTy=*/"::mlir::Value",
      /*methodName=*/"convertFromReductionType",
      /*args=*/(ins "::mlir::OpBuilder &":$builder, "::mlir::Location":$loc,
                    "::mlir::Value":$val,
                    "::mlir::acc::ReductionOperator":$redOp),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::Value();
      }]
    >,
    InterfaceMethod<
      /*description=*/[{
        Returns true if `redOp` is supported for reductions on this type
        (including operators that do not have a direct `arith::AtomicRMWKind`
        mapping, such as Fortran `.eqv.` and `.neqv.`).
      }],
      /*retTy=*/"bool",
      /*methodName=*/"supportsReductionOperator",
      /*args=*/(ins "::mlir::acc::ReductionOperator":$redOp),
      /*methodBody=*/"",
      /*defaultImplementation=*/[{
        return ::mlir::cast<::mlir::acc::ReducibleType>($_type)
            .getAtomicRMWKind(redOp)
            .has_value();
      }]
    >,
  ];
}

#endif // OPENACC_TYPE_INTERFACES
