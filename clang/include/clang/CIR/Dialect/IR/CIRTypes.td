//===- CIRTypes.td - CIR dialect types ---------------------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the CIR dialect types.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRTYPES_TD
#define CLANG_CIR_DIALECT_IR_CIRTYPES_TD

include "clang/CIR/Dialect/IR/CIRDialect.td"
include "clang/CIR/Dialect/IR/CIREnumAttr.td"
include "clang/CIR/Dialect/IR/CIRTypeConstraints.td"
include "clang/CIR/Interfaces/CIRTypeInterfaces.td"
include "mlir/Interfaces/DataLayoutInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

//===----------------------------------------------------------------------===//
// CIR Types
//===----------------------------------------------------------------------===//

class CIR_Type<string name, string typeMnemonic, list<Trait> traits = [],
               string baseCppClass = "::mlir::Type">
    : TypeDef<CIR_Dialect, name, traits, baseCppClass> {
  let cppIncludes = ["clang/CIR/Dialect/IR/CIRTypes.h"];
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// IntType
//===----------------------------------------------------------------------===//

def CIR_IntType : CIR_Type<"Int", "int", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
        ["areCompatible", "verifyEntries"]>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_IntTypeInterface>,
]> {
  let summary = "Integer type with arbitrary precision up to a fixed limit";
  let description = [{
    CIR type that represents integer types with arbitrary precision, including
    standard integral types such as `int` and `long`, extended integral types
    such as `__int128`, and arbitrary width types such as `_BitInt(n)`.

    Those integer types that are directly available in C/C++ standard are called
    fundamental integer types. Said types are: `signed char`, `short`, `int`,
    `long`, `long long`, and their unsigned variations.

    Examples: `!cir.int<s, 32>`, `!cir.int<u, 64>`, `!cir.int<s, 128, bitint>`
  }];
  let parameters = (ins "unsigned":$width, "bool":$is_signed,
                        DefaultValuedParameter<"bool", "false">:$is_bit_int);
  let builders = [
    TypeBuilder<(ins "unsigned":$width, "bool":$is_signed), [{
      return $_get($_ctxt, width, is_signed, /*is_bit_int=*/false);
    }]>,
  ];
  let hasCustomAssemblyFormat = 1;
  let extraClassDeclaration = [{
    /// Return true if this is a signed integer type.
    bool isSigned() const { return getIsSigned(); }
    /// Return true if this is an unsigned integer type.
    bool isUnsigned() const { return !getIsSigned(); }
    /// Return true if this is a _BitInt type.
    bool isBitInt() const { return getIsBitInt(); }
    /// Return type alias.
    std::string getAlias() const {
      std::string alias =
          (isSigned() ? 's' : 'u') + std::to_string(getWidth()) + 'i';
      if (isBitInt())
        alias += "_bitint";
      return alias;
    }
    /// Return true if this is a fundamental integer type (i.e. signed or
    /// unsigned integer types whose bit width is 8, 16, 32, or 64).
    /// _BitInt types are never fundamental even if their width matches.
    bool isFundamental() const {
      return isFundamentalIntType(*this);
    }
    bool isSignedFundamental() const {
      return isFundamentalSIntType(*this);
    }
    bool isUnsignedFundamental() const {
      return isFundamentalUIntType(*this);
    }

    /// Key of the data-layout entry that carries
    /// TargetInfo::getBitIntMaxAlign(), in bits. The width is not a layout
    /// input. Every _BitInt reads this one entry.
    static IntType getBitIntMaxAlignKey(mlir::MLIRContext *ctx) {
      return get(ctx, /*width=*/1, /*isSigned=*/false, /*isBitInt=*/true);
    }

    /// The _BitInt alignment cap, in bits, held by the #cir.bitint_spec entry
    /// in \p params, or the default cap when there is no entry.
    static uint64_t
    getBitIntMaxAlignBits(mlir::DataLayoutEntryListRef params);

    /// The alignment, in bytes, that C requires of this _BitInt when the
    /// target caps _BitInt alignment at \p maxAlignBits bits.
    uint64_t getBitIntAlignRequirement(uint64_t maxAlignBits) const;

    /// Returns a minimum bitwidth of cir::IntType
    static unsigned minBitwidth() { return 1; }
    /// Returns a maximum bitwidth of cir::IntType.
    /// Matches llvm::IntegerType::MAX_INT_BITS (1 << 23).
    static unsigned maxBitwidth() { return (1 << 23); }

    /// The bit-width of this integer type when stored via LLVM-IR. This
    /// is just sizeof(ty)*CHAR_BIT for all but _BitInt, which is represented as
    /// widened for layout.
    unsigned getStorageTypeWidth(const mlir::DataLayout &dataLayout) const;

    /// Like getStorageTypeWidth, this gets the alignment of the type when
    /// lowered to LLVM-IR for the purposes of ensuring we get layout correct
    /// for record types (particularly around _BitInt, which has a different
    /// alignment in LLVM-IR vs the FE).
    uint64_t getStorageTypeAlignment(const mlir::DataLayout &dataLayout) const;
  }];
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// FloatType
//===----------------------------------------------------------------------===//

class CIR_FloatType<string name, string mnemonic> : CIR_Type<name, mnemonic, [
  DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
  DeclareTypeInterfaceMethods<CIR_FPTypeInterface>,
  DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]>;

def CIR_Single : CIR_FloatType<"Single", "float"> {
  let summary = "CIR single-precision 32-bit float type";
  let description = [{
    A 32-bit floating-point type whose format is IEEE-754 `binary32`.  It
    represents the types `float`, `_Float32`, and `std::float32_t` in C and C++.
  }];
}

def CIR_Double : CIR_FloatType<"Double", "double"> {
  let summary = "CIR double-precision 64-bit float type";
  let description = [{
    A 64-bit floating-point type whose format is IEEE-754 `binary64`. It
    represents the types `double', '_Float64`, `std::float64_t`, and `_Float32x`
    in C and C++.  This is the underlying type for `long double` on some
    platforms, including Windows.
  }];
}

def CIR_FP16 : CIR_FloatType<"FP16", "f16"> {
  let summary = "CIR half-precision 16-bit float type";
  let description = [{
    A 16-bit floating-point type whose format is IEEE-754 `binary16`. It
    represents the types '_Float16` and `std::float16_t` in C and C++.
  }];
}

def CIR_BFloat16 : CIR_FloatType<"BF16", "bf16"> {
  let summary = "CIR bfloat16 16-bit float type";
  let description = [{
    A 16-bit floating-point type in the bfloat16 format, which is the same as
    IEEE `binary32` except that the lower 16 bits of the mantissa are missing.
    It represents the type `std::bfloat16_t` in C++, also spelled `__bf16` in
    some implementations.
  }];
}

def CIR_FP80 : CIR_FloatType<"FP80", "f80"> {
  let summary = "CIR x87 80-bit float type";
  let description = [{
    An 80-bit floating-point type in the x87 extended precision format.  The
    size and alignment of the type are both 128 bits, even though only 80 of
    those bits are used.  This is the underlying type for `long double` on Linux
    x86 platforms, and it is available as an extension in some implementations.
  }];
}

def CIR_FP128 : CIR_FloatType<"FP128", "f128"> {
  let summary = "CIR quad-precision 128-bit float type";
  let description = [{
    A 128-bit floating-point type whose format is IEEE-754 `binary128`. It
    represents the types `_Float128` and `std::float128_t` in C and C++, and the
    extension `__float128` in some implementations.  This is the underlying type
    for `long double` on some platforms including Linux Arm.
  }];
}

def CIR_LongDouble : CIR_FloatType<"LongDouble", "long_double"> {
  let summary = "CIR float type for `long double`";
  let description = [{
    A floating-point type that represents the `long double` type in C and C++.

    The underlying floating-point format of a `long double` value depends on the
    target platform and the implementation. The `underlying` parameter specifies
    the CIR floating-point type that corresponds to this format. Underlying
    types of IEEE 64-bit, IEEE 128-bit, x87 80-bit, and IBM's double-double
    format are all in use.
  }];

  let parameters = (ins AnyTypeOf<[CIR_Double, CIR_FP80, CIR_FP128],
    "expects !cir.double, !cir.fp80 or !cir.fp128">:$underlying);

  let assemblyFormat = [{
    `<` $underlying `>`
  }];
}

//===----------------------------------------------------------------------===//
// OpaqueFloatType
//===----------------------------------------------------------------------===//

// A floating-point type with a fixed width and no fixed format. The format of
// a value is determined at run time, so these types have no float semantics
// and do not implement CIR_FPTypeInterface.
class CIR_OpaqueFloatType<string name, string mnemonic, int width>
    : CIR_Type<name, mnemonic, [
  DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
  DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let extraClassDeclaration = [{
    /// Returns the bit width of this type.
    unsigned getWidth() const { return }] # !cast<string>(width) # [{; }
  }];
}

def CIR_MFloat8 : CIR_OpaqueFloatType<"MFloat8", "mfp8", 8> {
  let summary = "CIR AArch64 modal 8-bit float type";
  let description = [{
    An 8-bit floating-point type whose format is selected at run time by the
    AArch64 FPMR register, and is either E5M2 or E4M3. It represents the type
    `__mfp8` (`mfloat8_t`) in C and C++.
  }];
}

//===----------------------------------------------------------------------===//
// ComplexType
//===----------------------------------------------------------------------===//

def CIR_ComplexType : CIR_Type<"Complex", "complex", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR complex type";
  let description = [{
    CIR type that represents a C complex number. `cir.complex` models the C type
    `T _Complex`.

    `cir.complex` type is not directly mapped to `std::complex`.

    The type models complex values, per C99 6.2.5p11. It supports the C99
    complex float types as well as the GCC integer complex extensions.

    The parameter `elementType` gives the type of the real and imaginary part of
    the complex number. `elementType` must be either a CIR integer type or a CIR
    floating-point type.

    ```
    !cir.complex<!s32i>
    !cir.complex<!cir.float>
    ```
  }];

  let parameters = (ins CIR_AnyIntOrFloatType:$elementType);

  let builders = [
    TypeBuilderWithInferredContext<(ins "mlir::Type":$elementType), [{
      return $_get(elementType.getContext(), elementType);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $elementType `>`
  }];

  let extraClassDeclaration = [{
    bool isFloatingPointComplex() const {
      return isAnyFloatingPointType(getElementType());
    }

    bool isIntegerComplex() const {
      return mlir::isa<cir::IntType>(getElementType());
    }
  }];
}

//===----------------------------------------------------------------------===//
// PointerType
//===----------------------------------------------------------------------===//

def CIR_PointerType : CIR_Type<"Pointer", "ptr", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
        ["getPreferredAlignment", "getIndexBitwidth", "areCompatible",
         "verifyEntries"]>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR pointer type";
  let description = [{
    The `!cir.ptr` type is a typed pointer type. It is used to represent
    pointers to objects in C/C++. The type of the pointed-to object is given by
    the `pointee` parameter. The `addrSpace` parameter is an optional address
    space attribute that specifies the address space of the pointer. If not
    specified, the pointer is assumed to be in the default address space.

    The `!cir.ptr` type can point to any CIR type, including fundamental types,
    records, arrays, vectors, functions, and other pointers. It can also point
    to incomplete types, such as incomplete records.

    Examples:

    ```
    !cir.ptr<!cir.int<u, 8>>
    !cir.ptr<!cir.float>
    !cir.ptr<!cir.record<struct "MyStruct">>
    !cir.ptr<!cir.int<u, 8>, target_address_space(1)>
    !cir.ptr<!cir.record<struct "MyStruct">, target_address_space(5)>
    ```
  }];

  let parameters = (ins
    CIR_DialectType:$pointee,
    OptionalParameter<
        "mlir::ptr::MemorySpaceAttrInterface">:$addrSpace
  );

  let skipDefaultBuilders = 1;
  let builders = [
    TypeBuilderWithInferredContext<(ins
      "mlir::Type":$pointee,
       CArg<"mlir::ptr::MemorySpaceAttrInterface", "{}">:$addrSpace), [{
        // Drop default address space and replace with empty attribute.
        addrSpace = cir::normalizeDefaultAddressSpace(addrSpace);
        return $_get(pointee.getContext(), pointee, addrSpace);
    }]>,
    TypeBuilder<(ins
      "mlir::Type":$pointee,
      CArg<"mlir::ptr::MemorySpaceAttrInterface", "{}">:$addrSpace), [{
        // Drop default address space and replace with empty attribute.
        addrSpace = cir::normalizeDefaultAddressSpace(addrSpace);
        return $_get($_ctxt, pointee, addrSpace);
    }]>
  ];

  let assemblyFormat = [{
    `<`
      $pointee
      ( `,` ` ` custom<MemorySpace>($addrSpace)^ )?
    `>`
  }];

  let extraClassDeclaration = [{
    template <typename ...Types>
    bool isPtrTo() const {
      return mlir::isa< Types... >(getPointee());
    }

    bool isVoidPtr() const {
      return isPtrTo<cir::VoidType>();
    }

    template <typename ...Types>
    bool isPtrToPtrTo() const {
      if (auto ptrType = mlir::dyn_cast<cir::PointerType>(getPointee()))
        return ptrType.isPtrTo<Types...>();
      return false;
    }

    bool isPtrTo(mlir::Type type) const {
      return getPointee() == type;
    }

    bool isPtrToPtrTo(mlir::Type type) const {
      if (auto ptrType = mlir::dyn_cast<cir::PointerType>(getPointee()))
        return ptrType.isPtrTo(type);
      return false;
    }
  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// CIR_DataMemberType
//===----------------------------------------------------------------------===//

def CIR_DataMemberType : CIR_Type<"DataMember", "data_member", [
  DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
  DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR type that represents a pointer-to-data-member in C++";
  let description = [{
    `cir.data_member` models a pointer-to-data-member in C++. Values of this
    type are essentially offsets of the pointed-to member within one of its
    containing record.
  }];

  let parameters = (ins CIR_DialectType:$member_ty,
                        "cir::RecordType":$class_ty);

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "mlir::Type":$member_ty, "cir::RecordType":$class_ty
    ), [{
      return $_get(member_ty.getContext(), member_ty, class_ty);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $member_ty `in` $class_ty `>`
  }];
}

//===----------------------------------------------------------------------===//
// CIR_VPtrType
//===----------------------------------------------------------------------===//

def CIR_VPtrType : CIR_Type<"VPtr", "vptr", [
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>,
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>
]> {
  let summary = "CIR type that is used for the vptr member of C++ objects";
  let description = [{
    `cir.vptr` is a special type used as the type for the vptr member of a C++
    object. This avoids using arbitrary pointer types to declare vptr values
    and allows stronger type-based checking for operations that use or provide
    access to the vptr.

    This type will be the element type of the 'vptr' member of structures that
    require a vtable pointer. The `cir.vtable.address_point` operation returns
    this type. The `cir.vtable.get_vptr` operations returns a pointer to this
    type. This pointer may be passed to the `cir.vtable.get_virtual_fn`
    operation to get a virtual function pointer.

    The pointer may also be cast to other pointer types in order to perform
    pointer arithmetic based on information encoded in the AST layout to get
    the offset from a pointer to a dynamic object to the base object pointer,
    the base object offset value from the vtable, or the type information
    entry for an object.
    TODO: We should have special operations to do that too.
  }];
}

//===----------------------------------------------------------------------===//
// CIR_VTableEntryType
//===----------------------------------------------------------------------===//

def CIR_VTableEntryType : CIR_Type<"VTableEntry", "vtable_entry", [
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>,
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
        ["areCompatible", "verifyEntries"]>
]> {
  let summary = "CIR type of one entry of a vtable";
  let description = [{
    `!cir.vtable_entry` is the element type of the arrays that make up a
    vtable. An entry is a function pointer, a pointer to the RTTI, or an offset.
    How it is represented depends on the layout of the vtables of the module. In
    the `standard` layout an entry is a pointer. In the `relative` layout it is
    a 32-bit offset from the address point of the vtable.

    The module records the layout in its data layout, with an entry keyed on
    this type whose value is a `#cir.vtable_kind`, and the size of the type
    comes from it. A module without the entry has `standard` vtables.

    ```mlir
    #dlti.dl_spec<!cir.vtable_entry = #cir.vtable_kind<relative>>
    ```

    The entries of a vtable are initialized with `#cir.vtable_offset` and
    `#cir.global_view` attributes of this type.

    Example:

    ```
    !rec_anon_struct = !cir.struct<{data !cir.array<!cir.vtable_entry x 4>}>
    ```
  }];

  let extraClassDeclaration = [{
    /// Whether \p entries, the data layout entries for this type, say that the
    /// vtables have the relative layout.
    static bool usesRelativeLayout(mlir::DataLayoutEntryListRef entries);
  }];
}

//===----------------------------------------------------------------------===//
// CUDADeviceSurfaceType
//===----------------------------------------------------------------------===//

def CIR_CUDADeviceSurfaceType :
    CIR_Type<"CUDADeviceSurface", "cuda_surface"> {
  let summary = "CUDA device surface reference type";
  let description = [{
    `!cir.cuda_surface` represents a CUDA built-in surface reference in CIR.
    The type preserves surface semantics at the CIR level and lowers to the NVPTX
    device-side handle representation (`i64`) during lowering to LLVM IR.
  }];
}

//===----------------------------------------------------------------------===//
// CUDADeviceTextureType
//===----------------------------------------------------------------------===//

def CIR_CUDADeviceTextureType :
    CIR_Type<"CUDADeviceTexture", "cuda_texture"> {
  let summary = "CUDA device texture reference type";
  let description = [{
    `!cir.cuda_texture` represents a CUDA built-in texture reference in CIR.
    The type preserves texture semantics at the CIR level and is lowered to
    the target device representation during lowering to LLVM IR.
  }];
}

//===----------------------------------------------------------------------===//
// BoolType
//===----------------------------------------------------------------------===//

def CIR_BoolType : CIR_Type<"Bool", "bool", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR bool type";
  let description = [{
    `!cir.bool` represents C++ bool type.
  }];
}

//===----------------------------------------------------------------------===//
// ArrayType
//===----------------------------------------------------------------------===//

def CIR_ArrayType : CIR_Type<"Array", "array", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface, ["isSized"]>,
]> {
  let summary = "CIR array type";
  let description = [{
    `!cir.array` represents C/C++ constant arrays.

    The element type cannot be a scalable vector, `!cir.sve_count`, or
    `!cir.sve_tuple`, whose sizes are not known at compile time. Fixed-length
    SVE vectors are allowed.
  }];

  let parameters = (ins CIR_ArrayElementType:$elementType, "uint64_t":$size);

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "mlir::Type":$elementType, "uint64_t":$size
    ), [{
        return $_get(elementType.getContext(), elementType, size);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $elementType `x` $size `>`
  }];

  let extraClassDefinition = [{
    bool $cppClass::isSized() const {
      return ::cir::isSized(getElementType());
    }
  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// VectorType
//===----------------------------------------------------------------------===//

// This corresponds to the llvm::abi::VectorKind enum.
def CIR_VectorAbiKind : CIR_I32Enum<"VectorAbiKind", "vector ABI kind", [
    I32EnumCase<"Generic", 0, "generic">,
    I32EnumCase<"SVEData", 1, "sve_data">,
    I32EnumCase<"SVEPredicate", 2, "sve_predicate">
]>;

def CIR_VectorType : CIR_Type<"Vector", "vector", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface,
        ["areCompatible", "verifyEntries"]>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface, ["isSized"]>,
]> {
  let summary = "CIR vector type";
  let description = [{
    The `!cir.vector` type represents a one-dimensional vector.
    It takes three parameters: the element type, an element count, which
    records both the known minimum number of elements and whether the vector is
    scalable, and a vector kind.

    Syntax:

    ```
    vector-type ::= !cir.vector<size x element-type (`,` kind)?>
    size ::= (decimal-literal | `[` decimal-literal `]`)
    element-type ::= float-type | opaque-float-type | integer-type | bool-type
    kind ::= `sve_data` | `sve_predicate`
    ```

    The `element-type` must be a scalar CIR type. Zero-sized vectors are not
    allowed. The `size` must be a positive integer.

    Examples:

    ```
    !cir.vector<4 x !cir.int<u, 8>>
    !cir.vector<2 x !cir.float>
    ```

    A fixed-length vector of `!cir.bool` is packed one bit per element, and its
    size is rounded up to a power of two of at least one byte, so
    `!cir.vector<4 x !cir.bool>` occupies one byte and
    `!cir.vector<17 x !cir.bool>` occupies four.

    A vector's ABI alignment is its size in bytes, rounded up to a power of
    two. Its language alignment is the same, capped at `max_align` bits when
    the module carries a `#cir.vector_spec` entry.

    Scalable vectors are indicated by enclosing size in square brackets.

    The kind is omitted from the syntax for a generic vector, which is any
    vector the target does not give a vector kind of its own. The SVE kinds
    mark the AArch64 SVE types, both the sizeless ones and those given a fixed
    length by `arm_sve_vector_bits`:

    - An `sve_data` vector has 8-, 16-, 32-, or 64-bit integer elements or
      `!cir.mfp8`, `!cir.f16`, `!cir.bf16`, `!cir.float`, or `!cir.double`
      elements. A scalable `sve_data` vector has a power-of-two number of
      elements in at most 128 bits per vscale, and a scalable `!cir.mfp8`
      vector has exactly `[16]` elements. A fixed-length `sve_data` vector
      has a power-of-two size from 128 to 2048 bits.
    - A scalable `sve_predicate` vector has `!cir.int<u, 1>` elements, one per
      element of a 128-bit data vector, so it has `[1]`, `[2]`, `[4]`, `[8]`,
      or `[16]` elements. A fixed-length `sve_predicate` vector holds the
      predicate one bit per byte of a fixed-length data vector in 2, 4, 8, 16,
      or 32 `!cir.int<u, 8>` elements.

    A scalable vector must have a kind other than generic. The size of a
    scalable vector is unknown at compile time, so it cannot be an array element
    or a record member. The language alignment of an `sve_data` vector is
    16 bytes and that of an `sve_predicate` vector is 2 bytes, whatever their
    size.

    Examples:
    ```
    !cir.vector<[4] x !cir.int<s, 32>, sve_data>
    !cir.vector<[16] x !cir.int<u, 1>, sve_predicate>
    !cir.vector<16 x !cir.int<s, 32>, sve_data>
    !cir.vector<8 x !cir.int<u, 8>, sve_predicate>
    ```
  }];

  let parameters = (ins
    CIR_VectorElementType:$element_type,
    "llvm::ElementCount":$size,
    DefaultValuedParameter<"cir::VectorAbiKind",
                           "cir::VectorAbiKind::Generic">:$kind
  );

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "mlir::Type":$element_type, "llvm::ElementCount":$size,
      CArg<"cir::VectorAbiKind", "cir::VectorAbiKind::Generic">:$kind
    ), [{
        return $_get(element_type.getContext(), element_type, size, kind);
    }]>,
  ];

  let extraClassDeclaration = [{
    /// Return the size of a fixed-width vector.
    uint64_t getFixedSize() const { return getSize().getFixedValue(); }

    /// Return whether this vector is scalable.
    bool isScalable() const { return getSize().isScalable(); }

    /// Return whether this vector is an AArch64 SVE data or predicate vector.
    bool isSVE() const {
      return getKind() == VectorAbiKind::SVEData ||
             getKind() == VectorAbiKind::SVEPredicate;
    }

    /// Return a fixed-width vector with the given element type, size, and
    /// kind.
    static VectorType getFixed(mlir::Type elementType, uint64_t size,
                               VectorAbiKind kind = VectorAbiKind::Generic) {
      return get(elementType, llvm::ElementCount::getFixed(size), kind);
    }

    /// Return a scalable vector with the given element type, minimum size,
    /// and kind.
    static VectorType getScalable(mlir::Type elementType, uint64_t size,
                                  VectorAbiKind kind) {
      return get(elementType, llvm::ElementCount::getScalable(size), kind);
    }

    /// The width of the integer a vector of `!cir.bool` is stored as: one bit
    /// per element, at least a byte.
    uint64_t getBoolStorageWidth() const;

    /// Key of the data-layout entry that carries
    /// TargetInfo::getMaxVectorAlign(), in bits. The element type and the
    /// element count are not layout inputs. Every vector reads this one
    /// entry.
    static VectorType getMaxAlignKey(mlir::MLIRContext *ctx) {
      return getFixed(IntType::get(ctx, /*width=*/8, /*isSigned=*/false),
                      /*size=*/1);
    }

    /// The vector alignment cap, in bits, held by the #cir.vector_spec entry
    /// in \p params, or 0 when there is no entry and the target sets no cap.
    static uint64_t getMaxAlignBits(mlir::DataLayoutEntryListRef params);
  }];

  let extraClassDefinition = [{
    bool $cppClass::isSized() const {
      return ::cir::isSized(getElementType());
    }
  }];

  let genVerifyDecl = 1;
  let skipDefaultBuilders = 1;
  let hasCustomAssemblyFormat = 1;
}

//===----------------------------------------------------------------------===//
// SveCountType
//===----------------------------------------------------------------------===//

def CIR_SveCountType : CIR_Type<"SveCount", "sve_count", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "AArch64 SVE predicate-as-counter type";
  let description = [{
    `!cir.sve_count` represents the AArch64 `__SVCount_t` (`svcount_t`) type.
    Such a value contains information about the number of active lanes, the
    element width and a bit that indicates whether the generated mask should be
    inverted. It lowers to the LLVM type `target("aarch64.svcount")`.
  }];
}

//===----------------------------------------------------------------------===//
// SveTupleType
//===----------------------------------------------------------------------===//

def CIR_SveTupleType : CIR_Type<"SveTuple", "sve_tuple", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "AArch64 SVE tuple type";
  let description = [{
    `!cir.sve_tuple` represents an AArch64 SVE tuple type, such as
    `svint32x2_t` or `svboolx4_t`. A tuple holds values of one scalable SVE
    data or predicate vector type:

    - A data tuple holds 2, 3, or 4 `sve_data` vectors of 128 bits per
      vscale, such as `[4] x !cir.int<s, 32>` or `[16] x !cir.mfp8`.
    - A predicate tuple holds 2 or 4 `[16] x !cir.int<u, 1>` `sve_predicate`
      vectors.

    A tuple's size is the number of vectors times the size of the vector, and
    its alignment is the alignment of the vector. Like a scalable vector, a
    tuple cannot be an array element or a record member.

    A tuple lowers to an LLVM literal struct with one member per vector.

    Examples:

    ```
    !cir.sve_tuple<!cir.vector<[4] x !cir.int<s, 32>, sve_data> x 2>
    !cir.sve_tuple<!cir.vector<[16] x !cir.int<u, 1>, sve_predicate> x 4>
    ```
  }];

  let parameters = (ins "cir::VectorType":$vectorType, "unsigned":$numVectors);

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "cir::VectorType":$vectorType, "unsigned":$numVectors
    ), [{
        return $_get(vectorType.getContext(), vectorType, numVectors);
    }]>,
  ];

  let assemblyFormat = [{
    `<` qualified($vectorType) `x` $numVectors `>`
  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// MatrixType
//===----------------------------------------------------------------------===//

def CIR_MatrixType : CIR_Type<"Matrix", "matrix", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>,
]> {
  let summary = "CIR matrix type";
  let description = [{
    The `!cir.matrix` type represents a fixed-size 2-dimensional matrix.
    It takes three parameters: the element type, the number of rows,
    and columns.

    Syntax:

    ```
    matrix-type ::= !cir.matrix<row x colum x element-type>
    size ::= (decimal-literal | `[` decimal-literal `]`)
    element-type ::= float-type | integer-type | bool-type
    ```

    The `element-type` must be a scalar CIR type. Zero-sized matrices are not
    allowed. The `row` and `column` count must be a positive integer.

    Examples:

    ```
    !cir.matrix<3 x 3 x !cir.int<u, 8>>
    !cir.matrix<2 x 4 x !cir.float>
    ```
  }];

  let parameters = (ins
    CIR_MatrixElementType:$element_type,
    "uint64_t":$num_rows,
    "uint64_t":$num_columns
  );

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "mlir::Type":$element_type, "uint64_t":$num_rows, "uint64_t":$num_columns
    ), [{
        return $_get(element_type.getContext(), element_type, num_rows, num_columns);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $num_rows `x` $num_columns `x` $element_type `>`
  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// FuncType
//===----------------------------------------------------------------------===//

def CIR_FuncType : CIR_Type<"Func", "func"> {
  let summary = "CIR function type";
  let description = [{
    The `!cir.func` is a function type. It consists of an optional return type,
    a list of parameter types and can optionally be variadic.

    Example:

    ```
    !cir.func<()>
    !cir.func<() -> bool>
    !cir.func<(!s8i, !s8i)>
    !cir.func<(!s8i, !s8i) -> !s32i>
    !cir.func<(!s32i, ...) -> !s32i>
    ```
  }];

  let parameters = (ins ArrayRefParameter<"mlir::Type">:$inputs,
                        OptionalParameter<"mlir::Type">:$optionalReturnType,
                        "bool":$varArg);
  // Use a custom parser to handle argument types with variadic elipsis.
  let assemblyFormat = [{
    `<` custom<FuncTypeParams>($inputs, $varArg)  (`->` $optionalReturnType^)? `>`
  }];

  let builders = [
    // Create a FuncType, converting the return type from C-style to
    // MLIR-style.  If the given return type is `cir::VoidType`, ignore it
    // and create the FuncType with no return type, which is how MLIR
    // represents function types.
    TypeBuilderWithInferredContext<(ins
      "llvm::ArrayRef<mlir::Type>":$inputs, "mlir::Type":$returnType,
      CArg<"bool", "false">:$isVarArg), [{
        return $_get(returnType.getContext(), inputs,
                     mlir::isa<cir::VoidType>(returnType) ? nullptr : returnType,
                     isVarArg);
    }]>
  ];

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    /// Returns whether the function is variadic.
    bool isVarArg() const { return getVarArg(); }

    /// Returns the `i`th input operand type. Asserts if out of bounds.
    mlir::Type getInput(unsigned i) const { return getInputs()[i]; }

    /// Returns the number of arguments to the function.
    unsigned getNumInputs() const { return getInputs().size(); }

    /// Get the C-style return type of the function, which is !cir.void if the
    /// function returns nothing and the actual return type otherwise.
    mlir::Type getReturnType() const;

    /// Get the MLIR-style return type of the function, which is an empty
    /// ArrayRef if the function returns nothing and a single-element ArrayRef
    /// with the actual return type otherwise.
    llvm::ArrayRef<mlir::Type> getReturnTypes() const;

    /// Does the function type return nothing?
    bool hasVoidReturn() const;

    /// Returns a clone of this function type with the given argument
    /// and result types.
    FuncType clone(mlir::TypeRange inputs, mlir::TypeRange results) const;
  }];
}

//===----------------------------------------------------------------------===//
// MethodType
//===----------------------------------------------------------------------===//

def CIR_MethodType : CIR_Type<"Method", "method", [
  DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
  DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR type that represents C++ pointer-to-member-function type";
  let description = [{
    `cir.method` models the pointer-to-member-function type in C++. The layout
    of this type is ABI-dependent.
  }];

  let parameters = (ins "cir::FuncType":$member_func_ty,
                        "cir::RecordType":$class_ty);

  let builders = [
    TypeBuilderWithInferredContext<(ins
      "cir::FuncType":$member_func_ty, "cir::RecordType":$class_ty
    ), [{
      return $_get(member_func_ty.getContext(), member_func_ty, class_ty);
    }]>,
  ];

  let assemblyFormat = [{
    `<` qualified($member_func_ty) `in` $class_ty `>`
  }];
}

//===----------------------------------------------------------------------===//
// Void type
//===----------------------------------------------------------------------===//

def CIR_VoidType : CIR_Type<"Void", "void"> {
  let summary = "CIR void type";
  let description = [{
    The `!cir.void` type represents the C and C++ `void` type.
  }];
  let extraClassDeclaration = [{
    std::string getAlias() const { return "void"; };
  }];
}

//===----------------------------------------------------------------------===//
// BitFieldType
//
// The member type of a bit-field access unit.
//===----------------------------------------------------------------------===//

def CIR_BitFieldType : CIR_Type<"BitField", "bitfield", [
    DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
    DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>
]> {
  let summary = "CIR bit-field access unit member type";
  let description = [{
    A run of bit-fields shares one access unit. A record has one member per
    access unit, and that member has this type. The `storage_type` is the unit
    the record stores, and `fields` says which bit-fields the source packed into
    it, in declaration order.

    The unit answers where the bits live, and `fields` answers how the fields
    were declared in the user's source code. The storage type can be narrower
    than the declared type of a bit-field within it, and the fields in it need
    not agree on a declared type.

    A zero-width bit-field belongs to no unit.  It is spelled as a member with
    no `storage_type` and a single zero-width field, which occupies no bytes of
    the record and becomes no field of the lowered LLVM struct.  Every other
    member of this type owns the bytes of its unit.

    Examples:

    ```
        // struct S { int a : 4; int b : 27; };
        !rec_S = !cir.struct<"S"
            {bitfield !cir.bitfield<!u32i, [#cir.bitfield_decl<!s32i, 4>,
                                            #cir.bitfield_decl<!s32i, 27>]>}>

        // struct M { int a : 2; long long b : 30; };
        !rec_M = !cir.struct<"M"
            {bitfield !cir.bitfield<!u32i, [#cir.bitfield_decl<!s32i, 2>,
                                            #cir.bitfield_decl<!s64i, 30>]>,
             pad !cir.array<!u8i x 4>}>

        // struct Tail { int x; unsigned : 0; };
        !rec_Tail = !cir.struct<"Tail"
            {data !s32i,
             empty !cir.bitfield<[#cir.bitfield_decl<!u32i, 0, unnamed>]>}>
    ```
  }];

  let parameters = (ins
    OptionalParameter<"mlir::Type">:$storage_type,
    OptionalArrayRefParameter<"cir::BitFieldDeclAttr">:$fields
  );

  // Storage comes first when there is any.  A zero-width bit-field has none,
  // and is spelled as the list on its own.  An empty list parses so that the
  // verifier is the one to reject it.
  let assemblyFormat = [{
    `<` (`[`) : ($storage_type^ `,` `[`)?
        (`]`) : (qualified($fields)^ `]`)? `>`
  }];

  let extraClassDeclaration = [{
    /// Whether this member owns the bytes of an access unit.  Only a
    /// zero-width bit-field does not, and it is the only member of this type
    /// that contributes neither size nor alignment to its record and becomes
    /// no field of the lowered LLVM struct.
    bool ownsBytes() const { return static_cast<bool>(getStorageType()); }

    /// Whether this member is a zero-width bit-field, which holds no bits and
    /// exists only to end the run of bit-fields before it.
    bool isZeroWidth() const { return !ownsBytes(); }

    /// Whether the source can read any of the bit-fields in this unit.
    bool holdsNamedField() const {
      return llvm::any_of(getFields(), [](cir::BitFieldDeclAttr decl) {
        return !decl.getIsUnnamed();
      });
    }

    /// Where the bit-field at \p idx starts within the unit, counted from the
    /// unit's first bit.  The fields of a unit are contiguous and in
    /// declaration order, so this is the widths of the fields ahead of it.
    uint64_t getFieldBitOffset(unsigned idx) const {
      uint64_t offset = 0;
      for (cir::BitFieldDeclAttr decl : getFields().take_front(idx))
        offset += decl.getWidth();
      return offset;
    }

  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// RecordMemberKind
//
// What a record member holds, and whether its extent is a declared one.
//===----------------------------------------------------------------------===//

def CIR_RecordMemberKind : CIR_I32Enum<
    "RecordMemberKind", "what a record member holds", [
  I32EnumCase<"Data", 0, "data">,
  I32EnumCase<"Pad", 1, "pad">,
  I32EnumCase<"Empty", 2, "empty">,
  I32EnumCase<"BitField", 3, "bitfield">
]> {
  let description = [{
    `pad` is storage the compiler inserted to place a later member at its
    required offset, and is reusable tail padding when it trails the record.

    `data` and `empty` both span something whose extent the source fixed: a
    field, a vtable pointer, or a base subobject.  They differ only on whether
    it holds data for argument passing.

    `bitfield` is a bit-field access unit the source can read at least one
    bit-field of, and its member type is `!cir.bitfield`.  The mark is needed
    because a unit can be narrower than the declared type of a bit-field in it:
    without it, a 32-bit unit holding a bit-field of `long long` would be
    indistinguishable from an `unsigned` field, and clang's x86-64 lowering
    coerces two records that differ only in that to `i64` and `i32`.

    A unit of nothing but unnamed bit-fields is `empty`, since no field of the
    source reads it, even though it still holds data for argument passing.  A
    zero-width bit-field is unnamed by definition, so it is always `empty`, and
    it is the only bit-field member that holds no such data.

    A union's base subobject is the one exception to all of this: a single
    member stands in for every variant, and it takes a bit-field mark as soon
    as any variant is one, whatever its own storage type came from.

    A record is empty for the ABI when no member is `data` or `bitfield`, which
    is trivially true for a record with no members, and when no `empty` member
    is an access unit of unnamed bit-fields.  The distinction between `pad` and
    the rest is load-bearing beyond that: only `pad` is reusable, so a record
    whose trailing member is a unit of unnamed bit-fields keeps that unit in
    its data size.
  }];
}

//===----------------------------------------------------------------------===//
// CIR_RecordTypeBase
//
// What StructType and UnionType share. Their storage classes are written in
// C++ for mutability, so the accessors are written by hand too.
//===----------------------------------------------------------------------===//

class CIR_RecordTypeBase<string name, string typeMnemonic>
    : CIR_Type<name, typeMnemonic, [
        DeclareTypeInterfaceMethods<DataLayoutTypeInterface>,
        DeclareTypeInterfaceMethods<CIR_SizedTypeInterface>,
        CIR_RecordTypeInterface,
        MutableType,
      ]> {
  // The parameters every record starts with.
  let parameters = (ins
    OptionalArrayRefParameter<"mlir::Type">:$members,
    OptionalParameter<"mlir::StringAttr">:$name,
    "bool":$incomplete,
    "bool":$packed
  );

  let storageClass = name # "TypeStorage";
  let genStorageClass = 0;

  let skipDefaultBuilders = 1;
  let genVerifyDecl = 1;
  let hasCustomAssemblyFormat = 1;

  let extraClassDeclaration = [{
    bool isComplete() const { return !isIncomplete(); }
    bool isIncomplete() const;

    size_t getNumElements() const { return getMembers().size(); }
    mlir::Type getElementType(size_t idx) const {
      return getMembers()[idx];
    }
    std::string getPrefixedName() const {
      return getKindAsStr() + "." + getName().getValue().str();
    }

    // The completion shared by both record kinds needs mutate().
    template <typename RecordTy>
    friend llvm::LogicalResult
    completeRecord(RecordTy record,
                   llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                   llvm::ArrayRef<mlir::Type> members, bool packed,
                   mlir::Type padding,
                   llvm::ArrayRef<cir::RecordMemberKind> memberKinds);

    // Checks the name of this record to check if it is a 'after' (or during)
    // ABI conversion.
    bool isABIConvertedRecord() const;

    // Get the version of this record's name for use during cxx-abi conversion.
    mlir::StringAttr getABIConvertedName() const;

    // This function should only be called after the CXXABILowering pass. It is
    // intended to do a 'fixup' of the name so that we don't end up with messy
    // looking CIR after CXXABI lowering. This should only be called if all uses
    // of the pre-CXXABILowering version have been removed, otherwise we'll have
    // a conflict in RecordStorage because two types will have the same hash.
    void removeABIConversionNamePrefix();

    bool isSized() const { return isComplete(); }

  private:
    static constexpr char abi_conversion_prefix[] = "__post_abi_";
  public:
  }];

  let extraClassDefinition = [{
    llvm::ArrayRef<mlir::Type> $cppClass::getMembers() const {
      return getImpl()->members;
    }
    mlir::StringAttr $cppClass::getName() const { return getImpl()->name; }
    bool $cppClass::isIncomplete() const { return getImpl()->incomplete; }
    bool $cppClass::getIncomplete() const { return getImpl()->incomplete; }
    bool $cppClass::getPacked() const { return getImpl()->packed; }
    llvm::ArrayRef<cir::RecordMemberKind> $cppClass::getMemberKinds() const {
      return getImpl()->member_kinds;
    }

    bool $cppClass::isABIConvertedRecord() const {
      return getName() &&
             getName().getValue().starts_with(abi_conversion_prefix);
    }

    mlir::StringAttr $cppClass::getABIConvertedName() const {
      assert(!isABIConvertedRecord());
      return mlir::StringAttr::get(getContext(),
                                   abi_conversion_prefix + getName().getValue());
    }

    void $cppClass::removeABIConversionNamePrefix() {
      mlir::StringAttr recordName = getName();
      if (recordName &&
          recordName.getValue().starts_with(abi_conversion_prefix))
        getImpl()->name = mlir::StringAttr::get(
            recordName.getValue().drop_front(sizeof(abi_conversion_prefix) - 1),
            recordName.getType());
    }
  }];
}

//===----------------------------------------------------------------------===//
// StructType
//
// The CIR type for C/C++ struct and class declarations.
//===----------------------------------------------------------------------===//

def CIR_StructType : CIR_RecordTypeBase<"Struct", "struct"> {
  let summary = "CIR struct/class type";
  let description = [{
    Each unique clang::RecordDecl with struct or class kind is mapped to a
    `cir.struct` type.  Any object in C/C++ that has a struct or class type
    will have a `!cir.struct` in CIR.

    There are three possible formats:

     - Identified and complete: unique name and a known body.
     - Identified and incomplete: unique name and unknown body.
     - Anonymous: no name and a known body.

    Typically, the full data size of a struct object is that which is calculated
    by adding the aligned sizes of all the members. However, note that there is
    one exception to this Flexible Array Members. When the last element is an
    array type of size zero(in CIR), this represents the C/C++ concept of
    'flexible array member', where as long as the type is allocated properly (or
    a global constant), an access through the array member may access outside of
    its bounds. This is necessary to represent C/C++ semantics.

    The optional `class` keyword distinguishes C++ class declarations from
    plain struct declarations.  Both are semantically identical; the keyword
    preserves the original source spelling.

    Every member has a kind, described by `CIR_RecordMemberKind`, saying what
    it holds, and every member is spelled with its mark.

    A member cannot be `!cir.void`, a scalable vector, `!cir.sve_count`, or
    `!cir.sve_tuple`. Fixed-length SVE vectors are allowed.

    Examples:

    ```
        !rec_complete = !cir.struct<"complete" {data !u8i}>
        !rec_class    = !cir.struct<class "MyClass" {data !s32i}>
        !rec_incomplete = !cir.struct<"incomplete" incomplete>
        !anonymous    = !cir.struct<{data !u8i}>
        !rec_packed   = !cir.struct<"p1" packed {data !u8i, data !u8i}>
        !rec_pad      = !cir.struct<"p3" {data !u8i, pad !cir.array<!u8i x 3>}>
        !rec_empty    = !cir.struct<"e" {empty !u8i}>
        !rec_bits     = !cir.struct<"b"
            {bitfield !cir.bitfield<!u8i, [#cir.bitfield_decl<!s32i, 4>]>,
             empty !cir.bitfield<[#cir.bitfield_decl<!s32i, 0, unnamed>]>}>
        !recursive    = !cir.struct<"Node" {data !cir.ptr<!cir.struct<"Node">>}>
    ```
  }];

  let append parameters = (ins
    ArrayRefParameter<"cir::RecordMemberKind">:$member_kinds,
    "bool":$is_class
  );

  let builders = [
    // Create an identified and complete struct/class type.
    TypeBuilder<(ins
      "llvm::ArrayRef<mlir::Type>":$members,
      "mlir::StringAttr":$name,
      "bool":$packed,
      "bool":$is_class,
      "llvm::ArrayRef<cir::RecordMemberKind>":$member_kinds
    ), [{
      return $_get($_ctxt, members, name, /*incomplete=*/false, packed,
                   member_kinds, is_class);
    }]>,

    // Create an identified and incomplete struct/class type.
    TypeBuilder<(ins
      "mlir::StringAttr":$name,
      "bool":$is_class
    ), [{
      return $_get($_ctxt, /*members=*/llvm::ArrayRef<mlir::Type>{}, name,
                   /*incomplete=*/true, /*packed=*/false,
                   /*member_kinds=*/llvm::ArrayRef<cir::RecordMemberKind>{},
                   is_class);
    }]>,

    // Create an anonymous struct/class type (always complete).
    TypeBuilder<(ins
      "llvm::ArrayRef<mlir::Type>":$members,
      "bool":$packed,
      "bool":$is_class,
      "llvm::ArrayRef<cir::RecordMemberKind>":$member_kinds
    ), [{
      return $_get($_ctxt, members, mlir::StringAttr{}, /*incomplete=*/false,
                   packed, member_kinds, is_class);
    }]>
  ];

  let append extraClassDeclaration = [{
    /// Verifies a storage key, as sub-element replacement rebuilds from one.
    /// It is a template because the storage class is incomplete here.
    template <typename StorageKey>
    static llvm::LogicalResult
    verifyInvariants(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                     const StorageKey &key) {
      return verifyInvariants(emitError, key.members, key.name, key.incomplete,
                              key.packed, key.member_kinds, key.is_class);
    }

    bool isClass() const { return getIsClass(); }
    bool isStruct() const { return !getIsClass(); }

    std::string getKindAsStr() const {
      return getIsClass() ? "class" : "struct";
    }

    void complete(llvm::ArrayRef<mlir::Type> members, bool packed,
                  llvm::ArrayRef<cir::RecordMemberKind> memberKinds);

    /// Like complete(), but reports an invalid body, or one that differs from
    /// the body this struct already has, through \p emitError instead of
    /// asserting. For bodies that come from untrusted input.
    llvm::LogicalResult
    completeChecked(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                    llvm::ArrayRef<mlir::Type> members, bool packed,
                    llvm::ArrayRef<cir::RecordMemberKind> memberKinds);

    /// Whether any member is marked pad.
    bool getPadded() const;

    uint64_t getElementOffset(const mlir::DataLayout &dataLayout,
                              unsigned idx) const;

    /// The field of the lowered LLVM struct that member \p idx is stored in.
    /// A zero-width bit-field owns no bytes and is left out of the LLVM body,
    /// so the two numberings differ from there on.
    unsigned getLLVMFieldIndex(unsigned idx) const;

    /// Marks are provenance rather than layout, so two records that differ
    /// only in how their members were produced are layout-identical.
    bool isLayoutIdentical(const StructType &other);

    /// Returns the data size for this struct type.  Tail padding is the
    /// trailing run of pad members, so interior padding and a trailing member
    /// of any other kind stay inside the data size.
    unsigned computeStructDataSize(const mlir::DataLayout &dataLayout) const;

  private:
    unsigned computeStructSize(const mlir::DataLayout &dataLayout) const;
    uint64_t computeStructAlignment(const mlir::DataLayout &dataLayout) const;
  public:
  }];

  let append extraClassDefinition = [{
    bool $cppClass::getIsClass() const { return getImpl()->is_class; }
  }];
}

//===----------------------------------------------------------------------===//
// UnionType
//
// The CIR type for C/C++ union declarations.
//===----------------------------------------------------------------------===//

def CIR_UnionType : CIR_RecordTypeBase<"Union", "union"> {
  let summary = "CIR union type";
  let description = [{
    Each unique clang::RecordDecl with union kind is mapped to a `cir.union`
    type.  Any object in C/C++ that has a union type will have a `!cir.union`
    in CIR.

    There are three possible formats:

     - Identified and complete: unique name and a known body.
     - Identified and incomplete: unique name and unknown body.
     - Anonymous: no name and a known body.

    A member cannot be `!cir.void`, a scalable vector, `!cir.sve_count`, or
    `!cir.sve_tuple`. Fixed-length SVE vectors are allowed.

    Padded unions carry an explicit tail-padding type to ensure the LLVM struct
    that models the union has the correct byte size.  The padding type is
    `!u8i` or an array of `!u8i`.  That slot is separate from the
    per-member kinds described by `CIR_RecordMemberKind`, which say what each
    variant holds.  The parser rejects a mark on that slot.

    Examples:

    ```
        !u_complete   = !cir.union<"U" {data !s32i, data !u8i}>
        !u_incomplete = !cir.union<"U" incomplete>
        !u_anonymous  = !cir.union<{data !s32i, data !u8i}>
        !u_padded     = !cir.union<"U" {data !s32i, data !u8i}, padding = {!u8i}>
        !u_empty      = !cir.union<"U" {empty !u8i}>
        !u_bits       = !cir.union<"U"
            {bitfield !cir.bitfield<!u8i, [#cir.bitfield_decl<!s32i, 4>]>,
             empty !cir.bitfield<!u8i, [#cir.bitfield_decl<!s32i, 3, unnamed>]>}>
    ```
  }];

  let append parameters = (ins
    OptionalParameter<"mlir::Type">:$padding,
    ArrayRefParameter<"cir::RecordMemberKind">:$member_kinds
  );

  let builders = [
    // Create an identified and complete union type.
    TypeBuilder<(ins
      "llvm::ArrayRef<mlir::Type>":$members,
      "mlir::StringAttr":$name,
      "bool":$packed,
      "mlir::Type":$padding,
      "llvm::ArrayRef<cir::RecordMemberKind>":$member_kinds
    ), [{
      return $_get($_ctxt, members, name, /*incomplete=*/false, packed,
                   padding, member_kinds);
    }]>,

    // Create an identified and incomplete union type.
    TypeBuilder<(ins "mlir::StringAttr":$name), [{
      return $_get($_ctxt, /*members=*/llvm::ArrayRef<mlir::Type>{}, name,
                   /*incomplete=*/true, /*packed=*/false,
                   /*padding=*/mlir::Type{},
                   /*member_kinds=*/llvm::ArrayRef<cir::RecordMemberKind>{});
    }]>,

    // Create an anonymous union type (always complete).
    TypeBuilder<(ins
      "llvm::ArrayRef<mlir::Type>":$members,
      "bool":$packed,
      "mlir::Type":$padding,
      "llvm::ArrayRef<cir::RecordMemberKind>":$member_kinds
    ), [{
      return $_get($_ctxt, members, mlir::StringAttr{}, /*incomplete=*/false,
                   packed, padding, member_kinds);
    }]>
  ];

  let append extraClassDeclaration = [{
    /// Verifies a storage key, as sub-element replacement rebuilds from one.
    /// It is a template because the storage class is incomplete here.
    template <typename StorageKey>
    static llvm::LogicalResult
    verifyInvariants(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                     const StorageKey &key) {
      return verifyInvariants(emitError, key.members, key.name, key.incomplete,
                              key.packed, key.padding, key.member_kinds);
    }

    bool isUnion() const { return true; }

    /// Whether this union carries a tail-padding type.
    bool getPadded() const;

    std::string getKindAsStr() const { return "union"; }

    /// Returns the highest-alignment variant of the union (the member used as
    /// the storage type when lowering to LLVM IR).  Returns a null type for
    /// empty unions.
    mlir::Type getUnionStorageType(const mlir::DataLayout &dataLayout) const;
    static mlir::Type getUnionStorageType(const mlir::DataLayout &dataLayout,
                                          llvm::ArrayRef<mlir::Type> members);

    void complete(llvm::ArrayRef<mlir::Type> members, bool packed,
                  mlir::Type padding,
                  llvm::ArrayRef<cir::RecordMemberKind> memberKinds);

    /// Like complete(), but reports an invalid body, or one that differs from
    /// the body this union already has, through \p emitError instead of
    /// asserting. For bodies that come from untrusted input.
    llvm::LogicalResult
    completeChecked(llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
                    llvm::ArrayRef<mlir::Type> members, bool packed,
                    mlir::Type padding,
                    llvm::ArrayRef<cir::RecordMemberKind> memberKinds);

    uint64_t getElementOffset(const mlir::DataLayout &, unsigned) const {
      return 0;
    }

    /// Marks are provenance rather than layout, so two unions that differ only
    /// in how their members were produced are layout-identical.
    bool isLayoutIdentical(const UnionType &other);
  }];

  let append extraClassDefinition = [{
    mlir::Type $cppClass::getPadding() const { return getImpl()->padding; }
  }];
}

// CIRRecordType: tablegen constraint matching either !cir.struct or !cir.union.
// Note: CIRRecordType is used instead of CIR_StructType / CIR_UnionType in op
// definitions so a single constraint covers both record kinds.
def CIRRecordType : Type<
  CPred<"::mlir::isa<::cir::RecordType>($_self)">, "CIR record type">;

//===----------------------------------------------------------------------===//
// Exception Handling Token Types
//===----------------------------------------------------------------------===//

def CIR_EhTokenType : CIR_Type<"EhToken", "eh_token"> {
  let summary = "CIR exception handling token type";
  let description = [{
    `!cir.eh_token` is an opaque type used to track exception handling state
    in flattened CIR. It is returned by `cir.eh.initiate` and passed to
    `cir.eh.dispatch`, `cir.begin_cleanup`, and `cir.begin_catch` operations.

    This token represents an in-flight exception and is used during ABI-lowering
    to generate the appropriate exception handling code.
  }];
}

def CIR_CleanupTokenType : CIR_Type<"CleanupToken", "cleanup_token"> {
  let summary = "CIR cleanup token type";
  let description = [{
    `!cir.cleanup_token` is an opaque type used to track cleanup handling state
    in flattened CIR. It is returned by `cir.begin_cleanup` and consumed by
    `cir.end_cleanup`.

    This token ensures that cleanup regions are properly paired and allows
    the ABI lowering pass to generate appropriate cleanup handling code.
  }];
}

def CIR_CatchTokenType : CIR_Type<"CatchToken", "catch_token"> {
  let summary = "CIR catch token type";
  let description = [{
    `!cir.catch_token` is an opaque type used to track catch handling state
    in flattened CIR. It is returned by `cir.begin_catch` and consumed by
    `cir.end_catch`.

    This token ensures that catch handlers are properly paired and allows
    the ABI lowering pass to generate appropriate exception catching code.
  }];
}

//===----------------------------------------------------------------------===//
// Global type constraints
//===----------------------------------------------------------------------===//

def CIR_AnyType : AnyTypeOf<[
  CIR_VoidType, CIR_BoolType, CIR_ArrayType, CIR_VectorType, CIR_SveCountType,
  CIR_SveTupleType, CIR_MatrixType, CIR_IntType, CIR_AnyFloatType,
  CIR_AnyOpaqueFloatType, CIR_PointerType, CIR_FuncType, CIR_StructType,
  CIR_UnionType, CIR_BitFieldType, CIR_ComplexType, CIR_VPtrType,
  CIR_VTableEntryType, CIR_CUDADeviceSurfaceType, CIR_CUDADeviceTextureType,
  CIR_DataMemberType, CIR_MethodType,
  CIR_EhTokenType, CIR_CleanupTokenType, CIR_CatchTokenType
]>;

#endif // CLANG_CIR_DIALECT_IR_CIRTYPES_TD
