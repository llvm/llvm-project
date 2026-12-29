//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the CIR dialect attributes.
//
//===----------------------------------------------------------------------===//

#ifndef CLANG_CIR_DIALECT_IR_CIRATTRS_TD
#define CLANG_CIR_DIALECT_IR_CIRATTRS_TD

include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/Dialect/Ptr/IR/MemorySpaceInterfaces.td"

include "clang/CIR/Dialect/IR/CIRAttrConstraints.td"
include "clang/CIR/Dialect/IR/CIRDialect.td"
include "clang/CIR/Dialect/IR/CIREnumAttr.td"
include "clang/CIR/Dialect/IR/CIRTypeConstraints.td"

include "clang/CIR/Interfaces/ASTAttrInterfaces.td"

//===----------------------------------------------------------------------===//
// CIR Attrs
//===----------------------------------------------------------------------===//

class CIR_Attr<string name, string attrMnemonic, list<Trait> traits = [],
               string baseCppClass = "::mlir::Attribute">
    : AttrDef<CIR_Dialect, name, traits, baseCppClass> {
  let cppIncludes = ["clang/CIR/Dialect/IR/CIRAttrs.h"];
  let mnemonic = attrMnemonic;
  // Setting this to 0 will make the CXXABILowering always consider this
  // attribute 'legal', so that it won't require any transformation. This should
  // not be set to 0 if this type has any ability to have a 'record' type,
  // member type, or method type.
  bit canHaveIllegalCXXABIType = 1;

  // When set, clang-tblgen includes this attribute in the DirectToLLVM
  // `CIRAttrToValue` TypeSwitch and emits a `visitCirAttr` declaration;
  // a matching definition must exist in LowerToLLVM.cpp.
  bit hasAttrToValueLowering = 0;
}

class CIR_ValueLikeAttr<string name, string attrMnemonic,
                        list<Trait> traits = []>
    : CIR_Attr<name, attrMnemonic, !listconcat(traits, [TypedAttrInterface])> {
  // Most CIR attributes that can be lowered to an LLVM constant will be lowered
  // to that constant during the LowerToLLVM pass. Those that don't should
  // override this setting.
  let hasAttrToValueLowering = 1;
}

class CIR_TypedAttr<string name, string attrMnemonic, list<Trait> traits = []>
    : CIR_ValueLikeAttr<name, attrMnemonic, traits> {
  let parameters = (ins AttributeSelfTypeParameter<"">:$type);

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type), [{
      return $_get(type.getContext(), type);
    }]>
  ];

  let assemblyFormat = [{}];
}

class CIR_UnitAttr<string name, string attrMnemonic, list<Trait> traits = []>
    : CIR_Attr<name, attrMnemonic, traits> {
  let returnType = "bool";
  let defaultValue = "false";
  let valueType = NoneType;
  let isOptional = 1;
}

//===----------------------------------------------------------------------===//
// SourceLanguageAttr
//===----------------------------------------------------------------------===//

// TODO: Add cases for other languages that Clang supports.

def CIR_SourceLanguage : CIR_I32Enum<"SourceLanguage", "source language", [
  I32EnumCase<"C", 1, "c">,
  I32EnumCase<"CXX", 2, "cxx">,
  I32EnumCase<"OpenCLC", 3, "opencl_c">,
  I32EnumCase<"OpenCLCXX", 4, "opencl_cxx">
]>;

def CIR_SourceLanguageAttr : CIR_EnumAttr<CIR_SourceLanguage, "lang"> {

  let summary = "Module source language";
  let description = [{
    Represents the source language used to generate the module.

    Example:
    ```
    // Module compiled from C.
    module attributes {cir.lang = cir.lang<c>} {}
    // Module compiled from C++.
    module attributes {cir.lang = cir.lang<cxx>} {}
    // Module compiled from OpenCL C.
    module attributes {cir.lang = cir.lang<opencl_c>} {}
    // Module compiled from C++ for OpenCL.
    module attributes {cir.lang = cir.lang<opencl_cxx>} {}
    ```

    Module source language attribute name is `cir.lang` is defined by
    `getSourceLanguageAttrName` method in CIRDialect class.
  }];

  let extraClassDeclaration = [{
    bool isC() const { return getValue() == SourceLanguage::C; }
    bool isCXX() const { return getValue() == SourceLanguage::CXX; }
    bool isOpenCLC() const { return getValue() == SourceLanguage::OpenCLC; }
    bool isOpenCLCXX() const { return getValue() == SourceLanguage::OpenCLCXX; }
  }];
}

//===----------------------------------------------------------------------===//
// OffloadKindAttr
//===----------------------------------------------------------------------===//

def CIR_OffloadKind : CIR_I32Enum<"OffloadKind", "offload kind", [
  I32EnumCase<"Host", 0, "host">,
  I32EnumCase<"Device", 1, "device">
]>;

def CIR_OffloadKindAttr : CIR_EnumAttr<CIR_OffloadKind, "offload"> {
  let summary = "Offload kind of a module in an offload container";
  let description = [{
    Marks a module nested inside an offload container - identified by the
    `cir.offload.container` unit attribute - as either the host module (carrying
    `cir.offload.kind = #cir.offload<host>`) or one of the device modules
    (carrying `cir.offload.kind = #cir.offload<device>`) of the offload
    container. This creates a tiered module layout, where a singular offload
    container contains a single host module and one or more device modules,
    granting the offload merge/split pipeline passes the cross-boundary view.

    Example:
    ```mlir
    module attributes {cir.offload.container} {
      module @host attributes {cir.offload.kind = #cir.offload<host>} {}
      module @device1 attributes {cir.offload.kind = #cir.offload<device>} {}
      module @device2 attributes {cir.offload.kind = #cir.offload<device>} {}
    }
    ```

    Note: In order to simplify offload passes, the offload container module
    requires that the first module inside it is the host module and the rest
    of the modules are device modules.

    The nested modules are plain `builtin.module` ops rather than a dedicated
    container op, so that the existing module infrastructure applies to them
    unchanged; the layout above is enforced by the CIR dialect attribute
    verifier, following the `gpu.container_module` precedent.

    The attribute names `cir.offload.container` and `cir.offload.kind` are
    defined by the `getOffloadContainerAttrName` and `getOffloadKindAttrName`
    methods in the CIRDialect class.
  }];
}

//===----------------------------------------------------------------------===//
// ArgPassingKind + RecordLayoutAttr
//===----------------------------------------------------------------------===//

def CIR_ArgPassingKind : CIR_I32Enum<
    "ArgPassingKind", "record argument passing eligibility", [
  I32EnumCase<"CanPassInRegs", 0, "can_pass_in_regs">,
  I32EnumCase<"CannotPassInRegs", 1, "cannot_pass_in_regs">,
  I32EnumCase<"CanNeverPassInRegs", 2, "can_never_pass_in_regs">
]>;

def CIR_RecordLayoutAttr : CIR_Attr<"RecordLayout", "record_layout", [
    // Both alignments are consumed as llvm::Align, whose constructor asserts
    // a non-zero power of two.
    PredAttrTrait<"record_align must be a non-zero power of two",
                  CPred<"$record_align != 0 && "
                        "::llvm::isPowerOf2_64($record_align)">>,
    PredAttrTrait<"unadjusted_align must be a non-zero power of two",
                  CPred<"$unadjusted_align != 0 && "
                        "::llvm::isPowerOf2_64($unadjusted_align)">>
  ]> {
  let summary = "ABI layout metadata for a record type";
  let description = [{
    Holds AST-derived ABI metadata for a named record type.  These
    properties are translation-unit / target properties, not intrinsic
    to the type, so they live on the module rather than on RecordType.

    Fields:
    - `arg_passing_kind`: whether the record can be passed in registers
      per the C++ ABI (mirrors `RecordDecl::getArgPassingRestrictions()`).
    - `has_trivial_destructor`: from `CXXRecordDecl::hasTrivialDestructor()`.
    - `record_align_in_bytes`: from `ASTRecordLayout::getAlignment()`.
      Needed because CIR's DataLayout cannot account for
      `__attribute__((aligned(N)))`.
    - `unadjusted_align`: the alignment the members give the record before an
      alignment attribute on the record raises it.  AAPCS64 sizes argument slots
      using this alignment.  This field is not printed when it is equal to
      `record_align`.
    - `transparent_union`: whether the record is a union with
      `__attribute__((transparent_union))`, which is passed as its first
      member.  False, the default, is omitted from the printed form.
    - `flexible_array_member`: from `RecordDecl::hasFlexibleArrayMember()`,
      which is also set when the last field is a record that has one.  A
      zero-length array is not a flexible array member.  False, the default,
      is omitted from the printed form.

    Example:
    ```
    module attributes {
      cir.record_layouts = {
        "Trivial" = #cir.record_layout<
          arg_passing_kind = can_pass_in_regs,
          has_trivial_dtor = true,
          record_align = 4>,
        "NonTrivialDtor" = #cir.record_layout<
          arg_passing_kind = cannot_pass_in_regs,
          has_trivial_dtor = false,
          record_align = 4>
      }
    }
    ```
  }];

  let parameters = (ins
    EnumParameter<CIR_ArgPassingKind>:$arg_passing_kind,
    "bool":$has_trivial_dtor,
    "uint64_t":$record_align,
    "uint64_t":$unadjusted_align,
    DefaultValuedParameter<"bool", "false">:$transparent_union,
    DefaultValuedParameter<"bool", "false">:$flexible_array_member
  );

  let builders = [
    AttrBuilder<(ins "cir::ArgPassingKind":$arg_passing_kind,
                     "bool":$has_trivial_dtor,
                     "uint64_t":$record_align), [{
      return $_get($_ctxt, arg_passing_kind, has_trivial_dtor, record_align,
                   /*unadjusted_align=*/record_align,
                   /*transparent_union=*/false,
                   /*flexible_array_member=*/false);
    }]>
  ];

  // Printing and parsing available in CIRAttrs.cpp.
  let hasCustomAssemblyFormat = 1;

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// OptInfoAttr
//===----------------------------------------------------------------------===//

def CIR_OptInfoAttr : CIR_Attr<"OptInfo", "opt_info"> {
  let summary =
    "A module-level attribute that holds the optimization information";
  let description = [{
    The `#cir.opt_info` attribute holds optimization related information. For
    now this attribute is a module-level attribute that gets attached to the
    module operation during CIRGen.

    The `level` parameter gives the optimization level. It must be an integer
    between 0 and 3, inclusive. It corresponds to the `OptimizationLevel` field
    within the `clang::CodeGenOptions` structure.

    The `size` parameter gives the code size optimization level. It must be an
    integer between 0 and 2, inclusive. It corresponds to the `OptimizeSize`
    field within the `clang::CodeGenOptions` structure.

    The `level` and `size` parameters correspond to the optimization level
    command line options passed to clang driver. The table below lists the
    current correspondance relationship:

    | Flag             | `level` | `size` |
    |------------------|---------|--------|
    | `-O0` or nothing | 0       | 0      |
    | `-O1`            | 1       | 0      |
    | `-O2`            | 2       | 0      |
    | `-O3`            | 3       | 0      |
    | `-Os`            | 2       | 1      |
    | `-Oz`            | 2       | 2      |

    Examples:

    ```
    #cir.opt_info<level = 2, size = 0>  // -O2
    ```
  }];

  let parameters = (ins "unsigned":$level, "unsigned":$size);

  let assemblyFormat = [{
    `<` struct(params) `>`
  }];
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// BoolAttr
//===----------------------------------------------------------------------===//

def CIR_BoolAttr : CIR_ValueLikeAttr<"Bool", "bool", [TypedAttrInterface]> {
  let summary = "Represent true/false for !cir.bool types";
  let description = [{
    The BoolAttr represents a 'true' or 'false' value.
  }];

  let parameters = (ins AttributeSelfTypeParameter<
                        "", "cir::BoolType">:$type,
                    "bool":$value);

  let builders = [
    AttrBuilder<(ins "bool":$value), [{
      return $_get($_ctxt, cir::BoolType::get($_ctxt), value);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $value `>`
  }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// ZeroAttr
//===----------------------------------------------------------------------===//

def CIR_ZeroAttr : CIR_TypedAttr<"Zero", "zero"> {
  let summary = "Attribute to represent zero initialization";
  let description = [{
    The ZeroAttr is used to indicate zero initialization on structs.
  }];
}

//===----------------------------------------------------------------------===//
// UndefAttr
//===----------------------------------------------------------------------===//

def CIR_UndefAttr : CIR_TypedAttr<"Undef", "undef"> {
  let summary = "Represent an undef constant";
  let description = [{
    The UndefAttr represents an undef constant, corresponding to LLVM's notion
    of undef.
  }];
}

//===----------------------------------------------------------------------===//
// PoisonAttr
//===----------------------------------------------------------------------===//

def CIR_PoisonAttr : CIR_TypedAttr<"Poison", "poison"> {
  let summary = "Represent a typed poison constant";
  let description = [{
    The PoisonAttr represents a typed poison constant, corresponding to LLVM's
    notion of poison.
  }];
}

//===----------------------------------------------------------------------===//
// IntegerAttr
//===----------------------------------------------------------------------===//

def CIR_IntAttr : CIR_ValueLikeAttr<"Int", "int"> {
  let summary = "An attribute containing an integer value";
  let description = [{
    An integer attribute is a literal attribute that represents an integral
    value of the specified integer type.
  }];

  let parameters = (ins
    AttributeSelfTypeParameter<"", "cir::IntTypeInterface">:$type,
    APIntParameter<"">:$value
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "const llvm::APInt &":$value), [{
      auto intType = mlir::cast<cir::IntTypeInterface>(type);
      return $_get(type.getContext(), intType, value);
    }]>,
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "int64_t":$value), [{
      auto intType = mlir::cast<cir::IntTypeInterface>(type);
      mlir::APInt apValue(intType.getWidth(), value, intType.isSigned());
      return $_get(intType.getContext(), intType, apValue);
    }]>,
  ];

  let extraClassDeclaration = [{
    int64_t getSInt() const;
    uint64_t getUInt() const;
    bool isNullValue() const;
    bool isSigned() const;
    bool isUnsigned() const;
    uint64_t getBitWidth() const;
  }];

 let extraClassDefinition = [{
    int64_t $cppClass::getSInt() const {
      return getValue().getSExtValue();
    }
    uint64_t $cppClass::getUInt() const {
      return getValue().getZExtValue();
    }
    bool $cppClass::isNullValue() const {
      return getValue() == 0;
    }
    bool $cppClass::isSigned() const {
      return mlir::cast<IntTypeInterface>(getType()).isSigned();
    }
    bool $cppClass::isUnsigned() const {
      return mlir::cast<IntTypeInterface>(getType()).isUnsigned();
    }
    uint64_t $cppClass::getBitWidth() const {
      return mlir::cast<IntTypeInterface>(getType()).getWidth();
    }
  }];

  let assemblyFormat = [{
    `<` custom<IntLiteral>($value, ref($type)) `>`
  }];

  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// FPAttr
//===----------------------------------------------------------------------===//

def CIR_FPAttr : CIR_ValueLikeAttr<"FP", "fp"> {
  let summary = "An attribute containing a floating-point value";
  let description = [{
    An fp attribute is a literal attribute that represents a floating-point
    value of the specified floating-point type. Supporting only CIR FP types.
  }];

  let parameters = (ins
    AttributeSelfTypeParameter<"", "::cir::FPTypeInterface">:$type,
    APFloatParameter<"">:$value
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "const llvm::APFloat &":$value), [{
      return $_get(type.getContext(), mlir::cast<FPTypeInterface>(type), value);
    }]>
  ];

  let extraClassDeclaration = [{
    static FPAttr getZero(mlir::Type type);
  }];

  let assemblyFormat = [{
    `<` custom<FloatLiteral>($value, ref($type)) `>`
  }];

  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}


//===----------------------------------------------------------------------===//
// ConstArrayAttr
//===----------------------------------------------------------------------===//

def CIR_ConstArrayAttr : CIR_ValueLikeAttr<"ConstArray", "const_array"> {
  let summary = "A constant array from ArrayAttr or StringRefAttr";
  let description = [{
    An CIR array attribute is an array of literals of the specified attr types.
  }];

  let parameters = (ins AttributeSelfTypeParameter<"">:$type,
                        "mlir::Attribute":$elts,
                        "int":$trailingZerosNum);

  // Define a custom builder for the type; that removes the need to pass
  // in an MLIRContext instance, as it can be infered from the `type`.
  let builders = [
    AttrBuilderWithInferredContext<(ins "cir::ArrayType":$type,
                                        "mlir::Attribute":$elts), [{
      int zeros = 0;
      auto typeSize = mlir::cast<cir::ArrayType>(type).getSize();
      if (auto str = mlir::dyn_cast<mlir::StringAttr>(elts))
        zeros = typeSize - str.size();
      else
        zeros = typeSize - mlir::cast<mlir::ArrayAttr>(elts).size();

      return $_get(type.getContext(), type, elts, zeros);
    }]>,
    AttrBuilderWithInferredContext<(ins "cir::ArrayType":$type,
                                        "mlir::Attribute":$elts,
                                        "int":$trailingZerosNum), [{
      return $_get(type.getContext(), type, elts, trailingZerosNum);
    }]>
  ];

  // Printing and parsing available in CIRAttrs.cpp
  let hasCustomAssemblyFormat = 1;

  // Enable verifier.
  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    bool hasTrailingZeros() const { return getTrailingZerosNum() != 0; };
  }];
}

//===----------------------------------------------------------------------===//
// ConstVectorAttr
//===----------------------------------------------------------------------===//

def CIR_ConstVectorAttr : CIR_ValueLikeAttr<"ConstVector", "const_vector"> {
  let summary = "A constant vector from ArrayAttr";
  let description = [{
    A CIR vector attribute is an array of literals of the specified attribute
    types.
  }];

  let parameters = (ins AttributeSelfTypeParameter<"">:$type,
		        "mlir::ArrayAttr":$elts);

  // Define a custom builder for the type; that removes the need to pass in an
  // MLIRContext instance, as it can be inferred from the `type`.
  let builders = [
    AttrBuilderWithInferredContext<(ins "cir::VectorType":$type,
		                        "mlir::ArrayAttr":$elts), [{
      return $_get(type.getContext(), type, elts);
    }]>
  ];

  let assemblyFormat = [{
    `<` $elts `>`
  }];

  // Enable verifier.
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// ConstRecordAttr
//===----------------------------------------------------------------------===//

def CIR_ConstRecordAttr : CIR_ValueLikeAttr<"ConstRecord", "const_record"> {
  let summary = "Represents a constant record";
  let description = [{
    Effectively supports "struct-like" constants. It's must be built from
    an `mlir::ArrayAttr` instance where each element is a typed attribute
    (`mlir::TypedAttribute`).

    These must be initialized with a set of types that exactly match the type of
    the attribute, with one exception: flexible array members. If the last
    member of a struct type or a member of a union type is a zero-length array,
    the `ConstRecordAttr` may initialize it with a larger array of the same
    element type. This is necessary to support global and static storage
    duration variables that use the flexible array member functionality.

    Example:
    ```
    cir.global external @rgb2 = #cir.const_record<{#cir.int<0> : !s8i,
        #cir.int<5> : !s64i, #cir.ptr<null> : !cir.ptr<!s8i>
      }> : !cir.struct<{data !s8i, data !s64i, data !cir.ptr<!s8i>}>
    ```
  }];

  let parameters = (ins AttributeSelfTypeParameter<"">:$type,
                        "mlir::ArrayAttr":$members);

  let builders = [
    AttrBuilderWithInferredContext<(ins "cir::RecordType":$type,
                                        "mlir::ArrayAttr":$members), [{
      return $_get(type.getContext(), type, members);
    }]>
  ];

  let assemblyFormat = [{
    `<` custom<RecordMembers>($members) `>`
  }];

  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// ConstPtrAttr
//===----------------------------------------------------------------------===//

def CIR_ConstPtrAttr : CIR_ValueLikeAttr<"ConstPtr", "ptr"> {
  let summary = "Holds a constant pointer value";
  let parameters = (ins
    AttributeSelfTypeParameter<"", "::cir::PointerType">:$type,
    "mlir::IntegerAttr":$value);
  let description = [{
    A pointer attribute is a literal attribute that represents an integral
    value of a pointer type.
  }];
  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "mlir::IntegerAttr":$value), [{
      return $_get(type.getContext(), mlir::cast<cir::PointerType>(type),
                   value);
    }]>
  ];
  let extraClassDeclaration = [{
    bool isNullValue() const { return getValue().getInt() == 0; }
  }];

  let assemblyFormat = [{
    `<` custom<ConstPtr>($value) `>`
  }];
}

//===----------------------------------------------------------------------===//
// DataMemberAttr
//===----------------------------------------------------------------------===//

def CIR_DataMemberAttr : CIR_ValueLikeAttr<"DataMember", "data_member"> {
  let summary = "Holds a constant data member pointer value";
  let parameters = (ins AttributeSelfTypeParameter<
                            "", "cir::DataMemberType">:$type,
                        OptionalParameter<
                            "mlir::DenseI32ArrayAttr">:$member_path);
  let description = [{
    A data member attribute is a literal attribute that represents a constant
    pointer-to-data-member value.

    The `member_path` parameter is a GEP-like sequence of field indices
    navigating from `classTy` down to the pointed-to member.  An absent
    `member_path` represents a null pointer-to-data-member.

    Examples:
    ```
    // int Point::*p = &Point::z  (z is field 2)
    #cir.data_member<[2]> : !cir.data_member<!s32i in !rec_Point>

    // int Derived::*p = &Derived::x  (Base subobject at [0], x at [0])
    #cir.data_member<[0, 0]> : !cir.data_member<!s32i in !rec_Derived>

    // null
    #cir.data_member<null> : !cir.data_member<!s32i in !rec_Point>
    ```
  }];

  let builders = [
    // Null pointer-to-data-member.
    AttrBuilderWithInferredContext<(ins "cir::DataMemberType":$type), [{
      return $_get(type.getContext(), type, mlir::DenseI32ArrayAttr{});
    }]>,
    // Non-null pointer-to-data-member with an explicit field-index path.
    AttrBuilderWithInferredContext<(ins "cir::DataMemberType":$type,
                                       "llvm::ArrayRef<int32_t>":$path), [{
      return $_get(type.getContext(), type,
                   mlir::DenseI32ArrayAttr::get(type.getContext(), path));
    }]>,
    // Pointer-to-data-member reusing an existing path attribute.
    AttrBuilderWithInferredContext<(ins "cir::DataMemberType":$type,
                                       "mlir::DenseI32ArrayAttr":$member_path),
                                  [{
      return $_get(type.getContext(), type, member_path);
    }]>,
  ];

  // This attribute gets lowered during CXXABILowering.
  let hasAttrToValueLowering = 0;

  let genVerifyDecl = 1;

  let assemblyFormat = [{
    `<` custom<DataMemberPath>($member_path) `>`
  }];

  let extraClassDeclaration = [{
    bool isNullPtr() const { return !getMemberPath(); }
    llvm::ArrayRef<int32_t> getPath() const {
      assert(!isNullPtr() && "getPath() called on null data member pointer");
      return getMemberPath().asArrayRef();
    }
  }];
}

//===----------------------------------------------------------------------===//
// DataMemberOffsetAttr
//===----------------------------------------------------------------------===//

def CIR_DataMemberOffsetAttr
    : CIR_ValueLikeAttr<"DataMemberOffset", "data_member_offset"> {
  let summary = "Constant pointer-to-data-member given by a byte offset";
  let parameters = (ins AttributeSelfTypeParameter<
                            "", "cir::DataMemberType">:$type,
                        "uint64_t":$offset);
  let description = [{
    Like `#cir.data_member`, this is a literal attribute representing a constant
    (non-null) pointer-to-data-member value.  It is used for members that are
    not laid out in the CIR record and therefore have no field-index path -- in
    particular `[[no_unique_address]]` empty fields.  The concrete byte offset
    of the member within the class is stored directly.

    Example:
    ```
    // Empty S::*p = &S::e  (e is a no_unique_address empty field at byte 1)
    #cir.data_member_offset<1> : !cir.data_member<!rec_Empty in !rec_S>
    ```
  }];

  let builders = [
    AttrBuilderWithInferredContext<(ins "cir::DataMemberType":$type,
                                       "uint64_t":$offset), [{
      return $_get(type.getContext(), type, offset);
    }]>,
  ];

  // This attribute gets lowered during CXXABILowering.
  let hasAttrToValueLowering = 0;

  let assemblyFormat = [{
    `<` $offset `>`
  }];
}

//===----------------------------------------------------------------------===//
// MethodAttr
//===----------------------------------------------------------------------===//

def CIR_MethodAttr : CIR_ValueLikeAttr<"Method", "method"> {
  let summary = "Holds a constant pointer-to-member-function value";
  let description = [{
    A method attribute is a literal attribute that represents a constant
    pointer-to-member-function value.

    If the member function is a non-virtual function, the `symbol` parameter
    gives the global symbol for the non-virtual member function.

    If the member function is a virtual function, the `vtable_index` parameter
    gives the index of the vtable entry corresponding to the virtual member
    function, counted from the address point.

    `symbol` and `vtable_index` cannot be present at the same time. If both of
    `symbol` and `vtable_index` are not present, the attribute represents a
    null pointer constant.

    Examples:
    ```
    // Non-virtual method
    %0 = cir.const #cir.method<@_ZN1S2m1Ei> :
             !cir.method<!cir.func<(!s32i)> in !rec_S>

    // Virtual method
    %1 = cir.const #cir.method<vtable_index = 1> :
             !cir.method<!cir.func<(!s32i)> in !rec_S>

    // Null method pointer
    %0 = cir.const #cir.method<null> :
             !cir.method<!cir.func<(!s32i)> in !rec_S>
    ```
  }];

  let parameters = (ins AttributeSelfTypeParameter<
                            "", "cir::MethodType">:$type,
                        OptionalParameter<
                            "std::optional<mlir::FlatSymbolRefAttr>">:$symbol,
                        OptionalParameter<
                            "std::optional<uint64_t>">:$vtable_index);

  let builders = [
    AttrBuilderWithInferredContext<(ins "cir::MethodType":$type), [{
      return $_get(type.getContext(), type, std::nullopt, std::nullopt);
    }]>,
    AttrBuilderWithInferredContext<(ins "cir::MethodType":$type,
                                        "mlir::FlatSymbolRefAttr":$symbol), [{
      return $_get(type.getContext(), type, symbol, std::nullopt);
    }]>,
    AttrBuilderWithInferredContext<(ins "cir::MethodType":$type,
                                        "uint64_t":$vtable_index), [{
      return $_get(type.getContext(), type, std::nullopt, vtable_index);
    }]>,
  ];

  // This attribute gets lowered during CXXABILowering
  let hasAttrToValueLowering = 0;

  let hasCustomAssemblyFormat = 1;

  let genVerifyDecl = 1;

  let extraClassDeclaration = [{
    bool isNull() const {
      return !getSymbol().has_value() && !getVtableIndex().has_value();
    }

    bool isVirtual() const {
      return getVtableIndex().has_value();
    }
  }];
}

//===----------------------------------------------------------------------===//
// CmpThreeWayInfoAttr
//===----------------------------------------------------------------------===//

def CIR_CmpOrdering : CIR_I32Enum<
  "CmpOrdering", "three-way comparison ordering kind", [
    I32EnumCase<"Strong", 0, "strong">,
    I32EnumCase<"Weak", 1, "weak">,
    I32EnumCase<"Partial", 2, "partial">
]>;

def CIR_CmpThreeWayInfoAttr : CIR_Attr<"CmpThreeWayInfo", "cmp3way_info"> {
  let summary = "Holds information about a three-way comparison operation";
  let description = [{
    The `#cmpinfo` attribute contains information about a three-way
    comparison operation `cir.cmp3way`.

    The `ordering` parameter gives the ordering kind of the three-way comparison
    operation: strong ordering, weak ordering, or partial ordering. Strong and
    weak orderings are both total orderings (i.e. every two elements are comparable),
    while partial orderings can have incomparable elements.

    Given the two input operands of the three-way comparison operation `lhs` and
    `rhs`, the `lt`, `eq`, `gt`, and `unordered` parameters gives the result
    value that should be produced by the three-way comparison operation when the
    ordering between `lhs` and `rhs` is `lhs < rhs`, `lhs == rhs`, `lhs > rhs`,
    or neither, respectively.

    Example:

    ```
    !s32i = !cir.int<s, 32>

    #cmpinfo_partial_ltn1eq0gt1unn127 = #cir.cmp3way_info<partial, lt = -1, eq = 0, gt = 1, unordered = -127>
    #cmpinfo_strong_ltn1eq0gt1 = #cir.cmp3way_info<strong, lt = -1, eq = 0, gt = 1>

    %0 = cir.const #cir.int<0> : !s32i
    %1 = cir.const #cir.int<1> : !s32i
    %2 = cir.cmp3way(%0 : !s32i, %1, #cmpinfo_strong_ltn1eq0gt1) : !s8i

    %3 = cir.const #cir.fp<0.0> : !cir.float
    %4 = cir.const #cir.fp<1.0> : !cir.float
    %5 = cir.cmp3way(%3 : !cir.float, %4, #cmpinfo_partial_ltn1eq0gt1unn127) : !s8
    ```
  }];

  let parameters = (ins
    EnumParameter<CIR_CmpOrdering>:$ordering,
    "int64_t":$lt, "int64_t":$eq, "int64_t":$gt,
    OptionalParameter<"std::optional<int64_t>">:$unordered
  );

  let builders = [
    AttrBuilder<(ins "CmpOrdering":$ordering, "int64_t":$lt, "int64_t":$eq,
                     "int64_t":$gt), [{
      return $_get($_ctxt, ordering, lt, eq, gt, std::nullopt);
    }]>,
    AttrBuilder<(ins "int64_t":$lt, "int64_t":$eq, "int64_t":$gt,
                     "int64_t":$unordered), [{
      return $_get($_ctxt, CmpOrdering::Partial, lt, eq, gt, unordered);
    }]>,
  ];

  let extraClassDeclaration = [{
    /// Get attribute alias name for this attribute.
    std::string getAlias() const;
  }];

  let assemblyFormat = [{
    `<`
      $ordering `,`
      `lt` `=` $lt `,`
      `eq` `=` $eq `,`
      `gt` `=` $gt
      (`,` `unordered` `=` $unordered^)?
    `>`
  }];

  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// FenvAttr
//===----------------------------------------------------------------------===//

def CIR_FPDynamicRoundingMode : CIR_I32Enum<
    "FPDynamicRoundingMode", "floating-point dynamic rounding mode", [
  I32EnumCase<"ToNearest", 0, "tonearest">,
  I32EnumCase<"Downward", 1, "downward">,
  I32EnumCase<"Upward", 2, "upward">,
  I32EnumCase<"UpwardZero", 3, "upwardzero">,
  I32EnumCase<"ToNearestAway", 4, "tonearestaway">,
  I32EnumCase<"Unknown", 7, "unknown">
]> {
  let description = [{
    The known dynamic rounding mode at the point the instruction is executed.
    If the actual dynamic rounding mode differs from this value, the behavior
    is undefined.
  }];
}

def CIR_FPExceptionMode : CIR_I32Enum<
    "FPExceptionMode", "floating-point exception mode", [
  I32EnumCase<"Unknown", 0, "unknown">,
  I32EnumCase<"Masked", 1, "masked">,
  I32EnumCase<"Unmasked", 2, "unmasked">
]> {
  let description = [{
    The known floating-point exception mode at the point the instruction is
    executed. If the actual exception mode differs from this value, the
    behavior is undefined.
  }];
}

def CIR_FenvAttr : CIR_Attr<"Fenv", "fenv"> {
  let summary = "Describes floating-point environment constraints";
  let description = [{
    The `#cir.fenv` attribute describes constraints on the floating-point
    handling of a floating-point operation. It is attached to floating-point
    operations to capture rounding and exception behavior.

    - `dynamic_rounding_mode`: the known dynamic rounding mode at the point the
      instruction is executed. Otherwise the behavior is undefined.
    - `except_mode`: the known exception mode at the point the instruction is
      executed. Otherwise the behavior is undefined.
    - `strict_except`: if `false`, any case that would produce an FP exception
      produces it non-deterministically instead (i.e. it may or may not occur).
      This means the FP status is written non-deterministically, and, if
      exceptions are unmasked, the instruction traps non-deterministically.

    Each parameter defaults to its value in the default floating-point
    environment: `dynamic_rounding_mode` to `tonearest`, `except_mode` to
    `masked`, and `strict_except` to `false`. A parameter that has its default
    value is not printed, so `#cir.fenv<>` is the default environment.

    An operation without the attribute is not constrained. An operation that
    carries it is constrained, even when the attribute is `#cir.fenv<>`: it is
    modelled as reading and writing the floating-point environment, so
    transformations that respect memory effects do not move it across
    operations that change the environment or read the status flags.

    Example:
    ```
    #cir.fenv<dynamic_rounding_mode = upward, except_mode = unknown,
              strict_except = true>
    ```
  }];

  let parameters = (ins
    DefaultValuedParameter<"cir::FPDynamicRoundingMode",
                           "cir::FPDynamicRoundingMode::ToNearest">
        :$dynamic_rounding_mode,
    DefaultValuedParameter<"cir::FPExceptionMode",
                           "cir::FPExceptionMode::Masked">:$except_mode,
    DefaultValuedParameter<"bool", "false">:$strict_except);

  let assemblyFormat = [{
    `<` struct($dynamic_rounding_mode, $except_mode, $strict_except) `>`
  }];

  let extraClassDeclaration = [{
    /// Whether exceptions are masked and not strict. The operation then
    /// cannot trap and need not raise its exception flags.
    bool canIgnoreExceptions() const {
      return getExceptMode() == cir::FPExceptionMode::Masked &&
             !getStrictExcept();
    }
  }];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// CIR_FlagParam
//===----------------------------------------------------------------------===//

/// A simple UnitAttr wrapper so that an attributes parameter can print JUST its
/// name and be used with the ($keyword^)? syntax in assemblyFormat.
class CIR_FlagParam<string keyword> : OptionalParameter<"mlir::UnitAttr"> {
  let printer = "$_printer << \"" # keyword # "\"";
  let parser = "[&]() -> ::mlir::FailureOr<::mlir::UnitAttr> {\n"
               "  if (::mlir::succeeded($_parser.parseOptionalKeyword(\""
               # keyword # "\")))\n"
               "    return ::mlir::UnitAttr::get($_ctxt);\n"
               "  return ::mlir::UnitAttr();\n"
               "}()";
}

//===----------------------------------------------------------------------===//
// LoopUnrollMode
//===----------------------------------------------------------------------===//

def CIR_LoopUnrollMode : CIR_I32Enum<
    "LoopUnrollMode", "loop unrolling mode", [
  I32EnumCase<"Enable", 0, "enable">,
  I32EnumCase<"Disable", 1, "disable">,
  I32EnumCase<"Full", 2, "full">
]> {
  let description = [{
    How a loop is unrolled (or unrolled and jammed): `enable` asks for the
    optimizer to unroll the loop, `disable` forbids it, and `full` asks for it
    to be unrolled completely.
  }];
}

//===----------------------------------------------------------------------===//
// LoopHintAttr
//===----------------------------------------------------------------------===//

def CIR_LoopHintAttr : CIR_Attr<"LoopHint", "loop_hint"> {
  let summary = "Optimizer hints and guarantees attached to a loop";
  let description = [{
    The `#cir.loop_hint` attribute carries per-loop information for the
    optimizer: the forward-progress guarantee and the hints from
    `#pragma clang loop`, `#pragma unroll`, `[[clang::code_align]]` and their
    OpenCL and HLSL spellings. It is attached to the loop operations
    (`cir.for`, `cir.while`, `cir.do`).

    - `must_progress`: the loop must eventually terminate or have an
      observable side effect (the forward-progress guarantee of C++11 and
      later, and C11 loops with a non-constant condition).
    - `vectorize_enable`: force vectorization on/off.
    - `vectorize_width`: the vectorization factor. A width of 1 disables
      vectorization.
    - `vectorize_scalable`: whether the vectorization factor is
      scalable, or explicitly fixed.
    - `vectorize_predicate`: enable or disable predicated vectorization.
    - `interleave_count`: the interleave count. A count of 1 disables
      interleaving.
    - `unroll`: The unrolling mode: enable, disable, or full.
    - `unroll_count`: the unroll factor.
    - `unroll_and_jam`: the unroll-and-jam mode: enable, disable, or full.
    - `distribute`: enable or disable loop distribution.
    - `pipeline_disabled`: disable software pipelining.
    - `pipeline_initiation_interval`: the pipelining initiation interval.
    - `licm_disabled`: disable loop-invariant code motion.
    - `parallel`: the loop's iterations are independent, so its memory
      accesses are parallel accesses.
    - `code_align`: the alignment of the loop, in bytes.
    - `vectorized`: the loop is the result of vectorizing another one. This is
      only valid on the hints in `unroll_and_jam_inner`.
    - `unroll_and_jam_inner`: only valid when the loop is unrolled and jammed.
      It holds the hints that apply to the first loop inside of this one after
      it has been jammed. That loop's own hints only have what happens before
      the jam.

    Example:
    ```
    #cir.loop_hint<>
    #cir.loop_hint< must_progress>
    #cir.loop_hint< must_progress vectorize_enable = true interleave_count = 2
                    unroll_count = 4>
    #cir.loop_hint< must_progress unroll_and_jam = enable
                    unroll_and_jam_inner = #cir.loop_hint< unroll_count = 4>>
    ```
  }];

  let parameters = (ins
    CIR_FlagParam<"must_progress">:$must_progress,
    OptionalParameter<"mlir::BoolAttr">:$vectorize_enable,
    OptionalParameter<"uint32_t">:$vectorize_width,
    OptionalParameter<"mlir::BoolAttr">:$vectorize_scalable,
    OptionalParameter<"mlir::BoolAttr">:$vectorize_predicate,
    OptionalParameter<"uint32_t">:$interleave_count,
    OptionalParameter<"std::optional<cir::LoopUnrollMode>">:$unroll,
    OptionalParameter<"uint32_t">:$unroll_count,
    OptionalParameter<"std::optional<cir::LoopUnrollMode>">:$unroll_and_jam,
    OptionalParameter<"uint32_t">:$unroll_and_jam_count,
    OptionalParameter<"mlir::BoolAttr">:$distribute,
    CIR_FlagParam<"pipeline_disabled">:$pipeline_disabled,
    OptionalParameter<"uint32_t">:$pipeline_initiation_interval,
    CIR_FlagParam<"licm_disabled">:$licm_disabled,
    CIR_FlagParam<"parallel">:$parallel,
    OptionalParameter<"uint32_t">:$code_align,
    CIR_FlagParam<"vectorized">:$vectorized,
    // This is a LoopHintAttr, but the attribute can't have a parameter of its
    // own type, so this is checked by the verifier.
    OptionalParameter<"mlir::Attribute">:$unroll_and_jam_inner);

  let genVerifyDecl = 1;

  let assemblyFormat = [{
    `<`
      (` ` $must_progress^)?
      (` ` `vectorize_enable` `=` $vectorize_enable^)?
      (` ` `vectorize_width` `=` $vectorize_width^)?
      (` ` `vectorize_scalable` `=` $vectorize_scalable^)?
      (` ` `vectorize_predicate` `=` $vectorize_predicate^)?
      (` ` `interleave_count` `=` $interleave_count^)?
      (` ` `unroll` `=` $unroll^)?
      (` ` `unroll_count` `=` $unroll_count^)?
      (` ` `unroll_and_jam` `=` $unroll_and_jam^)?
      (` ` `unroll_and_jam_count` `=` $unroll_and_jam_count^)?
      (` ` `distribute` `=` $distribute^)?
      (` ` $pipeline_disabled^)?
      (` ` `pipeline_initiation_interval` `=` $pipeline_initiation_interval^)?
      (` ` $licm_disabled^)?
      (` ` $parallel^)?
      (` ` `code_align` `=` $code_align^)?
      (` ` $vectorized^)?
      (` ` `unroll_and_jam_inner` `=` $unroll_and_jam_inner^)?
    `>`
  }];

  let extraClassDeclaration = [{
    /// Returns true if no hint is set, in which case the attribute has no
    /// information and there is no reason to use it. Every parameter is
    /// unset when it is null, empty or 0, so this must name all of them.
    bool isEmpty() const {
      return !getMustProgress() && !getVectorizeEnable() &&
             !getVectorizeWidth() && !getVectorizeScalable() &&
             !getVectorizePredicate() && !getInterleaveCount() &&
             !getUnroll() && !getUnrollCount() && !getUnrollAndJam() &&
             !getUnrollAndJamCount() && !getDistribute() &&
             !getPipelineDisabled() && !getPipelineInitiationInterval() &&
             !getLicmDisabled() && !getParallel() && !getCodeAlign() &&
             !getVectorized() && !getUnrollAndJamInner();
    }

    /// The hints for the first loop inside of this one, after this one has
    /// been unrolled and jammed. Null if there are none.
    cir::LoopHintAttr getUnrollAndJamInnerHints() const {
      return mlir::cast_or_null<cir::LoopHintAttr>(getUnrollAndJamInner());
    }
  }];

  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// FastMathFlagsAttr
//===----------------------------------------------------------------------===//

def CIR_FMFnone     : I32BitEnumAttrCaseNone<"none">;
def CIR_FMFnnan     : I32BitEnumAttrCaseBit<"nnan", 0>;
def CIR_FMFninf     : I32BitEnumAttrCaseBit<"ninf", 1>;
def CIR_FMFnsz      : I32BitEnumAttrCaseBit<"nsz", 2>;
def CIR_FMFarcp     : I32BitEnumAttrCaseBit<"arcp", 3>;
def CIR_FMFcontract : I32BitEnumAttrCaseBit<"contract", 4>;
def CIR_FMFafn      : I32BitEnumAttrCaseBit<"afn", 5>;
def CIR_FMFreassoc  : I32BitEnumAttrCaseBit<"reassoc", 6>;
def CIR_FMFfast     : I32BitEnumAttrCaseGroup<"fast", [
  CIR_FMFnnan, CIR_FMFninf, CIR_FMFnsz, CIR_FMFarcp, CIR_FMFcontract,
  CIR_FMFafn, CIR_FMFreassoc
]>;

def CIR_FastMathFlags : CIR_I32BitEnum<
    "FastMathFlags", "fast-math flags", [
  CIR_FMFnone, CIR_FMFnnan, CIR_FMFninf, CIR_FMFnsz, CIR_FMFarcp,
  CIR_FMFcontract, CIR_FMFafn, CIR_FMFreassoc, CIR_FMFfast
]> {
  let description = [{
    Describes fast-math flags for CIR operations. This attribute is shared by
    operations with floating-point semantics and is not specific to LLVM intrinsic
    calls.
  }];

  let separator = ", ";
  let printBitEnumPrimaryGroups = 1;
}

def CIR_FastMathFlagsAttr : CIR_EnumAttr<CIR_FastMathFlags, "fastmath">;

//===----------------------------------------------------------------------===//
// OverflowFlags
//===----------------------------------------------------------------------===//

// `nuw` is listed first so the flags print in LLVM IR order, `nuw nsw`.
def CIR_OFNone : I32BitEnumCaseNone<"None", "none">;
def CIR_OFNoSignedWrap : I32BitEnumCaseBit<"NoSignedWrap", 0, "nsw">;
def CIR_OFNoUnsignedWrap : I32BitEnumCaseBit<"NoUnsignedWrap", 1, "nuw">;

def CIR_OverflowFlags : CIR_I32BitEnum<
    "OverflowFlags", "integer overflow flags", [
  CIR_OFNone, CIR_OFNoUnsignedWrap, CIR_OFNoSignedWrap
]> {
  let separator = " ";
}

//===----------------------------------------------------------------------===//
// VTableOffsetAttr
//===----------------------------------------------------------------------===//

def CIR_VTableOffsetAttr : CIR_ValueLikeAttr<"VTableOffset", "vtable_offset"> {
  let summary = "Holds an offset for a vtable entry";
  let parameters = (ins
    AttributeSelfTypeParameter<"", "::cir::VTableEntryType">:$type,
    "int64_t":$value);
  let description = [{
    A `#cir.vtable_offset` is a vtable entry that is not a reference to a symbol
    because it is an offset, such as the offset to top or the offset of a
    virtual base.  It can also be 0 for an entry that is unused.

    Example:

    ```
    #cir.vtable_offset<-8> : !cir.vtable_entry
    ```
  }];
  let assemblyFormat = [{
    `<` $value `>`
  }];
}

//===----------------------------------------------------------------------===//
// GlobalViewAttr
//===----------------------------------------------------------------------===//

def CIR_GlobalViewAttr : CIR_ValueLikeAttr<"GlobalView", "global_view"> {
  let summary = "Provides constant access to a global address";
  let description = [{
    Get constant address of global `symbol` and optionally apply offsets to
    access existing subelements. It provides a way to access globals from other
    global and always produces a pointer.

    The type of the input symbol can be different from `#cir.global_view`
    output type, since a given view of the global might require a static
    cast for initializing other globals.

    A list of indices can be optionally passed and each element subsequently
    indexes underlying types. For `symbol` types like `!cir.array`
    and `!cir.record`, it leads to the constant address of sub-elements, while
    for `!cir.ptr`, an offset is applied. The first index is relative to the
    original symbol type, not the produced one.

    The result type of this attribute may be an integer type. In such a case,
    the pointer to the referenced global is casted to an integer and this
    attribute represents the casted result.

    Example:

    ```
      cir.global external @s = @".str2": !cir.ptr<!s8i>
      cir.global external @x = #cir.global_view<@s> : !cir.ptr<!s8i>
      cir.global external @s_addr = #cir.global_view<@s> : !s64i

      cir.global external @rgb = #cir.const_array<[#cir.int<0> : !s8i,
          #cir.int<-23> : !s8i, #cir.int<33> : !s8i]> : !cir.array<!s8i x 3>
      cir.global external @elt_ptr = #cir.global_view<@rgb, [1]> : !cir.ptr<!s8i>
    ```

    Note, that unlike LLVM IR's gep instruction, CIR doesn't add the leading
    zero index when it's known to be constant zero, e.g. for pointers, i.e. we
    use indexes exactly to access sub elements or for the offset. The leading
    zero index is added later in the lowering.

    Example:
    ```
    struct A {
      int a;
    };

    struct B:  virtual A {
      int b;
    };
    ```
    `address_point` marks a vtable address point: `symbol` is a vtable and
    `indices` are the vtable within the group and the address point within
    it. As in classic codegen, it lowers to an `inbounds` GEP whose `inrange`
    spans that one vtable.

    VTT for B in CIR:
    ```
    cir.global linkonce_odr @_ZTT1B = #cir.const_array<[
              #cir.global_view<@_ZTV1B, [0 : i32, 3 : i32], address_point>
                   : !cir.ptr<!u8i>]> : !cir.array<!cir.ptr<!u8i> x 1>
    ```
    VTT for B in LLVM IR:
    ```
    @_ZTT1B = linkonce_odr global [1 x ptr] [ptr getelementptr inbounds
              inrange(-24, 0) (i8, ptr @_ZTV1B, i64 24)], align 8
    ```
  }];

  let parameters = (ins AttributeSelfTypeParameter<"">:$type,
                        "mlir::FlatSymbolRefAttr":$symbol,
                        OptionalParameter<"mlir::ArrayAttr">:$indices,
                        DefaultValuedParameter<"bool", "false">:$address_point);

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "mlir::FlatSymbolRefAttr":$symbol,
                                        CArg<"mlir::ArrayAttr", "{}">:$indices,
                                        CArg<"bool", "false">:$addressPoint), [{
      return $_get(type.getContext(), type, symbol, indices, addressPoint);
    }]>
  ];

  // let genVerifyDecl = 1;
  let assemblyFormat = [{
    `<`
      $symbol
      (`,` $indices^)?
      (`,` `address_point` $address_point^)?
    `>`
  }];
}

//===----------------------------------------------------------------------===//
// GlobalOffsetAttr
//===----------------------------------------------------------------------===//

def CIR_GlobalOffsetAttr : CIR_ValueLikeAttr<"GlobalOffset", "global_offset"> {
  let summary = "Provides constant access to a byte offset from a global";
  let description = [{
    Get the constant address that is `offset` bytes away from the address of
    global `symbol`. Like `#cir.global_view`, it provides a way to access
    globals from other globals and always produces a pointer, and the type of
    the referenced symbol may differ from the type of the attribute.

    Whereas `#cir.global_view` navigates the type of the symbol using
    subelement indices, this attribute describes a flat displacement in bytes.
    It is used for the addresses that cannot be described by subelement
    indices, namely addresses outside of the referenced object, such as the
    one-past-the-end address of a record, and addresses that do not fall on a
    subelement boundary. This mirrors the byte offset that classic codegen
    applies to every constant lvalue.

    Example:

    ```
    struct S { int x; };
    S s;
    S *p = &s + 1;
    ```

    produces

    ```
    cir.global external @p = #cir.global_offset<@s, 4> : !cir.ptr<!rec_S>
    ```

    which lowers to

    ```
    @p = global ptr getelementptr (i8, ptr @s, i64 4)
    ```

    The optional `inbounds` marks the address as being inside of the object, as
    classic codegen does for the address point of the vtable of the runtime that
    a type_info refers to in the relative layout, and the lowering marks the GEP
    inbounds.
  }];

  let parameters = (ins AttributeSelfTypeParameter<"">:$type,
                        "mlir::FlatSymbolRefAttr":$symbol,
                        "int64_t":$offset,
                        DefaultValuedParameter<"bool", "false">:$inbounds);

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "mlir::FlatSymbolRefAttr":$symbol,
                                        "int64_t":$offset,
                                        CArg<"bool", "false">:$inbounds), [{
      return $_get(type.getContext(), type, symbol, offset, inbounds);
    }]>
  ];

  let assemblyFormat = [{
    `<` $symbol `,` $offset (`,` `inbounds` $inbounds^)? `>`
  }];
}

//===----------------------------------------------------------------------===//
// VTableAttr
//===----------------------------------------------------------------------===//

def CIR_VTableAttr : CIR_ValueLikeAttr<"VTable", "vtable"> {
  let summary = "Represents a C++ vtable";
  let description = [{
    Wraps a #cir.const_record containing one or more vtable arrays.

    In most cases, the anonymous record type wrapped by this attribute will
    contain a single array corresponding to the vtable for one class. However,
    in the case of multiple inheritence, the anonymous structure may contain
    multiple arrays, each of which is a vtable.

    The `address_points` parameter holds the `#cir.address_point` object for
    each entry in the vtable array. The address point is the 'split' location
    between the offset/RTTI components and the virtual table elements.

    Example 1 (single vtable):
    ```
    cir.global linkonce_odr @_ZTV6Mother =
      #cir.vtable<{
        #cir.const_array<[
          #cir.ptr<null> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZTI6Mother> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZN6Mother9MotherFooEv> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZN6Mother10MotherFoo2Ev> : !cir.ptr<!u8i>
        ]> : !cir.array<!cir.ptr<!u8i> x 4>
      }, address_points = [<index = 0, offset = 2>]> : !rec_anon_struct1
    ```

    Example 2 (multiple vtables):
    ```
    cir.global linkonce_odr @_ZTV5Child =
      #cir.vtable<{
        #cir.const_array<[
          #cir.ptr<null> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZTI5Child> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZN5Child9MotherFooEv> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZN6Mother10MotherFoo2Ev> : !cir.ptr<!u8i>
        ]> : !cir.array<!cir.ptr<!u8i> x 4>,
        #cir.const_array<[
          #cir.ptr<-8 : i64> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZTI5Child> : !cir.ptr<!u8i>,
          #cir.global_view<@_ZN6Father9FatherFooEv> : !cir.ptr<!u8i>
        ]> : !cir.array<!cir.ptr<!u8i> x 3>
      }, address_points = [<index = 0, offset = 2>, <index = 1, offset = 2>]> : !rec_anon_struct2
    ```
  }];

  // `data` is a const record with one element, containing an array of
  // vtable information.
  let parameters = (ins
    AttributeSelfTypeParameter<"">:$type,
    "mlir::ArrayAttr":$data,
    "mlir::ArrayAttr":$address_points
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "mlir::ArrayAttr":$data,
                                        "mlir::ArrayAttr":$address_points), [{
      return $_get(type.getContext(), type, data, address_points);
    }]>
  ];

  let genVerifyDecl = 1;
  let assemblyFormat = [{
    `<` custom<RecordMembers>($data) `,` `address_points` `=`
    $address_points `>`
  }];
}

//===----------------------------------------------------------------------===//
// DynamicCastInfoAttr
//===----------------------------------------------------------------------===//

def CIR_DynamicCastInfoAttr : CIR_Attr<"DynamicCastInfo", "dyn_cast_info"> {
  let summary = "ABI specific information about a dynamic cast";
  let description = [{
    Provide ABI specific information about a dynamic cast operation.

    The `src_rtti` and the `dest_rtti` parameters give the RTTI of the source
    record type and the destination record type, respectively.

    The `runtime_func` parameter gives the `__dynamic_cast` function which is
    provided by the runtime. The `bad_cast_func` parameter gives the
    `__cxa_bad_cast` function which is also provided by the runtime.

    The `offset_hint` parameter gives the hint value that should be passed to
    the `__dynamic_cast` runtime function.
  }];

  let parameters = (ins
    CIR_GlobalViewAttr:$src_rtti,
    CIR_GlobalViewAttr:$dest_rtti,
    "mlir::FlatSymbolRefAttr":$runtime_func,
    "mlir::FlatSymbolRefAttr":$bad_cast_func,
    CIR_IntAttr:$offset_hint
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins
                                    "GlobalViewAttr":$src_rtti,
                                    "GlobalViewAttr":$dest_rtti,
                                    "mlir::FlatSymbolRefAttr":$runtime_func,
                                    "mlir::FlatSymbolRefAttr":$bad_cast_func,
                                    "IntAttr":$offset_hint), [{
      return $_get(src_rtti.getContext(), src_rtti, dest_rtti, runtime_func,
                   bad_cast_func, offset_hint);
    }]>,
  ];

  let genVerifyDecl = 1;
  let assemblyFormat = [{
    `<`
      struct(qualified($src_rtti),
             qualified($dest_rtti),
             $runtime_func,
             $bad_cast_func,
             qualified($offset_hint))
    `>`
  }];

  let extraClassDeclaration = [{
    /// Get attribute alias name for this attribute.
    std::string getAlias() const;
  }];
}

//===----------------------------------------------------------------------===//
// LangAddressSpaceAttr
//===----------------------------------------------------------------------===//

def CIR_LangAddressSpaceAttr : CIR_EnumAttr<CIR_LangAddressSpace,
                                            "lang_address_space", [
    DeclareAttrInterfaceMethods<MemorySpaceAttrInterface>
]> {
  let summary = "Represents a language address space";
  let description = [{
    Encodes the semantic address spaces defined by the front-end language
    (e.g. `__shared__`, `__constant__`, `__local__`). Values are stored using the
    `cir::LangAddressSpace` enum, keeping the representation compact and
    preserving the qualifier until it is mapped onto target/LLVM address-space
    numbers.

    Example:
    ```
    !cir.ptr<!s32i, lang_address_space(offload_local)>
    cir.global constant external lang_address_space(offload_constant)
    ```
  }];

  let builders = [
    AttrBuilder<(ins "clang::LangAS":$langAS), [{
      return $_get($_ctxt, cir::toCIRLangAddressSpace(langAS));
    }]>
  ];

  let defaultValue = "cir::LangAddressSpace::Default";

  let extraClassDeclaration = [{
    unsigned getAsUnsignedValue() const;
  }];

  let extraClassDefinition = [{
    unsigned $cppClass::getAsUnsignedValue() const {
      return static_cast<unsigned>(getValue());
    }
  }];
}

// Used by OpenCL kernel argument metadata for the addr_space field.
def CIR_LangAddressSpaceArrayAttr
    : CIR_TypedArrayAttrBase<CIR_LangAddressSpaceAttr,
                             "language address space array attribute">;

//===----------------------------------------------------------------------===//
// TargetAddressSpaceAttr
//===----------------------------------------------------------------------===//

def CIR_TargetAddressSpaceAttr : CIR_Attr< "TargetAddressSpace",
                                         "target_address_space", [
    DeclareAttrInterfaceMethods<MemorySpaceAttrInterface>
  ]> {
  let summary = "Represents a target-specific numeric address space";
  let description = [{
    The TargetAddressSpaceAttr represents a target-specific numeric address space,
    corresponding to the LLVM IR `addrspace` qualifier and the clang
     `address_space` attribute.
    
    A value of zero represents the default address space. The semantics of non-zero
    address spaces are target-specific.

    Example:
    ```
    // Target-specific numeric address spaces
    !cir.ptr<!s32i, addrspace(target<1>)>
    !cir.ptr<!s32i, addrspace(target<10>)>
    ```
  }];

  let parameters = (ins "unsigned":$value);
  let assemblyFormat = "`<` `target` `<` $value `>` `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// PtrSpecAttr
//===----------------------------------------------------------------------===//

def CIR_PtrSpecAttr : CIR_Attr<"PtrSpec", "ptr_spec"> {
  let summary = "!cir.ptr data layout spec";
  let description = [{
    Pointer data layout for `!cir.ptr`: `size`, `abi` and `preferred` are
    required bitwidths; `index` is the optional bitwidth for index
    computations, defaulting to `size`. All present values must be divisible
    by 8, with `preferred` >= `abi`.

    This is the CIR-native analogue of the ptr dialect's `#ptr.spec`; a
    native attribute keeps CIR's data-layout queries free of any ptr-dialect
    dependency.

    Used as the value of the `!cir.ptr<!cir.void>`-keyed data-layout entry:

    ```mlir
    #dlti.dl_spec<!cir.ptr<!cir.void> =
        #cir.ptr_spec<size = 64, abi = 64, preferred = 64>>
    ```
  }];
  let parameters = (ins
    "uint32_t":$size,
    "uint32_t":$abi,
    "uint32_t":$preferred,
    DefaultValuedParameter<"uint32_t", "kOptionalSpecValue">:$index
  );
  let skipDefaultBuilders = 1;
  let builders = [
    AttrBuilder<(ins "uint32_t":$size, "uint32_t":$abi, "uint32_t":$preferred,
                     CArg<"uint32_t", "kOptionalSpecValue">:$index), [{
      return $_get($_ctxt, size, abi, preferred, index);
    }]>
  ];
  let assemblyFormat = "`<` struct(params) `>`";
  let extraClassDeclaration = [{
    /// Sentinel value marking the optional `index` parameter as unset.
    static constexpr uint32_t kOptionalSpecValue =
        std::numeric_limits<uint32_t>::max();
  }];
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// BitIntSpecAttr
//===----------------------------------------------------------------------===//

def CIR_BitIntSpecAttr : CIR_Attr<"BitIntSpec", "bitint_spec"> {
  let summary = "!cir.int _BitInt data layout spec";
  let description = [{
    Upper bound, in bits, on the language alignment of a `_BitInt`. This is
    `TargetInfo::getBitIntMaxAlign()`. The language alignment of `_BitInt(N)`
    is `min(PowerOf2Ceil(N), max_align)` bits, and at least one byte. The cap
    does not apply to the `_BitInt`'s ABI alignment, which is the alignment
    of the integer that holds it, or 1 when it is held as bytes.

    Used as the value of the `!cir.int<u, 1, bitint>`-keyed data-layout
    entry. The key names the `_BitInt` class. Its width is not a layout
    input.

    ```mlir
    #dlti.dl_spec<!cir.int<u, 1, bitint> =
        #cir.bitint_spec<max_align = 64>>
    ```
  }];
  let parameters = (ins "uint32_t":$max_align);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// VTableKindAttr
//===----------------------------------------------------------------------===//

def CIR_VTableKind : CIR_I32Enum<"VTableKind", "layout of the C++ vtables", [
    I32EnumCase<"Standard", 0, "standard">,
    I32EnumCase<"Relative", 1, "relative">
]>;

def CIR_VTableKindAttr : CIR_Attr<"VTableKind", "vtable_kind"> {
  let summary = "!cir.vtable_entry data layout spec";
  let description = [{
    The layout kind of a vtable at a module level.  A `standard` layout vtable
    entry is a pointer, and a `relative` layout is a 32-bit offset from the
    address point of the vtable. If not specified, this defaults to `standard`.

    Used as the value of the `!cir.vtable_entry`-keyed data-layout entry.

    ```mlir
    #dlti.dl_spec<!cir.vtable_entry = #cir.vtable_kind<relative>>
    ```
  }];
  let parameters = (ins EnumParameter<CIR_VTableKind>:$kind);
  let assemblyFormat = "`<` $kind `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// VectorSpecAttr
//===----------------------------------------------------------------------===//

def CIR_VectorSpecAttr : CIR_Attr<"VectorSpec", "vector_spec"> {
  let summary = "!cir.vector data layout spec";
  let description = [{
    Upper bound, in bits, on the language alignment of a vector. This is
    `TargetInfo::getMaxVectorAlign()`. The language alignment of a vector is
    its size in bytes rounded up to a power of two, and then at most
    `max_align` bits. The cap does not apply to the vector's ABI alignment,
    which is the alignment of the LLVM vector type it lowers to. A target
    that leaves the maximum at 0 records no entry, and the vector's
    language alignment equals its ABI alignment.

    Used as the value of the `!cir.vector<1 x !cir.int<u, 8>>`-keyed
    data-layout entry. The key names the vector class. Its element type
    and element count are not layout inputs.

    ```mlir
    #dlti.dl_spec<!cir.vector<1 x !cir.int<u, 8>> =
        #cir.vector_spec<max_align = 128>>
    ```
  }];
  let parameters = (ins "uint32_t":$max_align);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// ConstComplexAttr
//===----------------------------------------------------------------------===//

def CIR_ConstComplexAttr : CIR_ValueLikeAttr<"ConstComplex", "const_complex"> {
  let summary = "An attribute that contains a constant complex value";
  let description = [{
    The `#cir.const_complex` attribute contains a constant value of complex
    number type. The `real` parameter gives the real part of the complex number
    and the `imag` parameter gives the imaginary part of the complex number.

    The `real` and `imag` parameters must both reference the same type and must
    be either IntAttr or FPAttr.

    ```
    %ci = #cir.const_complex<#cir.int<1> : !s32i, #cir.int<2> : !s32i>
        : !cir.complex<!s32i>
    %cf = #cir.const_complex<#cir.fp<1.000000e+00> : !cir.float,
        #cir.fp<2.000000e+00> : !cir.float> : !cir.complex<!cir.float>
    ```
  }];

  let parameters = (ins
    AttributeSelfTypeParameter<"", "cir::ComplexType">:$type,
    CIR_AnyIntOrFloatAttr:$real,
    CIR_AnyIntOrFloatAttr:$imag
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::TypedAttr":$real,
                                        "mlir::TypedAttr":$imag), [{
      auto type = cir::ComplexType::get(real.getType());
      return $_get(type.getContext(), type, real, imag);
    }]>,
  ];

  let genVerifyDecl = 1;

  let assemblyFormat = [{
    `<` qualified($real) `,` qualified($imag) `>`
  }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// VisibilityKind
//===----------------------------------------------------------------------===//

def CIR_VisibilityDefault : I32EnumCase<"Default", 0, "default">;
def CIR_VisibilityHidden : I32EnumCase<"Hidden", 1, "hidden">;
def CIR_VisibilityProtected : I32EnumCase<"Protected", 2, "protected">;

def CIR_VisibilityKind : CIR_I32Enum<"VisibilityKind", "C/C++ visibility", [
  CIR_VisibilityDefault,
  CIR_VisibilityHidden,
  CIR_VisibilityProtected
]>;

//===----------------------------------------------------------------------===//
// UnwindTableKind
//===----------------------------------------------------------------------===//
def CIR_UnwindTableKind : CIR_I32Enum<"UnwindTableKind", "Unwind Table Kind", [
  I32EnumCase<"None", 0, "none">,
  I32EnumCase<"Sync", 1, "sync">,
  I32EnumCase<"Async", 2, "async">
]>;

def CIR_UnwindTableKindAttr : CIR_EnumAttr<CIR_UnwindTableKind, "uwtable"> {
  let summary = "Encodes the unwind table kind for a function.";

  let description = [{
    This mirrors the UWTableKindEnum in The LLVM dialect,
    and is passed through to the llvm dialect. According to the LLVM
    documentation:
        The ‘uwtable’ attribute is about the ABI or the user mandating an /
            entry in the unwind table.
  }];
}

//===----------------------------------------------------------------------===//
// FramePointerKind
//===----------------------------------------------------------------------===//

def CIR_FramePointerKind : CIR_I32Enum<"FramePointerKind",
                                       "frame pointer kind", [
  I32EnumCase<"None", 0, "none">,
  I32EnumCase<"NonLeaf", 1, "non_leaf">,
  I32EnumCase<"All", 2, "all">,
  I32EnumCase<"Reserved", 3, "reserved">,
  I32EnumCase<"NonLeafNoReserve", 4, "non_leaf_no_reserve">
]>;

def CIR_FramePointerKindAttr
    : CIR_EnumAttr<CIR_FramePointerKind, "frame_pointer"> {
  let summary = "Encodes the frame pointer kind for a function.";

  let description = [{
    Mirrors the `frame-pointer` function attribute of LLVM IR
    (https://llvm.org/docs/LangRef.html#function-attributes), which tells
    the code generator whether a function should keep its frame pointer.  The
    code generator may keep a frame pointer even when the kind says it can
    be eliminated.

    - `none`: the frame pointer can be eliminated, and its register can be
      used for other purposes.
    - `reserved`: the frame pointer register must either be updated to point
      to a valid frame record for the current function, or not be modified.
    - `non_leaf`: the frame pointer should be kept if the function calls
      other functions.
    - `non_leaf_no_reserve`: like `non_leaf`, but a leaf function may use
      the frame pointer register for other purposes.
    - `all`: the frame pointer should be kept.

    Without the attribute, the kind is `none`. The module-wide default is the
    `frame-pointer` entry of `cir.module_flags`.

    Example:

    ```
    cir.func private @f() attributes {frame_pointer = #cir.frame_pointer<all>}
    ```
  }];
}

//===----------------------------------------------------------------------===//
// CodeModel
//===----------------------------------------------------------------------===//

def CIR_CodeModel : CIR_I32Enum<"CodeModel", "code model", [
  I32EnumCase<"Tiny", 0, "tiny">,
  I32EnumCase<"Small", 1, "small">,
  I32EnumCase<"Kernel", 2, "kernel">,
  I32EnumCase<"Medium", 3, "medium">,
  I32EnumCase<"Large", 4, "large">
]>;

def CIR_CodeModelAttr : CIR_EnumAttr<CIR_CodeModel, "code_model"> {
  let summary = "Encodes a code model.";

  let description = [{
    Mirrors `llvm::CodeModel::Model`, which tells the code generator what it
    may assume about the distance between code and data. The module-wide code
    model from `-mcmodel` is the `Code Model` entry of `cir.module_flags`.

    Example:

    ```
    #cir.code_model<large>
    ```
  }];
}

//===----------------------------------------------------------------------===//
// ModuleFlagAttr
//===----------------------------------------------------------------------===//

// Mirrors llvm::Module::ModFlagBehavior, including its values.
def CIR_ModFlagBehavior : CIR_I32Enum<"ModFlagBehavior",
    "module flag merge behavior", [
  I32EnumCase<"Error", 1, "error">,
  I32EnumCase<"Warning", 2, "warning">,
  I32EnumCase<"Require", 3, "require">,
  I32EnumCase<"Override", 4, "override">,
  I32EnumCase<"Append", 5, "append">,
  I32EnumCase<"AppendUnique", 6, "append_unique">,
  I32EnumCase<"Max", 7, "max">,
  I32EnumCase<"Min", 8, "min">
]>;

def CIR_ModuleFlagAttr : CIR_Attr<"ModuleFlag", "module_flag"> {
  let summary = "An LLVM module flag";
  let description = [{
    One entry of the `llvm.module.flags` metadata of LLVM IR: the behavior
    used when modules are linked (see
    https://llvm.org/docs/LangRef.html#module-flags-metadata), a key, and a
    value. The value is an integer, whose width is preserved, a string, or a
    non-empty array of strings, which becomes a tuple of strings.

    CIRGen collects the flags in the `cir.module_flags` module attribute, in
    emission order.

    Example:

    ```
    module attributes {cir.module_flags = [
      #cir.module_flag<max, "frame-pointer", 2 : i32>,
      #cir.module_flag<error, "Large Data Threshold", 0 : i64>
    ]} {}
    ```
  }];
  let parameters = (ins EnumParameter<CIR_ModFlagBehavior>:$behavior,
                        "mlir::StringAttr":$key,
                        "mlir::Attribute":$value);
  let assemblyFormat = "`<` $behavior `,` $key `,` $value `>`";
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// MaxWorkGroupSizeAttr
//===----------------------------------------------------------------------===//

def CIR_MaxWorkGroupSizeAttr
    : CIR_Attr<"MaxWorkGroupSize", "max_work_group_size"> {
  let summary = "Maximum kernel work-group size";
  let description = [{
    Stores the maximum work-group size of a kernel, emitted to LLVM IR as
    `max_work_group_size` function metadata.
  }];

  let parameters = (ins
    "uint32_t":$x,
    "uint32_t":$y,
    "uint32_t":$z
  );

  let assemblyFormat = "`<` $x `,` $y `,` $z `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// VScaleRangeAttr
//===----------------------------------------------------------------------===//

def CIR_VScaleRangeAttr : CIR_Attr<"VScaleRange", "vscale_range"> {
  let summary = "Range of vscale values a function may run with";
  let description = [{
    Mirrors the `vscale_range` function attribute of LLVM IR
    (https://llvm.org/docs/LangRef.html#function-attributes), which bounds
    the runtime value of `vscale` within a function.  The minimum must be a
    nonzero power of two.  A maximum of 0 means the maximum is unbounded;
    otherwise the maximum must be a power of two no less than the minimum.

    Example:

    ```
    cir.func @f() attributes {vscale_range = #cir.vscale_range<min = 1, max = 16>}
    ```
  }];

  let parameters = (ins "uint32_t":$min, "uint32_t":$max);
  let assemblyFormat = "`<` struct(params) `>`";
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// GloblCtorAttr
//===----------------------------------------------------------------------===//

class CIR_GlobalCtorDtor<string name, string attrMnemonic>
    : CIR_Attr<"Global" #name, "global_" #attrMnemonic> {
  let parameters = (ins "mlir::StringAttr":$name, "int":$priority,
                        OptionalParameter<"mlir::FlatSymbolRefAttr">:$associated);

  let skipDefaultBuilders = 1;
  let builders = [
    AttrBuilder<(ins
        "llvm::StringRef":$name,
        CArg<"int", "65535">:$priority,
        CArg<"mlir::FlatSymbolRefAttr", "{}">:$associated), [{
      return $_get($_ctxt, mlir::StringAttr::get($_ctxt, name), priority,
                   associated);
    }]>,
    AttrBuilderWithInferredContext<(ins
        "mlir::StringAttr":$name,
        CArg<"int", "65535">:$priority,
        CArg<"mlir::FlatSymbolRefAttr", "{}">:$associated), [{
      return $_get(name.getContext(), name, priority, associated);
    }]>
  ];

  let assemblyFormat = [{
    `<` $name `,` $priority (`,` $associated^)? `>`
  }];

  let extraClassDeclaration = [{
    bool isDefaultPriority() const {
      return getPriority() == getDefaultPriority();
    };

    static int getDefaultPriority() { return 65535; }
  }];
  let canHaveIllegalCXXABIType = 0;
}

def CIR_GlobalCtorAttr : CIR_GlobalCtorDtor<"Ctor", "ctor"> {
  let summary = "Marks a function as a global constructor";
  let description = [{
    Marks the function as a global constructor in the module's constructor list.
    It will be executed before main() is called.
  }];
}

def CIR_GlobalDtorAttr : CIR_GlobalCtorDtor<"Dtor", "dtor"> {
  let summary = "Marks a function as a global destructor";
  let description = [{
      Marks a function as a global destructor in the module dtors list.
      The function will be executed before the module unloading.
  }];
}

//===----------------------------------------------------------------------===//
// CXX SpecialMemberAttr
//===----------------------------------------------------------------------===//

def CIR_CtorKind : CIR_I32Enum<"CtorKind", "CXX Constructor Kind", [
  I32EnumCase<"Custom", 0, "custom">,
  I32EnumCase<"Default", 1, "default">,
  I32EnumCase<"Copy", 2, "copy">,
  I32EnumCase<"Move", 3, "move">,
]>;

def CIR_CXXCtorAttr : CIR_Attr<"CXXCtor", "cxx_ctor"> {
  let summary = "Marks a function as a C++ constructor";
  let description = [{
    This attribute identifies a C++ constructor and classifies its kind:

    - `custom`: a user-defined constructor
    - `default`: a default constructor
    - `copy`: a copy constructor
    - `move`: a move constructor

    Example:
    ```
    #cir.cxx_ctor<!rec_a, copy>
    #cir.cxx_ctor<!rec_b, default, trivial>
    ```
  }];

  let parameters = (ins
    "mlir::Type":$type,
    EnumParameter<CIR_CtorKind>:$ctor_kind,
    DefaultValuedParameter<"bool", "false">:$is_trivial
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
        CArg<"CtorKind", "cir::CtorKind::Custom">:$ctorKind,
        CArg<"bool", "false">:$isTrivial), [{
      return $_get(type.getContext(), type, ctorKind, isTrivial);
    }]>,
  ];

  let assemblyFormat = [{
    `<` $type `,` $ctor_kind (`,` `trivial` $is_trivial^)? `>`
  }];
}

def CIR_CXXDtorAttr : CIR_Attr<"CXXDtor", "cxx_dtor"> {
  let summary = "Marks a function as a CXX destructor";
  let description = [{
    This attribute identifies a C++ destructor.
  }];

  let parameters = (ins
    "mlir::Type":$type,
    DefaultValuedParameter<"bool", "false">:$is_trivial
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
        CArg<"bool", "false">:$isTrivial), [{
      return $_get(type.getContext(), type, isTrivial);
    }]>
  ];

  let assemblyFormat = [{
    `<` $type (`,` `trivial` $is_trivial^)? `>`
  }];
}

def CIR_AssignKind : CIR_I32Enum<"AssignKind", "CXX Assignment Operator Kind", [
  I32EnumCase<"Copy", 0, "copy">,
  I32EnumCase<"Move", 1, "move">,
]>;

def CIR_CXXAssignAttr : CIR_Attr<"CXXAssign", "cxx_assign"> {
  let summary = "Marks a function as a CXX assignment operator";
  let description = [{
    This attribute identifies a C++ assignment operator and classifies its kind:

    - `copy`: a copy assignment
    - `move`: a move assignment
  }];

  let parameters = (ins
    "mlir::Type":$type,
    EnumParameter<CIR_AssignKind>:$assign_kind,
    DefaultValuedParameter<"bool", "false">:$is_trivial
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
        CArg<"AssignKind">:$assignKind,
        CArg<"bool", "false">:$isTrivial), [{
      return $_get(type.getContext(), type, assignKind, isTrivial);
    }]>
  ];

  let assemblyFormat = [{
    `<` $type `,` $assign_kind (`,` `trivial` $is_trivial^)? `>`
  }];
}

//===----------------------------------------------------------------------===//
// FuncInfoAttr
//===----------------------------------------------------------------------===//

// The standard library entities the identity tag can name. Each entry
// pairs with one raised operation in CIRStdOps.td.
def CIR_KnownFuncKind : CIR_I32Enum<"KnownFuncKind",
    "known standard library entity", [
  I32EnumCase<"StdFind", 1, "std::find">,
]>;

def CIR_FuncIdentityAttr : CIR_Attr<"FuncIdentity", "func_identity"> {
  let summary = "Identifies a function as a known standard library entity";
  let description = [{
    Names the standard library entity a function represents, so that
    transformations can recognize calls to well known library functions
    without decoding mangled symbol names.

    The tag names the whole entity. For `std::find` that is the free
    function named `find` in the `std` namespace, so a member function, a
    static member, or an operator can never carry the tag. Inline
    namespaces, such as the versioning namespace of libc++, count as part
    of `std`. The tag never encodes signatures, and a function that
    matches no known entity carries no attribute.

    Example:
    ```
    #cir.func_identity<"std::find">
    ```
  }];

  let parameters = (ins
    EnumParameter<CIR_KnownFuncKind>:$kind
  );

  let assemblyFormat = [{
    `<` $kind `>`
  }];

  let canHaveIllegalCXXABIType = 0;
}

// The attributes accepted in the optional func_info slot on cir.func.
def CIR_FuncInfoAttr : AnyAttrOf<[
  CIR_CXXCtorAttr,
  CIR_CXXDtorAttr,
  CIR_CXXAssignAttr,
  CIR_FuncIdentityAttr
], "function information attribute">;


//===----------------------------------------------------------------------===//
// CoroutineKindAttr
//===----------------------------------------------------------------------===//

def CIR_CoroutineKind : CIR_I32Enum<"CoroutineKind", "coroutine kind", [
  I32EnumCase<"Coroutine", 0, "coroutine">,
  I32EnumCase<"FlattenedCoroutine", 1, "flattened_coroutine">
]>;

def CIR_CoroutineKindAttr : CIR_EnumAttr<CIR_CoroutineKind, "coroutine_kind"> {
  let description = [{
    Marks a `cir.func` as a coroutine and records which form its body
    is in. A function without this attribute is not a coroutine.

    - `coroutine`: the body still holds the structured `cir.coroutine` op
      (and its `cir.await` / `cir.co_return` children), as emitted by CIRGen.
    - `flattened_coroutine`: FlattenCFG has inlined those regions into plain
      blocks. The function no longer contains a `cir.coroutine` op, but is
      still a coroutine for the purposes of LLVM lowering.

    On `cir.func` it is printed as a bare keyword:

    ```mlir
    cir.func coroutine @f() { ... }
    cir.func flattened_coroutine @f() { ... }
    ```
  }];
}

//===----------------------------------------------------------------------===//
// BitFieldDeclAttr
//===----------------------------------------------------------------------===//

// A flag spelled as the bare `unnamed` keyword.  A named bit-field leaves the
// keyword out, so the parameter defaults to false and prints nothing.
def CIR_UnnamedBitFieldParameter
    : AttrOrTypeParameter<"bool", "unnamed bit-field flag"> {
  let parser = [{ [&]() -> ::mlir::FailureOr<bool> {
    if ($_parser.parseKeyword("unnamed"))
      return ::mlir::failure();
    return true;
  }() }];
  let printer = [{ $_printer << "unnamed" }];
  let defaultValue = "false";
}

def CIR_BitFieldDeclAttr : CIR_Attr<"BitFieldDecl", "bitfield_decl"> {
  let summary = "How the source declared one bit-field";
  let description = [{
    Records a single bit-field as its declaration wrote it: the declared type,
    the number of bits the field holds, and whether the declaration named it.

    A run of bit-fields shares one access unit whose width the compiler picks,
    so none of this can be recovered from the unit.  The fields in a run need
    not even agree on a declared type: `struct { int a : 2; long long b : 30; }`
    packs an `int` and a `long long` into a single 32-bit unit.  This attribute
    is therefore per field, and `!cir.bitfield` carries one of them for every
    bit-field in the unit.

    A width of zero is a zero-width bit-field, `int : 0`, which holds no bits
    and exists only to end the run before it.

    `unnamed` marks a bit-field the source cannot read, `int : 3`.  It still
    occupies bits of the unit, and the x86-64 classifier reads it, but it is
    not a field any expression names.  Every zero-width bit-field is unnamed.

    Example:
    ```
      #cir.bitfield_decl<!s32i, 4>
      #cir.bitfield_decl<!s64i, 30>
      #cir.bitfield_decl<!s32i, 3, unnamed>
      #cir.bitfield_decl<!u32i, 0, unnamed>
    ```
  }];

  let parameters = (ins CIR_AnyIntOrBoolType:$declared_type, "uint64_t":$width,
                        CIR_UnnamedBitFieldParameter:$is_unnamed);

  let assemblyFormat = [{
    `<` $declared_type `,` $width (`,` $is_unnamed^)? `>`
  }];

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$declaredType,
                                        "uint64_t":$width,
                                        CArg<"bool", "false">:$isUnnamed), [{
      return $_get(declaredType.getContext(), declaredType, width, isUnnamed);
    }]>
  ];

  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// BitfieldInfoAttr
//===----------------------------------------------------------------------===//

def CIR_BitfieldInfoAttr : CIR_Attr<"BitfieldInfo", "bitfield_info"> {
  let summary = "Represents info for a bit-field member";
  let description = [{
    Holds the following information about bitfields: name, storage type, size
    and position in the storage, and signedness.
    Example:
      Given the following struct with bitfields:
        ```c++
        typedef struct {
          int a : 4;
          int b : 27;
          int c : 17;
          int d : 2;
          int e : 15;
        } S;
        ```

      The CIR representation of the struct `S` might look like:
      ```
        !rec_S = !cir.struct<"S" packed {!u64i, !u16i,
                                         pad !cir.array<!u8i x 2>}>
      ```
      And the bitfield info attribute for member `a` would be:
      ```
        #bfi_a = #cir.bitfield_info<name = "a", storage_type = !u64i,
                                    size = 4, offset = 0, is_signed = true>
      ```

      This metadata describes that field `a` is stored in a 64-bit integer,
      is 4 bits wide, starts at offset 0, and is signed.
  }];
  let parameters = (ins "mlir::StringAttr":$name,
                        "mlir::Type":$storage_type,
                        "uint64_t":$size,
                        "uint64_t":$offset,
                        "bool":$is_signed);

  let assemblyFormat = [{`<` struct($name,
                                    $storage_type,
                                    $size,
                                    $offset,
                                    $is_signed)
                         `>`
                        }];

  let builders = [
    AttrBuilder<(ins "llvm::StringRef":$name,
                     "mlir::Type":$storage_type,
                     "uint64_t":$size,
                     "uint64_t":$offset,
                     "bool":$is_signed
                     ), [{
      return $_get($_ctxt, mlir::StringAttr::get($_ctxt, name), storage_type,
                   size, offset, is_signed);
    }]>
  ];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// AddressPointAttr
//===----------------------------------------------------------------------===//

def CIR_AddressPointAttr : CIR_Attr<"AddressPoint", "address_point"> {
  let summary = "Address point attribute";

  let description = [{
    Attribute specifying the address point within a C++ virtual table (vtable).

    The `index` (vtable index) parameter identifies which vtable to use within a
    vtable group, while the `offset` (address point index) specifies the offset
    within that vtable where the address begins.

    Example:
    ```
    cir.global linkonce_odr @_ZTV1B = ...
    ...
    %3 = cir.vtable.address_point(@_ZTV1B,
                                  address_point = <index = 0, offset = 2>)
                                 : !cir.vptr
    ```
  }];

  let parameters = (ins "int32_t":$index,
                        "int32_t":$offset);

  let assemblyFormat = [{
    `<` struct($index, $offset) `>`
  }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// OffsetPairAttr
//===----------------------------------------------------------------------===//

def CIR_OffsetPairAttr : CIR_Attr<"OffsetPair", "offset_pair"> {
  let summary = "Offset Pair attribute";

  let description = [{
    An attribute that specifies a pair of positive integral values that
    represent a bit-offset range in an existing structure.  The range
    represented by this is [start, end).

    Example:
    ```
    cir.clear_padding(align(1) %1,
                      [#cir.offset_pair<0, 2>, #cir.offset_pair<6, 8>])
                      : <rec_Type> -> ()
    ```
  }];

  let parameters = (ins "uint64_t":$start,
                        "uint64_t":$end);

  let assemblyFormat = [{
    `<` $start`,` $end `>`
  }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// TypeInfoAttr
//===----------------------------------------------------------------------===//

def CIR_TypeInfoAttr : CIR_ValueLikeAttr<"TypeInfo", "typeinfo"> {
  let summary = "Represents a typeinfo used for RTTI";
  let description = [{
    The typeinfo data for a given class is stored into an ArrayAttr. The
    layout is determined by the C++ ABI used (clang only implements
    itanium on CIRGen).

    The verifier enforces that the output type is always a `!cir.record`,
    and that the ArrayAttr element types match the equivalent member type
    for the resulting record, i.e, a GlobalViewAttr or a GlobalOffsetAttr for
    symbol reference or an IntAttr for flags. A GlobalOffsetAttr is how the
    type_info refers to the vtable of the runtime in the relative layout, where
    the offset is that of the address point, as in classic codegen.

    Example:

    ```
    cir.global "private" external @_ZTVN10__cxxabiv120__si_class_type_infoE
      : !cir.ptr<!s32i>

    !rec_anon_struct = !cir.record<struct  {!cir.ptr<!u8i>, !cir.ptr<!u8i>,
      !cir.ptr<!u8i>}>

    cir.global constant external @type_info = #cir.typeinfo<{
      #cir.global_view<@_ZTVN10__cxxabiv120__si_class_type_infoE, [2 : i32]>
      : !cir.ptr<!u8i>, #cir.global_view<@_ZTS1B> : !cir.ptr<!u8i>,
      #cir.global_view<@_ZTI1A> : !cir.ptr<!u8i>}> : !rec_anon_struct
    ```
  }];

  let parameters = (ins
    AttributeSelfTypeParameter<"">:$type,
    CIR_IntOrGlobalAddressArrayAttr:$data
  );

  let builders = [
    AttrBuilderWithInferredContext<(ins "mlir::Type":$type,
                                        "mlir::ArrayAttr":$data), [{
      return $_get(type.getContext(), type, data);
    }]>
  ];

  // Checks record element types should match the array for every equivalent
  // element type.
  let genVerifyDecl = 1;
  let assemblyFormat = [{
    `<` custom<RecordMembers>($data) `>`
  }];
}
//===----------------------------------------------------------------------===//
// InlineKindAttr
//===----------------------------------------------------------------------===//

def CIR_InlineKind : CIR_I32Enum<"InlineKind", "inline kind", [
  I32EnumCase<"NoInline", 1, "no_inline">,
  I32EnumCase<"AlwaysInline", 2, "always_inline">,
  I32EnumCase<"InlineHint", 3, "inline_hint">
]>;

def CIR_InlineKindAttr: CIR_EnumAttr<CIR_InlineKind, "inline"> {
  let description = [{ Inline Kind attributes.  `no_inline` and `always_inline`
    spellings correspond to the attributes of the same name, and `inline_hint`
      is the `inline` keyword in the language.}];
}

//===----------------------------------------------------------------------===//
// TailCallKindAttr
//===----------------------------------------------------------------------===//

def CIR_TailCallKind : CIR_I32Enum<"TailCallKind", "tail call kind", [
  I32EnumCase<"None", 0, "none">,
  I32EnumCase<"Tail", 1, "tail">,
  I32EnumCase<"MustTail", 2, "musttail">,
  I32EnumCase<"NoTail", 3, "notail">
]>;

def CIR_TailCallKindAttr : CIR_EnumAttr<CIR_TailCallKind, "tail_call_kind"> {
  let description = [{
    Whether a call is a tail call. These are the same four states that a call
    has in LLVM IR:
    - `none`: no tail call information.
    - `tail`: the call is a candidate to be a tail call, but is not required to
      be one.
    - `musttail`: the call must be a tail call, so it also has to be followed
      by a return of its result.
    - `notail`: the call must not be a tail call.
  }];
}

//===----------------------------------------------------------------------===//
// CatchAllAttr & UnwindAttr
//===----------------------------------------------------------------------===//

// Represents the catch_all region.
def CIR_CatchAllAttr : CIR_UnitAttr<"CatchAll", "all"> {
  let storageType = [{ CatchAllAttr }];
  let canHaveIllegalCXXABIType = 0;
}

// Represents the unwind region where unwind continues or
// the program std::terminate's.
def CIR_UnwindAttr : CIR_UnitAttr<"Unwind", "unwind"> {
  let storageType = [{ CatchUnwind }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// EhFilterAttr & EhUnexpectedAttr
//===----------------------------------------------------------------------===//

def CIR_EhFilterAttr : CIR_Attr<"EhFilter", "eh_filter"> {
  let summary = "Dynamic exception specification filter handler";
  let description = [{
    Identifies the handler of a `cir.try` operation that is reached when the
    in-flight exception is permitted by the dynamic exception specification of
    the enclosing function. The attribute carries the list of type info symbols
    naming the permitted types. An empty list represents `throw()`, which
    permits nothing.
  }];

  let parameters = (ins "mlir::ArrayAttr":$permitted_types);
  let assemblyFormat = [{ `<` $permitted_types `>` }];
  let genVerifyDecl = 1;
  let canHaveIllegalCXXABIType = 0;
}

// Represents the region reached when an exception violates the dynamic
// exception specification of the enclosing function.
def CIR_EhUnexpectedAttr : CIR_UnitAttr<"EhUnexpected", "eh_unexpected"> {
  let summary = "Dynamic exception specification unexpected exception handler";
  let description = [{
    Identifies the handler of a `cir.try` operation that is reached when the
    in-flight exception is not permitted by the dynamic exception specification
    of the enclosing function.
  }];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// CIR_LabelAttr
//===----------------------------------------------------------------------===//

def CIR_LabelAttr : CIR_Attr<"Label", "label"> {
  let summary = "Name of a source label";
  let description = [{
    Names a source-level label within a function. `cir.label` defines it;
    `cir.goto`, `#cir.block_addr_info` and `#cir.block_addr_diff` refer to it.
    Labels are unique per function, so this attribute is the key that matches
    a reference to its definition.

    The operations and attributes that use it print only the name, as in
    `cir.goto "end"`. Standalone, for example in generic op form, it prints
    as `#cir<label "end">`.
  }];

  let parameters = (ins "mlir::StringAttr":$name);
  let assemblyFormat = "$name";

  let builders = [
    AttrBuilder<(ins "llvm::StringRef":$name), [{
      return $_get($_ctxt, mlir::StringAttr::get($_ctxt, name));
    }]>
  ];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// CIR_BlockAddrInfoAttr
//===----------------------------------------------------------------------===//

def CIR_BlockAddrInfoAttr
    : CIR_ValueLikeAttr<"BlockAddrInfo", "block_addr_info"> {
  let summary = "Block address attribute";
  let description = [{
    This attribute is used to represent the address of a basic block
    within a function. It combines the symbol reference to a function
    with the name of a label inside that function.
  }];
  let parameters = (ins
      AttributeSelfTypeParameter<
          "", "cir::PointerType",
          "cir::PointerType::get(cir::VoidType::get($_ctxt))">:$type,
      "mlir::FlatSymbolRefAttr":$func,
      "cir::LabelAttr":$label);

  let assemblyFormat = "`<` $func `,` $label `>`";
  let builders = [
    AttrBuilder<(ins "llvm::StringRef":$func_name,
                     "cir::LabelAttr":$label), [{
      return $_get($_ctxt,
                   cir::PointerType::get(cir::VoidType::get($_ctxt)),
                   mlir::FlatSymbolRefAttr::get($_ctxt, func_name), label);
    }]>
  ];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// CIR_BlockAddrDiffAttr
//===----------------------------------------------------------------------===//

def CIR_BlockAddrDiffAttr
    : CIR_ValueLikeAttr<"BlockAddrDiff", "block_addr_diff"> {
  let summary = "Difference between two block addresses";
  let description = [{
    This attribute represents the constant difference between the addresses of
    two basic blocks within the same function. It is produced for GCC's "labels
    as values" extension when the difference of two label addresses appears in a
    constant context, e.g. `&&lhs - &&rhs`.

    Both labels belong to the function referenced by `func`. The value is the
    address of `lhs_label` minus the address of `rhs_label`, truncated to the
    attribute's integer type.

    Example:
    ```
    cir.global "private" internal @b.ar =
        #cir.block_addr_diff<@b, "l2", "l1"> : !s32i
    ```
  }];

  let parameters = (ins
      AttributeSelfTypeParameter<"", "cir::IntType">:$type,
      "mlir::FlatSymbolRefAttr":$func,
      "cir::LabelAttr":$lhs_label,
      "cir::LabelAttr":$rhs_label);

  let assemblyFormat = "`<` $func `,` $lhs_label `,` $rhs_label `>`";

  let builders = [
    AttrBuilder<(ins "cir::IntType":$type,
                     "llvm::StringRef":$func_name,
                     "cir::LabelAttr":$lhs_label,
                     "cir::LabelAttr":$rhs_label), [{
      return $_get($_ctxt, type,
                   mlir::FlatSymbolRefAttr::get($_ctxt, func_name), lhs_label,
                   rhs_label);
    }]>
  ];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// Memory Effects
//===----------------------------------------------------------------------===//

def CIR_ModRefInfo : CIR_I32Enum<
    "ModRefInfo", "whether memory may be read and/or written", [
      I32EnumCase<"NoModRef", 0, "none">,
      I32EnumCase<"Ref", 1, "read">,
      I32EnumCase<"Mod", 2, "write">,
      I32EnumCase<"ModRef", 3, "readwrite">
]> {
  let description = [{
    The access a function or callee may perform on a class of memory.  Which
    class is given by the `#cir.memory_effects` parameter that holds the
    value.  The possible values are:

    - `none`: the memory is neither read nor written.
    - `read`: the memory may be read, but it is not written.
    - `write`: the memory may be written, but it is not read.
    - `readwrite`: the memory may be both read and written.
  }];
}

def CIR_MemoryEffectsAttr : CIR_Attr<"MemoryEffects", "memory_effects"> {
  let summary = "Describes the possible memory effects of a function or callee";
  let description = [{
    Specifies the possible memory effects of a function or callee.  Memory
    is divided into classes, each carrying its own access, so that a promise
    about one class need not be a promise about all of them:

    - `other`: the access for every location not named by one of the other
      parameters, including locations with no class of their own such as
      globals and captured pointers.
    - `arg_mem`: accesses based on the function's pointer arguments.
    - `inaccessible_mem`: accesses to memory the current module cannot reach,
      often used to model the control dependencies of intrinsics.
    - `errno_mem`: accesses to the `errno` variable.
    - `target_mem0`, `target_mem1`: target-specific state.

    The classes and their meanings match the LLVM dialect's
    `#llvm.memory_effects`, which lowering converts this attribute to.

    An absent attribute means the effects are unknown, which is the
    conservative default and what a function with no memory annotation gets.
    Lowering leaves such a function with no memory attribute at all.

    Example:
    ```
    #cir.memory_effects<other = read, arg_mem = readwrite,
                        inaccessible_mem = none, errno_mem = none,
                        target_mem0 = none, target_mem1 = none>
    ```

    The attribute has no keyword syntax, so on an operation it is written in
    the attribute dictionary:

    ```
    cir.func private @f() attributes {memory_effects = #cir.memory_effects<...>}
    %0 = cir.call @f() {memory_effects = #cir.memory_effects<...>} : () -> !s32i
    ```
  }];

  let parameters = (ins "ModRefInfo":$other, "ModRefInfo":$arg_mem,
                        "ModRefInfo":$inaccessible_mem,
                        "ModRefInfo":$errno_mem, "ModRefInfo":$target_mem0,
                        "ModRefInfo":$target_mem1);

  let builders = [
    AttrBuilder<(ins "ModRefInfo":$all), [{
      return $_get($_ctxt, all, all, all, all, all, all);
    }]>
  ];

  let extraClassDeclaration = [{
    // These mirror the like-named factories on `llvm::MemoryEffects`.

    /// Create MemoryEffectsAttr that cannot read or write any memory.
    static MemoryEffectsAttr none(::mlir::MLIRContext *ctx);

    /// Create MemoryEffectsAttr that can read any memory.
    static MemoryEffectsAttr readOnly(::mlir::MLIRContext *ctx);

    /// Create MemoryEffectsAttr that can write any memory.
    static MemoryEffectsAttr writeOnly(::mlir::MLIRContext *ctx);

    /// Create MemoryEffectsAttr that can only access argument memory.
    static MemoryEffectsAttr argMemOnly(::mlir::MLIRContext *ctx,
                                        ModRefInfo mr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access inaccessible memory.
    static MemoryEffectsAttr
    inaccessibleMemOnly(::mlir::MLIRContext *ctx,
                        ModRefInfo mr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access errno memory.
    static MemoryEffectsAttr errnoMemOnly(::mlir::MLIRContext *ctx,
                                          ModRefInfo mr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access other memory.
    static MemoryEffectsAttr otherMemOnly(::mlir::MLIRContext *ctx,
                                          ModRefInfo mr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access inaccessible or argument
    /// memory.
    static MemoryEffectsAttr
    inaccessibleOrArgMemOnly(::mlir::MLIRContext *ctx,
                             ModRefInfo mr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access inaccessible or errno
    /// memory.
    static MemoryEffectsAttr inaccessibleOrErrnoMemOnly(
        ::mlir::MLIRContext *ctx,
        ModRefInfo inaccessibleMr = ModRefInfo::ModRef,
        ModRefInfo errnoMr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access inaccessible, argument or
    /// errno memory.
    static MemoryEffectsAttr inaccessibleOrArgOrErrnoMemOnly(
        ::mlir::MLIRContext *ctx,
        ModRefInfo inaccessibleOrArgMr = ModRefInfo::ModRef,
        ModRefInfo errnoMr = ModRefInfo::ModRef);

    /// Create MemoryEffectsAttr that can only access argument or errno memory.
    static MemoryEffectsAttr
    argumentOrErrnoMemOnly(::mlir::MLIRContext *ctx,
                           ModRefInfo argMr = ModRefInfo::ModRef,
                           ModRefInfo errnoMr = ModRefInfo::ModRef);
  }];

  let assemblyFormat = "`<` struct(params) `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// DynamicInitGuardAttr
//===----------------------------------------------------------------------===//

def CIR_DynamicInitGuardAttr : CIR_Attr<"DynamicInitGuard",
                                         "dynamic_init_guard"> {
  let summary = "Guard variable name for guarded dynamic initialization";
  let description = [{
    Contains the mangled guard variable name for guarded dynamic
    initialization. This covers both function-local static variables and
    namespace-scope variables with vague linkage (e.g. weak/linkonce_odr
    inline variables), which both use the Itanium `__cxa_guard_*` protocol.
    See `DynamicInitInfoAttr` for the facts that distinguish the two.

    Example:
    ```
    cir.global internal dynamic_init_guard<"_ZGVZ3foovE1x"> @_ZZ3foovE1x = ...
    ```
  }];
  let parameters = (ins "mlir::StringAttr":$name);
  let assemblyFormat = "`<` $name `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// SanitizerMetadataAttr
//===----------------------------------------------------------------------===//

def CIR_SanitizerMetadataAttr : CIR_Attr<"SanitizerMetadata",
                                         "sanitizer_metadata"> {
  let summary = "Sanitizer instrumentation settings for a global variable";
  let description = [{
    Models a subset of `llvm::GlobalValue::SanitizerMetadata`. `no_address`
    and `no_hw_address` exclude the global from AddressSanitizer and
    HWAddressSanitizer instrumentation respectively. The `Memtag` and
    `IsDynInit` fields are not modeled yet.

    Example:
    ```
    cir.global external @g = #cir.int<0> : !s32i
        sanitizer_metadata<no_address = true>
    ```
  }];
  let parameters = (ins DefaultValuedParameter<"bool", "false">:$no_address,
                        DefaultValuedParameter<"bool", "false">:$no_hw_address);
  let assemblyFormat = "`<` struct(params) `>`";
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// ThreadLocalGlobalWrapperInitAttr
//===----------------------------------------------------------------------===//

def CIR_ThreadLocalGlobalWrapperInitAttr : CIR_Attr<
    "ThreadLocalGlobalWrapperInit", "tls_wrapper_init"> {
    let summary = "Wrapper and Init function names for thread local variables";
    let description = [{
      Contains the mangled name of the wrapper function, init function, and
      guard variable for a namespace/global scope thread local variable. The
      guard variable is optional, as it is only required for unordered thread
      local variables, as ordered thread local variables share a guard.

      Unordered global thread local variables (such as variable template
      instantiations) are individually initialized when first used on a thread.
      Ordered global thread local variables are ALL initialized together when
      any that require initialization are referenced.

      This is accomplished by rewriting all calls to these variables as calls to
      the wrapper.  If the variable requires initialization, the wrapper calls
      the init function, then returns the global variable reference.

      Throughout CIR though, these are just represented as normal `get_global`
      calls to `global`s with `ctor`/`dtor` regions (if necessary).  The
      lowering-prepare pass manages the generation of the wrapper,x
      initialization, and call rewrites.

      Example:
      ```
      cir.global tls_dyn dyn_tls_refs = <"_ZTW7tls_var", "_ZTH7tls_var"> @_ZZZ7tls_var = ...
      ...
      cir.get_global thread_local @ZZZ7tls_var : !cir.ptr<!s32i>
      ```
    }];
    let parameters = (ins
        "mlir::StringAttr" : $wrapper_name,
        "mlir::StringAttr" : $init_name,
        OptionalParameter<"mlir::StringAttr">: $guard_name
        );

    let builders = [
      AttrBuilder<(ins "llvm::StringRef"
                   : $wrapper, "llvm::StringRef"
                   : $init, "llvm::StringRef"
                   : $guard),
                  [{
                    mlir::StringAttr guardAttr;
                    if (!guard.empty())
                      guardAttr = mlir::StringAttr::get($_ctxt, guard);
                    return $_get($_ctxt, mlir::StringAttr::get($_ctxt, wrapper),
                                 mlir::StringAttr::get($_ctxt, init),
                                 guardAttr);
                  }]>,
    ];
    let assemblyFormat =
        "`<` $wrapper_name `,` $init_name (`,` $guard_name^)? `>`";
    let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// UsualDeleteParamsAttr
//===----------------------------------------------------------------------===//

def CIR_UsualDeleteParamsAttr
    : CIR_Attr<"UsualDeleteParams", "usual_delete_params"> {
  let summary = "Parameters describing the usual operator delete signature";
  let description = [{
    Captures the properties of the usual deallocation function associated with
    an operator delete. These mirror the fields of `clang::UsualDeleteParams`.
  }];

  let parameters = (ins
    DefaultValuedParameter<"bool", "false">:$size,
    OptionalParameter<"std::optional<uint64_t>">:$alignment,
    DefaultValuedParameter<"bool", "false">:$type_aware_delete,
    DefaultValuedParameter<"bool", "false">:$destroying_delete
  );

  let assemblyFormat = [{
    `<` struct($size, $alignment, $type_aware_delete, $destroying_delete) `>`
  }];
  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// AST Wrappers
//===----------------------------------------------------------------------===//

class CIR_AST<string name, string prefix, list<Trait> traits = []>
    : CIR_Attr<!strconcat("AST", name), !strconcat(prefix, ".ast"), traits> {
  string clang_name = !strconcat("const clang::", name, " *");

  let summary = !strconcat("Wraps a '", clang_name, "' AST node.");
  let description = [{
    Operations optionally refer to this node, they could be available depending
    on the CIR lowering stage. Whether it's attached to the appropriate
    CIR operation is delegated to the operation verifier.

    Note: the AST pointer can be null when CIR is parsed from text, since
    there is no serialization support for AST nodes yet.
  }];
  let parameters = (ins clang_name:$ast);

  // Printing and parsing available in CIRDialect.cpp
  let hasCustomAssemblyFormat = 1;

  let extraClassDefinition = [{
    ::mlir::Attribute $cppClass::parse(::mlir::AsmParser &parser,
                                       ::mlir::Type type) {
      // We cannot really parse anything AST related at this point
      // since we have no serialization/JSON story.
      return $cppClass::get(parser.getContext(), nullptr);
    }

    void $cppClass::print(::mlir::AsmPrinter &printer) const {
      // Nothing to print besides the mnemonics.
    }
  }];
  let canHaveIllegalCXXABIType = 0;
}

def CIR_ASTVarDeclAttr : CIR_AST<"VarDecl", "var.decl", [
  ASTVarDeclInterface
]>;

//===----------------------------------------------------------------------===//
// DynamicInitInfoAttr
//===----------------------------------------------------------------------===//

// CIR-native thread-local storage kind. Cases mirror clang::VarDecl::TLSKind
// so CIRGen can map between them, but CIR does not depend on the underlying
// clang enumerator values.
def CIR_TLSKind : CIR_I32Enum<"TLSKind", "thread-local storage kind", [
  I32EnumCase<"None", 0, "none">,          // clang::VarDecl::TLS_None
  I32EnumCase<"Static", 1, "static">,      // clang::VarDecl::TLS_Static
  I32EnumCase<"Dynamic", 2, "dynamic">     // clang::VarDecl::TLS_Dynamic
]>;

// CIR-native template-specialization kind. Cases mirror
// clang::TemplateSpecializationKind.
def CIR_TemplateSpecializationKind
    : CIR_I32Enum<"TemplateSpecializationKind",
                      "template specialization kind", [
  // clang::TSK_Undeclared
  I32EnumCase<"Undeclared", 0, "undeclared">,
  // clang::TSK_ImplicitInstantiation
  I32EnumCase<"ImplicitInstantiation", 1, "implicit_instantiation">,
  // clang::TSK_ExplicitSpecialization
  I32EnumCase<"ExplicitSpecialization", 2, "explicit_specialization">,
  // clang::TSK_ExplicitInstantiationDeclaration
  I32EnumCase<"ExplicitInstantiationDeclaration", 3,
                  "explicit_instantiation_declaration">,
  // clang::TSK_ExplicitInstantiationDefinition
  I32EnumCase<"ExplicitInstantiationDefinition", 4,
                  "explicit_instantiation_definition">
]>;

def CIR_DynamicInitInfoAttr
    : CIR_Attr<"DynamicInitInfo", "dynamic_init_info"> {
  let summary = "Variable facts needed by guarded dynamic initialization lowering";
  let description = [{
    Holds the subset of a guarded-dynamic-initialization variable's
    declaration facts that post-CIRGen lowering needs, as plain data (no
    `clang::VarDecl` pointer). Always accompanies a `DynamicInitGuardAttr`,
    and applies equally to function-local statics and to namespace-scope
    variables with vague linkage (e.g. weak/linkonce_odr inline variables).

    - `local`: whether the variable is a block-scope (local) declaration.
      Mirrors `clang::VarDecl::isLocalVarDecl()`. The namespace-scope inline
      variables that also reach guarded initialization are not local.

    - `tls`: the thread-local storage kind (`none`, `static`, or `dynamic`).

    - `is_inline`: whether the variable is inline. Mirrors
      `clang::VarDecl::isInline()`.

    - `tsk`: the template-specialization kind (`undeclared`,
      `implicit_instantiation`, `explicit_specialization`,
      `explicit_instantiation_declaration`, or
      `explicit_instantiation_definition`).

    Example:
    ```
    cir.global ... @x = ...
      dynamic_init_info<local = true, tls = none, is_inline = false,
                        tsk = undeclared>
    ```

    Because it stores plain data rather than a `clang::VarDecl` pointer, it
    round-trips through textual CIR and stays valid once the AST is gone.
    This is what lets LoweringPrepare consume these facts without a live
    `clang::ASTContext`; the `$ast` `ASTVarDeclAttr` remains a separate,
    live-AST handle for consumers that need arbitrary AST properties.
  }];

  let parameters = (ins
    "bool":$local,
    EnumParameter<CIR_TLSKind>:$tls,
    "bool":$is_inline,
    EnumParameter<CIR_TemplateSpecializationKind>:$tsk
  );

  let assemblyFormat = [{
    `<` struct($local, $tls, $is_inline, $tsk) `>`
  }];

  let extraClassDeclaration = [{
    /// Whether the variable is an instantiation of a template. Matches clang's
    /// isTemplateInstantiation(TemplateSpecializationKind).
    bool isTemplateInstantiation() const {
      cir::TemplateSpecializationKind kind = getTsk();
      return kind == cir::TemplateSpecializationKind::ImplicitInstantiation ||
             kind == cir::TemplateSpecializationKind::
                         ExplicitInstantiationDeclaration ||
             kind ==
                 cir::TemplateSpecializationKind::ExplicitInstantiationDefinition;
    }
  }];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// LoweringOptionsAttr
//===----------------------------------------------------------------------===//

def CIR_LoweringOptionsAttr
    : CIR_Attr<"LoweringOptions", "lowering_options"> {
  let summary =
    "LangOptions and CodeGenOptions facts that post-CIRGen lowering consumes";
  let description = [{
    Serializes the subset of `clang::LangOptions` and `clang::CodeGenOptions`
    that post-CIRGen lowering reads, as plain data, so a reloaded `.cir`
    module lowers the same way it was compiled without a live
    `clang::LangOptions` or `clang::CodeGenOptions`. Only flags with no
    triple/module representation live here; target-derived facts (size_t
    width, CXXABI, fp formats, etc.) are rebuilt from `cir.triple` instead.

    The following fields come from `LangOptions`.  Each bool field mirrors the
    like-named `LangOptions` member: `exceptions`,
    `threadsafe_statics`, `cuda`, `cuda_is_device`, `hip`, `hlsl`,
    `sycl_is_device`, `gpu_rdc`, `openmp` (`LangOpts.OpenMP != 0`; only its
    on/off state matters), and `openmp_is_target_device`. `clang_abi_compat`
    is an `i32` mirroring `LangOptions::ClangABI`; it is an `i32` rather than
    a CIR enum because `ClangABI` gains an enumerator every Clang release
    (see `clang/Basic/ABIVersions.def`), and the ordinal round-trips fine
    within a single toolchain. `no_trapping_math` is true when
    `LangOptions::getDefaultExceptionMode()` is `FPE_Ignore`.
    `sanitize_address`, `sanitize_kernel_address` and `sanitize_hwaddress`
    mirror the like-named bits of `LangOptions::Sanitize`.

    The following fields come from `CodeGenOptions`.
    `enable_noundef_attrs` mirrors `CodeGenOptions::EnableNoundefAttrs`,
    which calling convention lowering reads when it decides whether an
    argument is `noundef`. `ssp_buffer_size` mirrors
    `CodeGenOptions::SSPBufferSize`. `loop_alignment` mirrors
    `CodeGenOptions::LoopAlignment` (`-falign-loops=N`). It is omitted when 0,
    which leaves the loop alignment to the target.

    `LowerToLLVM` turns `no_trapping_math`, `ssp_buffer_size` and a nonzero
    `loop_alignment` into the `"no-trapping-math"`,
    `"stack-protector-buffer-size"` and `"align-loops"` LLVM function
    attributes of every function not marked `runtime_func`. A `strictfp`
    function does not get `"no-trapping-math"`, since a pragma such as
    `float_control(except, on)` can make its FP operations observe exceptions
    even when the TU-wide default ignores them.

    Example:
    ```
    module attributes {cir.lowering_options = #cir.lowering_options<
      exceptions = false, threadsafe_statics = true, cuda = false,
      cuda_is_device = false, hip = false, hlsl = false, sycl_is_device = false,
      gpu_rdc = false, openmp = false, openmp_is_target_device = false,
      clang_abi_compat = 17, long_double_size = 0, sanitize_address = false,
      sanitize_kernel_address = false, sanitize_hwaddress = false,
      enable_noundef_attrs = false, no_trapping_math = true,
      ssp_buffer_size = 8>} { }
    ```
  }];

  let parameters = (ins
    "bool":$exceptions,
    "bool":$threadsafe_statics,
    "bool":$cuda,
    "bool":$cuda_is_device,
    "bool":$hip,
    "bool":$hlsl,
    "bool":$sycl_is_device,
    "bool":$gpu_rdc,
    "bool":$openmp,
    "bool":$openmp_is_target_device,
    "int32_t":$clang_abi_compat,
    "int32_t":$long_double_size,
    "bool":$sanitize_address,
    "bool":$sanitize_kernel_address,
    "bool":$sanitize_hwaddress,
    "bool":$enable_noundef_attrs,
    "bool":$no_trapping_math,
    "uint32_t":$ssp_buffer_size,
    DefaultValuedParameter<"uint32_t", "0">:$loop_alignment
  );

  let assemblyFormat = [{
    `<` struct($exceptions, $threadsafe_statics, $cuda, $cuda_is_device, $hip,
               $hlsl, $sycl_is_device, $gpu_rdc, $openmp,
               $openmp_is_target_device, $clang_abi_compat, $long_double_size,
               $sanitize_address, $sanitize_kernel_address,
               $sanitize_hwaddress, $enable_noundef_attrs, $no_trapping_math,
               $ssp_buffer_size, $loop_alignment) `>`
  }];

  let canHaveIllegalCXXABIType = 0;
}

//===----------------------------------------------------------------------===//
// AnnotationAttr
//===----------------------------------------------------------------------===//

def CIR_AnnotationAttr : CIR_Attr<"Annotation", "annotation"> {
  let summary = "A C/C++ `annotate` attribute";
  let description = [{
    Represents a C/C++ `__attribute__((annotate(...)))` in CIR. Global
    variables and functions carry these in their `annotations` attribute; local
    variables, parameters, record fields, and `__builtin_annotation` use them
    through the `cir.var_annotation`, `cir.ptr_annotation`, and
    `cir.annotation` operations. The source file and line of an annotation are
    taken from the location of the operation that carries it, and its strings
    are emitted as globals in the `llvm.metadata` section.

    Example C code:
    ```c
    int *a __attribute__((annotate("testptr", "21", 12)));
    ```

    In CIR, the attribute for above annotation looks like:
    ```
    [#cir.annotation<"testptr", ["21", 12 : i32]>]
    ```
  }];

  let parameters = (ins "::mlir::StringAttr":$name,
                        OptionalParameter<"mlir::ArrayAttr">:$args);

  let assemblyFormat = "`<` $name (`,` $args^)? `>`";

  let genVerifyDecl = 1;
}

def CIR_AnnotationArrayAttr
    : CIR_TypedArrayAttrBase<CIR_AnnotationAttr,
                             "array of cir.annotation attributes">;

//===----------------------------------------------------------------------===//
// TypeMetadataAttr
//===----------------------------------------------------------------------===//

def CIR_TypeMetadataAttr : CIR_Attr<"TypeMetadata", "type_metadata"> {
  let summary = "LLVM !type metadata entry";
  let description = [{
    Type identifier `type_id` at byte `offset` of a global, lowered to LLVM
    `!type` metadata. `internal` ids are lowered to distinct nodes.

    ```
    #cir.type_metadata<16, "_ZTS1A">
    #cir.type_metadata<16, "_ZTSN12_GLOBAL__N_11BE", internal true>
    ```
  }];

  let parameters = (ins "uint64_t":$offset,
                        "mlir::StringAttr":$type_id,
                        DefaultValuedParameter<"bool", "false">:$internal);

  let assemblyFormat = [{
    `<` $offset `,` $type_id (`,` `internal` $internal^)? `>`
  }];
}

def CIR_TypeMetadataArrayAttr
    : CIR_TypedArrayAttrBase<CIR_TypeMetadataAttr,
                             "array of cir.type_metadata attributes">;

//===----------------------------------------------------------------------===//
// VCallVisibilityAttr
//===----------------------------------------------------------------------===//

def CIR_VCallVisibility : CIR_I32Enum<"VCallVisibility", "vcall visibility", [
  I32EnumCase<"Public", 0, "public">,
  I32EnumCase<"LinkageUnit", 1, "linkage_unit">,
  I32EnumCase<"TranslationUnit", 2, "translation_unit">
]>;

def CIR_VCallVisibilityAttr
    : CIR_EnumAttr<CIR_VCallVisibility, "vcall_visibility"> {
  let summary = "LLVM !vcall_visibility of a vtable";
  let description = [{
    Lowered to the `!vcall_visibility` metadata of a vtable. Public visibility
    emits no metadata.
  }];
}

include "clang/CIR/Dialect/IR/CIROpenCLAttrs.td"
include "clang/CIR/Dialect/IR/CIRCUDAAttrs.td"
include "clang/CIR/Dialect/IR/CIRTBAAAttrs.td"

//===----------------------------------------------------------------------===//
// CXXModuleInitAttr
//===----------------------------------------------------------------------===//

def CIR_CXXModuleInitAttr : CIR_Attr<"CXXModuleInit", "cxx_module_init"> {
  let summary = "Initializer function of an imported C++20 named module";
  let description = [{
    The Itanium-mangled name of the initializer function of a C++20 named
    module the translation unit imports, with the location of the import
    declaration. CIRGen lists one per module whose initializer the unit's
    global init function must call, in call order, in the
    `cir.cxx_module_imported_inits` module attribute; LoweringPrepare declares
    each function at that location and calls it before the unit's own
    initializers.

    Example:
    ```mlir
    cir.cxx_module_imported_inits = [#cir.cxx_module_init<"_ZGIW1a", loc("use.cpp":1:1)>]
    ```
  }];
  let parameters = (ins "mlir::StringAttr":$name, "mlir::LocationAttr":$loc);
  let assemblyFormat = [{ `<` $name `,` $loc `>` }];
  let canHaveIllegalCXXABIType = 0;
}

#endif // CLANG_CIR_DIALECT_IR_CIRATTRS_TD
