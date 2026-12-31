//===-- CIRDialectBytecode.td - CIR bytecode defs ----------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This is the CIR bytecode reader/writer definition file.
//
// Modelled on mlir/include/mlir/Dialect/LLVMIR/LLVMDialectBytecode.td.
// With the default cBuilder, parameters must match the builder's argument
// order. Parameter names determine the generated getter names.
//
//===----------------------------------------------------------------------===//

#ifndef CIR_DIALECT_BYTECODE
#define CIR_DIALECT_BYTECODE

include "mlir/IR/BytecodeBase.td"

//===----------------------------------------------------------------------===//
// Bytecode classes for attributes and types.
//===----------------------------------------------------------------------===//

class Attr<string type> : WithType<type, Attribute>;

// The reader's templated readType dyn_casts and fails cleanly on mismatch.
class Ty<string type> : WithType<type, Type>;

class OptionalAttribute<string type> :
  WithParser <"succeeded($_reader.readOptionalAttribute($_var))",
  WithPrinter<"$_writer.writeOptionalAttribute($_getter)",
  WithType<type, Attribute>>>;

// For a parameter declared std::optional<...> rather than nullable: absent
// needs a flag of its own.
class OptionalInt<string type> :
  WithParser <"succeeded(readOptionalInt($_reader, $_var))",
  WithBuilder<"$_args",
  WithPrinter<"writeOptionalInt($_writer, $_getter)",
  WithType   <"std::optional<" # type # ">">>>>;

// OptionalAttribute for a parameter declared std::optional<...>. Same wire
// format, different C++ spelling.
class StdOptionalAttribute<string type> :
  WithParser <"succeeded(readStdOptionalAttribute($_reader, $_var))",
  WithBuilder<"$_args",
  WithPrinter<"writeStdOptionalAttribute($_writer, $_getter)",
  WithType   <"std::optional<" # type # ">">>>>;

def OptionalType :
  WithParser <"succeeded(readOptionalType($_reader, $_var))",
  WithPrinter<"writeOptionalType($_writer, $_getter)",
  WithType   <"mlir::Type", Type>>>;

// A scoped enum as a validated varint; see readEnum.
class EnumParam<string name> :
  WithParser<"succeeded(readEnum($_reader, $_var, cir::symbolize" # name # ", \"" # name # "\"))",
  WithPrinter<"$_writer.writeVarInt(static_cast<uint64_t>($_getter))",
  WithType<"cir::" # name>>>;

def CtorKindParam : EnumParam<"CtorKind">;
def AssignKindParam : EnumParam<"AssignKind">;
def VectorAbiKindParam : EnumParam<"VectorAbiKind">;
def RecordMemberKindParam :
  WithBuilder<"$_args", EnumParam<"RecordMemberKind">>;

// An attribute holding only an enum. A bit enum's symbolizer rejects unknown
// bits.
class EnumAttribute<string name, string param = "value"> :
  DialectAttribute<!dag(attr, [EnumParam<name>], [param])>;

def AsmFlavorAttr : EnumAttribute<"AsmFlavor">;
def AssumeBundleKindAttr : EnumAttribute<"AssumeBundleKind">;
def AtomicFetchKindAttr : EnumAttribute<"AtomicFetchKind">;
def AwaitKindAttr : EnumAttribute<"AwaitKind">;
def CallingConvAttr : EnumAttribute<"CallingConv">;
def CaseOpKindAttr : EnumAttribute<"CaseOpKind">;
def CastKindAttr : EnumAttribute<"CastKind">;
def CleanupKindAttr : EnumAttribute<"CleanupKind">;
def CmpOpKindAttr : EnumAttribute<"CmpOpKind">;
def CodeModelAttr : EnumAttribute<"CodeModel">;
def VCallVisibilityAttr : EnumAttribute<"VCallVisibility">;
def ComplexRangeKindAttr : EnumAttribute<"ComplexRangeKind">;
def CoroutineKindAttr : EnumAttribute<"CoroutineKind">;
def DynamicCastKindAttr : EnumAttribute<"DynamicCastKind">;
def FastMathFlagsAttr : EnumAttribute<"FastMathFlags">;
def FCmpOpKindAttr : EnumAttribute<"FCmpOpKind">;
def FPClassTestAttr : EnumAttribute<"FPClassTest">;
def FramePointerKindAttr : EnumAttribute<"FramePointerKind">;
def GlobalLinkageKindAttr : EnumAttribute<"GlobalLinkageKind">;
def InitCatchKindAttr : EnumAttribute<"InitCatchKind">;
def InlineKindAttr : EnumAttribute<"InlineKind">;
def LangAddressSpaceAttr : EnumAttribute<"LangAddressSpace">;
def MemOrderAttr : EnumAttribute<"MemOrder">;
def OffloadKindAttr : EnumAttribute<"OffloadKind">;
def SourceLanguageAttr : EnumAttribute<"SourceLanguage">;
def SyncScopeKindAttr : EnumAttribute<"SyncScopeKind">;
def TLSModelAttr : EnumAttribute<"TLSModel">;
def TailCallKindAttr : EnumAttribute<"TailCallKind">;
def UnwindTableKindAttr : EnumAttribute<"UnwindTableKind">;
def VTableKindAttr : EnumAttribute<"VTableKind", "kind">;

def CheckedInt :
  WithParser<"succeeded(readCheckedInt($_reader, $_var))",
  WithPrinter<"$_writer.writeSignedVarInt($_getter)",
  WithType<"int">>>;

def CheckedInt32 :
  WithParser<"succeeded(readCheckedInt($_reader, $_var))",
  WithPrinter<"$_writer.writeSignedVarInt($_getter)",
  WithType<"int32_t">>>;

def CheckedUnsigned :
  WithParser<"succeeded(readCheckedInt($_reader, $_var))",
  WithPrinter<"$_writer.writeVarInt($_getter)",
  WithType<"unsigned">>>;

def OptInfoAttr : DialectAttribute<(attr
  CheckedUnsigned:$level,
  CheckedUnsigned:$size
)> {
  let cBuilder = "$_resultType::getChecked([&]() { return reader.emitError(); }, context, $_args)";
}

// Negative offsets are legitimate.
def AddressPointAttr : DialectAttribute<(attr
  CheckedInt32:$index,
  CheckedInt32:$offset
)>;

def OpenCLVersionAttr : DialectAttribute<(attr
  CheckedInt32:$majorVersion,
  CheckedInt32:$minorVersion
)>;

def LabelAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name
)>;

def BlockAddrInfoAttr : DialectAttribute<(attr
  Ty<"cir::PointerType">:$type,
  Attr<"mlir::FlatSymbolRefAttr">:$func,
  Attr<"cir::LabelAttr">:$label
)>;

def BitfieldInfoAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name,
  Type:$storage_type,
  VarInt:$size,
  VarInt:$offset,
  Bool:$is_signed
)>;

def BitFieldDeclAttr : DialectAttribute<(attr
  Type:$declared_type,
  VarInt:$width,
  Bool:$is_unnamed
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, $_args)";
}

//===----------------------------------------------------------------------===//
// Constants
//===----------------------------------------------------------------------===//
//
// Every literal in a function body is one of these, so each fallback
// occurrence costs its full printed form.

// The payload width is implied by the type and not stored twice, mirroring
// builtin's IntegerAttr / FloatAttr.
def IntAttr : DialectAttribute<(attr
  Type:$type,
  KnownWidthAPInt<"type">:$value
)> {
  let cBuilder = "get<$_resultType>(context, mlir::cast<cir::IntTypeInterface>(type), *value)";
}

def FPAttr : DialectAttribute<(attr
  Type:$type,
  KnownSemanticsAPFloat<"type">:$value
)> {
  let cBuilder = "get<$_resultType>(context, mlir::cast<cir::FPTypeInterface>(type), *value)";
}

// BoolType is a singleton, so the type is rebuilt on read rather than stored.
// Qualified, as the name is ambiguous with mlir::BoolAttr otherwise.
def BoolAttr : DialectAttribute<(attr
  Bool:$value
)> {
  let cType = "::cir::BoolAttr";
  let cBuilder = "get<$_resultType>(context, cir::BoolType::get(context), value)";
}

def ConstPtrAttr : DialectAttribute<(attr
  Ty<"cir::PointerType">:$type,
  Attr<"mlir::IntegerAttr">:$value
)>;

def VTableOffsetAttr : DialectAttribute<(attr
  Ty<"cir::VTableEntryType">:$type,
  SignedVarInt:$value
)>;

//===----------------------------------------------------------------------===//
// Parameterless marker attributes
//===----------------------------------------------------------------------===//
//
// No payload: each costs a kind index instead of its mnemonic.

def CatchAllAttr : DialectAttribute<(attr)>;
def UnwindAttr : DialectAttribute<(attr)>;

//===----------------------------------------------------------------------===//
// Constant initializers
//===----------------------------------------------------------------------===//
//
// Each occurrence embeds its self type's full printed form; encoded, it
// writes a type-table reference instead.

def ZeroAttr : DialectAttribute<(attr
  Type:$type
)>;

def UndefAttr : DialectAttribute<(attr
  Type:$type
)>;

def PoisonAttr : DialectAttribute<(attr
  Type:$type
)>;

def ConstArrayAttr : DialectAttribute<(attr
  Type:$type,
  Attribute:$elts,
  CheckedInt:$trailingZerosNum
)> {
  let cBuilder = "$_resultType::getChecked([&]() { return reader.emitError(); }, context, $_args)";
}

def ConstRecordAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::ArrayAttr">:$members
)> {
  let cBuilder = "$_resultType::getChecked([&]() { return reader.emitError(); }, context, $_args)";
}

// Each carries the aggregate type, which the fallback prints fully expanded.
def CXXCtorAttr : DialectAttribute<(attr
  Type:$type,
  CtorKindParam:$ctorKind,
  Bool:$isTrivial
)>;

def CXXDtorAttr : DialectAttribute<(attr
  Type:$type,
  Bool:$isTrivial
)>;

def CXXAssignAttr : DialectAttribute<(attr
  Type:$type,
  AssignKindParam:$assignKind,
  Bool:$isTrivial
)>;

def VTableAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::ArrayAttr">:$data,
  Attr<"mlir::ArrayAttr">:$address_points
)>;

def BlockAddrDiffAttr : DialectAttribute<(attr
  Ty<"cir::IntType">:$type,
  Attr<"mlir::FlatSymbolRefAttr">:$func,
  Attr<"cir::LabelAttr">:$lhs_label,
  Attr<"cir::LabelAttr">:$rhs_label
)>;

// Containers only pay off once their nested attributes are encoded too.
def GlobalViewAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::FlatSymbolRefAttr">:$symbol,
  OptionalAttribute<"mlir::ArrayAttr">:$indices,
  Bool:$address_point
)>;

def TypeInfoAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::ArrayAttr">:$data
)>;

def DynamicCastInfoAttr : DialectAttribute<(attr
  Attr<"cir::GlobalViewAttr">:$src_rtti,
  Attr<"cir::GlobalViewAttr">:$dest_rtti,
  Attr<"mlir::FlatSymbolRefAttr">:$runtime_func,
  Attr<"mlir::FlatSymbolRefAttr">:$bad_cast_func,
  Attr<"cir::IntAttr">:$offset_hint
)>;

def ConstVectorAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::ArrayAttr">:$elts
)>;

def ConstComplexAttr : DialectAttribute<(attr
  Ty<"cir::ComplexType">:$type,
  Attr<"mlir::TypedAttr">:$real,
  Attr<"mlir::TypedAttr">:$imag
)>;

def DataMemberAttr : DialectAttribute<(attr
  Ty<"cir::DataMemberType">:$type,
  OptionalAttribute<"mlir::DenseI32ArrayAttr">:$member_path
)>;

def MethodAttr : DialectAttribute<(attr
  Ty<"cir::MethodType">:$type,
  StdOptionalAttribute<"mlir::FlatSymbolRefAttr">:$symbol,
  OptionalInt<"uint64_t">:$vtable_index
)> {
  let cBuilder = "$_resultType::getChecked([&]() { return reader.emitError(); }, context, $_args)";
}

class CheckedDialectAttribute<dag d> : DialectAttribute<d> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, $_args)";
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

class CheckedDialectType<dag d> : DialectType<d> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, $_args)";
}

def IntType : CheckedDialectType<(type
  CheckedUnsigned:$width,
  Bool:$is_signed,
  Bool:$is_bit_int
)>;

def SingleType : DialectType<(type)>;
def DoubleType : DialectType<(type)>;
def FP16Type : DialectType<(type)>;
def BF16Type : DialectType<(type)>;
def FP80Type : DialectType<(type)>;
def FP128Type : DialectType<(type)>;
def LongDoubleType : CheckedDialectType<(type
  Type:$underlying
)>;
def MFloat8Type : DialectType<(type)>;

def BoolType : DialectType<(type)>;
def VoidType : DialectType<(type)>;
def VPtrType : DialectType<(type)>;
def VTableEntryType : DialectType<(type)>;

def PointerType : CheckedDialectType<(type
  Type:$pointee,
  OptionalAttribute<"mlir::ptr::MemorySpaceAttrInterface">:$addrSpace
)>;

def ArrayType : CheckedDialectType<(type
  Type:$elementType,
  VarInt:$size
)>;

// Qualified, as the name is ambiguous with mlir::ComplexType otherwise.
def ComplexType : CheckedDialectType<(type
  Type:$elementType
)> {
  let cType = "::cir::ComplexType";
}

def FuncType : DialectType<(type
  Array<Type>:$inputs,
  // Null for a void function.
  OptionalType:$optionalReturnType,
  Bool:$varArg
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, " #
                 "llvm::ArrayRef<mlir::Type>(inputs), optionalReturnType, " #
                 "varArg)";
}

// Qualified, as the name is ambiguous with mlir::VectorType otherwise.
def VectorType : DialectType<(type
  Type:$element_type,
  WithGetter<"$_attrType.getSize().getKnownMinValue()",
             CheckedUnsigned>:$size,
  WithGetter<"$_attrType.isScalable()", Bool>:$scalable,
  VectorAbiKindParam:$kind
)> {
  let cType = "::cir::VectorType";
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, element_type, " #
                 "llvm::ElementCount::get(size, scalable), kind)";
}

def MatrixType : CheckedDialectType<(type
  Type:$element_type,
  VarInt:$num_rows,
  VarInt:$num_columns
)>;

def DataMemberType : CheckedDialectType<(type
  Type:$member_ty,
  Ty<"cir::RecordType">:$class_ty
)>;

def MethodType : DialectType<(type
  Ty<"cir::FuncType">:$member_func_ty,
  Ty<"cir::RecordType">:$class_ty
)>;

def BitFieldType : DialectType<(type
  OptionalType:$storage_type,
  Array<List<Attr<"cir::BitFieldDeclAttr">>>:$fields
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, " #
                 "storage_type, llvm::ArrayRef<cir::BitFieldDeclAttr>(fields))";
}

def CUDADeviceSurfaceType : DialectType<(type)>;
def CUDADeviceTextureType : DialectType<(type)>;
def EhTokenType : DialectType<(type)>;
def CleanupTokenType : DialectType<(type)>;
def CatchTokenType : DialectType<(type)>;
def SveCountType : DialectType<(type)>;
def SveTupleType : CheckedDialectType<(type
  Ty<"cir::VectorType">:$vectorType,
  CheckedUnsigned:$numVectors
)>;

//===----------------------------------------------------------------------===//
// TBAA
//===----------------------------------------------------------------------===//
//
// Descriptors are shared by reference, so a tag does not repeat the struct
// descriptors it refers to.

def String :
  WithParser <"succeeded($_reader.readString($_var))",
  WithBuilder<"$_args",
  WithPrinter<"$_writer.writeOwnedString($_getter)",
  WithType   <"::llvm::StringRef">>>>;

def TBAAOmnipotentCharAttr : DialectAttribute<(attr)>;

def TBAAVTablePointerAttr : DialectAttribute<(attr)>;

def TBAAStructFieldAttr : DialectAttribute<(attr
  VarInt:$offset,
  VarInt:$size,
  Attr<"cir::TBAATagAttr">:$tag
)>;

def TBAAScalarAttr : DialectAttribute<(attr
  String:$id,
  OptionalAttribute<"cir::TBAAScalarAttr">:$parent
)>;

def TBAAMemberAttr : DialectAttribute<(attr
  Attr<"cir::TBAATypeDescriptorAttr">:$type_desc,
  VarInt:$offset
)>;

def TBAAMemberElem : WithGetter<"$_member", Attr<"cir::TBAAMemberAttr">>;

def TBAAStructAttr : DialectAttribute<(attr
  String:$id,
  Array<TBAAMemberElem>:$members
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, id, " #
                 "::llvm::ArrayRef<cir::TBAAMemberAttr>(members))";
}

def TBAATagAttr : DialectAttribute<(attr
  Attr<"cir::TBAATypeDescriptorAttr">:$base,
  Attr<"cir::TBAATypeDescriptorAttr">:$access,
  VarInt:$offset
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, $_args)";
}

//===----------------------------------------------------------------------===//
// Module, function and operation metadata
//===----------------------------------------------------------------------===//

def CheckedUint16 :
  WithParser<"succeeded(readCheckedInt($_reader, $_var))",
  WithPrinter<"$_writer.writeVarInt($_getter)",
  WithType<"uint16_t">>>;

class APIntOfWidth<string width> :
  WithParser <"succeeded(readAPIntOfWidth($_reader, " # width # ", $_var))",
  WithBuilder<"$_args",
  WithPrinter<"$_writer.writeAPIntWithKnownWidth($_getter)",
  WithType   <"FailureOr<APInt>">>>>;

def CheckedUint32 :
  WithParser<"succeeded(readCheckedInt($_reader, $_var))",
  WithPrinter<"$_writer.writeVarInt($_getter)",
  WithType<"uint32_t">>>;

class OptionalEnumParam<string name> :
  WithParser<"succeeded(readOptionalEnum($_reader, $_var, cir::symbolize" #
             name # ", \"" # name # "\"))",
  WithBuilder<"$_args",
  WithPrinter<"writeOptionalEnum($_writer, $_getter)",
  WithType<"std::optional<cir::" # name # ">">>>>;

def AnnotationAttr : CheckedDialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name,
  OptionalAttribute<"mlir::ArrayAttr">:$args
)>;

def CmpThreeWayInfoAttr : CheckedDialectAttribute<(attr
  EnumParam<"CmpOrdering">:$ordering,
  SignedVarInt:$lt,
  SignedVarInt:$eq,
  SignedVarInt:$gt,
  OptionalInt<"int64_t">:$unordered
)>;

def CXXModuleInitAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name,
  Attr<"mlir::LocationAttr">:$loc
)>;

def DataMemberOffsetAttr : DialectAttribute<(attr
  Ty<"cir::DataMemberType">:$type,
  VarInt:$offset
)>;

def DynamicInitGuardAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name
)>;

def DynamicInitInfoAttr : DialectAttribute<(attr
  Bool:$local,
  EnumParam<"TLSKind">:$tls,
  Bool:$is_inline,
  EnumParam<"TemplateSpecializationKind">:$tsk
)>;

def EhFilterAttr : CheckedDialectAttribute<(attr
  Attr<"mlir::ArrayAttr">:$permitted_types
)>;

def EhUnexpectedAttr : DialectAttribute<(attr)>;

def FenvAttr : DialectAttribute<(attr
  EnumParam<"FPDynamicRoundingMode">:$dynamic_rounding_mode,
  EnumParam<"FPExceptionMode">:$except_mode,
  Bool:$strict_except
)>;

def FuncIdentityAttr : EnumAttribute<"KnownFuncKind", "kind">;

class GlobalCtorDtorAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$name,
  CheckedInt:$priority,
  OptionalAttribute<"mlir::FlatSymbolRefAttr">:$associated
)>;

def GlobalCtorAttr : GlobalCtorDtorAttr;
def GlobalDtorAttr : GlobalCtorDtorAttr;

def GlobalOffsetAttr : DialectAttribute<(attr
  Type:$type,
  Attr<"mlir::FlatSymbolRefAttr">:$symbol,
  SignedVarInt:$offset,
  Bool:$inbounds
)>;

def LoopHintAttr : CheckedDialectAttribute<(attr
  OptionalAttribute<"mlir::UnitAttr">:$must_progress,
  OptionalAttribute<"mlir::BoolAttr">:$vectorize_enable,
  CheckedUint32:$vectorize_width,
  OptionalAttribute<"mlir::BoolAttr">:$vectorize_scalable,
  OptionalAttribute<"mlir::BoolAttr">:$vectorize_predicate,
  CheckedUint32:$interleave_count,
  OptionalEnumParam<"LoopUnrollMode">:$unroll,
  CheckedUint32:$unroll_count,
  OptionalEnumParam<"LoopUnrollMode">:$unroll_and_jam,
  CheckedUint32:$unroll_and_jam_count,
  OptionalAttribute<"mlir::BoolAttr">:$distribute,
  OptionalAttribute<"mlir::UnitAttr">:$pipeline_disabled,
  CheckedUint32:$pipeline_initiation_interval,
  OptionalAttribute<"mlir::UnitAttr">:$licm_disabled,
  OptionalAttribute<"mlir::UnitAttr">:$parallel,
  CheckedUint32:$code_align,
  OptionalAttribute<"mlir::UnitAttr">:$vectorized,
  OptionalAttribute<"mlir::Attribute">:$unroll_and_jam_inner
)>;

def LoweringOptionsAttr : DialectAttribute<(attr
  Bool:$exceptions,
  Bool:$threadsafe_statics,
  Bool:$cuda,
  Bool:$cuda_is_device,
  Bool:$hip,
  Bool:$hlsl,
  Bool:$sycl_is_device,
  Bool:$gpu_rdc,
  Bool:$openmp,
  Bool:$openmp_is_target_device,
  CheckedInt32:$clang_abi_compat,
  CheckedInt32:$long_double_size,
  Bool:$sanitize_address,
  Bool:$sanitize_kernel_address,
  Bool:$sanitize_hwaddress,
  Bool:$enable_noundef_attrs,
  Bool:$no_trapping_math,
  CheckedUint32:$ssp_buffer_size,
  CheckedUint32:$loop_alignment
)>;

def MemoryEffectsAttr : DialectAttribute<(attr
  EnumParam<"ModRefInfo">:$other,
  EnumParam<"ModRefInfo">:$arg_mem,
  EnumParam<"ModRefInfo">:$inaccessible_mem,
  EnumParam<"ModRefInfo">:$errno_mem,
  EnumParam<"ModRefInfo">:$target_mem0,
  EnumParam<"ModRefInfo">:$target_mem1
)>;

def OffsetPairAttr : DialectAttribute<(attr
  VarInt:$start,
  VarInt:$end
)>;

def RecordLayoutAttr : CheckedDialectAttribute<(attr
  EnumParam<"ArgPassingKind">:$arg_passing_kind,
  Bool:$has_trivial_dtor,
  VarInt:$record_align,
  VarInt:$unadjusted_align,
  Bool:$transparent_union,
  Bool:$flexible_array_member
)>;

def ThreadLocalGlobalWrapperInitAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$wrapper_name,
  Attr<"mlir::StringAttr">:$init_name,
  OptionalAttribute<"mlir::StringAttr">:$guard_name
)>;

def TypeMetadataAttr : DialectAttribute<(attr
  VarInt:$offset,
  Attr<"mlir::StringAttr">:$type_id,
  Bool:$internal
)>;

def UsualDeleteParamsAttr : DialectAttribute<(attr
  Bool:$size,
  OptionalInt<"uint64_t">:$alignment,
  Bool:$type_aware_delete,
  Bool:$destroying_delete
)>;

// Publishes a named record before its members are read; see startRecordRead.
class RecordStart<string type, string keyArgs> :
  WithParser<"succeeded(startRecordRead($_reader, context, name, $_var" #
             keyArgs # "))",
  WithBuilder<"$_args",
  WithPrinter<"",
  WithType<type>>>>;

def StructType : DialectType<(type
  OptionalAttribute<"mlir::StringAttr">:$name,
  Bool:$is_class,
  RecordStart<"cir::StructType", ", is_class">:$partial,
  Bool:$incomplete,
  Bool:$packed,
  Array<Type>:$members,
  Array<List<RecordMemberKindParam>>:$member_kinds
)> {
  let cBuilder = "buildStruct(reader, context, partial, name, is_class, " #
                 "incomplete, packed, members, member_kinds)";
}

def UnionType : DialectType<(type
  OptionalAttribute<"mlir::StringAttr">:$name,
  RecordStart<"cir::UnionType", "">:$partial,
  Bool:$incomplete,
  Bool:$packed,
  Array<Type>:$members,
  OptionalType:$padding,
  Array<List<RecordMemberKindParam>>:$member_kinds
)> {
  let cBuilder = "buildUnion(reader, context, partial, name, incomplete, " #
                 "packed, members, padding, member_kinds)";
}

//===----------------------------------------------------------------------===//
// Offloading and target
//===----------------------------------------------------------------------===//
//
// ASTVarDeclAttr has no encoding: the clang::VarDecl it points to cannot
// outlive the compilation that produced it.

// The getter returns a temporary, so the string is copied into the bytecode
// rather than referenced.
def StdString :
  WithParser <"succeeded(readStdString($_reader, $_var))",
  WithPrinter<"writeStdString($_writer, $_getter)",
  WithType   <"std::string">>>;

def CUDAKernelNameAttr : DialectAttribute<(attr
  Attr<"mlir::StringAttr">:$kernel_name
)>;

def CUDAExternallyInitializedAttr : DialectAttribute<(attr)>;

def CUDAVarRegistrationInfoAttr : DialectAttribute<(attr
  StdString:$device_side_name,
  EnumParam<"CUDADeviceVarKind">:$kind,
  Bool:$isExtern,
  Bool:$isConstant,
  Bool:$isManaged,
  CheckedInt32:$surfTexType,
  Bool:$normalized
)>;

def CUDAOffloadEntryAttr : DialectAttribute<(attr
  CheckedUint16:$kind,
  Attr<"mlir::FlatSymbolRefAttr">:$addr,
  Attr<"mlir::StringAttr">:$name,
  VarInt:$size,
  CheckedUint32:$flags,
  VarInt:$data,
  OptionalAttribute<"mlir::FlatSymbolRefAttr">:$aux_addr
)>;

def OpenCLKernelArgMetadataAttr : CheckedDialectAttribute<(attr
  Attr<"mlir::ArrayAttr">:$addr_space,
  Attr<"mlir::ArrayAttr">:$access_qual,
  Attr<"mlir::ArrayAttr">:$type,
  Attr<"mlir::ArrayAttr">:$base_type,
  Attr<"mlir::ArrayAttr">:$type_qual,
  OptionalAttribute<"mlir::ArrayAttr">:$name
)>;

def MaxWorkGroupSizeAttr : DialectAttribute<(attr
  CheckedUint32:$x,
  CheckedUint32:$y,
  CheckedUint32:$z
)>;

def VScaleRangeAttr : CheckedDialectAttribute<(attr
  CheckedUint32:$min,
  CheckedUint32:$max
)>;

// The width is stored once; both bounds are read back at that width.
def ConstantRangeAttr : CheckedDialectAttribute<(attr
  CheckedUint32:$bitWidth,
  APIntOfWidth<"bitWidth">:$lower,
  APIntOfWidth<"bitWidth">:$upper
)> {
  let cBuilder = "$_resultType::getChecked(" #
                 "[&]() { return reader.emitError(); }, context, *lower, *upper)";
}

def TargetAddressSpaceAttr : DialectAttribute<(attr
  CheckedUnsigned:$value
)>;

def SanitizerMetadataAttr : DialectAttribute<(attr
  Bool:$no_address,
  Bool:$no_hw_address
)>;

def BitIntSpecAttr : CheckedDialectAttribute<(attr
  CheckedUint32:$max_align
)>;

def PtrSpecAttr : CheckedDialectAttribute<(attr
  CheckedUint32:$size,
  CheckedUint32:$abi,
  CheckedUint32:$preferred,
  CheckedUint32:$index
)>;

def VectorSpecAttr : CheckedDialectAttribute<(attr
  CheckedUint32:$max_align
)>;

def CIRDialectAttributes : DialectAttributes<"CIR"> {
  let elems = [
    OptInfoAttr,
    AddressPointAttr,
    OpenCLVersionAttr,
    BlockAddrInfoAttr,
    BitfieldInfoAttr,
    IntAttr,
    FPAttr,
    BoolAttr,
    ConstPtrAttr,
    CatchAllAttr,
    UnwindAttr,
    ZeroAttr,
    UndefAttr,
    PoisonAttr,
    ConstArrayAttr,
    ConstRecordAttr,
    VTableAttr,
    BlockAddrDiffAttr,
    CXXCtorAttr,
    CXXDtorAttr,
    CXXAssignAttr,
    GlobalViewAttr,
    TypeInfoAttr,
    DynamicCastInfoAttr,
    ConstVectorAttr,
    ConstComplexAttr,
    DataMemberAttr,
    MethodAttr,
    BitFieldDeclAttr,
    TBAAOmnipotentCharAttr,
    TBAAScalarAttr,
    TBAAMemberAttr,
    TBAAStructAttr,
    TBAATagAttr,
    TBAAVTablePointerAttr,
    TBAAStructFieldAttr,
    VTableOffsetAttr,
    AsmFlavorAttr,
    AssumeBundleKindAttr,
    AtomicFetchKindAttr,
    AwaitKindAttr,
    CallingConvAttr,
    CaseOpKindAttr,
    CastKindAttr,
    CleanupKindAttr,
    CmpOpKindAttr,
    ComplexRangeKindAttr,
    CoroutineKindAttr,
    DynamicCastKindAttr,
    FastMathFlagsAttr,
    FCmpOpKindAttr,
    FPClassTestAttr,
    FramePointerKindAttr,
    GlobalLinkageKindAttr,
    InitCatchKindAttr,
    InlineKindAttr,
    LangAddressSpaceAttr,
    MemOrderAttr,
    OffloadKindAttr,
    SourceLanguageAttr,
    SyncScopeKindAttr,
    TLSModelAttr,
    TailCallKindAttr,
    UnwindTableKindAttr,
    VTableKindAttr,
    AnnotationAttr,
    CmpThreeWayInfoAttr,
    CXXModuleInitAttr,
    DataMemberOffsetAttr,
    DynamicInitGuardAttr,
    DynamicInitInfoAttr,
    EhFilterAttr,
    EhUnexpectedAttr,
    FenvAttr,
    FuncIdentityAttr,
    GlobalCtorAttr,
    GlobalDtorAttr,
    GlobalOffsetAttr,
    LoopHintAttr,
    LoweringOptionsAttr,
    MemoryEffectsAttr,
    OffsetPairAttr,
    RecordLayoutAttr,
    ThreadLocalGlobalWrapperInitAttr,
    TypeMetadataAttr,
    UsualDeleteParamsAttr,
    CUDAKernelNameAttr,
    CUDAExternallyInitializedAttr,
    CUDAVarRegistrationInfoAttr,
    CUDAOffloadEntryAttr,
    OpenCLKernelArgMetadataAttr,
    MaxWorkGroupSizeAttr,
    VScaleRangeAttr,
    TargetAddressSpaceAttr,
    SanitizerMetadataAttr,
    BitIntSpecAttr,
    PtrSpecAttr,
    VectorSpecAttr,
    CodeModelAttr,
    VCallVisibilityAttr,
    LabelAttr,
    ConstantRangeAttr,
    // APPEND ONLY. An entry's position in this list *is* its kind
    // discriminator on disk, so inserting one renumbers every entry after
    // it. No dialect version is recorded yet, so this is a same-revision
    // scheme, not a compatibility promise.
  ];
}

def CIRDialectTypes : DialectTypes<"CIR"> {
  let elems = [
    IntType,
    SingleType,
    DoubleType,
    FP16Type,
    BF16Type,
    FP80Type,
    FP128Type,
    LongDoubleType,
    BoolType,
    VoidType,
    VPtrType,
    PointerType,
    ArrayType,
    ComplexType,
    FuncType,
    VectorType,
    MatrixType,
    DataMemberType,
    MethodType,
    BitFieldType,
    CUDADeviceSurfaceType,
    CUDADeviceTextureType,
    EhTokenType,
    CleanupTokenType,
    CatchTokenType,
    MFloat8Type,
    SveCountType,
    StructType,
    UnionType,
    VTableEntryType,
    SveTupleType,
    // APPEND ONLY, as for the attributes.
  ];
}

#endif // CIR_DIALECT_BYTECODE
