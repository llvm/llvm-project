//===- WebAssembly.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABIInfoImpl.h"
#include "TargetInfo.h"
#include "clang/AST/RecordLayout.h"
#include "clang/Basic/DiagnosticFrontend.h"

using namespace clang;
using namespace clang::CodeGen;

//===----------------------------------------------------------------------===//
// WebAssembly ABI Implementation
//
// This is a very simple ABI that relies a lot on DefaultABIInfo.
//===----------------------------------------------------------------------===//

class WebAssemblyABIInfo final : public ABIInfo {
  DefaultABIInfo defaultInfo;
  WebAssemblyABIKind Kind;

public:
  explicit WebAssemblyABIInfo(CodeGen::CodeGenTypes &CGT,
                              WebAssemblyABIKind Kind)
      : ABIInfo(CGT), defaultInfo(CGT), Kind(Kind) {}

private:
  ABIArgInfo classifyReturnType(QualType RetTy, bool UseMultivalue) const;
  ABIArgInfo classifyArgumentType(QualType Ty, bool UseMultivalue) const;
  ABIArgInfo classifyMultivalueAggregate(QualType Ty, bool IsReturn) const;

  // DefaultABIInfo's classifyReturnType and classifyArgumentType are
  // non-virtual, but computeInfo and EmitVAArg are virtual, so we
  // overload them.
  void computeInfo(CGFunctionInfo &FI) const override {
    bool IsMultivalue =
        FI.getCallingConvention() == llvm::CallingConv::WASM_Multivalue;
    if (!getCXXABI().classifyReturnType(FI))
      FI.getReturnInfo() = classifyReturnType(FI.getReturnType(), IsMultivalue);
    // Variadic arguments are passed through the caller-allocated buffer using
    // the "C" convention; they are never flattened by wasm-multivalue.
    unsigned NumRequiredArgs = FI.getNumRequiredArgs();
    unsigned ArgIdx = 0;
    for (auto &Arg : FI.arguments()) {
      Arg.info = classifyArgumentType(Arg.type,
                                      IsMultivalue && ArgIdx < NumRequiredArgs);
      ++ArgIdx;
    }
  }

  RValue EmitVAArg(CodeGenFunction &CGF, Address VAListAddr, QualType Ty,
                   AggValueSlot Slot) const override;
};

class WebAssemblyTargetCodeGenInfo final : public TargetCodeGenInfo {
public:
  explicit WebAssemblyTargetCodeGenInfo(CodeGen::CodeGenTypes &CGT,
                                        WebAssemblyABIKind K)
      : TargetCodeGenInfo(std::make_unique<WebAssemblyABIInfo>(CGT, K)) {
    SwiftInfo =
        std::make_unique<SwiftABIInfo>(CGT, /*SwiftErrorInRegister=*/false);
  }

  void setTargetAttributes(const Decl *D, llvm::GlobalValue *GV,
                           CodeGen::CodeGenModule &CGM) const override {
    TargetCodeGenInfo::setTargetAttributes(D, GV, CGM);
    if (const auto *VD = dyn_cast_or_null<VarDecl>(D)) {
      auto *Global = cast<llvm::GlobalVariable>(GV);
      const auto *ModuleAttr = VD->getAttr<WebAssemblyImportModuleAttr>();
      const auto *NameAttr = VD->getAttr<WebAssemblyImportNameAttr>();
      if (ModuleAttr || NameAttr) {
        if (VD->isThisDeclarationADefinition() != VarDecl::DeclarationOnly) {
          bool IsExplicit = (ModuleAttr && !ModuleAttr->isInherited()) ||
                            (NameAttr && !NameAttr->isInherited());
          if (IsExplicit) {
            auto AttrLoc = ModuleAttr ? ModuleAttr->getLocation()
                                      : NameAttr->getLocation();
            CGM.getDiags().Report(AttrLoc, diag::err_fe_backend_unsupported)
                << "import attribute cannot be applied to a definition";
          }
          return;
        }
        if (Global->getAddressSpace() == 0) {
          auto AttrLoc =
              ModuleAttr ? ModuleAttr->getLocation() : NameAttr->getLocation();
          CGM.getDiags().Report(AttrLoc, diag::err_fe_backend_unsupported)
              << "import attribute cannot be applied to a non-wasm-variable "
                 "global";
          return;
        }
        if (ModuleAttr)
          Global->addAttribute("wasm-import-module",
                               ModuleAttr->getImportModule());
        if (NameAttr)
          Global->addAttribute("wasm-import-name", NameAttr->getImportName());
      }
      if (const auto *Attr = VD->getAttr<WebAssemblyExportNameAttr>()) {
        Global->addAttribute("wasm-export-name", Attr->getExportName());
      }
    } else if (const auto *FD = dyn_cast_or_null<FunctionDecl>(D)) {
      auto *Fn = cast<llvm::Function>(GV);
      const auto *ModuleAttr = FD->getAttr<WebAssemblyImportModuleAttr>();
      const auto *NameAttr = FD->getAttr<WebAssemblyImportNameAttr>();
      if (ModuleAttr || NameAttr) {
        if (FD->isThisDeclarationADefinition()) {
          bool IsExplicit = (ModuleAttr && !ModuleAttr->isInherited()) ||
                            (NameAttr && !NameAttr->isInherited());
          if (IsExplicit) {
            auto AttrLoc = ModuleAttr ? ModuleAttr->getLocation()
                                      : NameAttr->getLocation();
            CGM.getDiags().Report(AttrLoc, diag::err_fe_backend_unsupported)
                << "import attribute cannot be applied to a definition";
            auto *NonConstFD = const_cast<FunctionDecl *>(FD);
            NonConstFD->dropAttr<WebAssemblyImportModuleAttr>();
            NonConstFD->dropAttr<WebAssemblyImportNameAttr>();
          }
          return;
        }
        if (ModuleAttr)
          Fn->addFnAttr("wasm-import-module", ModuleAttr->getImportModule());
        if (NameAttr)
          Fn->addFnAttr("wasm-import-name", NameAttr->getImportName());
      }
      if (const auto *Attr = FD->getAttr<WebAssemblyExportNameAttr>()) {
        Fn->addFnAttr("wasm-export-name", Attr->getExportName());
      }

      if (!FD->doesThisDeclarationHaveABody() && !FD->hasPrototype())
        Fn->addFnAttr("no-prototype");
    }
  }

  /// Return the WebAssembly externref reference type.
  virtual llvm::Type *getWasmExternrefReferenceType() const override {
    return llvm::Type::getWasm_ExternrefTy(getABIInfo().getVMContext());
  }
  /// Return the WebAssembly funcref reference type.
  virtual llvm::Type *getWasmFuncrefReferenceType() const override {
    return llvm::Type::getWasm_FuncrefTy(getABIInfo().getVMContext());
  }
};

namespace {

/// A scalar leaf field of an aggregate flattened for the wasm-multivalue
/// calling convention
struct MVField {
  enum class FieldKind { Int, F32, F64 };

  CharUnits Offset;
  FieldKind Kind;
  CharUnits Size;
};

/// A single WebAssembly value produced by classifying flattened fields.
struct MVValue {
  enum class ValueKind { I32, I64, F32, F64 };

  CharUnits Offset;
  ValueKind Kind;
};

/// The result of mapping flattened fields onto WebAssembly values.
struct MVClassification {
  SmallVector<MVValue, 8> Values;
  unsigned NumInt = 0;
  unsigned NumFP = 0;
};

} // namespace

/// Flattening an aggregate with more fields than this is guaranteed to
/// produce more than 100 values: every field occupies at least one byte and
/// an integer unit spans at most 8 bytes, so each value covers at most 8
/// fields. That exceeds the wasm-multivalue 100-value result
/// limit, and definitely the 2-integer/4-floating-point parameter limits, so
/// flattening can fail early without changing the classification in either
/// position.
static constexpr unsigned MaxMVFlattenedFields = 800;

/// Append a flattened scalar field, which must lie at an offset that is a
/// multiple of its natural alignment (equal to its size for every flattened
/// scalar field). Returns false for unnaturally aligned fields, e.g. when the
/// layout was altered by __attribute__((packed)) or #pragma pack.
static bool pushMVField(SmallVectorImpl<MVField> &Fields, CharUnits Offset,
                        MVField::FieldKind Kind, CharUnits Size) {
  if (!Offset.isMultipleOf(Size))
    return false;
  Fields.push_back({Offset, Kind, Size});
  return true;
}

static bool flattenMVFields(ASTContext &Ctx, QualType Ty, CharUnits Offset,
                            SmallVectorImpl<MVField> &Fields);

/// A record member can be flattened unless it is a bit-field or a
/// potentially-overlapping ([[no_unique_address]]) member, which may share
/// storage with other fields.
static bool isFlattenableMVField(const FieldDecl *FD) {
  return !FD->isBitField() && !FD->hasAttr<NoUniqueAddressAttr>();
}

/// Flatten a union at byte offset \p Offset. A union with exactly one member
/// flattens to the flattened fields of that member. A union with more than
/// one member flattens to a single integer field covering the union's size,
/// if the union is at most 8 bytes and every member's flattened fields are
/// all integer fields.
static bool flattenMVUnionFields(ASTContext &Ctx, const RecordDecl *RD,
                                 CharUnits Offset,
                                 SmallVectorImpl<MVField> &Fields) {
  if (!llvm::all_of(RD->fields(), isFlattenableMVField))
    return false;
  auto Members = llvm::to_vector<4>(RD->fields());
  if (Members.empty())
    return true;
  if (Members.size() == 1)
    return flattenMVFields(Ctx, Members.front()->getType(), Offset, Fields);

  CharUnits Size = Ctx.getASTRecordLayout(RD).getSize();
  if (Size > CharUnits::fromQuantity(8))
    return false;
  for (const FieldDecl *FD : Members) {
    SmallVector<MVField, 8> MemberFields;
    if (!flattenMVFields(Ctx, FD->getType(), CharUnits::Zero(), MemberFields))
      return false;
    if (!llvm::all_of(MemberFields, [](const MVField &F) {
          return F.Kind == MVField::FieldKind::Int;
        }))
      return false;
  }
  // Push directly: the synthetic field covers the union's storage, so its
  // size need not be a power of two and its members may lie at any offsets
  // within it; the offset-alignment check does not apply.
  Fields.push_back({Offset, MVField::FieldKind::Int, Size});
  return true;
}

/// Flatten a struct or class at byte offset \p Offset to the flattened
/// fields of its non-virtual base subobjects and non-static data members,
/// each at its offset within the complete object.
static bool flattenMVStructFields(ASTContext &Ctx, const RecordDecl *RD,
                                  CharUnits Offset,
                                  SmallVectorImpl<MVField> &Fields) {
  const ASTRecordLayout &Layout = Ctx.getASTRecordLayout(RD);

  if (const auto *CXXRD = dyn_cast<CXXRecordDecl>(RD)) {
    if (CXXRD->getNumVBases() != 0)
      return false;
    for (const CXXBaseSpecifier &Base : CXXRD->bases()) {
      const CXXRecordDecl *BaseRD = Base.getType()->getAsCXXRecordDecl();
      // An empty base contributes no fields.
      if (BaseRD->isEmpty())
        continue;
      if (!flattenMVFields(Ctx, Base.getType(),
                           Offset + Layout.getBaseClassOffset(BaseRD), Fields))
        return false;
    }
  }

  if (!llvm::all_of(RD->fields(), isFlattenableMVField))
    return false;
  for (const FieldDecl *FD : RD->fields()) {
    CharUnits FieldOffset =
        Ctx.toCharUnitsFromBits(Layout.getFieldOffset(FD->getFieldIndex()));
    if (!flattenMVFields(Ctx, FD->getType(), Offset + FieldOffset, Fields))
      return false;
  }
  return true;
}

/// Compute the "flattened fields" of \p Ty at byte offset \p Offset for the
/// wasm-multivalue calling convention, appending them to \p Fields in
/// declaration order.
///
/// Returns false if flattening fails, in which case the type is classified
/// INDIRECT. Flattening fails for types that recursively contain bit-fields,
/// flexible array members, fields at unnaturally aligned offsets (e.g.
/// because the layout was altered by __attribute__((packed)) or
/// #pragma pack), unions larger than 8 bytes or with non-integer-flattening
/// members, C++ classes with virtual bases or potentially-overlapping
/// ([[no_unique_address]]) members, and any scalar type without a defined
/// classification (e.g. vectors or _Float16).
static bool flattenMVFields(ASTContext &Ctx, QualType Ty, CharUnits Offset,
                            SmallVectorImpl<MVField> &Fields) {
  if (Fields.size() > MaxMVFlattenedFields)
    return false;

  // A _Complex type flattens as a struct with real and imaginary fields of
  // its corresponding floating-point type. Complex integer types have no
  // specified classification.
  if (const auto *CT = Ty->getAs<ComplexType>()) {
    QualType Elt = CT->getElementType();
    if (!Elt->isRealFloatingType())
      return false;
    CharUnits EltSize = Ctx.getTypeSizeInChars(Elt);
    return flattenMVFields(Ctx, Elt, Offset, Fields) &&
           flattenMVFields(Ctx, Elt, Offset + EltSize, Fields);
  }

  // An array flattens to the flattened fields of its elements in index
  // order.
  if (const auto *AT = Ctx.getAsArrayType(Ty)) {
    const auto *CAT = dyn_cast<ConstantArrayType>(AT);
    if (!CAT)
      return false;
    QualType Elt = CAT->getElementType();
    uint64_t N = CAT->getZExtSize();
    SmallVector<MVField, 8> EltFields;
    if (!flattenMVFields(Ctx, Elt, N ? Offset : CharUnits::Zero(), EltFields))
      return false;
    if (EltFields.empty())
      return true;
    // Checking N by itself keeps the multiplication in the second comparison
    // from overflowing.
    if (N > MaxMVFlattenedFields ||
        Fields.size() + N * EltFields.size() > MaxMVFlattenedFields)
      return false;
    CharUnits EltSize = Ctx.getTypeSizeInChars(Elt);
    if (N != 0)
      Fields.append(EltFields.begin(), EltFields.end());
    for (uint64_t I = 1; I < N; ++I)
      if (!flattenMVFields(Ctx, Elt, Offset + EltSize * I, Fields))
        return false;
    return true;
  }

  if (const auto *RD = Ty->getAsRecordDecl()) {
    if (RD->hasFlexibleArrayMember())
      return false;
    return RD->isUnion() ? flattenMVUnionFields(Ctx, RD, Offset, Fields)
                         : flattenMVStructFields(Ctx, RD, Offset, Fields);
  }

  CharUnits Size = Ctx.getTypeSizeInChars(Ty);

  if (Ty->isRealFloatingType()) {
    switch (Ty->castAs<BuiltinType>()->getKind()) {
    case BuiltinType::Float:
      return pushMVField(Fields, Offset, MVField::FieldKind::F32, Size);
    case BuiltinType::Double:
      return pushMVField(Fields, Offset, MVField::FieldKind::F64, Size);
    case BuiltinType::LongDouble:
    case BuiltinType::Float128: {
      // Treated as two consecutive 8-byte integer fields.
      CharUnits Eight = CharUnits::fromQuantity(8);
      return pushMVField(Fields, Offset, MVField::FieldKind::Int, Eight) &&
             pushMVField(Fields, Offset + Eight, MVField::FieldKind::Int,
                         Eight);
    }
    default:
      // _Float16, __bf16, and any other floating type have no specified
      // classification.
      return false;
    }
  }

  if (const auto *MPT = Ty->getAs<MemberPointerType>()) {
    // A pointer to a member function is classified as a struct of its
    // pointer and adjustment components; a pointer to a data member is a
    // single ptrdiff_t.
    if (MPT->isMemberFunctionPointer()) {
      CharUnits Half = Size / 2;
      return pushMVField(Fields, Offset, MVField::FieldKind::Int, Half) &&
             pushMVField(Fields, Offset + Half, MVField::FieldKind::Int, Half);
    }
    return pushMVField(Fields, Offset, MVField::FieldKind::Int, Size);
  }

  if (Ty->isIntegralOrEnumerationType() || Ty->isPointerType() ||
      Ty->isReferenceType() || Ty->isBlockPointerType() ||
      Ty->isNullPtrType()) {
    // A field wider than 64 bits (__int128_t and _BitInt(N) with N > 64) is
    // treated as two consecutive 8-byte integer fields.
    if (Size > CharUnits::fromQuantity(8)) {
      if (Size != CharUnits::fromQuantity(16))
        return false;
      CharUnits Eight = CharUnits::fromQuantity(8);
      return pushMVField(Fields, Offset, MVField::FieldKind::Int, Eight) &&
             pushMVField(Fields, Offset + Eight, MVField::FieldKind::Int,
                         Eight);
    }
    return pushMVField(Fields, Offset, MVField::FieldKind::Int, Size);
  }

  // Vectors, _Float16/__bf16, atomics, WebAssembly reference types, and any
  // other unhandled type have no specified classification.
  return false;
}

/// Return the byte width of the WebAssembly value type \p Kind.
static CharUnits mvValueWidth(MVValue::ValueKind Kind) {
  return CharUnits::fromQuantity(
      Kind == MVValue::ValueKind::I32 || Kind == MVValue::ValueKind::F32 ? 4
                                                                         : 8);
}

/// Map flattened fields, which must be in offset order, onto a sequence of
/// WebAssembly values: floating-point fields become individual f32/f64
/// values, and each maximal run of consecutive integer fields is bit-packed
/// into i32/i64 "integer units" based on the fields' in-memory offsets.
///
/// Returns std::nullopt, classifying the type INDIRECT, if a value's offset
/// lies within the bytes of the preceding value's type. Rejecting these
/// guarantees that every value of a classification can be loaded from and
/// stored to the object at its own offset without touching another value's
/// bytes. This can only happen in C++, where empty bases and members can
/// shift a run of integer fields to a base offset that is not a multiple of
/// 4, letting an i64 unit's window reach into the next value.
static std::optional<MVClassification>
classifyMVFields(ArrayRef<MVField> Fields) {
  MVClassification Result;

  bool InUnit = false;
  CharUnits UnitBase, UnitEnd;
  bool UnitHasWide = false;
  auto FlushUnit = [&] {
    if (!InUnit)
      return;
    // An integer unit whose fields all lie within the 4 bytes starting at
    // its base is an i32 value; any other integer unit is an i64 value.
    Result.Values.push_back({UnitBase,
                             UnitEnd - UnitBase <= CharUnits::fromQuantity(4)
                                 ? MVValue::ValueKind::I32
                                 : MVValue::ValueKind::I64});
    ++Result.NumInt;
    InUnit = false;
  };

  for (const MVField &F : Fields) {
    if (F.Kind != MVField::FieldKind::Int) {
      // Floating-point fields are never bit-packed together with other
      // fields; they also end the current run of integer fields.
      FlushUnit();
      Result.Values.push_back({F.Offset, F.Kind == MVField::FieldKind::F32
                                             ? MVValue::ValueKind::F32
                                             : MVValue::ValueKind::F64});
      ++Result.NumFP;
      continue;
    }
    // Add the field to the current integer unit if it lies entirely within
    // the 8 bytes starting at the unit's base and the unit would contain at
    // most one field of 4 bytes or more; otherwise begin a new unit based at
    // the field's offset.
    bool Wide = F.Size >= CharUnits::fromQuantity(4);
    CharUnits FieldEnd = F.Offset + F.Size;
    if (InUnit && FieldEnd <= UnitBase + CharUnits::fromQuantity(8) &&
        !(UnitHasWide && Wide)) {
      UnitEnd = std::max(UnitEnd, FieldEnd);
      UnitHasWide |= Wide;
    } else {
      FlushUnit();
      InUnit = true;
      UnitBase = F.Offset;
      UnitEnd = FieldEnd;
      UnitHasWide = Wide;
    }
  }
  FlushUnit();

  for (auto [A, B] : llvm::zip(Result.Values, llvm::drop_begin(Result.Values)))
    if (B.Offset < A.Offset + mvValueWidth(A.Kind))
      return std::nullopt;

  return Result;
}

/// Build the coerce-and-expand lowering of a classification: a packed struct
/// whose non-padding elements each produce one WebAssembly value and sit at
/// that value's offset, so that each element is loaded from and stored to
/// the right bytes of the object. An integer unit whose 4/8-byte window
/// extends beyond the end of the object is narrowed to the bytes that
/// remain; the wasm value's bits beyond the unit's fields are unspecified,
/// and narrow integer arguments and returns are anyext'd by the backend.
static ABIArgInfo getMVCoerceAndExpand(ArrayRef<MVValue> Values,
                                       CharUnits ObjSize,
                                       llvm::LLVMContext &VMCtx,
                                       const llvm::DataLayout &DL) {
  SmallVector<llvm::Type *, 8> Elems, UnpaddedElems;
  CharUnits Cursor = CharUnits::Zero();
  for (const MVValue &V : Values) {
    // classifyMVFields rejected values whose offset lies within the bytes of
    // the preceding value's type, and an element's allocation size only
    // differs from its value type's width when the unit was narrowed at the
    // end of the object, where no further value can follow.
    assert(V.Offset >= Cursor && "overlapping values");
    if (V.Offset > Cursor)
      Elems.push_back(llvm::ArrayType::get(llvm::Type::getInt8Ty(VMCtx),
                                           (V.Offset - Cursor).getQuantity()));
    llvm::Type *ElemTy;
    switch (V.Kind) {
    case MVValue::ValueKind::F32:
      ElemTy = llvm::Type::getFloatTy(VMCtx);
      break;
    case MVValue::ValueKind::F64:
      ElemTy = llvm::Type::getDoubleTy(VMCtx);
      break;
    case MVValue::ValueKind::I32:
    case MVValue::ValueKind::I64: {
      CharUnits Width = std::min(mvValueWidth(V.Kind), ObjSize - V.Offset);
      ElemTy = llvm::IntegerType::get(VMCtx, Width.getQuantity() * 8);
      break;
    }
    }
    Elems.push_back(ElemTy);
    UnpaddedElems.push_back(ElemTy);
    Cursor = V.Offset + CharUnits::fromQuantity(DL.getTypeAllocSize(ElemTy));
  }

  auto *CoerceTy = llvm::StructType::get(VMCtx, Elems, /*isPacked=*/true);
  llvm::Type *UnpaddedTy = UnpaddedElems.size() == 1
                               ? UnpaddedElems.front()
                               : llvm::StructType::get(VMCtx, UnpaddedElems);
  return ABIArgInfo::getCoerceAndExpand(CoerceTy, UnpaddedTy);
}

/// Classify an aggregate type according to the wasm-multivalue, in phases: flatten
/// the aggregate into its leaf scalar fields, map the fields onto a sequence
/// of WebAssembly values, apply the positional limits, and build the
/// coerce-and-expand lowering. A parameter whose classification needs more
/// than 2 integer values or more than 4 floating-point values, and a result
/// whose classification needs more than 100 values, is passed indirectly.
ABIArgInfo WebAssemblyABIInfo::classifyMultivalueAggregate(QualType Ty,
                                                           bool IsReturn) const {
  ASTContext &Ctx = getContext();
  unsigned AS = getDataLayout().getAllocaAddrSpace();

  SmallVector<MVField, 16> Fields;
  if (!flattenMVFields(Ctx, Ty, CharUnits::Zero(), Fields))
    return getNaturalAlignIndirect(Ty, AS);

  // Aggregates that flatten to no fields (e.g. structs containing only empty
  // C++ classes) are classified as the empty sequence.
  if (Fields.empty())
    return ABIArgInfo::getIgnore();

  // Flattening emits fields in offset order: C fields and Itanium
  // non-virtual base subobjects are laid out at increasing offsets in
  // declaration order (dynamic classes, whose primary base could break this,
  // are never trivially copyable and so never reach flattening), and
  // bit-fields and potentially-overlapping members are rejected.
  assert(llvm::is_sorted(Fields,
                         [](const MVField &A, const MVField &B) {
                           return A.Offset < B.Offset;
                         }) &&
         "flattened fields not in offset order");

  std::optional<MVClassification> C = classifyMVFields(Fields);
  if (!C)
    return getNaturalAlignIndirect(Ty, AS);

  if (IsReturn ? C->Values.size() > 100 : (C->NumInt > 2 || C->NumFP > 4))
    return getNaturalAlignIndirect(Ty, AS);

  return getMVCoerceAndExpand(C->Values, Ctx.getTypeSizeInChars(Ty),
                              getVMContext(), getDataLayout());
}

/// Classify argument of given type \p Ty. \p UseMultivalue selects the
/// wasm-multivalue calling convention's classification; it is false for
/// arguments in variadic positions, which always use the "C" convention's
/// buffer-based passing.
ABIArgInfo WebAssemblyABIInfo::classifyArgumentType(QualType Ty,
                                                    bool UseMultivalue) const {
  Ty = useFirstFieldIfTransparentUnion(Ty);

  if (isAggregateTypeForABI(Ty)) {
    // Records with non-trivial destructors/copy-constructors should not be
    // passed by value.
    if (auto RAA = getRecordArgABI(Ty, getCXXABI()))
      return getNaturalAlignIndirect(Ty, getDataLayout().getAllocaAddrSpace(),
                                     RAA == CGCXXABI::RAA_DirectInMemory);
    // Ignore empty structs/unions.
    if (isEmptyRecord(getContext(), Ty, true))
      return ABIArgInfo::getIgnore();
    if (UseMultivalue) {
      // _Complex float and _Complex double are classified as two direct f32
      // or f64 values. Other complex types go through the generic
      // classification, which passes them indirectly (complex integer types
      // fail to flatten and _Complex long double needs 4 integer values).
      if (const auto *CT = Ty->getAs<ComplexType>()) {
        QualType Elt = CT->getElementType();
        if (Elt->isSpecificBuiltinType(BuiltinType::Float) ||
            Elt->isSpecificBuiltinType(BuiltinType::Double))
          return ABIArgInfo::getDirect();
      }
      return classifyMultivalueAggregate(Ty, /*IsReturn=*/false);
    }
    // Lower single-element structs to just pass a regular value. TODO: We
    // could do reasonable-size multiple-element structs too, using getExpand(),
    // though watch out for things like bitfields.
    if (const Type *SeltTy = isSingleElementRecord(Ty, getContext()))
      return ABIArgInfo::getDirect(CGT.ConvertType(QualType(SeltTy, 0)));
    // For the experimental multivalue ABI, fully expand all other aggregates
    if (Kind == WebAssemblyABIKind::ExperimentalMV) {
      if (Ty->getAs<ComplexType>())
        return ABIArgInfo::getDirect();
      const auto *RD = Ty->getAsRecordDecl();
      if (RD) {
        bool HasBitField = false;
        for (auto *Field : RD->fields()) {
          if (Field->isBitField()) {
            HasBitField = true;
            break;
          }
        }
        if (!HasBitField)
          return ABIArgInfo::getExpand();
      }
    }
  }

  // Otherwise just do the default thing.
  return defaultInfo.classifyArgumentType(Ty);
}

ABIArgInfo WebAssemblyABIInfo::classifyReturnType(QualType RetTy,
                                                  bool UseMultivalue) const {
  if (isAggregateTypeForABI(RetTy)) {
    // Records with non-trivial destructors/copy-constructors should not be
    // returned by value.
    if (!getRecordArgABI(RetTy, getCXXABI())) {
      // Ignore empty structs/unions.
      if (isEmptyRecord(getContext(), RetTy, true))
        return ABIArgInfo::getIgnore();
      if (UseMultivalue) {
        // See classifyArgumentType for the complex special case. Complex
        // types that are not special-cased are still returned according to
        // the generic classification (e.g. _Complex long double is returned
        // as 4 i64 values).
        if (const auto *CT = RetTy->getAs<ComplexType>()) {
          QualType Elt = CT->getElementType();
          if (Elt->isSpecificBuiltinType(BuiltinType::Float) ||
              Elt->isSpecificBuiltinType(BuiltinType::Double))
            return ABIArgInfo::getDirect();
        }
        return classifyMultivalueAggregate(RetTy, /*IsReturn=*/true);
      }
      // Lower single-element structs to just return a regular value. TODO: We
      // could do reasonable-size multiple-element structs too, using
      // ABIArgInfo::getDirect().
      if (const Type *SeltTy = isSingleElementRecord(RetTy, getContext()))
        return ABIArgInfo::getDirect(CGT.ConvertType(QualType(SeltTy, 0)));
      // For the experimental multivalue ABI, return all other aggregates
      if (Kind == WebAssemblyABIKind::ExperimentalMV)
        return ABIArgInfo::getDirect();
    }
  }

  // Otherwise just do the default thing.
  return defaultInfo.classifyReturnType(RetTy);
}

RValue WebAssemblyABIInfo::EmitVAArg(CodeGenFunction &CGF, Address VAListAddr,
                                     QualType Ty, AggValueSlot Slot) const {
  bool IsIndirect = isAggregateTypeForABI(Ty) &&
                    !isEmptyRecord(getContext(), Ty, true) &&
                    !isSingleElementRecord(Ty, getContext());
  return emitVoidPtrVAArg(CGF, VAListAddr, Ty, IsIndirect,
                          getContext().getTypeInfoInChars(Ty),
                          CharUnits::fromQuantity(4),
                          /*AllowHigherAlign=*/true, Slot);
}

std::unique_ptr<TargetCodeGenInfo>
CodeGen::createWebAssemblyTargetCodeGenInfo(CodeGenModule &CGM,
                                            WebAssemblyABIKind K) {
  return std::make_unique<WebAssemblyTargetCodeGenInfo>(CGM.getTypes(), K);
}
