//===- TypeLoc.cpp - Type Source Info Wrapper -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file defines the TypeLoc subclasses implementations.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/TypeLoc.h"
#include "clang/AST/ASTConcept.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/NestedNameSpecifier.h"
#include "clang/AST/TemplateBase.h"
#include "clang/AST/TemplateName.h"
#include "clang/AST/TypeLocVisitor.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>

using namespace clang;

static const unsigned TypeLocMaxDataAlign = alignof(void *);

//===----------------------------------------------------------------------===//
// TypeLoc Implementation
//===----------------------------------------------------------------------===//

namespace {

class TypeLocRanger : public TypeLocVisitor<TypeLocRanger, SourceRange> {
public:
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT) \
  SourceRange Visit##CLASS##TypeLoc(CLASS##TypeLoc TyLoc) { \
    return TyLoc.getLocalSourceRange(); \
  }
#include "clang/AST/TypeLocNodes.def"
};

} // namespace

SourceRange TypeLoc::getLocalSourceRangeImpl(TypeLoc TL) {
  if (TL.isNull()) return SourceRange();
  return TypeLocRanger().Visit(TL);
}

namespace {

class TypeAligner : public TypeLocVisitor<TypeAligner, unsigned> {
public:
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT) \
  unsigned Visit##CLASS##TypeLoc(CLASS##TypeLoc TyLoc) { \
    return TyLoc.getLocalDataAlignment(); \
  }
#include "clang/AST/TypeLocNodes.def"
};

} // namespace

/// Returns the alignment of the type source info data block.
unsigned TypeLoc::getLocalAlignmentForType(QualType Ty) {
  if (Ty.isNull()) return 1;
  return TypeAligner().Visit(TypeLoc(Ty, nullptr));
}

/// Returns the size of the type source info data block.
unsigned TypeLoc::getFullDataSizeForType(QualType Ty) {
  unsigned Total = 0;
  TypeLoc TyLoc(Ty, nullptr);
  unsigned MaxAlign = 1;
  while (!TyLoc.isNull()) {
    switch (TyLoc.getTypeLocClass()) {
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT)                                                 \
    case CLASS: {                                                              \
      CLASS##TypeLoc TLCasted = TyLoc.castAs<CLASS##TypeLoc>();                \
      unsigned Align = TLCasted.getLocalDataAlignment();                       \
      MaxAlign = std::max(Align, MaxAlign);                                    \
      Total = llvm::alignToPowerOf2(Total, Align);                             \
      Total += TLCasted.getLocalDataSize();                                    \
      TyLoc = TLCasted.getNextTypeLoc();                                       \
      break;                                                                   \
    }
#include "clang/AST/TypeLocNodes.def"
  }
  }
  return llvm::alignToPowerOf2(Total, MaxAlign);
}

namespace {

class NextLoc : public TypeLocVisitor<NextLoc, TypeLoc> {
public:
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT) \
  TypeLoc Visit##CLASS##TypeLoc(CLASS##TypeLoc TyLoc) { \
    return TyLoc.getNextTypeLoc(); \
  }
#include "clang/AST/TypeLocNodes.def"
};

} // namespace

/// Get the next TypeLoc pointed by this TypeLoc, e.g for "int*" the
/// TypeLoc is a PointerLoc and next TypeLoc is for "int".
TypeLoc TypeLoc::getNextTypeLocImpl(TypeLoc TL) {
  return NextLoc().Visit(TL);
}

/// Initializes a type location, and all of its children
/// recursively, as if the entire tree had been written in the
/// given location.
void TypeLoc::initializeImpl(ASTContext &Context, TypeLoc TL,
                             SourceLocation Loc) {
  while (true) {
    switch (TL.getTypeLocClass()) {
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT)        \
    case CLASS: {                     \
      CLASS##TypeLoc TLCasted = TL.castAs<CLASS##TypeLoc>(); \
      TLCasted.initializeLocal(Context, Loc);  \
      TL = TLCasted.getNextTypeLoc(); \
      if (!TL) return;                \
      continue;                       \
    }
#include "clang/AST/TypeLocNodes.def"
    }
  }
}

void TypeLoc::copy(TypeLoc other) {
  assert(getFullDataSize() == other.getFullDataSize());

  // If both data pointers are aligned to the maximum alignment, we
  // can memcpy because getFullDataSize() accurately reflects the
  // layout of the data.
  if (reinterpret_cast<uintptr_t>(Data) ==
          llvm::alignToPowerOf2(reinterpret_cast<uintptr_t>(Data),
                        TypeLocMaxDataAlign) &&
      reinterpret_cast<uintptr_t>(other.Data) ==
          llvm::alignToPowerOf2(reinterpret_cast<uintptr_t>(other.Data),
                        TypeLocMaxDataAlign)) {
    memcpy(Data, other.Data, getFullDataSize());
    return;
  }

  // Copy each of the pieces.
  TypeLoc TL(getType(), Data);
  while (true) {
    switch (TL.getTypeLocClass()) {
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT)                                                 \
    case CLASS: {                                                              \
      CLASS##TypeLoc Dest = TL.castAs<CLASS##TypeLoc>();                       \
      CLASS##TypeLoc Src = other.castAs<CLASS##TypeLoc>();                     \
      Dest.copyLocal(Src);                                                     \
      TL = Dest.getNextTypeLoc();                                              \
      if (!TL)                                                                 \
        return;                                                                \
      other = Src.getNextTypeLoc();                                            \
      continue;                                                                \
    }
#include "clang/AST/TypeLocNodes.def"
    }
  }
}

SourceLocation TypeLoc::getBeginLoc() const {
  TypeLoc Cur = *this;
  SourceLocation LeftMostLoc;
  while (true) {
    switch (Cur.getTypeLocClass()) {
#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT)                                                 \
    case CLASS: {                                                              \
      CLASS##TypeLoc TLCasted = Cur.castAs<CLASS##TypeLoc>();                  \
      if constexpr (CLASS == FunctionProto) {                                  \
        if (Cur.castAs<FunctionProtoTypeLoc>()                                 \
                .getTypePtr()                                                  \
                ->hasTrailingReturn())                                         \
          return TLCasted.getLocalSourceRange().getBegin();                    \
        Cur = TLCasted.getNextTypeLoc();                                       \
        continue;                                                              \
      } else if constexpr (CLASS == FunctionNoProto ||                         \
                           CLASS == ConstantArray ||                           \
                           CLASS == DependentSizedArray ||                     \
                           CLASS == IncompleteArray ||                         \
                           CLASS == VariableArray || CLASS == Qualified) {     \
        Cur = TLCasted.getNextTypeLoc();                                       \
        continue;                                                              \
      } else {                                                                 \
        SourceLocation Loc = TLCasted.getLocalSourceRange().getBegin();        \
        if (Loc.isValid())                                                     \
          LeftMostLoc = Loc;                                                   \
        Cur = TLCasted.getNextTypeLoc();                                       \
        if (Cur.isNull())                                                      \
          break;                                                               \
        continue;                                                              \
      }                                                                        \
    }
#include "clang/AST/TypeLocNodes.def"
      }
    break;
  }
  return LeftMostLoc.isValid() ? LeftMostLoc
                               : getLocalSourceRange().getBegin();
}

SourceLocation TypeLoc::getEndLoc() const {
  TypeLoc Cur = *this;
  TypeLoc Last;
  while (true) {
    switch (Cur.getTypeLocClass()) {
    default:
      if (!Last)
        return Cur.getLocalSourceRange().getEnd();
      return Last.getLocalSourceRange().getEnd();
    case Paren:
      Last = Cur;
      Cur = Cur.castAs<ParenTypeLoc>().getNextTypeLoc();
      continue;
    case ConstantArray:
      Last = Cur;
      Cur = Cur.castAs<ConstantArrayTypeLoc>().getNextTypeLoc();
      continue;
    case DependentSizedArray:
      Last = Cur;
      Cur = Cur.castAs<DependentSizedArrayTypeLoc>().getNextTypeLoc();
      continue;
    case IncompleteArray:
      Last = Cur;
      Cur = Cur.castAs<IncompleteArrayTypeLoc>().getNextTypeLoc();
      continue;
    case VariableArray:
      Last = Cur;
      Cur = Cur.castAs<VariableArrayTypeLoc>().getNextTypeLoc();
      continue;
    case FunctionNoProto:
      Last = Cur;
      Cur = Cur.castAs<FunctionNoProtoTypeLoc>().getNextTypeLoc();
      continue;
    case FunctionProto: {
      auto FPTL = Cur.castAs<FunctionProtoTypeLoc>();
      if (FPTL.getTypePtr()->hasTrailingReturn())
        Last = TypeLoc();
      else
        Last = Cur;
      Cur = FPTL.getNextTypeLoc();
      continue;
    }
    case ObjCObjectPointer: {
      auto OTL = Cur.castAs<ObjCObjectPointerTypeLoc>();
      // `id` and `id<...>` have no star location.
      if (!OTL.getStarLoc().isInvalid() && !Last)
        Last = Cur;
      Cur = OTL.getNextTypeLoc();
      continue;
    }
    case Pointer:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<PointerTypeLoc>().getNextTypeLoc();
      continue;
    case BlockPointer:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<BlockPointerTypeLoc>().getNextTypeLoc();
      continue;
    case MemberPointer:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<MemberPointerTypeLoc>().getNextTypeLoc();
      continue;
    case LValueReference:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<LValueReferenceTypeLoc>().getNextTypeLoc();
      continue;
    case RValueReference:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<RValueReferenceTypeLoc>().getNextTypeLoc();
      continue;
    case PackExpansion:
      if (!Last)
        Last = Cur;
      Cur = Cur.castAs<PackExpansionTypeLoc>().getNextTypeLoc();
      continue;
    case Qualified:
      Cur = Cur.castAs<QualifiedTypeLoc>().getNextTypeLoc();
      continue;
    }
  }
}

namespace {

struct TSTChecker : public TypeLocVisitor<TSTChecker, bool> {
  // Overload resolution does the real work for us.
  static bool isTypeSpec(TypeSpecTypeLoc _) { return true; }
  static bool isTypeSpec(TypeLoc _) { return false; }

#define ABSTRACT_TYPELOC(CLASS, PARENT)
#define TYPELOC(CLASS, PARENT) \
  bool Visit##CLASS##TypeLoc(CLASS##TypeLoc TyLoc) { \
    return isTypeSpec(TyLoc); \
  }
#include "clang/AST/TypeLocNodes.def"
};

} // namespace

/// Determines if the given type loc corresponds to a
/// TypeSpecTypeLoc.  Since there is not actually a TypeSpecType in
/// the type hierarchy, this is made somewhat complicated.
///
/// There are a lot of types that currently use TypeSpecTypeLoc
/// because it's a convenient base class.  Ideally we would not accept
/// those here, but ideally we would have better implementations for
/// them.
bool TypeSpecTypeLoc::isKind(const TypeLoc &TL) {
  if (TL.getType().hasLocalQualifiers()) return false;
  return TSTChecker().Visit(TL);
}

bool TagTypeLoc::isDefinition() const {
  return getTypePtr()->isTagOwned() && getDecl()->isCompleteDefinition();
}

// Reimplemented to account for GNU/C++ extension
//     typeof unary-expression
// where there are no parentheses.
SourceRange TypeOfExprTypeLoc::getLocalSourceRange() const {
  if (getRParenLoc().isValid())
    return SourceRange(getTypeofLoc(), getRParenLoc());
  else
    return SourceRange(getTypeofLoc(),
                       getUnderlyingExpr()->getSourceRange().getEnd());
}


TypeSpecifierType BuiltinTypeLoc::getWrittenTypeSpec() const {
  if (needsExtraLocalData())
    return static_cast<TypeSpecifierType>(getWrittenBuiltinSpecs().Type);
  switch (getTypePtr()->getKind()) {
  case BuiltinType::Void:
    return TST_void;
  case BuiltinType::Bool:
    return TST_bool;
  case BuiltinType::Char_U:
  case BuiltinType::Char_S:
    return TST_char;
  case BuiltinType::Char8:
    return TST_char8;
  case BuiltinType::Char16:
    return TST_char16;
  case BuiltinType::Char32:
    return TST_char32;
  case BuiltinType::WChar_S:
  case BuiltinType::WChar_U:
    return TST_wchar;
  case BuiltinType::UChar:
  case BuiltinType::UShort:
  case BuiltinType::UInt:
  case BuiltinType::ULong:
  case BuiltinType::ULongLong:
  case BuiltinType::UInt128:
  case BuiltinType::SChar:
  case BuiltinType::Short:
  case BuiltinType::Int:
  case BuiltinType::Long:
  case BuiltinType::LongLong:
  case BuiltinType::Int128:
  case BuiltinType::Half:
  case BuiltinType::Float:
  case BuiltinType::Double:
  case BuiltinType::LongDouble:
  case BuiltinType::Float16:
  case BuiltinType::Float128:
  case BuiltinType::Ibm128:
  case BuiltinType::ShortAccum:
  case BuiltinType::Accum:
  case BuiltinType::LongAccum:
  case BuiltinType::UShortAccum:
  case BuiltinType::UAccum:
  case BuiltinType::ULongAccum:
  case BuiltinType::ShortFract:
  case BuiltinType::Fract:
  case BuiltinType::LongFract:
  case BuiltinType::UShortFract:
  case BuiltinType::UFract:
  case BuiltinType::ULongFract:
  case BuiltinType::SatShortAccum:
  case BuiltinType::SatAccum:
  case BuiltinType::SatLongAccum:
  case BuiltinType::SatUShortAccum:
  case BuiltinType::SatUAccum:
  case BuiltinType::SatULongAccum:
  case BuiltinType::SatShortFract:
  case BuiltinType::SatFract:
  case BuiltinType::SatLongFract:
  case BuiltinType::SatUShortFract:
  case BuiltinType::SatUFract:
  case BuiltinType::SatULongFract:
  case BuiltinType::BFloat16:
    llvm_unreachable("Builtin type needs extra local data!");
    // Fall through, if the impossible happens.

  case BuiltinType::NullPtr:
  case BuiltinType::Overload:
  case BuiltinType::Dependent:
  case BuiltinType::UnresolvedTemplate:
  case BuiltinType::BoundMember:
  case BuiltinType::UnknownAny:
  case BuiltinType::ARCUnbridgedCast:
  case BuiltinType::PseudoObject:
  case BuiltinType::ObjCId:
  case BuiltinType::ObjCClass:
  case BuiltinType::ObjCSel:
#define IMAGE_TYPE(ImgType, Id, SingletonId, Access, Suffix) \
  case BuiltinType::Id:
#include "clang/Basic/OpenCLImageTypes.def"
#define EXT_OPAQUE_TYPE(ExtType, Id, Ext) \
  case BuiltinType::Id:
#include "clang/Basic/OpenCLExtensionTypes.def"
  case BuiltinType::OCLSampler:
  case BuiltinType::OCLEvent:
  case BuiltinType::OCLClkEvent:
  case BuiltinType::OCLQueue:
  case BuiltinType::OCLReserveID:
#define SVE_TYPE(Name, Id, SingletonId) \
  case BuiltinType::Id:
#include "clang/Basic/AArch64ACLETypes.def"
#define PPC_VECTOR_TYPE(Name, Id, Size) \
  case BuiltinType::Id:
#include "clang/Basic/PPCTypes.def"
#define RVV_TYPE(Name, Id, SingletonId) case BuiltinType::Id:
#include "clang/Basic/RISCVVTypes.def"
#define WASM_TYPE(Name, Id, SingletonId) case BuiltinType::Id:
#include "clang/Basic/WebAssemblyReferenceTypes.def"
#define AMDGPU_TYPE(Name, Id, SingletonId, Width, Align) case BuiltinType::Id:
#include "clang/Basic/AMDGPUTypes.def"
#define HLSL_INTANGIBLE_TYPE(Name, Id, SingletonId) case BuiltinType::Id:
#include "clang/Basic/HLSLIntangibleTypes.def"
#define HLSL_PACKED_TYPE(Name, Id, SingletonId) case BuiltinType::Id:
#include "clang/Basic/HLSLPackedTypes.def"
#define SPIRV_TYPE(Name, Id, SingletonId) case BuiltinType::Id:
#include "clang/Basic/SPIRVTypes.def"
  case BuiltinType::BuiltinFn:
  case BuiltinType::IncompleteMatrixIdx:
  case BuiltinType::ArraySection:
  case BuiltinType::OMPArrayShaping:
  case BuiltinType::OMPIterator:
  case BuiltinType::MetaInfo:
    return TST_unspecified;
  }

  llvm_unreachable("Invalid BuiltinType Kind!");
}

TypeLoc TypeLoc::IgnoreParensImpl(TypeLoc TL) {
  while (ParenTypeLoc PTL = TL.getAs<ParenTypeLoc>())
    TL = PTL.getInnerLoc();
  return TL;
}

SourceLocation TypeLoc::findNullabilityLoc() const {
  if (auto ATL = getAs<AttributedTypeLoc>()) {
    const Attr *A = ATL.getAttr();
    if (A && (isa<TypeNullableAttr>(A) || isa<TypeNonNullAttr>(A) ||
              isa<TypeNullUnspecifiedAttr>(A)))
      return A->getLocation();
  }

  return {};
}

TypeLoc TypeLoc::findExplicitQualifierLoc() const {
  // Qualified types.
  if (auto qual = getAs<QualifiedTypeLoc>())
    return qual;

  TypeLoc loc = IgnoreParens();

  // Attributed types.
  if (auto attr = loc.getAs<AttributedTypeLoc>()) {
    if (attr.isQualifier()) return attr;
    return attr.getModifiedLoc().findExplicitQualifierLoc();
  }

  // C11 _Atomic types.
  if (auto atomic = loc.getAs<AtomicTypeLoc>()) {
    return atomic;
  }

  return {};
}

NestedNameSpecifierLoc TypeLoc::getPrefix() const {
  switch (getTypeLocClass()) {
  case TypeLoc::DependentName:
    return castAs<DependentNameTypeLoc>().getQualifierLoc();
  case TypeLoc::TemplateSpecialization:
    return castAs<TemplateSpecializationTypeLoc>().getQualifierLoc();
  case TypeLoc::DeducedTemplateSpecialization:
    return castAs<DeducedTemplateSpecializationTypeLoc>().getQualifierLoc();
  case TypeLoc::Enum:
  case TypeLoc::Record:
  case TypeLoc::InjectedClassName:
    return castAs<TagTypeLoc>().getQualifierLoc();
  case TypeLoc::Typedef:
    return castAs<TypedefTypeLoc>().getQualifierLoc();
  case TypeLoc::UnresolvedUsing:
    return castAs<UnresolvedUsingTypeLoc>().getQualifierLoc();
  case TypeLoc::Using:
    return castAs<UsingTypeLoc>().getQualifierLoc();
  default:
    return NestedNameSpecifierLoc();
  }
}

SourceLocation TypeLoc::getNonElaboratedBeginLoc() const {
  // For elaborated types (e.g. `struct a::A`) we want the portion after the
  // `struct` but including the namespace qualifier, `a::`.
  switch (getTypeLocClass()) {
  case TypeLoc::Qualified:
    return castAs<QualifiedTypeLoc>()
        .getUnqualifiedLoc()
        .getNonElaboratedBeginLoc();
  case TypeLoc::TemplateSpecialization: {
    auto T = castAs<TemplateSpecializationTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getTemplateNameLoc();
  }
  case TypeLoc::DeducedTemplateSpecialization: {
    auto T = castAs<DeducedTemplateSpecializationTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getTemplateNameLoc();
  }
  case TypeLoc::DependentName: {
    auto T = castAs<DependentNameTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getNameLoc();
  }
  case TypeLoc::Enum:
  case TypeLoc::Record:
  case TypeLoc::InjectedClassName: {
    auto T = castAs<TagTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getNameLoc();
  }
  case TypeLoc::Typedef: {
    auto T = castAs<TypedefTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getNameLoc();
  }
  case TypeLoc::UnresolvedUsing: {
    auto T = castAs<UnresolvedUsingTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getNameLoc();
  }
  case TypeLoc::Using: {
    auto T = castAs<UsingTypeLoc>();
    if (NestedNameSpecifierLoc QualifierLoc = T.getQualifierLoc())
      return QualifierLoc.getBeginLoc();
    return T.getNameLoc();
  }
  default:
    return getBeginLoc();
  }
}

void ObjCTypeParamTypeLoc::initializeLocal(ASTContext &Context,
                                           SourceLocation Loc) {
  setNameLoc(Loc);
  if (!getNumProtocols()) return;

  setProtocolLAngleLoc(Loc);
  setProtocolRAngleLoc(Loc);
  for (unsigned i = 0, e = getNumProtocols(); i != e; ++i)
    setProtocolLoc(i, Loc);
}

void ObjCObjectTypeLoc::initializeLocal(ASTContext &Context,
                                        SourceLocation Loc) {
  setHasBaseTypeAsWritten(true);
  setTypeArgsLAngleLoc(Loc);
  setTypeArgsRAngleLoc(Loc);
  for (unsigned i = 0, e = getNumTypeArgs(); i != e; ++i) {
    setTypeArgTInfo(i,
                   Context.getTrivialTypeSourceInfo(
                     getTypePtr()->getTypeArgsAsWritten()[i], Loc));
  }
  setProtocolLAngleLoc(Loc);
  setProtocolRAngleLoc(Loc);
  for (unsigned i = 0, e = getNumProtocols(); i != e; ++i)
    setProtocolLoc(i, Loc);
}

SourceRange AttributedTypeLoc::getLocalSourceRange() const {
  // Note that this does *not* include the range of the attribute
  // enclosure, e.g.:
  //    __attribute__((foo(bar)))
  //    ^~~~~~~~~~~~~~~        ~~
  // or
  //    [[foo(bar)]]
  //    ^~        ~~
  // That enclosure doesn't necessarily belong to a single attribute
  // anyway.
  return getAttr() ? getAttr()->getRange() : SourceRange();
}

SourceRange CountAttributedTypeLoc::getLocalSourceRange() const {
  return getCountExpr() ? getCountExpr()->getSourceRange() : SourceRange();
}

SourceRange BTFTagAttributedTypeLoc::getLocalSourceRange() const {
  return getAttr() ? getAttr()->getRange() : SourceRange();
}

SourceRange OverflowBehaviorTypeLoc::getLocalSourceRange() const {
  return SourceRange();
}

void TypeOfTypeLoc::initializeLocal(ASTContext &Context,
                                       SourceLocation Loc) {
  TypeofLikeTypeLoc<TypeOfTypeLoc, TypeOfType, TypeOfTypeLocInfo>
      ::initializeLocal(Context, Loc);
  this->getLocalData()->UnmodifiedTInfo =
      Context.getTrivialTypeSourceInfo(getUnmodifiedType(), Loc);
}

void UnaryTransformTypeLoc::initializeLocal(ASTContext &Context,
                                       SourceLocation Loc) {
    setKWLoc(Loc);
    setRParenLoc(Loc);
    setLParenLoc(Loc);
    this->setUnderlyingTInfo(
        Context.getTrivialTypeSourceInfo(getTypePtr()->getBaseType(), Loc));
}

template <class TL>
static void initializeElaboratedKeyword(TL T, SourceLocation Loc) {
  T.setElaboratedKeywordLoc(T.getTypePtr()->getKeyword() !=
                                    ElaboratedTypeKeyword::None
                                ? Loc
                                : SourceLocation());
}

static NestedNameSpecifierLoc initializeQualifier(ASTContext &Context,
                                                  NestedNameSpecifier Qualifier,
                                                  SourceLocation Loc) {
  if (!Qualifier)
    return NestedNameSpecifierLoc();
  NestedNameSpecifierLocBuilder Builder;
  Builder.MakeTrivial(Context, Qualifier, Loc);
  return Builder.getWithLocInContext(Context);
}

void DependentNameTypeLoc::initializeLocal(ASTContext &Context,
                                           SourceLocation Loc) {
  initializeElaboratedKeyword(*this, Loc);
  setQualifierLoc(
      initializeQualifier(Context, getTypePtr()->getQualifier(), Loc));
  setNameLoc(Loc);
}

void TemplateSpecializationTypeLoc::set(SourceLocation ElaboratedKeywordLoc,
                                        NestedNameSpecifierLoc QualifierLoc,
                                        SourceLocation TemplateKeywordLoc,
                                        SourceLocation NameLoc,
                                        SourceLocation LAngleLoc,
                                        SourceLocation RAngleLoc) {
  TemplateSpecializationLocInfo &Data = *getLocalData();

  Data.ElaboratedKWLoc = ElaboratedKeywordLoc;
  SourceLocation BeginLoc = ElaboratedKeywordLoc;

  getLocalData()->QualifierData = QualifierLoc.getOpaqueData();

  assert(QualifierLoc.getNestedNameSpecifier() ==
         getTypePtr()->getTemplateName().getQualifier());
  Data.QualifierData = QualifierLoc ? QualifierLoc.getOpaqueData() : nullptr;
  if (QualifierLoc && !BeginLoc.isValid())
    BeginLoc = QualifierLoc.getBeginLoc();

  Data.TemplateKWLoc = TemplateKeywordLoc;
  if (!BeginLoc.isValid())
    BeginLoc = TemplateKeywordLoc;

  Data.NameLoc = NameLoc;
  if (!BeginLoc.isValid())
    BeginLoc = NameLoc;

  Data.LAngleLoc = LAngleLoc;
  Data.SR = SourceRange(BeginLoc, RAngleLoc);
}

void TemplateSpecializationTypeLoc::set(SourceLocation ElaboratedKeywordLoc,
                                        NestedNameSpecifierLoc QualifierLoc,
                                        SourceLocation TemplateKeywordLoc,
                                        SourceLocation NameLoc,
                                        const TemplateArgumentListInfo &TAL) {
  set(ElaboratedKeywordLoc, QualifierLoc, TemplateKeywordLoc, NameLoc,
      TAL.getLAngleLoc(), TAL.getRAngleLoc());
  MutableArrayRef<TemplateArgumentLocInfo> ArgInfos = getArgLocInfos();
  assert(TAL.size() == ArgInfos.size());
  for (unsigned I = 0, N = TAL.size(); I != N; ++I)
    ArgInfos[I] = TAL[I].getLocInfo();
}

void TemplateSpecializationTypeLoc::initializeLocal(ASTContext &Context,
                                                    SourceLocation Loc) {

  auto [Qualifier, HasTemplateKeyword] =
      getTypePtr()->getTemplateName().getQualifierAndTemplateKeyword();

  SourceLocation ElaboratedKeywordLoc =
      getTypePtr()->getKeyword() != ElaboratedTypeKeyword::None
          ? Loc
          : SourceLocation();

  NestedNameSpecifierLoc QualifierLoc;
  if (Qualifier) {
    NestedNameSpecifierLocBuilder Builder;
    Builder.MakeTrivial(Context, Qualifier, Loc);
    QualifierLoc = Builder.getWithLocInContext(Context);
  }

  set(ElaboratedKeywordLoc, QualifierLoc,
      /*TemplateKeywordLoc=*/HasTemplateKeyword ? Loc : SourceLocation(),
      /*NameLoc=*/Loc, /*LAngleLoc=*/Loc, /*RAngleLoc=*/Loc);
  initializeArgLocs(Context, getTypePtr()->template_arguments(), getArgInfos(),
                    Loc);
}

void TemplateSpecializationTypeLoc::initializeArgLocs(
    ASTContext &Context, ArrayRef<TemplateArgument> Args,
    TemplateArgumentLocInfo *ArgInfos, SourceLocation Loc) {
  for (unsigned i = 0, e = Args.size(); i != e; ++i) {
    switch (Args[i].getKind()) {
    case TemplateArgument::Null:
      llvm_unreachable("Impossible TemplateArgument");

    case TemplateArgument::Pack:
    case TemplateArgument::Integral:
    case TemplateArgument::Declaration:
    case TemplateArgument::NullPtr:
    case TemplateArgument::StructuralValue:
      ArgInfos[i] = TemplateArgumentLocInfo(Context, Loc);
      break;

    case TemplateArgument::Expression:
      ArgInfos[i] = TemplateArgumentLocInfo(Args[i].getAsExpr());
      break;

    case TemplateArgument::Type:
      ArgInfos[i] = TemplateArgumentLocInfo(
                          Context.getTrivialTypeSourceInfo(Args[i].getAsType(),
                                                           Loc));
      break;

    case TemplateArgument::Template:
    case TemplateArgument::TemplateExpansion: {
      NestedNameSpecifierLocBuilder Builder;
      TemplateName Template = Args[i].getAsTemplateOrTemplatePattern();
      if (DependentTemplateName *DTN = Template.getAsDependentTemplateName())
        Builder.MakeTrivial(Context, DTN->getQualifier(), Loc);
      else if (QualifiedTemplateName *QTN = Template.getAsQualifiedTemplateName())
        Builder.MakeTrivial(Context, QTN->getQualifier(), Loc);

      ArgInfos[i] = TemplateArgumentLocInfo(
          Context, Loc, Builder.getWithLocInContext(Context), Loc,
          Args[i].getKind() == TemplateArgument::Template ? SourceLocation()
                                                          : Loc);
      break;
    }
    }
  }
}

// Builds a ConceptReference where all locations point at the same token,
// for use in trivial TypeSourceInfo for constrained AutoType
static ConceptReference *createTrivialConceptReference(ASTContext &Context,
                                                       SourceLocation Loc,
                                                       const AutoType *AT) {
  DeclarationName ConceptName =
      Context.getNameForTemplate(AT->getTypeConstraintConcept(), Loc).getName();
  DeclarationNameInfo DNI = DeclarationNameInfo(ConceptName, Loc, ConceptName);
  unsigned size = AT->getTypeConstraintArguments().size();
  llvm::SmallVector<TemplateArgumentLocInfo, 8> TALI(size);
  TemplateSpecializationTypeLoc::initializeArgLocs(
      Context, AT->getTypeConstraintArguments(), TALI.data(), Loc);
  TemplateArgumentListInfo TAListI;
  for (unsigned i = 0; i < size; ++i) {
    TAListI.addArgument(
        TemplateArgumentLoc(AT->getTypeConstraintArguments()[i],
                            TALI[i])); // TemplateArgumentLocInfo()
  }

  auto *ConceptRef = ConceptReference::Create(
      Context, NestedNameSpecifierLoc{}, Loc, DNI, nullptr,
      AT->getTypeConstraintConcept(),
      ASTTemplateArgumentListInfo::Create(Context, TAListI));
  return ConceptRef;
}

void AutoTypeLoc::initializeLocal(ASTContext &Context, SourceLocation Loc) {
  setRParenLoc(Loc);
  setNameLoc(Loc);
  setConceptReference(nullptr);
  if (getTypePtr()->isConstrained()) {
    setConceptReference(
        createTrivialConceptReference(Context, Loc, getTypePtr()));
  }
}

void DeducedTemplateSpecializationTypeLoc::initializeLocal(ASTContext &Context,
                                                           SourceLocation Loc) {
  initializeElaboratedKeyword(*this, Loc);
  setQualifierLoc(initializeQualifier(
      Context, getTypePtr()->getTemplateName().getQualifier(), Loc));
  setTemplateNameLoc(Loc);
}

namespace {

  class GetContainedAutoTypeLocVisitor :
    public TypeLocVisitor<GetContainedAutoTypeLocVisitor, TypeLoc> {
  public:
    using TypeLocVisitor<GetContainedAutoTypeLocVisitor, TypeLoc>::Visit;

    TypeLoc VisitAutoTypeLoc(AutoTypeLoc TL) {
      return TL;
    }

    // Only these types can contain the desired 'auto' type.

    TypeLoc VisitAtomicTypeLoc(AtomicTypeLoc T) {
      return Visit(T.getValueLoc());
    }

    TypeLoc VisitQualifiedTypeLoc(QualifiedTypeLoc T) {
      return Visit(T.getUnqualifiedLoc());
    }

    TypeLoc VisitPointerTypeLoc(PointerTypeLoc T) {
      return Visit(T.getPointeeLoc());
    }

    TypeLoc VisitBlockPointerTypeLoc(BlockPointerTypeLoc T) {
      return Visit(T.getPointeeLoc());
    }

    TypeLoc VisitReferenceTypeLoc(ReferenceTypeLoc T) {
      return Visit(T.getPointeeLoc());
    }

    TypeLoc VisitMemberPointerTypeLoc(MemberPointerTypeLoc T) {
      return Visit(T.getPointeeLoc());
    }

    TypeLoc VisitArrayTypeLoc(ArrayTypeLoc T) {
      return Visit(T.getElementLoc());
    }

    TypeLoc VisitFunctionTypeLoc(FunctionTypeLoc T) {
      return Visit(T.getReturnLoc());
    }

    TypeLoc VisitParenTypeLoc(ParenTypeLoc T) {
      return Visit(T.getInnerLoc());
    }

    TypeLoc VisitAttributedTypeLoc(AttributedTypeLoc T) {
      return Visit(T.getModifiedLoc());
    }

    TypeLoc VisitBTFTagAttributedTypeLoc(BTFTagAttributedTypeLoc T) {
      return Visit(T.getWrappedLoc());
    }

    TypeLoc VisitOverflowBehaviorTypeLoc(OverflowBehaviorTypeLoc T) {
      return Visit(T.getWrappedLoc());
    }

    TypeLoc
    VisitHLSLAttributedResourceTypeLoc(HLSLAttributedResourceTypeLoc T) {
      return Visit(T.getWrappedLoc());
    }

    TypeLoc VisitMacroQualifiedTypeLoc(MacroQualifiedTypeLoc T) {
      return Visit(T.getInnerLoc());
    }

    TypeLoc VisitAdjustedTypeLoc(AdjustedTypeLoc T) {
      return Visit(T.getOriginalLoc());
    }

    TypeLoc VisitPackExpansionTypeLoc(PackExpansionTypeLoc T) {
      return Visit(T.getPatternLoc());
    }
  };

} // namespace

AutoTypeLoc TypeLoc::getContainedAutoTypeLoc() const {
  TypeLoc Res = GetContainedAutoTypeLocVisitor().Visit(*this);
  if (Res.isNull())
    return AutoTypeLoc();
  return Res.getAs<AutoTypeLoc>();
}

SourceLocation TypeLoc::getTemplateKeywordLoc() const {
  if (const auto TSTL = getAsAdjusted<TemplateSpecializationTypeLoc>())
    return TSTL.getTemplateKeywordLoc();
  return SourceLocation();
}
