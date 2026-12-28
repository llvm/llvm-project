//===--- DeclSafeCxx.h - Safe C++ declarations --------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the alternatives of choices, and declares the implicit
// class templates behind the tuples, arrays, dyn types and impls of Safe C++.
// DeclCXX.h includes it.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_DECLSAFECXX_H
#define LLVM_CLANG_AST_DECLSAFECXX_H

#include "clang/AST/DeclCXX.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace clang {

class TemplateArgument;
class TemplateDecl;

/// [Safe C++] An alternative of a choice type, in the list at the start of
/// the choice's body:
/// \code
///   choice optional {
///     default none,       // no payload, the default alternative
///     some(T);            // payload of type T
///   };
/// \endcode
/// Its type is the choice type, as an enumerator's type is its enumeration;
/// the payload type is separate. The alternative's index is the value of
/// the choice's tag when it is active. A choice that isn't dependent stores
/// each payload in a member of an implicit union (getStorageField).
class ChoiceAlternativeDecl : public ValueDecl {
  TypeSourceInfo *PayloadTInfo;
  FieldDecl *StorageField = nullptr;
  SourceLocation DefaultLoc;
  SourceLocation RParenLoc;
  unsigned Index;

  ChoiceAlternativeDecl(DeclContext *DC, SourceLocation DefaultLoc,
                        SourceLocation NameLoc, const IdentifierInfo *Id,
                        QualType T, TypeSourceInfo *PayloadTInfo,
                        SourceLocation RParenLoc, unsigned Index)
      : ValueDecl(ChoiceAlternative, DC, NameLoc, Id, T),
        PayloadTInfo(PayloadTInfo), DefaultLoc(DefaultLoc),
        RParenLoc(RParenLoc), Index(Index) {}

  void anchor() override;

public:
  friend class ASTDeclReader;
  friend class ASTDeclWriter;

  static ChoiceAlternativeDecl *
  Create(ASTContext &C, CXXRecordDecl *Choice, SourceLocation DefaultLoc,
         SourceLocation NameLoc, const IdentifierInfo *Id, QualType T,
         TypeSourceInfo *PayloadTInfo, SourceLocation RParenLoc,
         unsigned Index);
  static ChoiceAlternativeDecl *CreateDeserialized(ASTContext &C,
                                                   GlobalDeclID ID);

  /// The choice type this is an alternative of.
  const CXXRecordDecl *getParent() const {
    return cast<CXXRecordDecl>(getDeclContext());
  }
  CXXRecordDecl *getParent() { return cast<CXXRecordDecl>(getDeclContext()); }

  /// Whether the alternative carries a value: `name(T)` rather than `name`.
  bool hasPayload() const { return PayloadTInfo != nullptr; }
  TypeSourceInfo *getPayloadTypeSourceInfo() const { return PayloadTInfo; }
  QualType getPayloadType() const {
    return PayloadTInfo ? PayloadTInfo->getType() : QualType();
  }

  /// Whether this is the alternative that a default-initialized choice
  /// holds (`default name`).
  bool isDefault() const { return DefaultLoc.isValid(); }
  SourceLocation getDefaultLoc() const { return DefaultLoc; }

  /// The ')' after the payload type; invalid without a payload.
  SourceLocation getRParenLoc() const { return RParenLoc; }

  /// The position of the alternative in its choice, from 0; the tag value.
  unsigned getIndex() const { return Index; }

  /// The member of the choice's implicit storage union that holds the
  /// payload; null without a payload and in a dependent choice. A
  /// reference payload is stored as a pointer.
  FieldDecl *getStorageField() const { return StorageField; }
  void setStorageField(FieldDecl *FD) { StorageField = FD; }

  SourceRange getSourceRange() const override LLVM_READONLY {
    return SourceRange(DefaultLoc.isValid() ? DefaultLoc : getLocation(),
                       RParenLoc.isValid() ? RParenLoc : getLocation());
  }

  static bool classof(const Decl *D) { return classofKind(D->getKind()); }
  static bool classofKind(Kind K) { return K == Decl::ChoiceAlternative; }
};

inline llvm::iterator_range<
    DeclContext::specific_decl_iterator<ChoiceAlternativeDecl>>
CXXRecordDecl::alternatives() const {
  using iterator = specific_decl_iterator<ChoiceAlternativeDecl>;
  return {iterator(decls_begin()), iterator(decls_end())};
}

/// The name of the implicit class template behind Safe C++ tuple types.
inline constexpr llvm::StringLiteral SafeCxxTupleTemplateName =
    "__safecxx_tuple";

/// Whether \p TD is the implicit class template whose specializations are the
/// Safe C++ tuple types `(T, U)`, `(T, )` and `()`. Sema creates it in the
/// translation unit and defines each specialization as an aggregate with one
/// public field per element, named `0`, `1`, ...
bool isSafeCxxTupleTemplate(const TemplateDecl *TD);

/// Whether \p D is a specialization of the Safe C++ tuple template.
bool isSafeCxxTupleRecord(const Decl *D);

/// The name of the implicit class template behind Safe C++ array types.
inline constexpr llvm::StringLiteral SafeCxxArrayTemplateName =
    "__safecxx_array";

/// The name of the one field of a Safe C++ array type: its builtin array.
inline constexpr llvm::StringLiteral SafeCxxArrayElementsName = "__elems";

/// Whether \p TD is the implicit class template whose specializations are the
/// Safe C++ array types `[T; N]`: `template<class T, size_t N> struct
/// __safecxx_array`, which Sema creates in the translation unit and defines
/// each specialization of as an aggregate whose one public field is `T[N]`.
bool isSafeCxxArrayTemplate(const TemplateDecl *TD);

/// Whether \p D is a specialization of the Safe C++ array template.
bool isSafeCxxArrayRecord(const Decl *D);

/// The name of the implicit class template behind Safe C++ impls.
inline constexpr llvm::StringLiteral SafeCxxImplTemplateName = "__safecxx_impl";

/// Whether \p TD is the implicit class template
/// `template<class Self, template<class> class Interface> struct
/// __safecxx_impl`, printed `impl`. It has no definition: `impl X : I { ... }`
/// declares an explicit specialization `impl<X, I>` and
/// `template<class T> impl Box<T> : I { ... }` a partial specialization.
bool isSafeCxxImplTemplate(const TemplateDecl *TD);

/// Whether \p D is a specialization or partial specialization of the Safe C++
/// impl template.
bool isSafeCxxImplRecord(const Decl *D);

/// The name of the implicit class template behind Safe C++ `dyn I` types.
inline constexpr llvm::StringLiteral SafeCxxDynTemplateName = "__safecxx_dyn";

/// Whether \p TD is the implicit class template whose specializations are the
/// Safe C++ types `dyn I`, `dyn I + send` and so on: `template<template<class>
/// class Interface, bool Send, bool Sync> struct __safecxx_dyn/(b = static)`.
/// It has no definition, since an object of such a type has no size known when
/// compiling. A borrow of one holds the object's address and its method table.
bool isSafeCxxDynTemplate(const TemplateDecl *TD);

/// Whether \p D is a specialization of the Safe C++ dyn template.
bool isSafeCxxDynRecord(const Decl *D);

/// The interface I of the Safe C++ type `dyn I` that \p Dyn declares; null if
/// it isn't one or its interface is dependent.
ClassTemplateDecl *getSafeCxxDynInterface(const Decl *Dyn);

/// Whether the Safe C++ impl method \p M has the signature of the interface
/// method \p IM: the same parameter and return types. Exception
/// specifications may differ (an impl method may be noexcept).
bool isSafeCxxSameSignature(const ASTContext &Context, const CXXMethodDecl *M,
                            const CXXMethodDecl *IM);

/// The methods that \p Interface, a Safe C++ interface instantiated for some
/// type, declares, in the order of the entries of its method tables.
void getSafeCxxInterfaceMethods(const CXXRecordDecl *Interface,
                                SmallVectorImpl<CXXMethodDecl *> &Methods);

/// Collects the methods of the table with which a \p T is used as the Safe C++
/// type `dyn I` that \p Dyn declares: for each method of I, the one in
/// `impl<T, I>`, or I's default. Returns that impl, or null if it has not been
/// instantiated.
CXXRecordDecl *
getSafeCxxDynTableMethods(const ASTContext &Context, QualType T,
                          const CXXRecordDecl *Dyn,
                          SmallVectorImpl<CXXMethodDecl *> &Methods);

/// Whether \p D is a Safe C++ interface: the implicit class template
/// `template<class self_type> I` that `interface I { ... }` declares, its
/// pattern, or one of its specializations.
bool isSafeCxxInterface(const Decl *D);

/// The name of the member interface that a Safe C++ interface template
/// declares.
inline constexpr llvm::StringLiteral SafeCxxInterfaceMemberName = "interface";

/// `template<class T> interface I { ... }` declares the class template
///   template<class T> struct I { interface interface { ... }; };
/// and `I<int>` names the interface of the specialization I<int>. Returns that
/// member interface of the class \p RD, or null if it has none.
ClassTemplateDecl *getSafeCxxMemberInterface(const CXXRecordDecl *RD);

/// Whether \p TD is the class template that a Safe C++ interface template
/// declares.
bool isSafeCxxInterfaceTemplate(const TemplateDecl *TD);

/// The class whose member interface \p TD is, if a Safe C++ interface template
/// declares it: the class I<int> for the interface that is written `I<int>`.
/// Null for any other template.
const CXXRecordDecl *getSafeCxxInterfaceTemplateRecord(const Decl *TD);

/// Whether \p Fn holds for each type among the template arguments \p Args,
/// those in packs included. Stops at the first for which it does not.
bool allTypeArguments(ArrayRef<TemplateArgument> Args,
                      llvm::function_ref<bool(QualType)> Fn);

/// Calls \p Fn with each type among the template arguments \p Args, those in
/// packs included, in order.
void forEachTypeArgument(ArrayRef<TemplateArgument> Args,
                         llvm::function_ref<void(QualType)> Fn);

} // namespace clang

#endif // LLVM_CLANG_AST_DECLSAFECXX_H
