//===--- SafeCxxSemaUtils.h - Shared by the SemaSafeCxx files ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the helpers that more than one part of the semantic
// analysis for Safe C++ needs.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_SEMA_SAFECXXSEMAUTILS_H
#define LLVM_CLANG_LIB_SEMA_SAFECXXSEMAUTILS_H

#include "clang/AST/Decl.h"
#include "clang/AST/Type.h"

namespace clang {
class Sema;

namespace safecxx {

/// Returns whether calling a function of type \p FPT is allowed in a safe
/// context.
inline bool isSafeFunctionType(const FunctionProtoType *FPT) {
  return FPT && FPT->isSafe();
}

/// Whether \p T is qualified with the Safe C++ 'unsafe' type qualifier.
inline bool isUnsafeQualified(QualType T) {
  return !T.isNull() && T.getQualifiers().hasUnsafe();
}

/// Whether \p FD is the payload of a choice's alternative: a member of the
/// choice's implicit storage union.
bool isSafeCxxChoicePayloadField(const FieldDecl *FD);

/// The type of field \p FD of an object of type \p ObjectTy, as an lvalue.
QualType getSafeCxxFieldType(ASTContext &Ctx, QualType ObjectTy,
                             const FieldDecl *FD);

/// The location to insert ' safe' at in the declaration of \p FD: after the
/// exception specification, or else after the parameter list and any cv-
/// and ref-qualifiers. Invalid when the declarator can't be followed.
SourceLocation getSafeSpecifierInsertLoc(Sema &S, const FunctionDecl *FD);

} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_LIB_SEMA_SAFECXXSEMAUTILS_H
