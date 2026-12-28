//===--- CGSafeCxx.h - Safe C++ code generation helpers ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the parts of the code generation for Safe C++ that the
// code for ordinary C++ calls and that aren't members of CodeGenFunction.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_LIB_CODEGEN_CGSAFECXX_H
#define LLVM_CLANG_LIB_CODEGEN_CGSAFECXX_H

#include "CGValue.h"
#include "llvm/ADT/STLFunctionalExtras.h"

namespace llvm {
class Value;
}

namespace clang {
class ChoiceAlternativeDecl;
class CXXRecordDecl;
class CXXStdInitializerListExpr;
class Expr;
class RecordDecl;

namespace CodeGen {
class CodeGenFunction;

/// The element count of the slice lvalue \p LV, emitted from \p E.
llvm::Value *getSafeCxxSliceLength(CodeGenFunction &CGF, LValue LV,
                                   const Expr *E);

/// The lvalue of the payload of \p Alt within the choice \p This.
LValue emitSafeCxxChoicePayloadLValue(CodeGenFunction &CGF, LValue This,
                                      const ChoiceAlternativeDecl *Alt);

/// Emit a switch on the tag of the choice \p This, with a case for each
/// alternative that has a payload and satisfies \p Wanted. Each case runs
/// \p Body for its alternative; other tags do nothing.
void emitSafeCxxChoiceSwitch(
    CodeGenFunction &CGF, LValue This, const CXXRecordDecl *Choice,
    llvm::function_ref<bool(const ChoiceAlternativeDecl *)> Wanted,
    llvm::function_ref<void(const ChoiceAlternativeDecl *)> Body);

/// Destroy the active payload of the choice \p Choice at \p This.
void emitSafeCxxChoicePayloadDestroy(CodeGenFunction &CGF, LValue This,
                                     const CXXRecordDecl *Choice,
                                     bool UseEHCleanupForArray);

/// Whether \p RD is a specialization of 'std2::initializer_list'.
bool isSafeCxxStd2InitializerList(const RecordDecl *RD);

/// Emits a 'std2::initializer_list<T>' from a braced list, as
/// its private constructor from '[T; dyn]^' would: the list owns its
/// elements (they are relocated out of it, and its destructor destroys the
/// ones left), so the array holding them has no cleanup. Its fields are the
/// start and end pointers; the borrow of the elements that follows them is
/// phantom data, with no storage. Any other field gets the start.
void emitSafeCxxStd2InitializerList(CodeGenFunction &CGF,
                                    CXXStdInitializerListExpr *E,
                                    LValue DestLV);

} // namespace CodeGen
} // namespace clang

#endif // LLVM_CLANG_LIB_CODEGEN_CGSAFECXX_H
