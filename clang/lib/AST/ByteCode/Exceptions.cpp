//===-------------------------- Exceptions.cpp ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Exceptions.h"
#include "Block.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/CXXInheritance.h"

using namespace clang;
using namespace clang::interp;

static bool isPointerOrMemberPointerType(const Type *T) {
  return T->isPointerType() || T->isMemberPointerType();
}
static bool isPointerOrMemberPointerType(QualType T) {
  return isPointerOrMemberPointerType(T.getTypePtr());
}

bool clang::interp::canCatch(QualType CatchType, QualType ThrowType,
                             const ASTContext &ASTCtx) {

  // "A handler is a match for an exception object of type E if ..."

  // "The handler is of type cv T or cv T& and E and T are the same type
  // (ignoring the top-level cv-qualifiers)"
  if (CatchType.isNull() ||
      ASTContext::hasSameType(CatchType.getUnqualifiedType(),
                              ThrowType.getUnqualifiedType()) ||
      (CatchType->isReferenceType() &&
       ASTContext::hasSameUnqualifiedType(CatchType->getPointeeType(),
                                          ThrowType)))
    return true;

  assert(!CatchType.isNull());

  // "the handler is of type cv T or const T& where T is a pointer or
  // pointer-to-member type and E is std::nullptr_t"
  if (ThrowType->isNullPtrType()) {
    if (isPointerOrMemberPointerType(CatchType))
      return true;

    if (CatchType->isReferenceType() &&
        (CatchType->getPointeeType()->isPointerType() ||
         CatchType->getPointeeType()->isMemberPointerType()))
      return true;
  }

  // [except.handle]p3 allows pointer conversions only for "cv T" and
  // "const T&" handlers. GCC and Clang also apply them for non-const T&,
  // since an Itanium ABI handler's type_info is the referenced type's:
  //   throw (D *)p;
  //   catch (B *&)  // Matches.
  // Follow them, so constant evaluation catches like the runtime does.
  if (CatchType->isReferenceType())
    CatchType = CatchType->getPointeeType();

  // cv void* catches object pointers whose pointee is at most as
  // cv-qualified, but no function pointers:
  //   throw (const int *)p;  // Caught by const void*, not by void*.
  if (CatchType->isVoidPointerType() && ThrowType->isPointerType() &&
      !ThrowType->isFunctionPointerType() &&
      CatchType->getPointeeType().isAtLeastAsQualifiedAs(
          ThrowType->getPointeeType(), ASTCtx))
    return true;

  // "the handler is of type cv T or const T& where T is a pointer or
  // pointer-to-member type and E is a pointer or pointer-to-member type that
  // can be converted to T by one or more of ..."
  if ((isPointerOrMemberPointerType(CatchType) ||
       (CatchType->isReferenceType() &&
        isPointerOrMemberPointerType(CatchType->getPointeeType()))) &&
      isPointerOrMemberPointerType(ThrowType)) {

    // "a function pointer conversion"
    if (CatchType->isFunctionPointerType() &&
        ThrowType->isFunctionPointerType()) {
      const auto *FuncT =
          CatchType->getPointeeType()->castAs<FunctionProtoType>();
      const auto *FuncE =
          ThrowType->getPointeeType()->castAs<FunctionProtoType>();

      // We can catch a noexcept function as non-noexcept, but not the other way
      // around.
      if (FuncT->hasNoexceptExceptionSpec() &&
          !FuncE->hasNoexceptExceptionSpec())
        return false;
      // Both being noexcept is also fine.
      return ASTContext::hasSameType(FuncT, FuncE);
    }

    // "a qualification conversion"
    if (CatchType->isPointerType() && ThrowType->isPointerType()) {
      QualType PointeeT = CatchType->getPointeeType();
      QualType PointeeE = ThrowType->getPointeeType();

      if (ASTContext::hasSameType(PointeeT, PointeeE))
        return true;

      // We can catch T* as const T*, not the other way around.
      if (!PointeeT.isConstQualified() && PointeeE.isConstQualified())
        return false;

      if (PointeeT.isConstQualified() && !PointeeE.isConstQualified() &&
          ASTCtx.hasSimilarType(PointeeT, PointeeE))
        return true;
    }
  }

  // "the handler is of type cv T or cv T& and T is an unambiguous public base
  // class of E"
  if (CatchType.isConstQualified() && CatchType->isReferenceType() &&
      ThrowType->isPointerType())
    CatchType = CatchType->getPointeeType();

  if (CatchType->isReferenceType() &&
      !CatchType->getPointeeType()->isPointerType())
    CatchType = CatchType->getPointeeType();

  // T* can only catch T*, not T.
  if (CatchType->isPointerType() && ThrowType->isPointerType()) {
    CatchType = CatchType->getPointeeType();
    ThrowType = ThrowType->getPointeeType();
  }

  if (CatchType->isRecordType() && ThrowType->isRecordType()) {
    const CXXRecordDecl *CatchDecl = CatchType->getAsCXXRecordDecl();
    const CXXRecordDecl *ThrowDecl = ThrowType->getAsCXXRecordDecl();
    assert(CatchDecl);
    assert(ThrowDecl);

    if (CatchDecl == ThrowDecl)
      return true;

    CXXBasePaths Paths;
    if (ThrowDecl->isDerivedFrom(CatchDecl, Paths)) {
      if (Paths.isAmbiguous(ASTCtx.getCanonicalTagType(CatchDecl)))
        return false;

      if (Paths.front().Access != AS_public)
        return false;

      return true;
    }
  }

  return false;
}

OptPrimType ThrowValue::getPrimType() const {
  if (B->getDescriptor()->isPrimitive())
    return B->getDescriptor()->getPrimType();
  return std::nullopt;
}

llvm::raw_ostream &clang::interp::operator<<(llvm::raw_ostream &OS,
                                             const ThrowValue &V) {
  OS << "ThrownValue {" << V.B << " ";
  V.B->getDescriptor()->dump(OS);
  OS << ", Type " << V.Ty << ", Caught: " << V.Caught
     << ", Rethrown: " << V.Rethrown << ", handlers: " << V.Handlers << "}";
  return OS;
}
