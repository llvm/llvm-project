//===--- SemaSafeCxx.cpp - Semantic analysis for Safe C++ -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the Safe C++ extensions
// (P3390): the safe-operator, the safe-specifier condition, and the set of
// operations that are not allowed in a safe context.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/EvaluatedExprVisitor.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Sema/Sema.h"

using namespace clang;

/// Returns whether calling a function of type \p FPT is allowed in a safe
/// context.
static bool isSafeFunctionType(const FunctionProtoType *FPT) {
  return FPT && FPT->isSafe();
}

/// Returns whether calling \p FD is allowed in a safe context. Trivial special
/// members perform no unsafe operations, so they count as safe.
static bool isSafeToCall(const FunctionDecl *FD) {
  if (!FD)
    return false;
  if (FD->isTrivial())
    return true;
  return isSafeFunctionType(FD->getType()->getAs<FunctionProtoType>());
}

/// Returns whether \p VD has static or thread storage duration and can be
/// modified. Naming such a variable is not allowed in a safe context because
/// other threads may access it.
static bool isMutableGlobal(const VarDecl *VD) {
  return VD->hasGlobalStorage() && !VD->getType().isConstQualified() &&
         !VD->isConstexpr();
}

namespace {

/// Finds the first operation in an expression that is not allowed in a safe
/// context. The draft lists: dereferencing pointers and legacy references,
/// pointer offset, subscript, difference and relational comparison, union
/// member access, naming mutable static and thread_local variables, inline
/// assembly, and calling functions that are not safe.
class UnsafeOperationFinder
    : public ConstEvaluatedExprVisitor<UnsafeOperationFinder> {
  using Inherited = ConstEvaluatedExprVisitor<UnsafeOperationFinder>;

public:
  const Stmt *Found = nullptr;

  explicit UnsafeOperationFinder(const ASTContext &Ctx) : Inherited(Ctx) {}

  void found(const Stmt *S) {
    if (!Found)
      Found = S;
  }

  void VisitCallExpr(const CallExpr *CE) {
    if (!isSafeCallee(CE))
      found(CE);
    Inherited::VisitCallExpr(CE);
  }

  void VisitCXXConstructExpr(const CXXConstructExpr *E) {
    if (!isSafeToCall(E->getConstructor()))
      found(E);
    Inherited::VisitStmt(E);
  }

  void VisitCXXBindTemporaryExpr(const CXXBindTemporaryExpr *E) {
    if (!isSafeToCall(E->getTemporary()->getDestructor()))
      found(E);
    Inherited::VisitStmt(E);
  }

  void VisitCXXNewExpr(const CXXNewExpr *E) {
    if (!isSafeToCall(E->getOperatorNew()))
      found(E);
    Inherited::VisitStmt(E);
  }

  void VisitCXXDeleteExpr(const CXXDeleteExpr *E) {
    // Deleting through a pointer dereferences it.
    found(E);
  }

  void VisitUnaryOperator(const UnaryOperator *E) {
    QualType T = E->getSubExpr()->getType();
    switch (E->getOpcode()) {
    case UO_Deref:
      // 'this' is not treated as a pointer dereference.
      if (T->isPointerType() &&
          !isa<CXXThisExpr>(E->getSubExpr()->IgnoreParenImpCasts()))
        found(E);
      break;
    case UO_PreInc:
    case UO_PreDec:
    case UO_PostInc:
    case UO_PostDec:
      if (T->isPointerType())
        found(E);
      break;
    default:
      break;
    }
    Inherited::VisitStmt(E);
  }

  void VisitBinaryOperator(const BinaryOperator *E) {
    bool LHSPtr = E->getLHS()->getType()->isPointerType();
    bool RHSPtr = E->getRHS()->getType()->isPointerType();
    switch (E->getOpcode()) {
    case BO_Add:
    case BO_Sub:
    case BO_AddAssign:
    case BO_SubAssign:
    case BO_LT:
    case BO_GT:
    case BO_LE:
    case BO_GE:
      if (LHSPtr || RHSPtr)
        found(E);
      break;
    default:
      break;
    }
    Inherited::VisitStmt(E);
  }

  void VisitArraySubscriptExpr(const ArraySubscriptExpr *E) {
    // Subscripting a built-in array is allowed; it is bounds-checked.
    // Subscripting a pointer is not.
    const Expr *Base = E->getBase()->IgnoreParenImpCasts();
    if (!Base->getType()->isArrayType())
      found(E);
    Inherited::VisitStmt(E);
  }

  void VisitMemberExpr(const MemberExpr *E) {
    if (const auto *FD = dyn_cast<FieldDecl>(E->getMemberDecl());
        FD && FD->getParent()->isUnion())
      found(E);
    else if (const auto *VD = dyn_cast<VarDecl>(E->getMemberDecl());
             VD && isMutableGlobal(VD))
      found(E);
    // 'this' is not treated as a pointer dereference.
    if (E->isArrow() && !isa<CXXThisExpr>(E->getBase()->IgnoreParenImpCasts()))
      found(E);
    Inherited::VisitMemberExpr(E);
  }

  void VisitDeclRefExpr(const DeclRefExpr *E) {
    if (const auto *VD = dyn_cast<VarDecl>(E->getDecl())) {
      if (isMutableGlobal(VD) || VD->getType()->isReferenceType())
        found(E);
    }
  }

  void VisitCXXDefaultArgExpr(const CXXDefaultArgExpr *E) {
    Visit(E->getExpr());
  }

  void VisitCXXDefaultInitExpr(const CXXDefaultInitExpr *E) {
    Visit(E->getExpr());
  }

  void VisitAsmStmt(const AsmStmt *S) { found(S); }

private:
  static bool isSafeCallee(const CallExpr *CE) {
    if (const FunctionDecl *FD = CE->getDirectCallee())
      return isSafeToCall(FD);

    const Expr *Callee = CE->getCallee()->IgnoreParens();
    if (isa<CXXPseudoDestructorExpr>(Callee))
      return true;

    QualType T = Callee->getType();
    if (T->isSpecificPlaceholderType(BuiltinType::BoundMember))
      T = Expr::findBoundMemberType(Callee);
    else if (const auto *PT = T->getAs<PointerType>())
      T = PT->getPointeeType();
    else if (const auto *BPT = T->getAs<BlockPointerType>())
      T = BPT->getPointeeType();
    else if (const auto *RT = T->getAs<ReferenceType>())
      T = RT->getPointeeType();
    if (T.isNull())
      return false;
    return isSafeFunctionType(T->getAs<FunctionProtoType>());
  }
};

} // namespace

const Stmt *Sema::findUnsafeOperation(const Expr *E) {
  assert(!E->isInstantiationDependent() &&
         "safeness of a dependent expression is not known");
  UnsafeOperationFinder Finder(Context);
  Finder.Visit(E);
  return Finder.Found;
}

ExprResult Sema::BuildCXXSafeExpr(SourceLocation KeyLoc, Expr *Operand,
                                  SourceLocation RParen) {
  ExprResult R = CheckPlaceholderExpr(Operand);
  if (R.isInvalid())
    return R;

  R = CheckUnevaluatedOperand(R.get());
  if (R.isInvalid())
    return ExprError();

  Operand = R.get();

  if (!inTemplateInstantiation() && !Operand->isInstantiationDependent() &&
      Operand->HasSideEffects(Context, false)) {
    // The operand is unevaluated, so side effects could result in unintended
    // consequences.
    Diag(Operand->getExprLoc(), diag::warn_side_effects_unevaluated_context);
  }

  bool IsSafe = !Operand->isInstantiationDependent() &&
                !findUnsafeOperation(Operand);
  return new (Context)
      CXXSafeExpr(Context.BoolTy, Operand, IsSafe, KeyLoc, RParen);
}

ExprResult Sema::ActOnSafeExpr(SourceLocation KeyLoc, SourceLocation,
                               Expr *Operand, SourceLocation RParen) {
  return BuildCXXSafeExpr(KeyLoc, Operand, RParen);
}

StmtResult Sema::ActOnUnsafeStmt(SourceLocation UnsafeLoc,
                                 SourceLocation LBraceLoc,
                                 ArrayRef<Stmt *> Stmts,
                                 SourceLocation RBraceLoc) {
  return UnsafeStmt::Create(Context, UnsafeLoc, LBraceLoc, Stmts, RBraceLoc);
}

void Sema::markUnsafeCondition(const ConditionResult &Cond) {
  if (Cond.isInvalid())
    return;
  auto [CondVar, CondExpr] = Cond.get();
  if (CondVar)
    Context.setSafeCxxUnsafeOperand(CondVar->getInit());
  else
    Context.setSafeCxxUnsafeOperand(CondExpr);
}

bool Sema::isUnsafeCondition(const VarDecl *CondVar,
                             const Expr *CondExpr) const {
  if (CondVar)
    return Context.isSafeCxxUnsafeOperand(CondVar->getInit());
  return Context.isSafeCxxUnsafeOperand(CondExpr);
}

void Sema::markUnsafeMemInitializer(CXXCtorInitializer *Init) {
  if (Init)
    Context.setSafeCxxUnsafeOperand(Init->getInit());
}

Expr *Sema::ActOnSafeSpecifierCondition(Expr *Cond, bool &IsSafe) {
  IsSafe = false;
  if (Cond->isTypeDependent() || Cond->containsUnexpandedParameterPack())
    return Cond;

  llvm::APSInt Result;
  ExprResult Converted = CheckConvertedConstantExpression(
      Cond, Context.BoolTy, Result, CCEKind::SafeSpecifier);
  if (Converted.isInvalid())
    return nullptr;
  if (Converted.get()->isValueDependent())
    return Converted.get();

  IsSafe = Result.getBoolValue();
  return nullptr;
}
