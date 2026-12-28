//===--- ExprSafeCxx.cpp - Safe C++ expressions and statements ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the expression and statement nodes that Safe C++ adds:
// choices, match expressions and their patterns, slices, formatting and unsafe
// blocks.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/ComputeDependence.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/DependenceFlags.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TypeLoc.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"

using namespace clang;

SafeCxxChoiceExpr::SafeCxxChoiceExpr(
    QualType Ty, ChoiceAlternativeDecl *Alt, IdentifierInfo *Name,
    SourceLocation BeginLoc, SourceLocation NameLoc, bool Implicit,
    SourceLocation LParenLoc, ArrayRef<Expr *> SubExprs,
    SourceLocation RParenLoc, bool ArgsAsWritten)
    : Expr(SafeCxxChoiceExprClass, Ty, VK_PRValue, OK_Ordinary), Alt(Alt),
      Name(Name), BeginLoc(BeginLoc), NameLoc(NameLoc), LParenLoc(LParenLoc),
      RParenLoc(RParenLoc), NumSubExprs(SubExprs.size()), Implicit(Implicit),
      ArgsAsWritten(ArgsAsWritten) {
  assert((ArgsAsWritten || SubExprs.size() <= 1) &&
         "a resolved choice expression has at most one payload");
  llvm::copy(SubExprs, getTrailingObjects());
  setDependence(computeDependence(this));
}

SafeCxxChoiceExpr *SafeCxxChoiceExpr::Create(
    const ASTContext &Ctx, QualType Ty, ChoiceAlternativeDecl *Alt,
    IdentifierInfo *Name, SourceLocation BeginLoc, SourceLocation NameLoc,
    bool Implicit, SourceLocation LParenLoc, ArrayRef<Expr *> SubExprs,
    SourceLocation RParenLoc, bool ArgsAsWritten) {
  void *Mem = Ctx.Allocate(totalSizeToAlloc<Stmt *>(SubExprs.size()),
                           alignof(SafeCxxChoiceExpr));
  return new (Mem)
      SafeCxxChoiceExpr(Ty, Alt, Name, BeginLoc, NameLoc, Implicit, LParenLoc,
                        SubExprs, RParenLoc, ArgsAsWritten);
}

SafeCxxChoiceExpr *SafeCxxChoiceExpr::CreateEmpty(const ASTContext &Ctx,
                                                  unsigned NumSubExprs) {
  void *Mem = Ctx.Allocate(totalSizeToAlloc<Stmt *>(NumSubExprs),
                           alignof(SafeCxxChoiceExpr));
  return new (Mem) SafeCxxChoiceExpr(EmptyShell(), NumSubExprs);
}

SafeCxxFormatExpr::SafeCxxFormatExpr(QualType Ty, TypeSourceInfo *TypeOperand,
                                     ArrayRef<Expr *> Children,
                                     SourceRange Range)
    // The result will be a string literal, an lvalue.
    : Expr(SafeCxxFormatExprClass, Ty, VK_LValue, OK_Ordinary),
      TypeOperand(TypeOperand), Range(Range), NumChildren(Children.size()) {
  llvm::copy(Children, getTrailingObjects());
  setDependence(computeDependence(this));
}

SafeCxxFormatExpr *SafeCxxFormatExpr::CreateTypeName(const ASTContext &C,
                                                     TypeSourceInfo *T,
                                                     SourceRange Range) {
  void *Mem =
      C.Allocate(totalSizeToAlloc<Stmt *>(0), alignof(SafeCxxFormatExpr));
  return new (Mem) SafeCxxFormatExpr(C.DependentTy, T, {}, Range);
}

SafeCxxFormatExpr *SafeCxxFormatExpr::CreateFormat(const ASTContext &C,
                                                   StringLiteral *Format,
                                                   ArrayRef<Expr *> Args,
                                                   SourceRange Range) {
  SmallVector<Expr *, 4> Children;
  Children.push_back(Format);
  Children.append(Args.begin(), Args.end());
  void *Mem = C.Allocate(totalSizeToAlloc<Stmt *>(Children.size()),
                         alignof(SafeCxxFormatExpr));
  return new (Mem) SafeCxxFormatExpr(C.DependentTy, nullptr, Children, Range);
}

SafeCxxFormatExpr *SafeCxxFormatExpr::CreateEmpty(const ASTContext &C,
                                                  unsigned NumChildren) {
  void *Mem = C.Allocate(totalSizeToAlloc<Stmt *>(NumChildren),
                         alignof(SafeCxxFormatExpr));
  return new (Mem) SafeCxxFormatExpr(EmptyShell(), NumChildren);
}

SafeCxxSliceExpr::SafeCxxSliceExpr(const ASTContext &C, Expr *Base,
                                   SourceLocation PeriodLoc, Expr *Begin,
                                   Expr *End, SourceLocation RBracketLoc)
    : Expr(SafeCxxSliceExprClass, C.DependentTy, VK_LValue, OK_Ordinary),
      PeriodLoc(PeriodLoc), RBracketLoc(RBracketLoc) {
  SubExprs[BASE] = Base;
  SubExprs[BEGIN] = Begin;
  SubExprs[END] = End;
  setDependence(computeDependence(this));
}

SafeCxxPattern::SafeCxxPattern(PatternKind Kind, IdentifierInfo *Name,
                               SourceLocation Loc, SourceLocation NameLoc,
                               SourceLocation AtLoc, SourceLocation LParenLoc,
                               ArrayRef<Stmt *> Children,
                               SourceLocation RParenLoc)
    : Stmt(SafeCxxPatternClass), Kind(Kind), Name(Name), Loc(Loc),
      NameLoc(NameLoc), AtLoc(AtLoc), LParenLoc(LParenLoc),
      RParenLoc(RParenLoc), NumChildren(Children.size()) {
  llvm::copy(Children, getTrailingObjects());
}

void *SafeCxxPattern::allocate(const ASTContext &C, unsigned NumChildren) {
  return C.Allocate(totalSizeToAlloc<Stmt *>(NumChildren),
                    alignof(SafeCxxPattern));
}

SafeCxxPattern *SafeCxxPattern::CreateWildcard(const ASTContext &C,
                                               SourceLocation Loc) {
  return new (allocate(C, 0))
      SafeCxxPattern(Wildcard, nullptr, Loc, Loc, SourceLocation(),
                     SourceLocation(), {}, SourceLocation());
}

SafeCxxPattern *
SafeCxxPattern::CreateBinding(const ASTContext &C, BindingMode Mode,
                              SourceLocation ModeLoc, IdentifierInfo *Name,
                              SourceLocation NameLoc, SourceLocation AtLoc,
                              SafeCxxPattern *Sub) {
  SmallVector<Stmt *, 1> Children;
  if (Sub)
    Children.push_back(Sub);
  auto *P = new (allocate(C, Children.size())) SafeCxxPattern(
      Binding, Name, ModeLoc.isValid() ? ModeLoc : NameLoc, NameLoc, AtLoc,
      SourceLocation(), Children, SourceLocation());
  P->Mode = Mode;
  return P;
}

VarDecl *SafeCxxPattern::getHoldingVar(const BindingDecl *BD) {
  Expr *B = BD->getBinding();
  auto *DRE = B ? dyn_cast<DeclRefExpr>(B->IgnoreImplicit()) : nullptr;
  auto *VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
  return VD && VD != BD->getDecomposedDecl() ? VD : nullptr;
}

StringRef SafeCxxPattern::getBindingModeSpelling(BindingMode M) {
  switch (M) {
  case BindDefault:
    return "";
  case BindReference:
    return "&";
  case BindBorrow:
    return "^";
  case BindConstBorrow:
    return "^const";
  case BindCopy:
    return "cpy";
  case BindRelocate:
    return "rel";
  }
  llvm_unreachable("unknown binding mode");
}

SafeCxxPattern *
SafeCxxPattern::CreateAlternative(const ASTContext &C, SourceLocation DotLoc,
                                  IdentifierInfo *Name, SourceLocation NameLoc,
                                  SourceLocation LParenLoc, SafeCxxPattern *Sub,
                                  SourceLocation RParenLoc) {
  SmallVector<Stmt *, 1> Children;
  if (Sub)
    Children.push_back(Sub);
  return new (allocate(C, Children.size()))
      SafeCxxPattern(Alternative, Name, DotLoc, NameLoc, SourceLocation(),
                     LParenLoc, Children, RParenLoc);
}

SafeCxxPattern *SafeCxxPattern::CreateRest(const ASTContext &C,
                                           SourceLocation DotDotLoc) {
  return new (allocate(C, 0))
      SafeCxxPattern(Rest, nullptr, DotDotLoc, SourceLocation(),
                     SourceLocation(), SourceLocation(), {}, SourceLocation());
}

SafeCxxPattern *SafeCxxPattern::CreateValue(const ASTContext &C, Expr *E) {
  Stmt *Children[] = {E};
  return new (allocate(C, 1)) SafeCxxPattern(
      Value, nullptr, E->getBeginLoc(), SourceLocation(), SourceLocation(),
      SourceLocation(), Children, SourceLocation());
}

SafeCxxPattern *SafeCxxPattern::CreateOr(const ASTContext &C,
                                         ArrayRef<SafeCxxPattern *> Branches) {
  SmallVector<Stmt *, 4> Children(Branches.begin(), Branches.end());
  return new (allocate(C, Children.size())) SafeCxxPattern(
      Or, nullptr, Branches.front()->getBeginLoc(), SourceLocation(),
      SourceLocation(), SourceLocation(), Children, SourceLocation());
}

SafeCxxPattern *
SafeCxxPattern::CreateAggregate(const ASTContext &C, SourceLocation LSquareLoc,
                                ArrayRef<SafeCxxPattern *> Elements,
                                SourceLocation RSquareLoc) {
  SmallVector<Stmt *, 4> Children(Elements.begin(), Elements.end());
  return new (allocate(C, Children.size()))
      SafeCxxPattern(Aggregate, nullptr, LSquareLoc, SourceLocation(),
                     SourceLocation(), LSquareLoc, Children, RSquareLoc);
}

SafeCxxPattern *SafeCxxPattern::CreateRange(const ASTContext &C, Expr *Lower,
                                            SourceLocation DotDotLoc,
                                            bool Inclusive, Expr *Upper) {
  SmallVector<Stmt *, 2> Children;
  if (Lower)
    Children.push_back(Lower);
  if (Upper)
    Children.push_back(Upper);
  auto *P = new (allocate(C, Children.size())) SafeCxxPattern(
      Range, nullptr, DotDotLoc, SourceLocation(), SourceLocation(),
      SourceLocation(), Children, SourceLocation());
  P->HasLower = Lower;
  P->HasUpper = Upper;
  P->Inclusive = Inclusive;
  return P;
}

SafeCxxPattern *
SafeCxxPattern::CreateType(const ASTContext &C, SourceLocation LBraceLoc,
                           TypeSourceInfo *TInfo, SourceLocation RBraceLoc,
                           SourceLocation LParenLoc, SafeCxxPattern *Sub,
                           SourceLocation RParenLoc) {
  SmallVector<Stmt *, 1> Children;
  if (Sub)
    Children.push_back(Sub);
  auto *P = new (allocate(C, Children.size()))
      SafeCxxPattern(Type, nullptr, LBraceLoc, RBraceLoc, SourceLocation(),
                     LParenLoc, Children, RParenLoc);
  P->TInfo = TInfo;
  return P;
}

SafeCxxPattern *SafeCxxPattern::CreateEmpty(const ASTContext &C,
                                            unsigned NumChildren) {
  return new (allocate(C, NumChildren))
      SafeCxxPattern(EmptyShell(), NumChildren);
}

BindingDecl *SafeCxxPattern::getBindingDecl() const {
  return Kind == Binding ? cast_or_null<BindingDecl>(D) : nullptr;
}

void SafeCxxPattern::setBindingDecl(BindingDecl *BD) {
  assert(Kind == Binding);
  D = BD;
}

ChoiceAlternativeDecl *SafeCxxPattern::getAlternative() const {
  return Kind == Alternative ? cast_or_null<ChoiceAlternativeDecl>(D) : nullptr;
}

void SafeCxxPattern::setAlternative(ChoiceAlternativeDecl *Alt) {
  assert(Kind == Alternative);
  D = Alt;
}

void SafeCxxPattern::collectBindings(
    SmallVectorImpl<BindingDecl *> &Out) const {
  switch (Kind) {
  case Binding:
    if (BindingDecl *BD = getBindingDecl())
      Out.push_back(BD);
    [[fallthrough]];
  case Alternative:
    if (const SafeCxxPattern *Sub = getSubPattern())
      Sub->collectBindings(Out);
    return;
  case Or:
    if (!getBranches().empty())
      getBranches().front()->collectBindings(Out);
    return;
  case Aggregate:
    for (const SafeCxxPattern *Element : getElements())
      Element->collectBindings(Out);
    return;
  case Type:
    if (Resolved)
      Resolved->collectBindings(Out);
    else if (const SafeCxxPattern *Sub = getSubPattern())
      Sub->collectBindings(Out);
    return;
  case Wildcard:
  case Value:
  case Range:
  case Rest:
    return;
  }
}

SourceLocation SafeCxxPattern::getBeginLoc() const {
  if (Kind == Value)
    return getValue()->getBeginLoc();
  if (Kind == Or)
    return getBranches().front()->getBeginLoc();
  if (Kind == Range && HasLower)
    return getLower()->getBeginLoc();
  return Loc;
}

SourceLocation SafeCxxPattern::getEndLoc() const {
  switch (Kind) {
  case Wildcard:
  case Rest:
    return Loc;
  case Binding:
    if (SafeCxxPattern *Sub = getSubPattern())
      return Sub->getEndLoc();
    return NameLoc;
  case Alternative:
    return RParenLoc.isValid() ? RParenLoc : NameLoc;
  case Value:
    return getValue()->getEndLoc();
  case Or:
    return getBranches().back()->getEndLoc();
  case Aggregate:
    return RParenLoc;
  case Range:
    return HasUpper ? getUpper()->getEndLoc() : Loc;
  case Type:
    return RParenLoc.isValid() ? RParenLoc : NameLoc;
  }
  llvm_unreachable("unknown pattern kind");
}

SafeCxxMatchExpr::SafeCxxMatchExpr(QualType Ty, ExprValueKind VK,
                                   SourceLocation MatchLoc,
                                   SourceLocation LParenLoc, Stmt *Operand,
                                   SourceLocation RParenLoc,
                                   SourceLocation ArrowLoc,
                                   TypeSourceInfo *ResultTypeInfo,
                                   SourceLocation LBraceLoc, unsigned NumArms,
                                   bool Concise, SourceLocation RBraceLoc)
    : Expr(SafeCxxMatchExprClass, Ty, VK, OK_Ordinary),
      ResultTypeInfo(ResultTypeInfo), MatchLoc(MatchLoc), LParenLoc(LParenLoc),
      RParenLoc(RParenLoc), ArrowLoc(ArrowLoc), LBraceLoc(LBraceLoc),
      RBraceLoc(RBraceLoc), NumArms(NumArms), Concise(Concise) {
  getTrailingObjects<Stmt *>()[0] = Operand;
}

SafeCxxMatchExpr *SafeCxxMatchExpr::Create(
    const ASTContext &C, QualType Ty, ExprValueKind VK, SourceLocation MatchLoc,
    SourceLocation LParenLoc, Stmt *Operand, SourceLocation RParenLoc,
    SourceLocation ArrowLoc, TypeSourceInfo *ResultTypeInfo,
    SourceLocation LBraceLoc, ArrayRef<Arm> Arms, bool Concise,
    SourceLocation RBraceLoc) {
  void *Mem = C.Allocate(totalSizeToAlloc<Stmt *, SourceLocation>(
                             1 + Arms.size() * StmtsPerArm, Arms.size()),
                         alignof(SafeCxxMatchExpr));
  auto *E = new (Mem) SafeCxxMatchExpr(
      Ty, VK, MatchLoc, LParenLoc, Operand, RParenLoc, ArrowLoc, ResultTypeInfo,
      LBraceLoc, Arms.size(), Concise, RBraceLoc);
  Stmt **S = E->getTrailingObjects<Stmt *>() + 1;
  SourceLocation *UnsafeLoc = E->getTrailingObjects<SourceLocation>();
  for (const Arm &A : Arms) {
    S[PatternOffset] = A.Pattern;
    S[CondOffset] = A.Cond;
    S[GuardOffset] = A.Guard;
    S[BodyOffset] = A.Body;
    S += StmtsPerArm;
    new (UnsafeLoc++) SourceLocation(A.UnsafeLoc);
  }
  E->setDependence(computeDependence(E));
  return E;
}

SafeCxxMatchExpr *SafeCxxMatchExpr::CreateEmpty(const ASTContext &C,
                                                unsigned NumArms) {
  void *Mem = C.Allocate(totalSizeToAlloc<Stmt *, SourceLocation>(
                             1 + NumArms * StmtsPerArm, NumArms),
                         alignof(SafeCxxMatchExpr));
  return new (Mem) SafeCxxMatchExpr(EmptyShell(), NumArms);
}

DeclStmt *SafeCxxMatchExpr::getOperandDeclStmt() const {
  return cast<DeclStmt>(getTrailingObjects<Stmt *>()[0]);
}

DecompositionDecl *SafeCxxMatchExpr::getOperandVar() const {
  return cast<DecompositionDecl>(getOperandDeclStmt()->getSingleDecl());
}

Expr *SafeCxxMatchExpr::getOperand() const {
  return getOperandVar()->getInit();
}

/// The mutable-context marker Sema places around the operand: a ParenExpr
/// in the mutable context at the match keyword, where 'mut' can't be
/// written.
static const ParenExpr *getImplicitMutMarker(const DecompositionDecl *Var) {
  const Expr *Init = Var->getInit();
  if (!Init)
    return nullptr;
  const auto *PE = dyn_cast<ParenExpr>(Init->IgnoreImpCasts());
  if (PE && PE->isSafeCxxMut() && PE->getLParen() == Var->getLocation())
    return PE;
  return nullptr;
}

bool SafeCxxMatchExpr::isOperandImplicitlyConst(const DecompositionDecl *Var) {
  return getImplicitMutMarker(Var);
}

const Stmt *SafeCxxMatchExpr::getArmJump(const Expr *Body) {
  const auto *SE =
      dyn_cast_or_null<StmtExpr>(Body ? Body->IgnoreParens() : nullptr);
  if (!SE || SE->getSubStmt()->size() != 1)
    return nullptr;
  const Stmt *S = SE->getSubStmt()->body_front();
  if (isa<ReturnStmt>(S) || isa<BreakStmt>(S) || isa<ContinueStmt>(S))
    return S;
  return nullptr;
}

/// Whether the statement \p S never completes: a return, break, continue
/// or throw, a call to a [[noreturn]] function, a block whose last statement
/// doesn't complete, or an if statement neither of whose branches does. A
/// break or continue inside a loop or switch of \p S isn't looked at.
static bool stmtDiverges(const Stmt *S) {
  if (!S)
    return false;
  if (isa<ReturnStmt, BreakStmt, ContinueStmt>(S))
    return true;
  if (const auto *CS = dyn_cast<CompoundStmt>(S))
    return !CS->body_empty() && stmtDiverges(CS->body_back());
  if (const auto *US = dyn_cast<UnsafeStmt>(S))
    return !US->body_empty() && stmtDiverges(US->body().back());
  if (const auto *AS = dyn_cast<AttributedStmt>(S))
    return stmtDiverges(AS->getSubStmt());
  if (const auto *IS = dyn_cast<IfStmt>(S))
    return IS->getElse() && !IS->isConsteval() && stmtDiverges(IS->getThen()) &&
           stmtDiverges(IS->getElse());
  const auto *E = dyn_cast<Expr>(S);
  if (!E)
    return false;
  E = E->IgnoreParens();
  if (const auto *EWC = dyn_cast<ExprWithCleanups>(E))
    E = EWC->getSubExpr()->IgnoreParens();
  if (const auto *SE = dyn_cast<StmtExpr>(E))
    return stmtDiverges(SE->getSubStmt());
  if (isa<CXXThrowExpr>(E))
    return true;
  const auto *CE = dyn_cast<CallExpr>(E);
  if (!CE || !CE->getType()->isVoidType())
    return false;
  const auto *FD = dyn_cast_or_null<FunctionDecl>(CE->getCalleeDecl());
  return FD && FD->isNoReturn();
}

const CompoundStmt *SafeCxxMatchExpr::getDivergingArmBlock(const Expr *Body) {
  const auto *SE =
      dyn_cast_or_null<StmtExpr>(Body ? Body->IgnoreParens() : nullptr);
  if (!SE || getArmJump(Body) || !stmtDiverges(SE->getSubStmt()))
    return nullptr;
  return SE->getSubStmt();
}

bool SafeCxxMatchExpr::armDiverges(const Expr *Body) {
  return Body && (getArmJump(Body) || stmtDiverges(Body));
}

Expr *SafeCxxMatchExpr::getWrittenOperand() const {
  if (const ParenExpr *PE = getImplicitMutMarker(getOperandVar()))
    return const_cast<Expr *>(PE->getSubExpr());
  return getOperand();
}

const InitListExpr *clang::getSafeCxxTupleExprElements(const Expr *E) {
  const TypeSourceInfo *TSI = nullptr;
  const Expr *Init = nullptr;
  if (const auto *FC = dyn_cast<CXXFunctionalCastExpr>(E)) {
    TSI = FC->getTypeInfoAsWritten();
    Init = FC->getSubExpr()->IgnoreImplicit();
  } else if (const auto *UC = dyn_cast<CXXUnresolvedConstructExpr>(E)) {
    if (!UC->isListInitialization() || UC->getNumArgs() != 1)
      return nullptr;
    TSI = UC->getTypeSourceInfo();
    Init = UC->getArg(0);
  }
  const auto *IL = dyn_cast_or_null<InitListExpr>(Init);
  if (!TSI || !IL)
    return nullptr;
  const auto *TST =
      dyn_cast<TemplateSpecializationType>(TSI->getType().getTypePtr());
  if (!TST ||
      !isSafeCxxTupleTemplate(TST->getTemplateName().getAsTemplateDecl()))
    return nullptr;
  if (const InitListExpr *Syntactic = IL->getSyntacticForm())
    IL = Syntactic;
  if (IL->getLBraceLoc() != TSI->getTypeLoc().getBeginLoc())
    return nullptr;
  return IL;
}

bool Expr::isInSafeCxxMutContext() const {
  const Expr *E = this;
  while (E) {
    if (const auto *PE = dyn_cast<ParenExpr>(E)) {
      if (PE->isSafeCxxMut())
        return true;
      E = PE->getSubExpr();
    } else if (const auto *CE = dyn_cast<CastExpr>(E)) {
      E = CE->getSubExpr();
    } else if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(E)) {
      E = MTE->getSubExpr();
    } else if (const auto *BTE = dyn_cast<CXXBindTemporaryExpr>(E)) {
      E = BTE->getSubExpr();
    } else if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
      E = UO->getSubExpr();
    } else if (const auto *ME = dyn_cast<MemberExpr>(E)) {
      E = ME->getBase();
    } else if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      E = ASE->getBase();
    } else if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(E)) {
      // Only the operators of a cast-expression: postfix subscript, call,
      // arrow, increment and decrement, and the unary operators. Binary
      // operators are outside the context even when the left operand is in it.
      switch (OCE->getOperator()) {
      case OO_Subscript:
      case OO_Call:
      case OO_Arrow:
        break;
      case OO_PlusPlus:
      case OO_MinusMinus:
        // Postfix forms carry a second, dummy int argument.
        break;
      default:
        if (OCE->getNumArgs() != 1)
          return false;
        break;
      }
      if (OCE->getNumArgs() == 0)
        return false;
      E = OCE->getArg(0);
    } else if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(E)) {
      // `mut f()` with an implicit `this` marks the callee, which is the
      // operand's primary expression; the object was never written.
      const Expr *Obj = MCE->getImplicitObjectArgument();
      const auto *This =
          Obj ? dyn_cast<CXXThisExpr>(Obj->IgnoreParenImpCasts()) : nullptr;
      E = This && This->isImplicit() ? MCE->getCallee() : Obj;
    } else if (const auto *Call = dyn_cast<CallExpr>(E)) {
      // A call to an explicit object member function passes the object as its
      // first argument; any other call continues through its callee.
      const auto *MD = dyn_cast_or_null<CXXMethodDecl>(Call->getDirectCallee());
      if (MD && MD->isExplicitObjectMemberFunction() && Call->getNumArgs() > 0)
        E = Call->getArg(0);
      else
        E = Call->getCallee();
    } else {
      return false;
    }
  }
  return false;
}

ExprDependence clang::computeDependence(CXXSafeExpr *E) {
  auto D = E->getOperand()->getDependence() & ~ExprDependence::TypeValue;
  if (E->getOperand()->isInstantiationDependent())
    D |= ExprDependence::ValueInstantiation;
  return D;
}

ExprDependence clang::computeDependence(SafeCxxChoiceExpr *E) {
  // The type is the choice's (or dependent while the choice type is unknown);
  // dependent arguments make the value, not the type, dependent.
  auto D = toExprDependenceForImpliedType(E->getType()->getDependence());
  for (Expr *Sub : E->getSubExprs()) {
    D |= Sub->getDependence() & ~ExprDependence::TypeValue;
    if (Sub->isInstantiationDependent())
      D |= ExprDependence::ValueInstantiation;
  }
  return D;
}

ExprDependence clang::computeDependence(SafeCxxFormatExpr *E) {
  // The result is a string literal whose length is not known yet, so the
  // type is dependent too.
  auto D = ExprDependence::TypeValueInstantiation;
  if (TypeSourceInfo *T = E->getTypeOperand())
    D |= toExprDependenceAsWritten(T->getType()->getDependence());
  for (Expr *Arg : E->arguments())
    D |= Arg->getDependence();
  return D;
}

ExprDependence clang::computeDependence(SafeCxxSliceExpr *E) {
  // The slice is itself an unexpanded pack, and its elements have their own
  // types, so it is type-dependent wherever it appears.
  auto D =
      ExprDependence::TypeValueInstantiation | ExprDependence::UnexpandedPack;
  D |= E->getBase()->getDependence();
  if (Expr *B = E->getBegin())
    D |= B->getDependence();
  if (Expr *End = E->getEnd())
    D |= End->getDependence();
  return D;
}

static void addSafeCxxPatternDependence(const SafeCxxPattern *P,
                                        ExprDependence &D) {
  if (!P)
    return;
  if (P->hasExprChildren()) {
    for (const Stmt *Child : P->children())
      D |= turnTypeToValueDependence(cast<Expr>(Child)->getDependence());
    return;
  }
  if (P->isType())
    D |= toExprDependenceForImpliedType(
        P->getTypeSourceInfo()->getType()->getDependence());
  for (const Stmt *Child : P->children())
    addSafeCxxPatternDependence(cast_or_null<SafeCxxPattern>(Child), D);
}

ExprDependence clang::computeDependence(SafeCxxMatchExpr *E) {
  // The type is the result type Sema computed (dependent while it cannot be
  // known); dependent subexpressions otherwise make only the value dependent.
  auto D = toExprDependenceForImpliedType(E->getType()->getDependence());
  if (Expr *Operand = E->getOperand())
    D |= turnTypeToValueDependence(Operand->getDependence());
  for (unsigned I = 0, N = E->getNumArms(); I != N; ++I) {
    SafeCxxMatchExpr::Arm A = E->getArm(I);
    addSafeCxxPatternDependence(A.Pattern, D);
    for (Expr *Sub : {A.Cond, A.Guard, A.Body})
      if (Sub)
        D |= turnTypeToValueDependence(Sub->getDependence());
  }
  return D;
}

UnsafeStmt::UnsafeStmt(SourceLocation UnsafeLoc, SourceLocation LBraceLoc,
                       ArrayRef<Stmt *> Stmts, SourceLocation RBraceLoc)
    : Stmt(UnsafeStmtClass), UnsafeLoc(UnsafeLoc), LBraceLoc(LBraceLoc),
      RBraceLoc(RBraceLoc), NumStmts(Stmts.size()) {
  llvm::copy(Stmts, getTrailingObjects());
}

UnsafeStmt *UnsafeStmt::Create(const ASTContext &C, SourceLocation UnsafeLoc,
                               SourceLocation LBraceLoc, ArrayRef<Stmt *> Stmts,
                               SourceLocation RBraceLoc) {
  void *Mem =
      C.Allocate(totalSizeToAlloc<Stmt *>(Stmts.size()), alignof(UnsafeStmt));
  return new (Mem) UnsafeStmt(UnsafeLoc, LBraceLoc, Stmts, RBraceLoc);
}

UnsafeStmt *UnsafeStmt::CreateEmpty(const ASTContext &C, unsigned NumStmts) {
  void *Mem =
      C.Allocate(totalSizeToAlloc<Stmt *>(NumStmts), alignof(UnsafeStmt));
  return new (Mem) UnsafeStmt(EmptyShell(), NumStmts);
}
