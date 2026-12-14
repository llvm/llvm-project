//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ParamToBorrowCheck.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/AST/TypeLoc.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Analysis/Analyses/ExprMutationAnalyzer.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"

using namespace clang::ast_matchers;

namespace clang::tidy::safecxx {

void ParamToBorrowCheck::registerPPCallbacks(const SourceManager &,
                                             Preprocessor *PP,
                                             Preprocessor *) {
  this->PP = PP;
}

void ParamToBorrowCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(
      functionDecl(isDefinition(), unless(isImplicit()),
                   unless(isExpansionInSystemHeader()),
                   unless(ast_matchers::isTemplateInstantiation()),
                   unless(isDeleted()),
                   unless(isDefaulted()), unless(isExternC()), unless(isMain()),
                   unless(cxxMethodDecl(anyOf(isVirtual(), isOverride()))),
                   hasAnyParameter(parmVarDecl(hasType(lValueReferenceType()))))
          .bind("fn"),
      this);
}

/// The nearest parent of \p E that isn't an implicit cast, and in \p Child
/// that parent's operand that holds \p E. A variable's initializer has the
/// variable as its parent.
static DynTypedNode parentOf(const Expr *E, ASTContext &Ctx,
                             const Expr *&Child) {
  Child = E;
  while (true) {
    DynTypedNodeList Parents = Ctx.getParents(*Child);
    if (Parents.size() != 1)
      return DynTypedNode();
    if (const auto *Cast = Parents[0].get<ImplicitCastExpr>()) {
      Child = Cast;
      continue;
    }
    return Parents[0];
  }
}

/// Whether \p Parent applies a postfix operator to \p Child, so a '*' on it
/// needs parentheses.
static bool isPostfixOperand(const Stmt *Parent, const Expr *Child) {
  if (!Parent)
    return false;
  if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Parent))
    return ASE->getBase() == Child;
  if (const auto *ME = dyn_cast<MemberExpr>(Parent))
    return ME->getBase() == Child;
  if (const auto *UO = dyn_cast<UnaryOperator>(Parent))
    return UO->isPostfix();
  if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(Parent)) {
    if (OCE->getNumArgs() == 0 || OCE->getArg(0) != Child)
      return false;
    switch (OCE->getOperator()) {
    case OO_Subscript:
    case OO_Call:
    case OO_Arrow:
      return true;
    case OO_PlusPlus:
    case OO_MinusMinus:
      return OCE->getNumArgs() == 2;
    default:
      return false;
    }
  }
  if (const auto *CE = dyn_cast<CallExpr>(Parent))
    return CE->getCallee() == Child;
  return false;
}

/// Whether the declarator spells the referenced type with declarator chunks
/// ('int*&', 'int (&)[3]'), where a leading 'const' would qualify the wrong
/// type.
static bool hasDeclaratorPointee(TypeLoc Pointee) {
  Pointee = Pointee.getUnqualifiedLoc();
  return !Pointee.getAs<PointerTypeLoc>().isNull() ||
         !Pointee.getAs<MemberPointerTypeLoc>().isNull() ||
         !Pointee.getAs<ArrayTypeLoc>().isNull() ||
         !Pointee.getAs<FunctionTypeLoc>().isNull() ||
         !Pointee.getAs<ParenTypeLoc>().isNull() ||
         !Pointee.getAs<BorrowTypeLoc>().isNull();
}

void ParamToBorrowCheck::check(const MatchFinder::MatchResult &Result) {
  const auto *FD = Result.Nodes.getNodeAs<FunctionDecl>("fn");
  ASTContext &Ctx = *Result.Context;
  const SourceManager &SM = *Result.SourceManager;
  const LangOptions &LO = getLangOpts();
  const Stmt *Body = FD->getBody();
  if (!PP || !Body || FD->isOverloadedOperator())
    return;
  if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
      Ctor && Ctor->isCopyOrMoveConstructor())
    return;
  // Every declaration is rewritten, so each must be where a borrow can be
  // spelled: in code with the safety feature, outside macros.
  auto SafetyOn = [&](SourceLocation Loc) {
    return Loc.isValid() && !Loc.isMacroID() &&
           PP->isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                       Loc);
  };
  for (const FunctionDecl *Redecl : FD->redecls())
    if (!SafetyOn(Redecl->getLocation()))
      return;

  const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
  for (unsigned Index = 0; Index != FD->getNumParams(); ++Index) {
    const ParmVarDecl *Param = FD->getParamDecl(Index);
    QualType Type = Param->getType();
    if (!Type->isLValueReferenceType() || Param->hasDefaultArg())
      continue;
    QualType Pointee = Type->getPointeeType();
    if (Pointee->isDependentType() || Pointee->isFunctionType() ||
        Pointee->isArrayType() || Pointee->isBorrowType())
      continue;
    bool IsConst = Pointee.isConstQualified();

    // Uses in the body and, for a constructor, in its member initializers.
    SmallVector<const DeclRefExpr *, 8> Uses;
    auto Collect = [&](const Stmt &Root) {
      for (const BoundNodes &Node :
           match(findAll(declRefExpr(to(varDecl(equalsNode(Param))))
                             .bind("use")),
                 Root, Ctx))
        Uses.push_back(Node.getNodeAs<DeclRefExpr>("use"));
    };
    Collect(*Body);
    bool UsedInInitializer = false;
    bool BindsMember = false;
    if (Ctor)
      for (const CXXCtorInitializer *Init : Ctor->inits()) {
        if (!Init->isWritten() || !Init->getInit())
          continue;
        size_t Before = Uses.size();
        Collect(*Init->getInit());
        if (Uses.size() != Before) {
          UsedInInitializer = true;
          if (const FieldDecl *Member = Init->getMember();
              Member && Member->getType()->isReferenceType())
            BindsMember = true;
        }
      }
    // A write in a member initializer isn't analyzed.
    if (BindsMember || (UsedInInitializer && !IsConst))
      continue;

    bool Mutated =
        !IsConst && ExprMutationAnalyzer(*Body, Ctx).isMutated(
                        static_cast<const Decl *>(Param));

    // Uses that would alias the borrow where the borrow checker can't follow
    // it keep the reference: its address, a returned reference, a reference
    // bound to it, a lambda capture.
    bool Escapes = false;
    SmallVector<FixItHint, 8> Fixes;
    for (const DeclRefExpr *Use : Uses) {
      if (Use->getBeginLoc().isMacroID() ||
          Use->refersToEnclosingVariableOrCapture()) {
        Escapes = true;
        break;
      }
      const Expr *Child = nullptr;
      DynTypedNode ParentNode = parentOf(Use, Ctx, Child);
      if (const auto *VD = ParentNode.get<VarDecl>();
          VD && VD->getType()->isReferenceType()) {
        Escapes = true;
        break;
      }
      const auto *Parent = ParentNode.get<Stmt>();
      if (const auto *UO = dyn_cast_or_null<UnaryOperator>(Parent);
          UO && UO->getOpcode() == UO_AddrOf) {
        Escapes = true;
        break;
      }
      if (isa_and_nonnull<ReturnStmt>(Parent) &&
          FD->getReturnType()->isReferenceType()) {
        Escapes = true;
        break;
      }
      // Member access with '.' reaches the borrowed object's members. It is
      // found from the next token: a call to a member function with an
      // explicit object parameter has the object as an argument, not as a
      // member expression's base.
      std::optional<Token> Next =
          Lexer::findNextToken(Use->getEndLoc(), SM, LO);
      if (Next && Next->is(tok::period))
        continue;
      bool Arrow = Next && Next->is(tok::arrow);
      if (Arrow || isPostfixOperand(Parent, Child)) {
        SourceLocation End =
            Lexer::getLocForEndOfToken(Use->getEndLoc(), 0, SM, LO);
        if (End.isInvalid()) {
          Escapes = true;
          break;
        }
        Fixes.push_back(FixItHint::CreateInsertion(Use->getBeginLoc(), "(*"));
        Fixes.push_back(FixItHint::CreateInsertion(End, ")"));
      } else {
        Fixes.push_back(FixItHint::CreateInsertion(Use->getBeginLoc(), "*"));
      }
    }
    if (Escapes)
      continue;

    std::string Spelled =
        (IsConst ? Pointee : Pointee.withConst()).getAsString(
            Ctx.getPrintingPolicy()) +
        "^";
    if (Mutated) {
      diag(Param->getLocation(),
           "parameter %0 is written through; as a borrow it is '%1', and "
           "each call site borrows its argument with '^'")
          << Param
          << (Pointee.getAsString(Ctx.getPrintingPolicy()) + "^");
      continue;
    }

    // The type, in every declaration of the function.
    bool Spellable = true;
    for (const FunctionDecl *Redecl : FD->redecls()) {
      const ParmVarDecl *P = Redecl->getParamDecl(Index);
      const TypeSourceInfo *TSI = P->getTypeSourceInfo();
      if (!TSI) {
        Spellable = false;
        break;
      }
      auto Ref = TSI->getTypeLoc().getAsAdjusted<LValueReferenceTypeLoc>();
      if (Ref.isNull() || Ref.getAmpLoc().isMacroID() ||
          Ref.getBeginLoc().isMacroID()) {
        Spellable = false;
        break;
      }
      Fixes.push_back(FixItHint::CreateReplacement(
          CharSourceRange::getTokenRange(Ref.getAmpLoc(), Ref.getAmpLoc()),
          "^"));
      if (!IsConst) {
        if (hasDeclaratorPointee(Ref.getPointeeLoc())) {
          Spellable = false;
          break;
        }
        Fixes.push_back(FixItHint::CreateInsertion(
            Ref.getPointeeLoc().getBeginLoc(), "const "));
      }
    }
    if (!Spellable)
      continue;

    diag(Param->getLocation(), "parameter %0 can be the borrow '%1'")
        << Param << Spelled << Fixes;
  }
}

} // namespace clang::tidy::safecxx
