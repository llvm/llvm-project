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
                   unless(isDeleted()), unless(isDefaulted()),
                   unless(isExternC()), unless(isMain()),
                   unless(cxxMethodDecl(anyOf(isVirtual(), isOverride()))),
                   hasAnyParameter(parmVarDecl(anyOf(
                       hasType(lValueReferenceType()),
                       hasType(pointerType())))))
          .bind("fn"),
      this);
  // Every reference to a function, to find its call sites. An instantiated
  // template repeats its pattern's calls, which are found in the pattern.
  Finder->addMatcher(declRefExpr(to(functionDecl()),
                                 unless(isInTemplateInstantiation()))
                         .bind("ref"),
                     this);
  Finder->addMatcher(memberExpr(member(functionDecl()),
                                unless(isInTemplateInstantiation()))
                         .bind("ref"),
                     this);
  Finder->addMatcher(unresolvedLookupExpr().bind("unresolved"), this);
  Finder->addMatcher(unresolvedMemberExpr().bind("unresolved"), this);
}

void ParamToBorrowCheck::check(const MatchFinder::MatchResult &Result) {
  Context = Result.Context;
  if (const auto *FD = Result.Nodes.getNodeAs<FunctionDecl>("fn"))
    Definitions.insert(FD);
  if (const auto *Ref = Result.Nodes.getNodeAs<Expr>("ref")) {
    const ValueDecl *D = nullptr;
    if (const auto *DRE = dyn_cast<DeclRefExpr>(Ref))
      D = DRE->getDecl();
    else if (const auto *ME = dyn_cast<MemberExpr>(Ref))
      D = ME->getMemberDecl();
    if (const auto *FD = dyn_cast_or_null<FunctionDecl>(D))
      References[FD->getCanonicalDecl()].push_back(Ref);
  }
  if (const auto *Unresolved = Result.Nodes.getNodeAs<OverloadExpr>("unresolved"))
    UnresolvedNames.insert(Unresolved->getName());
}

void ParamToBorrowCheck::onEndOfTranslationUnit() {
  for (const FunctionDecl *FD : Definitions)
    checkFunction(FD);
  Definitions.clear();
  References.clear();
  UnresolvedNames.clear();
}

/// The nearest parent of \p E that isn't an implicit cast or a 'mut' marker
/// ('mut p->f()' marks 'p'), and in \p Child that parent's operand that holds
/// \p E. A variable's initializer has the variable as its parent.
static DynTypedNode parentOf(const Expr *E, ASTContext &Ctx,
                             const Expr *&Child) {
  Child = E;
  while (true) {
    DynTypedNodeList Parents = Ctx.getParents(*Child);
    if (Parents.size() != 1)
      return {};
    if (const auto *Cast = Parents[0].get<ImplicitCastExpr>()) {
      Child = Cast;
      continue;
    }
    if (const auto *Mut = Parents[0].get<ParenExpr>();
        Mut && Mut->isSafeCxxMut()) {
      Child = Mut;
      continue;
    }
    return Parents[0];
  }
}

/// Whether \p E is part of an expression with errors. Sema recovers from an
/// error such as a non-const member call without 'mut' with a RecoveryExpr
/// that hides the call, so ExprMutationAnalyzer would miss the write.
static bool inExprWithErrors(const Expr *E, ASTContext &Ctx) {
  const Expr *Cur = E;
  while (true) {
    if (Cur->containsErrors())
      return true;
    DynTypedNodeList Parents = Ctx.getParents(*Cur);
    if (Parents.size() != 1)
      return false;
    const auto *Parent = Parents[0].get<Expr>();
    if (!Parent)
      return false;
    Cur = Parent;
  }
}

/// The call that \p Ref, a reference to a function, is the callee of; null
/// if the function is named for another reason (its address is taken).
static const CallExpr *callOf(const Expr *Ref, ASTContext &Ctx) {
  const Expr *Cur = Ref;
  while (true) {
    DynTypedNodeList Parents = Ctx.getParents(*Cur);
    if (Parents.size() != 1)
      return nullptr;
    if (const auto *E = Parents[0].get<Expr>();
        E && (isa<ImplicitCastExpr>(E) || isa<ParenExpr>(E))) {
      Cur = E;
      continue;
    }
    const auto *Call = Parents[0].get<CallExpr>();
    if (!Call || isa<CXXOperatorCallExpr>(Call) ||
        Call->getCallee()->IgnoreParenImpCasts() != Ref)
      return nullptr;
    return Call;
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

/// Whether the declarator spells the pointee with declarator chunks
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

/// Fixes changing parameter \p Index of every declaration of \p FD from a
/// reference or pointer to a borrow: its '&' or '*' becomes '^', and
/// \p AddConst puts 'const' before the pointee. False if a declaration
/// can't be rewritten.
static bool addDeclarationFixes(const FunctionDecl *FD, unsigned Index,
                                bool AddConst,
                                SmallVectorImpl<FixItHint> &Fixes) {
  for (const FunctionDecl *Redecl : FD->redecls()) {
    const TypeSourceInfo *TSI = Redecl->getParamDecl(Index)->getTypeSourceInfo();
    if (!TSI)
      return false;
    TypeLoc TL = TSI->getTypeLoc();
    SourceLocation Sigil;
    TypeLoc PointeeLoc;
    if (auto Ref = TL.getAsAdjusted<LValueReferenceTypeLoc>(); !Ref.isNull()) {
      Sigil = Ref.getAmpLoc();
      PointeeLoc = Ref.getPointeeLoc();
    } else if (auto Ptr = TL.getAsAdjusted<PointerTypeLoc>(); !Ptr.isNull()) {
      Sigil = Ptr.getStarLoc();
      PointeeLoc = Ptr.getPointeeLoc();
    } else {
      return false;
    }
    if (Sigil.isInvalid() || Sigil.isMacroID() ||
        PointeeLoc.getBeginLoc().isMacroID())
      return false;
    Fixes.push_back(FixItHint::CreateReplacement(
        CharSourceRange::getTokenRange(Sigil, Sigil), "^"));
    if (AddConst) {
      if (hasDeclaratorPointee(PointeeLoc))
        return false;
      Fixes.push_back(
          FixItHint::CreateInsertion(PointeeLoc.getBeginLoc(), "const "));
    }
  }
  return true;
}

void ParamToBorrowCheck::checkFunction(const FunctionDecl *FD) {
  if (!Context)
    return;
  ASTContext &Ctx = *Context;
  const SourceManager &SM = Ctx.getSourceManager();
  const LangOptions &LO = getLangOpts();
  const Stmt *Body = FD->getBody();
  if (!PP || !Body || FD->isOverloadedOperator())
    return;
  const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
  if (Ctor && Ctor->isCopyOrMoveConstructor())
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

  // Call sites can be rewritten only if they are all here: the function has
  // internal linkage (or the option says the other call sites will be fixed
  // where they are), every reference to it is a call, and no dependent call
  // could resolve to it.
  SmallVector<const CallExpr *, 4> Calls;
  bool CallersKnown = (!FD->isExternallyVisible() || RewriteExternalFunctions) &&
                      !UnresolvedNames.contains(FD->getDeclName());
  if (CallersKnown) {
    auto It = References.find(FD->getCanonicalDecl());
    if (It != References.end())
      for (const Expr *Ref : It->second) {
        const CallExpr *Call = callOf(Ref, Ctx);
        if (!Call || Call->getBeginLoc().isMacroID()) {
          CallersKnown = false;
          break;
        }
        Calls.push_back(Call);
      }
  }
  auto ArgumentAt = [](const CallExpr *Call, unsigned Index) -> const Expr * {
    return Index < Call->getNumArgs() ? Call->getArg(Index) : nullptr;
  };

  std::optional<ExprMutationAnalyzer> Analyzer;
  auto Mutation = [&]() -> ExprMutationAnalyzer & {
    if (!Analyzer)
      Analyzer.emplace(*Body, Ctx);
    return *Analyzer;
  };

  for (unsigned Index = 0; Index != FD->getNumParams(); ++Index) {
    const ParmVarDecl *Param = FD->getParamDecl(Index);
    QualType Type = Param->getType();
    bool IsPointer = Type->isPointerType();
    if ((!IsPointer && !Type->isLValueReferenceType()) ||
        Param->hasDefaultArg())
      continue;
    QualType Pointee = Type->getPointeeType();
    if (Pointee->isDependentType() || Pointee->isFunctionType() ||
        Pointee->isArrayType() || Pointee->isBorrowType() ||
        Pointee->isVoidType())
      continue;
    // A pointer to characters is usually a string, not one object.
    if (IsPointer && Pointee->isAnyCharacterType())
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
    if (BindsMember)
      continue;

    // Whether the function writes through the parameter. Writes in member
    // initializers aren't analyzed, so a use there counts as one.
    bool Mutated = false;
    if (!IsConst) {
      const auto *D = static_cast<const Decl *>(Param);
      Mutated = UsedInInitializer || (IsPointer ? Mutation().isPointeeMutated(D)
                                                : Mutation().isMutated(D));
    }

    // Uses that would alias the borrow where the borrow checker can't follow
    // it keep the reference or pointer: its address, a returned reference, a
    // reference bound to it, a lambda capture. A pointer is converted only if
    // every use dereferences it. A use in an expression with errors can't be
    // analyzed; the parameter is left for a later run, after the compiler's
    // fix-its have removed the errors.
    bool Keep = false;
    SmallVector<FixItHint, 8> Fixes;
    for (const DeclRefExpr *Use : Uses) {
      if (Use->getBeginLoc().isMacroID() ||
          Use->refersToEnclosingVariableOrCapture() ||
          inExprWithErrors(Use, Ctx)) {
        Keep = true;
        break;
      }
      const Expr *Child = nullptr;
      DynTypedNode ParentNode = parentOf(Use, Ctx, Child);
      const auto *Parent = ParentNode.get<Stmt>();
      if (IsPointer) {
        const auto *UO = dyn_cast_or_null<UnaryOperator>(Parent);
        const auto *ME = dyn_cast_or_null<MemberExpr>(Parent);
        if (!(UO && UO->getOpcode() == UO_Deref) &&
            !(ME && ME->isArrow() && ME->getBase() == Child)) {
          Keep = true;
          break;
        }
        continue;
      }
      if (const auto *VD = ParentNode.get<VarDecl>();
          VD && VD->getType()->isReferenceType()) {
        Keep = true;
        break;
      }
      if (const auto *UO = dyn_cast_or_null<UnaryOperator>(Parent);
          UO && UO->getOpcode() == UO_AddrOf) {
        Keep = true;
        break;
      }
      if (isa_and_nonnull<ReturnStmt>(Parent) &&
          FD->getReturnType()->isReferenceType()) {
        Keep = true;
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
      // The parameter's name is replaced rather than prefixed: a compiler
      // fix-it applied in the same clang-tidy run may insert 'cpy ' or
      // 'mut ' at the same offset, and an insertion next to a replacement
      // goes before it ('cpy *p'), while two insertions at one offset are
      // applied in an order that can put the keyword inside ('*cpy p').
      CharSourceRange Name =
          CharSourceRange::getTokenRange(Use->getSourceRange());
      StringRef Spelling = Lexer::getSourceText(Name, SM, LO);
      if (Spelling.empty()) {
        Keep = true;
        break;
      }
      bool Arrow = Next && Next->is(tok::arrow);
      if (Arrow || isPostfixOperand(Parent, Child))
        Fixes.push_back(
            FixItHint::CreateReplacement(Name, ("(*" + Spelling + ")").str()));
      else
        Fixes.push_back(
            FixItHint::CreateReplacement(Name, ("*" + Spelling).str()));
    }
    if (Keep)
      continue;

    const PrintingPolicy &Policy = Ctx.getPrintingPolicy();
    std::string Shared =
        (IsConst ? Pointee : Pointee.withConst()).getAsString(Policy) + "^";
    std::string Spelled =
        Mutated ? Pointee.getAsString(Policy) + "^" : Shared;
    // A reference becomes a shared borrow without touching its callers.
    bool RewritesCalls = IsPointer || Mutated;
    // That holds only for an argument that is an lvalue of the pointee type.
    // A const reference also binds a temporary, such as a string made from a
    // literal, and a base subobject; a borrow binds neither.
    if (!RewritesCalls && CallersKnown &&
        llvm::any_of(Calls, [&](const CallExpr *Call) {
          const Expr *Arg = ArgumentAt(Call, Index);
          if (!Arg)
            return true;
          Arg = Arg->IgnoreParens();
          while (const auto *Cast = dyn_cast<ImplicitCastExpr>(Arg)) {
            if (Cast->getCastKind() != CK_NoOp)
              return true;
            Arg = Cast->getSubExpr()->IgnoreParens();
          }
          return !Arg->isGLValue() || isa<MaterializeTemporaryExpr>(Arg) ||
                 !ASTContext::hasSameUnqualifiedType(Arg->getType(), Pointee);
        }))
      continue;

    // Each call site: '&x' becomes 'x' (shared) or '^x' (mutable) for a
    // pointer; a reference argument 'x' becomes '^x' for a mutable borrow.
    bool CallsRewritable = CallersKnown;
    if (RewritesCalls && CallsRewritable)
      for (const CallExpr *Call : Calls) {
        const Expr *Arg = ArgumentAt(Call, Index);
        if (!Arg || !SafetyOn(Arg->getBeginLoc())) {
          CallsRewritable = false;
          break;
        }
        const Expr *Stripped = Arg->IgnoreParenImpCasts();
        if (IsPointer) {
          const auto *AddrOf = dyn_cast<UnaryOperator>(Stripped);
          // The argument's pointee is the parameter's: a borrow doesn't
          // convert a derived class to a base.
          if (!AddrOf || AddrOf->getOpcode() != UO_AddrOf ||
              !ASTContext::hasSameUnqualifiedType(
                  AddrOf->getSubExpr()->getType(), Pointee)) {
            CallsRewritable = false;
            break;
          }
          CharSourceRange Op = CharSourceRange::getTokenRange(
              AddrOf->getOperatorLoc(), AddrOf->getOperatorLoc());
          Fixes.push_back(Mutated ? FixItHint::CreateReplacement(Op, "^")
                                  : FixItHint::CreateRemoval(Op));
          continue;
        }
        // An argument that is itself a reference parameter may be rewritten
        // to '*p' by this check; the two insertions would race.
        if (const auto *DRE = dyn_cast<DeclRefExpr>(Stripped);
            DRE && isa<ParmVarDecl>(DRE->getDecl()) &&
            DRE->getDecl()->getType()->isReferenceType()) {
          CallsRewritable = false;
          break;
        }
        // In safe code the argument already says it binds a mutable
        // reference, with 'mut x' or '&x'; the marker becomes '^'.
        SourceLocation Begin = Arg->getBeginLoc();
        StringRef Marker = Lexer::getSourceText(
            CharSourceRange::getTokenRange(Begin, Begin), SM, LO);
        if (Marker == "&") {
          Fixes.push_back(FixItHint::CreateReplacement(
              CharSourceRange::getTokenRange(Begin, Begin), "^"));
        } else if (Marker == "mut") {
          std::optional<Token> Next = Lexer::findNextToken(Begin, SM, LO);
          if (!Next) {
            CallsRewritable = false;
            break;
          }
          Fixes.push_back(FixItHint::CreateReplacement(
              CharSourceRange::getCharRange(Begin, Next->getLocation()), "^"));
        } else if (isa<DeclRefExpr, MemberExpr, ArraySubscriptExpr, ParenExpr,
                       CallExpr, UnaryOperator>(Arg->IgnoreImpCasts())) {
          Fixes.push_back(FixItHint::CreateInsertion(Arg->getBeginLoc(), "^"));
        } else {
          SourceLocation End =
              Lexer::getLocForEndOfToken(Arg->getEndLoc(), 0, SM, LO);
          if (End.isInvalid()) {
            CallsRewritable = false;
            break;
          }
          Fixes.push_back(FixItHint::CreateInsertion(Arg->getBeginLoc(), "^("));
          Fixes.push_back(FixItHint::CreateInsertion(End, ")"));
        }
      }

    if (RewritesCalls && !CallsRewritable) {
      if (IsPointer)
        diag(Param->getLocation(),
             "parameter %0 is only dereferenced; as a borrow it is '%1', and "
             "each call site passes %select{'x'|'^x'}2 instead of '&x'")
            << Param << Spelled << Mutated;
      else
        diag(Param->getLocation(),
             "parameter %0 is written through; as a borrow it is '%1', and "
             "each call site borrows its argument with '^'")
            << Param << Spelled;
      continue;
    }

    if (!addDeclarationFixes(FD, Index, !Mutated && !IsConst, Fixes))
      continue;
    diag(Param->getLocation(), "parameter %0 can be the borrow '%1'")
        << Param << Spelled << Fixes;
  }
}

} // namespace clang::tidy::safecxx
