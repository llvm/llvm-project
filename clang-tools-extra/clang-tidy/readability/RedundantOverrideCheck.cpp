//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RedundantOverrideCheck.h"
#include "../utils/LexerUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Lex/HeaderSearch.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/PPConditionalDirectiveRecord.h"
#include "clang/Lex/Preprocessor.h"
#include "llvm/ADT/STLExtras.h"
#include <memory>

using namespace clang::ast_matchers;

namespace clang::tidy::readability {

static bool isForwardingType(QualType Type) {
  return Type->isVoidType() || Type->isReferenceType() ||
         (Type->isScalarType() && !Type.isVolatileQualified());
}

static bool hasAdditionalInterface(const CXXMethodDecl *Method) {
  for (const FunctionDecl *Redecl : Method->redecls()) {
    if (Redecl->getBeginLoc().isMacroID() || Redecl->getEndLoc().isMacroID())
      return true;
    if (llvm::any_of(Redecl->attrs(),
                     [](const Attr *A) { return !isa<OverrideAttr>(A); }))
      return true;
    if (llvm::any_of(Redecl->parameters(), [](const ParmVarDecl *P) {
          return P->hasDefaultArg() || P->hasAttrs() ||
                 !isForwardingType(P->getType());
        }))
      return true;
  }
  return false;
}

static bool hasOtherOverloads(const CXXRecordDecl *Record,
                              const CXXMethodDecl *Method) {
  return llvm::any_of(
      Record->lookup(Method->getDeclName()),
      [Method](const NamedDecl *D) { return !declaresSameEntity(D, Method); });
}

static bool isForwardingCall(const CXXMethodDecl *Method,
                             const CXXMethodDecl *Base) {
  const auto *Body = dyn_cast<CompoundStmt>(Method->getBody());
  if (!Body || Body->size() != 1)
    return false;
  const Stmt *Statement = Body->body_front();
  const Expr *Expression = nullptr;
  if (const auto *Return = dyn_cast<ReturnStmt>(Statement))
    Expression = Return->getRetValue();
  else if (Method->getReturnType()->isVoidType())
    Expression = dyn_cast<Expr>(Statement);
  if (!Expression)
    return false;

  const auto *Call =
      dyn_cast<CXXMemberCallExpr>(Expression->IgnoreParenImpCasts());
  if (!Call || Call->getExprLoc().isMacroID() ||
      !declaresSameEntity(Call->getMethodDecl(), Base) ||
      Call->getNumArgs() != Method->getNumParams())
    return false;
  const auto *Member =
      dyn_cast<MemberExpr>(Call->getCallee()->IgnoreParenImpCasts());
  if (!Member || !Member->hasQualifier() ||
      !isa<CXXThisExpr>(
          Call->getImplicitObjectArgument()->IgnoreParenImpCasts()))
    return false;
  for (unsigned I = 0; I != Call->getNumArgs(); ++I) {
    const auto *Argument =
        dyn_cast<DeclRefExpr>(Call->getArg(I)->IgnoreParenImpCasts());
    if (!Argument || Argument->getLocation().isMacroID() ||
        Argument->getDecl() != Method->getParamDecl(I))
      return false;
  }
  return true;
}

static bool isRedundantOverride(const CXXMethodDecl *Method) {
  const CXXRecordDecl *Record = Method->getParent();
  if (Method->size_overridden_methods() != 1 || Method->isPureVirtual() ||
      !Method->getDeclName().isIdentifier() || Record->isDependentContext() ||
      isa<ClassTemplateSpecializationDecl>(Record) ||
      Method->getTemplatedKind() != FunctionDecl::TK_NonTemplate ||
      Record->getNumBases() != 1 || Record->hasAttrs() ||
      hasAdditionalInterface(Method))
    return false;

  const CXXMethodDecl *Base = *Method->begin_overridden_methods();
  const CXXBaseSpecifier &Inheritance = *Record->bases_begin();
  const CXXRecordDecl *BaseRecord = Inheritance.getType()->getAsCXXRecordDecl();
  if (!BaseRecord || Inheritance.isVirtual() || Base->isPureVirtual() ||
      Base->getAccess() != AS_public ||
      isa<ClassTemplateSpecializationDecl>(BaseRecord) ||
      BaseRecord->hasAttrs() ||
      !declaresSameEntity(BaseRecord, Base->getParent()) ||
      hasAdditionalInterface(Base) || hasOtherOverloads(Record, Method) ||
      hasOtherOverloads(BaseRecord, Base))
    return false;

  if (Inheritance.getAccessSpecifier() != AS_public ||
      Method->getAccess() != AS_public ||
      !ASTContext::hasSameType(Method->getType(), Base->getType()) ||
      !isForwardingType(Method->getReturnType()) ||
      Method->isConstexpr() != Base->isConstexpr() ||
      Method->isConsteval() != Base->isConsteval())
    return false;

  const auto *MethodType = Method->getType()->castAs<FunctionProtoType>();
  const auto *BaseType = Base->getType()->castAs<FunctionProtoType>();
  if (MethodType->isVariadic() || MethodType->hasDynamicExceptionSpec() ||
      MethodType->getExceptionSpecType() != BaseType->getExceptionSpecType() ||
      isUnresolvedExceptionSpec(MethodType->getExceptionSpecType()) ||
      MethodType->canThrow() == CT_Dependent ||
      MethodType->canThrow() != BaseType->canThrow())
    return false;

  return isForwardingCall(Method, Base);
}

static bool isConditionallyCompiled(
    SourceLocation Loc, const Preprocessor &PP,
    const PPConditionalDirectiveRecord &ConditionalDirectives) {
  const SourceLocation Region =
      ConditionalDirectives.findConditionalDirectiveRegionLoc(Loc);
  if (Region.isInvalid())
    return false;

  const auto File = PP.getSourceManager().getFileEntryRefForID(
      PP.getSourceManager().getFileID(Loc));
  if (!File)
    return true;
  const IdentifierInfo *Guard =
      PP.getHeaderSearchInfo().getFileInfo(*File).getControllingMacro(
          PP.getExternalSource());
  const MacroInfo *GuardInfo = Guard ? PP.getMacroInfo(Guard) : nullptr;
  // An ordinary header guard does not select between alternative declarations.
  return !GuardInfo ||
         Region != ConditionalDirectives.findConditionalDirectiveRegionLoc(
                       GuardInfo->getDefinitionLoc());
}

static bool
getRemovalRanges(const CXXMethodDecl *Method, const Preprocessor &PP,
                 const PPConditionalDirectiveRecord &ConditionalDirectives,
                 SmallVectorImpl<CharSourceRange> &Ranges) {
  const SourceManager &SM = PP.getSourceManager();
  const LangOptions &LangOpts = PP.getLangOpts();
  for (const FunctionDecl *Redecl : Method->redecls()) {
    const SourceRange Range = Redecl->getSourceRange();
    if (Range.isInvalid() || Range.getBegin().isMacroID() ||
        Range.getEnd().isMacroID() || SM.isInSystemHeader(Range.getBegin()) ||
        isConditionallyCompiled(Range.getBegin(), PP, ConditionalDirectives))
      return false;

    // The helper lexes the next token, so stop before the final token's start.
    if (utils::lexer::rangeContainsExpansionsOrDirectives(
            SourceRange(Range.getBegin(), Range.getEnd().getLocWithOffset(-1)),
            SM, LangOpts))
      return false;

    CharSourceRange FileRange = Lexer::makeFileCharRange(
        CharSourceRange::getTokenRange(Range), SM, LangOpts);
    if (FileRange.isInvalid())
      return false;
    if (!Redecl->doesThisDeclarationHaveABody()) {
      // A shared declaration such as "void f(), g();" cannot be removed whole.
      for (const Decl *Other : Redecl->getLexicalDeclContext()->decls())
        if (!declaresSameEntity(Other, Redecl) &&
            Other->getBeginLoc() == Range.getBegin())
          return false;

      const SourceLocation AfterSemicolon = Lexer::findLocationAfterToken(
          Range.getEnd(), tok::semi, SM, LangOpts,
          /*SkipTrailingWhitespaceAndNewLine=*/false);
      if (AfterSemicolon.isInvalid())
        return false;
      FileRange.setEnd(AfterSemicolon);
    }
    Ranges.push_back(FileRange);
  }
  return true;
}

bool RedundantOverrideCheck::isLanguageVersionSupported(
    const LangOptions &LangOpts) const {
  return LangOpts.CPlusPlus;
}

std::optional<TraversalKind>
RedundantOverrideCheck::getCheckTraversalKind() const {
  return TK_IgnoreUnlessSpelledInSource;
}

void RedundantOverrideCheck::registerPPCallbacks(
    const SourceManager &SM, Preprocessor *PP, Preprocessor *ModuleExpanderPP) {
  this->PP = PP;
  auto Record =
      std::make_unique<PPConditionalDirectiveRecord>(PP->getSourceManager());
  ConditionalDirectives = Record.get();
  PP->addPPCallbacks(std::move(Record));
}

void RedundantOverrideCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(cxxMethodDecl(isDefinition(), isOverride(),
                                   unless(cxxDestructorDecl()),
                                   hasBody(compoundStmt(statementCountIs(1))))
                         .bind("method"),
                     this);
  Finder->addMatcher(
      traverse(TK_AsIs,
               declRefExpr(
                   to(cxxMethodDecl(isOverride()).bind("referenced-method")))),
      this);
}

void RedundantOverrideCheck::check(const MatchFinder::MatchResult &Result) {
  if (const auto *Reference =
          Result.Nodes.getNodeAs<CXXMethodDecl>("referenced-method")) {
    // A pointer-to-member or its type can depend on the derived declaration.
    ReferencedMethods.insert(Reference->getCanonicalDecl());
    return;
  }
  const auto *Method = Result.Nodes.getNodeAs<CXXMethodDecl>("method");
  if (isRedundantOverride(Method))
    Candidates.push_back(Method);
}

void RedundantOverrideCheck::onEndOfTranslationUnit() {
  for (const CXXMethodDecl *Method : Candidates) {
    if (ReferencedMethods.contains(Method->getCanonicalDecl()) ||
        Method->getLocation().isMacroID())
      continue;
    SmallVector<CharSourceRange, 2> Ranges;
    if (!getRemovalRanges(Method, *PP, *ConditionalDirectives, Ranges))
      continue;
    const auto Diag = diag(Method->getLocation(), "redundant override of %0")
                      << *Method->begin_overridden_methods();
    for (const CharSourceRange Range : Ranges)
      Diag << FixItHint::CreateRemoval(Range);
  }
  Candidates.clear();
  ReferencedMethods.clear();
}

} // namespace clang::tidy::readability
