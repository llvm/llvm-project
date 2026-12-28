//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UnnecessaryValueParamCheck.h"
#include "../utils/DeclRefExprUtils.h"
#include "../utils/FixItHintUtils.h"
#include "../utils/Matchers.h"
#include "../utils/OptionsUtils.h"
#include "../utils/TypeTraits.h"
#include "clang/AST/DeclCXX.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"
#include <optional>

using namespace clang::ast_matchers;

namespace clang::tidy::performance {

static std::string paramNameOrIndex(StringRef Name, size_t Index) {
  return (Name.empty() ? llvm::Twine('#') + llvm::Twine(Index + 1)
                       : llvm::Twine('\'') + Name + llvm::Twine('\''))
      .str();
}

static bool hasLoopStmtAncestor(const DeclRefExpr &DeclRef, const Decl &Decl,
                                ASTContext &Context) {
  const auto Matches = match(
      traverse(TK_AsIs,
               decl(forEachDescendant(declRefExpr(
                   equalsNode(&DeclRef),
                   unless(hasAncestor(stmt(anyOf(forStmt(), cxxForRangeStmt(),
                                                 whileStmt(), doStmt())))))))),
      Decl, Context);
  return Matches.empty();
}

template <typename Range, typename Predicate>
static bool hasUsableMove(Range Methods, Predicate IsMove) {
  const CXXMethodDecl *Unqualified = nullptr;
  const CXXMethodDecl *Qualified = nullptr;
  for (const auto *Method : Methods) {
    if (!IsMove(Method) || Method->isIneligibleOrNotSelected())
      continue;
    // Defaulted moves defined as deleted do not participate in overload
    // resolution. Explicitly deleted moves do.
    if (Method->isDefaulted() && Method->isDeleted())
      continue;

    // Prefer T&& to const T&& for a non-const rvalue. If there are several
    // candidates in the same group, conservatively respect explicit deletion.
    const QualType Param = Method->getNonObjectParameter(0)->getType();
    auto &Candidate =
        Param->getPointeeType().hasQualifiers() ? Qualified : Unqualified;
    if (!Candidate || Method->isDeleted())
      Candidate = Method;
  }
  const auto *Move = Unqualified ? Unqualified : Qualified;
  return Move && !Move->isDeleted() && !Move->isTrivial();
}

static bool canMove(const DeclRefExpr &Ref, const FunctionDecl &Function,
                    ASTContext &Context) {
  const auto *Copy =
      utils::decl_ref_expr::getCopyOperation(Ref, Function, Context);
  if (!Copy)
    return false;

  // A derived-to-base copy uses the base class's special members.
  const auto *Record = Copy->getParent();
  const QualType Type = Context.getCanonicalTagType(Record);

  // A non-trivial move can be deleted, and a simple implicit move may not
  // have been declared yet.
  if (isa<CXXConstructorDecl>(Copy)) {
    if (!utils::type_traits::hasNonTrivialMoveConstructor(Type))
      return false;
    return Record->hasSimpleMoveConstructor() ||
           hasUsableMove(Record->ctors(), [](const auto *Ctor) {
             return Ctor->isMoveConstructor();
           });
  }
  if (!utils::type_traits::hasNonTrivialMoveAssignment(Type))
    return false;
  return Record->hasSimpleMoveAssignment() ||
         hasUsableMove(Record->methods(), [](const auto *Method) {
           return Method->isMoveAssignmentOperator();
         });
}

UnnecessaryValueParamCheck::UnnecessaryValueParamCheck(
    StringRef Name, ClangTidyContext *Context)
    : ClangTidyCheck(Name, Context),
      Inserter(Options.getLocalOrGlobal("IncludeStyle",
                                        utils::IncludeSorter::IS_LLVM),
               areDiagsSelfContained()),
      AllowedTypes(
          utils::options::parseStringList(Options.get("AllowedTypes", ""))),
      IgnoreCoroutines(Options.get("IgnoreCoroutines", true)) {}

void UnnecessaryValueParamCheck::registerMatchers(MatchFinder *Finder) {
  const auto ExpensiveValueParamDecl = parmVarDecl(
      hasType(qualType(hasCanonicalType(matchers::isExpensiveToCopy()),
                       unless(anyOf(hasCanonicalType(referenceType()),
                                    hasDeclaration(namedDecl(
                                        matchers::matchesAnyListedRegexName(
                                            AllowedTypes))))))),
      decl().bind("param"));
  Finder->addMatcher(
      traverse(TK_AsIs,
               functionDecl(
                   hasBody(IgnoreCoroutines ? stmt(unless(coroutineBodyStmt()))
                                            : stmt()),
                   isDefinition(), unless(isImplicit()),
                   unless(cxxMethodDecl(anyOf(isOverride(), isFinal()))),
                   has(typeLoc(forEach(ExpensiveValueParamDecl))),
                   decl().bind("functionDecl"))),
      this);
}

void UnnecessaryValueParamCheck::check(const MatchFinder::MatchResult &Result) {
  const auto *Param = Result.Nodes.getNodeAs<ParmVarDecl>("param");
  const auto *Function = Result.Nodes.getNodeAs<FunctionDecl>("functionDecl");

  const TraversalKindScope RAII(*Result.Context, TK_AsIs);

  FunctionParmMutationAnalyzer *Analyzer =
      FunctionParmMutationAnalyzer::getFunctionParmMutationAnalyzer(
          *Function, *Result.Context, MutationAnalyzerCache);
  if (Analyzer->isMutated(Param))
    return;

  const bool IsConstQualified =
      Param->getType().getCanonicalType().isConstQualified();

  // Prefer moving a non-const parameter if its only use is a copy that
  // can be replaced with a non-trivial move.
  if (!IsConstQualified) {
    const auto AllDeclRefExprs = utils::decl_ref_expr::allDeclRefExprs(
        *Param, *Function, *Result.Context);
    if (AllDeclRefExprs.size() == 1) {
      const auto &DeclRefExpr = **AllDeclRefExprs.begin();
      if (!hasLoopStmtAncestor(DeclRefExpr, *Function, *Result.Context) &&
          canMove(DeclRefExpr, *Function, *Result.Context)) {
        handleMoveFix(*Param, DeclRefExpr, *Result.Context);
        return;
      }
    }
  }

  handleConstRefFix(*Function, *Param, *Result.Context);
}

void UnnecessaryValueParamCheck::registerPPCallbacks(
    const SourceManager &SM, Preprocessor *PP, Preprocessor *ModuleExpanderPP) {
  Inserter.registerPreprocessor(PP);
}

void UnnecessaryValueParamCheck::storeOptions(
    ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "IncludeStyle", Inserter.getStyle());
  Options.store(Opts, "AllowedTypes",
                utils::options::serializeStringList(AllowedTypes));
  Options.store(Opts, "IgnoreCoroutines", IgnoreCoroutines);
}

void UnnecessaryValueParamCheck::onEndOfTranslationUnit() {
  MutationAnalyzerCache.clear();
}

void UnnecessaryValueParamCheck::handleConstRefFix(const FunctionDecl &Function,
                                                   const ParmVarDecl &Param,
                                                   ASTContext &Context) {
  const size_t Index =
      llvm::find(Function.parameters(), &Param) - Function.parameters().begin();
  const bool IsConstQualified =
      Param.getType().getCanonicalType().isConstQualified();

  const auto Diag =
      diag(Param.getLocation(),
           "the %select{|const qualified }0parameter %1 of type %2 is copied "
           "for each "
           "invocation%select{ but only used as a const reference|}0; consider "
           "making it a %select{const |}0reference")
      << IsConstQualified << paramNameOrIndex(Param.getName(), Index)
      << Param.getType();
  // Do not propose fixes when:
  // 1. the ParmVarDecl is in a macro, since we cannot place them correctly
  // 2. the function is virtual as it might break overrides
  // 3. the function is an explicit template/ specialization.
  const auto *Method = dyn_cast<CXXMethodDecl>(&Function);
  if (Param.getBeginLoc().isMacroID() || (Method && Method->isVirtual()) ||
      Function.getTemplateSpecializationKind() == TSK_ExplicitSpecialization)
    return;
  for (const auto *FunctionDecl = &Function; FunctionDecl != nullptr;
       FunctionDecl = FunctionDecl->getPreviousDecl()) {
    const auto &CurrentParam = *FunctionDecl->getParamDecl(Index);
    Diag << utils::fixit::changeVarDeclToReference(CurrentParam, Context);
    // The parameter of each declaration needs to be checked individually as to
    // whether it is const or not as constness can differ between definition and
    // declaration.
    if (!CurrentParam.getType().getCanonicalType().isConstQualified()) {
      if (std::optional<FixItHint> Fix = utils::fixit::addQualifierToVarDecl(
              CurrentParam, Context, Qualifiers::Const))
        Diag << *Fix;
    }
  }
}

void UnnecessaryValueParamCheck::handleMoveFix(const ParmVarDecl &Param,
                                               const DeclRefExpr &CopyArgument,
                                               ASTContext &Context) {
  const auto Diag =
      diag(CopyArgument.getBeginLoc(),
           "parameter %0 of type %1 is passed by value and only copied once; "
           "consider moving it to avoid unnecessary copies")
      << &Param << Param.getType();
  // Do not propose fixes in macros since we cannot place them correctly.
  if (CopyArgument.getBeginLoc().isMacroID())
    return;
  const auto &SM = Context.getSourceManager();
  const auto EndLoc = Lexer::getLocForEndOfToken(CopyArgument.getLocation(), 0,
                                                 SM, Context.getLangOpts());
  Diag << FixItHint::CreateInsertion(CopyArgument.getBeginLoc(), "std::move(")
       << FixItHint::CreateInsertion(EndLoc, ")")
       << Inserter.createIncludeInsertion(
              SM.getFileID(CopyArgument.getBeginLoc()), "<utility>");
}

} // namespace clang::tidy::performance
