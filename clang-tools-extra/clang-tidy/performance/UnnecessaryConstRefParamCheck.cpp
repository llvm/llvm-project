//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UnnecessaryConstRefParamCheck.h"
#include "../utils/LexerUtils.h"
#include "../utils/Matchers.h"
#include "../utils/OptionsUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Lex/Preprocessor.h"
#include <optional>

using namespace clang::ast_matchers;

namespace clang::tidy::performance {

namespace {

AST_MATCHER(LambdaCapture, isCapturedByReference) {
  return Node.getCaptureKind() == LCK_ByRef;
}

// Records which files each file includes. An include that is skipped because
// of an include guard is recorded too.
class IncludeRecorder : public PPCallbacks {
public:
  IncludeRecorder(const SourceManager &SM,
                  UnnecessaryConstRefParamCheck::IncludeGraph &Includes)
      : SM(SM), Includes(Includes) {}

  void InclusionDirective(SourceLocation HashLoc, const Token &IncludeTok,
                          StringRef FileName, bool IsAngled,
                          CharSourceRange FilenameRange,
                          OptionalFileEntryRef File, StringRef SearchPath,
                          StringRef RelativePath, const Module *SuggestedModule,
                          bool ModuleImported,
                          SrcMgr::CharacteristicKind FileType) override {
    if (!File)
      return;
    if (const FileEntry *Includer =
            SM.getFileEntryForID(SM.getFileID(SM.getExpansionLoc(HashLoc))))
      Includes[Includer].push_back(&File->getFileEntry());
  }

private:
  const SourceManager &SM;
  UnnecessaryConstRefParamCheck::IncludeGraph &Includes;
};

} // namespace

static bool isHorizontalSpace(char C) { return C == ' ' || C == '\t'; }

// Returns true if passing Param by value could leave a pointer or reference
// to it dangling: with a reference parameter these refer to the caller's
// object, with a value parameter they refer to a local.
static bool mayEscape(const ParmVarDecl &Param, const FunctionDecl &Function,
                      ASTContext &Context) {
  const auto Ref =
      ignoringParenImpCasts(declRefExpr(to(varDecl(equalsNode(&Param)))));
  const auto EscapingStmt = stmt(
      anyOf(unaryOperator(hasOperatorName("&"), hasUnaryOperand(Ref)),
            returnStmt(Function.getReturnType()->isReferenceType()
                           ? returnStmt(hasReturnValue(Ref))
                           : returnStmt(unless(anything()))),
            lambdaExpr(hasAnyCapture(lambdaCapture(
                isCapturedByReference(), capturesVar(equalsNode(&Param)))))));
  const auto EscapingDecl =
      // The implicit range variable of a range-based for loop is a reference
      // to the range, but it does not outlive the loop.
      varDecl(hasType(referenceType()), hasInitializer(Ref),
              unless(isImplicit()));
  if (!match(traverse(TK_AsIs, decl(anyOf(hasDescendant(EscapingStmt),
                                          hasDescendant(EscapingDecl)))),
             Function, Context)
           .empty())
    return true;
  return !match(traverse(
                    TK_AsIs,
                    cxxConstructorDecl(hasAnyConstructorInitializer(
                        cxxCtorInitializer(forField(hasType(referenceType())),
                                           withInitializer(Ref))))),
                Function, Context)
              .empty();
}

// Returns true if the file From includes the file To, directly or through
// other files.
static bool
includes(const FileEntry *From, const FileEntry *To,
         const UnnecessaryConstRefParamCheck::IncludeGraph &Includes) {
  llvm::SmallPtrSet<const FileEntry *, 32> Seen;
  SmallVector<const FileEntry *, 32> Worklist = {From};
  while (!Worklist.empty()) {
    const FileEntry *File = Worklist.pop_back_val();
    if (File == To)
      return true;
    if (!Seen.insert(File).second)
      continue;
    const auto It = Includes.find(File);
    if (It != Includes.end())
      Worklist.append(It->second.begin(), It->second.end());
  }
  return false;
}

// Returns true if the type of Param is defined ahead of it wherever the
// function is compiled. A reference parameter may name a type that is only
// declared; a value parameter of a function definition may not. A header must
// include the definition itself: that some other file included it first in
// this translation unit says nothing about the other users of the header.
static bool
isCompleteAtParam(const ParmVarDecl &Param, const SourceManager &SM,
                  const UnnecessaryConstRefParamCheck::IncludeGraph &Includes) {
  const QualType T = Param.getType().getNonReferenceType().getCanonicalType();
  const CXXRecordDecl *Record = T->getAsCXXRecordDecl();
  if (const auto *Spec =
          dyn_cast_or_null<ClassTemplateSpecializationDecl>(Record)) {
    if (!Spec->isExplicitSpecialization())
      Record = Spec->getSpecializedTemplate()->getTemplatedDecl();
  } else if (!Record) {
    const auto *TST = T->getAs<TemplateSpecializationType>();
    if (!TST)
      return true;
    const auto *Template = dyn_cast_or_null<ClassTemplateDecl>(
        TST->getTemplateName().getAsTemplateDecl());
    if (!Template)
      return true;
    Record = Template->getTemplatedDecl();
  }
  const CXXRecordDecl *Definition = Record->getDefinition();
  if (!Definition)
    return false;
  const SourceLocation DefinitionLoc =
      SM.getExpansionLoc(Definition->getLocation());
  const SourceLocation ParamLoc = SM.getExpansionLoc(Param.getLocation());
  if (!SM.isBeforeInTranslationUnit(DefinitionLoc, ParamLoc))
    return false;
  const FileID ParamFile = SM.getFileID(ParamLoc);
  const FileID DefinitionFile = SM.getFileID(DefinitionLoc);
  if (ParamFile == SM.getMainFileID() || ParamFile == DefinitionFile)
    return true;
  const FileEntry *From = SM.getFileEntryForID(ParamFile);
  const FileEntry *To = SM.getFileEntryForID(DefinitionFile);
  return From && To && includes(From, To, Includes);
}

// Returns true if Function is a member of an explicit or partial
// specialization of a class template. Such a class usually implements a
// trait, and the code that uses the trait may depend on the exact signature
// of its members in a way that is not visible here.
static bool
isMemberOfClassTemplateSpecialization(const FunctionDecl &Function) {
  for (const DeclContext *DC = Function.getDeclContext(); DC;
       DC = DC->getParent())
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(DC);
        Spec && (Spec->isExplicitSpecialization() ||
                 isa<ClassTemplatePartialSpecializationDecl>(Spec)))
      return true;
  return false;
}

// Returns true if the type of Param is spelled with a type alias that is a
// member of a class, such as `key_type`, and that alias is not listed itself.
// A member alias is usually part of the interface of a trait or a container:
// it may stand for a different type elsewhere, and the code that uses the
// class may depend on the exact signature of its members.
static bool isSpelledWithMemberAlias(const ParmVarDecl &Param,
                                     ArrayRef<StringRef> ValueTypes,
                                     ASTContext &Context) {
  QualType T = Param.getType().getNonReferenceType();
  while (const auto *Typedef = T->getAs<TypedefType>()) {
    const TypedefNameDecl *Alias = Typedef->getDecl();
    if (!match(namedDecl(matchers::matchesAnyListedRegexName(ValueTypes)),
               *Alias, Context)
             .empty())
      return false;
    if (Alias->getDeclContext()->isRecord())
      return true;
    T = Alias->getUnderlyingType();
  }
  return false;
}

// Appends the edits that turn the declaration `const T &Param` into `T Param`.
// Returns false if the declaration cannot be rewritten.
static bool addValueFix(const ParmVarDecl &Param, const ASTContext &Context,
                        SmallVectorImpl<FixItHint> &Fixes) {
  const SourceManager &SM = Context.getSourceManager();
  const TypeSourceInfo *TSI = Param.getTypeSourceInfo();
  if (!TSI || Param.getBeginLoc().isMacroID())
    return false;
  // The reference may be hidden in a type alias.
  const auto RefLoc = TSI->getTypeLoc().getAs<LValueReferenceTypeLoc>();
  if (!RefLoc)
    return false;
  const SourceLocation AmpLoc = RefLoc.getAmpLoc();
  if (AmpLoc.isInvalid() || AmpLoc.isMacroID())
    return false;

  bool Invalid = false;
  const StringRef Buffer = SM.getBufferData(SM.getFileID(AmpLoc), &Invalid);
  if (Invalid)
    return false;
  const unsigned AmpOffset = SM.getFileOffset(AmpLoc);
  // The offset of the first character that is still present ahead of the `&`.
  unsigned KeptEnd = AmpOffset;

  const char Next = AmpOffset + 1 < Buffer.size() ? Buffer[AmpOffset + 1] : 0;
  const bool NamedOrSpaced =
      isAsciiIdentifierContinue(Next) || isHorizontalSpace(Next);

  // When the qualifier comes from a type alias, only the `&` is removed.
  if (RefLoc.getPointeeLoc().getType().isLocalConstQualified()) {
    const std::optional<Token> ConstTok = utils::lexer::getQualifyingToken(
        tok::kw_const,
        CharSourceRange::getCharRange(Param.getBeginLoc(), AmpLoc), Context,
        SM);
    if (!ConstTok || ConstTok->getLocation().isMacroID() ||
        SM.getFileID(ConstTok->getLocation()) != SM.getFileID(AmpLoc))
      return false;
    unsigned ConstBegin = SM.getFileOffset(ConstTok->getLocation());
    unsigned ConstEnd = ConstBegin + ConstTok->getLength();
    while (ConstEnd < AmpOffset && isHorizontalSpace(Buffer[ConstEnd]))
      ++ConstEnd;
    if (ConstEnd == AmpOffset) {
      // `T const &)`: nothing follows the type, so drop the space after it.
      if (!NamedOrSpaced)
        while (ConstBegin > 0 && isHorizontalSpace(Buffer[ConstBegin - 1]))
          --ConstBegin;
      KeptEnd = ConstBegin;
    }
    const SourceLocation FileStart =
        SM.getLocForStartOfFile(SM.getFileID(AmpLoc));
    Fixes.push_back(FixItHint::CreateRemoval(
        CharSourceRange::getCharRange(FileStart.getLocWithOffset(ConstBegin),
                                      FileStart.getLocWithOffset(ConstEnd))));
  }

  const bool SpaceBefore =
      KeptEnd > 0 && isHorizontalSpace(Buffer[KeptEnd - 1]);
  if (isAsciiIdentifierContinue(Next)) {
    // `T &P` becomes `T P`, and `T&P` needs a separator.
    Fixes.push_back(SpaceBefore ? FixItHint::CreateRemoval(AmpLoc)
                                : FixItHint::CreateReplacement(AmpLoc, " "));
  } else if (isHorizontalSpace(Next)) {
    // `T& P` becomes `T P`, and `T & P` drops the second space as well.
    unsigned End = AmpOffset + 1;
    if (SpaceBefore)
      while (End < Buffer.size() && isHorizontalSpace(Buffer[End]))
        ++End;
    Fixes.push_back(FixItHint::CreateRemoval(CharSourceRange::getCharRange(
        AmpLoc, AmpLoc.getLocWithOffset(End - AmpOffset))));
  } else {
    // An unnamed parameter: `T &)` becomes `T)`.
    unsigned Begin = AmpOffset;
    if (KeptEnd == AmpOffset)
      while (Begin > 0 && isHorizontalSpace(Buffer[Begin - 1]))
        --Begin;
    Fixes.push_back(FixItHint::CreateRemoval(CharSourceRange::getCharRange(
        AmpLoc.getLocWithOffset(-static_cast<int>(AmpOffset - Begin)),
        AmpLoc.getLocWithOffset(1))));
  }
  return true;
}

UnnecessaryConstRefParamCheck::UnnecessaryConstRefParamCheck(
    StringRef Name, ClangTidyContext *Context)
    : ClangTidyCheck(Name, Context),
      ValueTypes(utils::options::parseStringList(Options.get(
          "ValueTypes", "^::std::basic_string_view$;^::std::span$"))) {}

void UnnecessaryConstRefParamCheck::storeOptions(
    ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "ValueTypes",
                utils::options::serializeStringList(ValueTypes));
}

void UnnecessaryConstRefParamCheck::registerPPCallbacks(
    const SourceManager &SM, Preprocessor *PP, Preprocessor *ModuleExpanderPP) {
  PP->addPPCallbacks(std::make_unique<IncludeRecorder>(SM, Includes));
}

void UnnecessaryConstRefParamCheck::registerMatchers(MatchFinder *Finder) {
  if (ValueTypes.empty())
    return;

  // Match either the name the type is spelled with, which may be an alias, or
  // the name of the type it stands for.
  const auto Listed = hasDeclaration(
      namedDecl(matchers::matchesAnyListedRegexName(ValueTypes)));
  const auto CheapConstRefParam = parmVarDecl(
      hasType(lValueReferenceType(
          pointee(qualType(isConstQualified(), unless(isVolatileQualified()),
                           anyOf(Listed, hasCanonicalType(Listed)))))),
      decl().bind("param"));
  Finder->addMatcher(
      traverse(
          TK_AsIs,
          functionDecl(
              isDefinition(),
              // A function with C linkage may be called from code that is not
              // C++, and its name does not encode its parameter types, so a
              // caller that is not updated would go unnoticed.
              unless(anyOf(isImplicit(), isDefaulted(), isDeleted(),
                           isInstantiated(), isExplicitTemplateSpecialization(),
                           isExternC())),
              // A copy operation has to take a reference, and the signature of
              // an override is fixed by the function it overrides.
              unless(cxxMethodDecl(
                  anyOf(isOverride(), isFinal(), isCopyAssignmentOperator()))),
              unless(cxxConstructorDecl(isCopyConstructor())),
              has(typeLoc(forEach(CheapConstRefParam))),
              decl().bind("function"))),
      this);

  // A function that is referenced other than to call it, for example to form
  // a function pointer, cannot change its signature safely.
  Finder->addMatcher(
      traverse(TK_AsIs,
               callExpr(callee(expr(ignoringParenImpCasts(
                   declRefExpr(to(functionDecl())).bind("calleeRef")))))),
      this);
  Finder->addMatcher(
      traverse(TK_AsIs, declRefExpr(to(functionDecl())).bind("functionRef")),
      this);
}

void UnnecessaryConstRefParamCheck::check(
    const MatchFinder::MatchResult &Result) {
  Context = Result.Context;
  if (const auto *Ref = Result.Nodes.getNodeAs<DeclRefExpr>("calleeRef")) {
    CalleeRefs.insert(Ref);
    return;
  }
  if (const auto *Ref = Result.Nodes.getNodeAs<DeclRefExpr>("functionRef")) {
    FunctionRefs.push_back(Ref);
    return;
  }

  const auto *Param = Result.Nodes.getNodeAs<ParmVarDecl>("param");
  const auto *Function = Result.Nodes.getNodeAs<FunctionDecl>("function");
  if (isMemberOfClassTemplateSpecialization(*Function) ||
      isSpelledWithMemberAlias(*Param, ValueTypes, *Result.Context) ||
      !isCompleteAtParam(*Param, *Result.SourceManager, Includes) ||
      mayEscape(*Param, *Function, *Result.Context))
    return;
  Candidates.push_back({Function, Param});
}

void UnnecessaryConstRefParamCheck::onEndOfTranslationUnit() {
  llvm::SmallPtrSet<const FunctionDecl *, 16> AddressTaken;
  for (const DeclRefExpr *Ref : FunctionRefs)
    if (!CalleeRefs.contains(Ref))
      AddressTaken.insert(
          cast<FunctionDecl>(Ref->getDecl())->getCanonicalDecl());

  for (const Candidate &C : Candidates)
    if (!AddressTaken.contains(C.Function->getCanonicalDecl()))
      diagnose(C);

  Candidates.clear();
  CalleeRefs.clear();
  FunctionRefs.clear();
}

void UnnecessaryConstRefParamCheck::diagnose(const Candidate &C) {
  const FunctionDecl &Function = *C.Function;
  const ParmVarDecl &Param = *C.Param;
  const size_t Index =
      llvm::find(Function.parameters(), &Param) - Function.parameters().begin();

  const auto Diag =
      diag(Param.getLocation(),
           "the parameter %select{%1|#%2}0 of type %3 is cheap to copy; "
           "consider passing it by value instead of by const reference")
      << Param.getName().empty() << &Param << static_cast<unsigned>(Index + 1)
      << Param.getType().getNonReferenceType().getUnqualifiedType();

  // The overrides of a virtual function would have to change with it.
  const auto *Method = dyn_cast<CXXMethodDecl>(&Function);
  if (Method && Method->isVirtual())
    return;

  // Rewrite every declaration or none of them.
  SmallVector<FixItHint, 4> Fixes;
  for (const FunctionDecl *FD = &Function; FD; FD = FD->getPreviousDecl())
    if (Index >= FD->getNumParams() ||
        !addValueFix(*FD->getParamDecl(Index), *Context, Fixes))
      return;
  Diag << Fixes;
}

} // namespace clang::tidy::performance
