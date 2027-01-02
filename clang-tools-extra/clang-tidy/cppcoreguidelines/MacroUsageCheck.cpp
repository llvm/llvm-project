//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MacroUsageCheck.h"
#include "../utils/LexerUtils.h"
#include "clang/Basic/TokenKinds.h"
#include "clang/Frontend/CompilerInstance.h"
#include "clang/Lex/PPCallbacks.h"
#include "clang/Lex/Preprocessor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Regex.h"
#include <cctype>
#include <functional>
#include <utility>

namespace clang::tidy::cppcoreguidelines {

static bool isCapsOnly(StringRef Name) {
  return llvm::all_of(Name, [](const char C) {
    return std::isupper(C) || std::isdigit(C) || C == '_';
  });
}

namespace {

class MacroUsageCallbacks : public PPCallbacks {
public:
  MacroUsageCallbacks(MacroUsageCheck *Check, const SourceManager &SM,
                      Preprocessor &PP, StringRef RegExpStr, bool CapsOnly,
                      bool IgnoreCommandLine)
      : Check(Check), SM(SM), PP(PP), RegExp(RegExpStr),
        CheckCapsOnly(CapsOnly), IgnoreCommandLineMacros(IgnoreCommandLine) {}

  void MacroDefined(const Token &MacroNameTok,
                    const MacroDirective *MD) override {
    if (SM.isWrittenInBuiltinFile(MD->getLocation()) ||
        MD->getMacroInfo()->isUsedForHeaderGuard() ||
        MD->getMacroInfo()->tokens_empty() ||
        llvm::any_of(MD->getMacroInfo()->tokens(), [](const Token &T) {
          return T.isOneOf(tok::TokenKind::hash, tok::TokenKind::hashhash);
        }))
      return;

    if (IgnoreCommandLineMacros &&
        SM.isWrittenInCommandLineFile(MD->getLocation()))
      return;

    const StringRef MacroName = MacroNameTok.getIdentifierInfo()->getName();
    if (MacroName == "__GCC_HAVE_DWARF2_CFI_ASM")
      return;
    if (!CheckCapsOnly && !RegExp.match(MacroName))
      Candidates.emplace_back(MD, MacroName);

    if (CheckCapsOnly && !isCapsOnly(MacroName))
      Check->warnNaming(MD, MacroName);
  }

  // Finds macros whose names are not spelled in the condition, such as names
  // created by token pasting.
  void MacroExpands(const Token &MacroNameTok, const MacroDefinition &MD,
                    SourceRange Range, const MacroArgs *Args) override {
    if (PP.isParsingIfOrElifDirective())
      markMacro(MD.getMacroInfo());
  }
  void If(SourceLocation Loc, SourceRange ConditionRange,
          ConditionValueKind ConditionValue) override {
    markMacrosInRange(CharSourceRange::getTokenRange(ConditionRange));
  }
  void Elif(SourceLocation Loc, SourceRange ConditionRange,
            ConditionValueKind ConditionValue, SourceLocation IfLoc) override {
    markMacrosInRange(CharSourceRange::getTokenRange(ConditionRange));
  }
  void Ifdef(SourceLocation Loc, const Token &MacroNameTok,
             const MacroDefinition &MD) override {
    markMacro(MD.getMacroInfo());
  }
  void Ifndef(SourceLocation Loc, const Token &MacroNameTok,
              const MacroDefinition &MD) override {
    markMacro(MD.getMacroInfo());
  }
  void Elifdef(SourceLocation Loc, const Token &MacroNameTok,
               const MacroDefinition &MD) override {
    markMacro(MD.getMacroInfo());
  }
  void Elifdef(SourceLocation Loc, SourceRange ConditionRange,
               SourceLocation IfLoc) override {
    markMacrosInRange(CharSourceRange::getTokenRange(ConditionRange));
  }
  void Elifndef(SourceLocation Loc, const Token &MacroNameTok,
                const MacroDefinition &MD) override {
    markMacro(MD.getMacroInfo());
  }
  void Elifndef(SourceLocation Loc, SourceRange ConditionRange,
                SourceLocation IfLoc) override {
    markMacrosInRange(CharSourceRange::getTokenRange(ConditionRange));
  }
  void InclusionDirective(SourceLocation HashLoc, const Token &IncludeTok,
                          StringRef FileName, bool IsAngled,
                          CharSourceRange FilenameRange,
                          OptionalFileEntryRef File, StringRef SearchPath,
                          StringRef RelativePath, const Module *SuggestedModule,
                          bool ModuleImported,
                          SrcMgr::CharacteristicKind FileType) override {
    if (FilenameRange.getBegin().isMacroID())
      markMacrosInRange(FilenameRange);
  }

  // A macro can be used by a directive long after its definition, so wait until
  // everything has been seen before warning.
  void EndOfMainFile() override {
    for (const auto &[MD, MacroName] : Candidates)
      if (!UsedInDirective.contains(MD->getMacroInfo()))
        Check->warnMacro(MD, MacroName);
  }

private:
  /// Marks \p Info, and all macros its replacement list refers to, as used by a
  /// preprocessor directive.
  void markMacro(const MacroInfo *Info) {
    if (!Info || !UsedInDirective.insert(Info).second)
      return;
    for (const Token &Tok : Info->tokens())
      if (const IdentifierInfo *II = Tok.getIdentifierInfo())
        markMacro(PP.getMacroInfo(II));
  }

  void markMacrosInRange(CharSourceRange Range) {
    // The range may start or end inside of a macro expansion.
    Range = SM.getExpansionRange(Range);
    for (const Token &Tok :
         utils::lexer::getRawTokens(Range, SM, PP.getLangOpts()))
      if (Tok.is(tok::raw_identifier))
        markMacro(
            PP.getMacroInfo(PP.getIdentifierInfo(Tok.getRawIdentifier())));
  }

  MacroUsageCheck *Check;
  const SourceManager &SM;
  Preprocessor &PP;
  const llvm::Regex RegExp;
  bool CheckCapsOnly;
  bool IgnoreCommandLineMacros;
  SmallVector<std::pair<const MacroDirective *, StringRef>> Candidates;
  llvm::SmallPtrSet<const MacroInfo *, 16> UsedInDirective;
};
} // namespace

void MacroUsageCheck::storeOptions(ClangTidyOptions::OptionMap &Opts) {
  Options.store(Opts, "AllowedRegexp", AllowedRegexp);
  Options.store(Opts, "CheckCapsOnly", CheckCapsOnly);
  Options.store(Opts, "IgnoreCommandLineMacros", IgnoreCommandLineMacros);
}

void MacroUsageCheck::registerPPCallbacks(const SourceManager &SM,
                                          Preprocessor *PP,
                                          Preprocessor *ModuleExpanderPP) {
  PP->addPPCallbacks(std::make_unique<MacroUsageCallbacks>(
      this, SM, *PP, AllowedRegexp, CheckCapsOnly, IgnoreCommandLineMacros));
}

void MacroUsageCheck::warnMacro(const MacroDirective *MD, StringRef MacroName) {
  const MacroInfo *Info = MD->getMacroInfo();
  StringRef Message;
  bool MacroBodyExpressionLike = true;
  if (Info->getNumTokens() > 0) {
    const Token &Tok = Info->getReplacementToken(0);
    // Now notice that keywords like `__attribute` cannot be a leading
    // token in an expression.
    MacroBodyExpressionLike = !Tok.is(tok::kw___attribute);
  }

  if (llvm::all_of(Info->tokens(), std::mem_fn(&Token::isLiteral)))
    Message = "macro '%0' used to declare a constant; consider using a "
              "'constexpr' constant";
  // A variadic macro is function-like at the same time. Therefore variadic
  // macros are checked first and will be excluded for the function-like
  // diagnostic.
  else if (Info->isVariadic() && MacroBodyExpressionLike)
    Message = "variadic macro '%0' used; consider using a 'constexpr' "
              "variadic template function";
  else if (Info->isFunctionLike() && MacroBodyExpressionLike)
    Message = "function-like macro '%0' used; consider a 'constexpr' template "
              "function";

  if (!Message.empty())
    diag(MD->getLocation(), Message) << MacroName;
}

void MacroUsageCheck::warnNaming(const MacroDirective *MD,
                                 StringRef MacroName) {
  diag(MD->getLocation(), "macro definition does not define the macro name "
                          "'%0' using all uppercase characters")
      << MacroName;
}

} // namespace clang::tidy::cppcoreguidelines
