//===--- ParseSafeCxxMatch.cpp - Safe C++ match expressions ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file parses the match expressions of Safe C++ and their patterns.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Basic/DiagnosticParse.h"
#include "clang/Lex/LiteralSupport.h"
#include "clang/Parse/Parser.h"
#include "clang/Parse/RAIIObjectsForParser.h"
#include "clang/Sema/DeclSpec.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/ParsedTemplate.h"
#include "clang/Sema/Scope.h"
#include <optional>

using namespace clang;

bool Parser::isSafeCxxMatchKeyword() {
  if (!isSafeCxxKeyword(Tok, Ident_match) || !NextToken().is(tok::l_paren))
    return false;
  // 'match(x)' is a call unless the parentheses are followed by '{' or '->',
  // or hold a ';' (the concise form).
  RevertingTentativeParsingAction PA(*this);
  ConsumeToken();
  ConsumeParen();
  if (!SkipUntil(tok::r_paren, tok::semi, StopBeforeMatch))
    return false;
  if (Tok.is(tok::semi))
    return true;
  ConsumeParen();
  return Tok.isOneOf(tok::l_brace, tok::arrow);
}

bool Parser::isSafeCxxUnwrapExpression() {
  return getLangOpts().CPlusPlus &&
         Tok.isOneOf(tok::kw_return, tok::kw_break, tok::kw_continue) &&
         NextToken().is(tok::question) &&
         PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                    Tok.getLocation());
}

ExprResult Parser::ParseSafeCxxUnwrapExpression() {
  tok::TokenKind JumpKind = Tok.getKind();
  const char *Spelling = tok::getKeywordSpelling(JumpKind);
  SourceLocation JumpLoc = ConsumeToken();
  SourceLocation QuestionLoc = ConsumeToken();
  // As in a match, the mutable context and an enclosing arm's guard don't
  // extend into the operand.
  SafeCxxMutContextReset MutReset(*this);
  llvm::SaveAndRestore NotGuard(SafeCxxMatchGuard, false);

  ExprResult Operand = ParseCastExpression(CastParseKind::AnyCastExpr);
  if (Operand.isInvalid())
    return ExprError();
  if (!getCurScope()->getFnParent() && !getCurScope()->getBlockParent()) {
    Diag(JumpLoc, diag::err_safecxx_unwrap_outside_function) << Spelling;
    return ExprError();
  }
  // The arms are built from the operand's alternatives, which a dependent
  // operand doesn't have yet.
  if (Operand.get()->isTypeDependent()) {
    Diag(QuestionLoc, diag::err_safecxx_unwrap_dependent) << Spelling;
    return ExprError();
  }
  // The operand is consumed, as Rust's '?' moves it.
  if (Operand.get()->isGLValue())
    Operand = Actions.BuildSafeCxxRelocation(QuestionLoc, Operand.get(),
                                             /*IsDrop=*/false);
  if (Operand.isInvalid())
    return ExprError();
  QualType T = Operand.get()->getType();
  const CXXRecordDecl *Choice = T->getAsCXXRecordDecl();
  ChoiceAlternativeDecl *Unwrap =
      Choice && Choice->isChoice() ? Actions.getSafeCxxUnwrapAlternative(Choice)
                                   : nullptr;
  if (!Unwrap) {
    Diag(QuestionLoc, diag::err_safecxx_unwrap_operand)
        << Spelling << T << Operand.get()->getSourceRange();
    return ExprError();
  }
  StmtResult OperandStmt =
      Actions.ActOnSafeCxxMatchOperand(JumpLoc, Operand.get());
  if (OperandStmt.isInvalid())
    return ExprError();

  // The arms, as tokens located at the '?':
  //   { .u(__v) => rel __v; .a(__v) => return .a(rel __v); .b => return .b; }
  // where u is the unwrap alternative. break? and continue? leave the loop
  // instead, dropping the payload: '.a(_) => break;'.
  SmallVector<Token, 64> Toks;
  auto Add = [&](tok::TokenKind K, StringRef Name = StringRef()) {
    Token T;
    T.startToken();
    T.setKind(K);
    T.setLocation(QuestionLoc);
    T.setLength(1);
    if (!Name.empty())
      T.setIdentifierInfo(PP.getIdentifierInfo(Name));
    Toks.push_back(T);
  };
  auto AddArrow = [&] {
    Add(tok::equal);
    Add(tok::greater);
  };
  const char *Var = "__unwrapped";
  Add(tok::l_brace);
  for (Decl *D : Choice->decls()) {
    auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
    if (!Alt)
      continue;
    StringRef Name = Alt->getName();
    Add(tok::period);
    Add(tok::identifier, Name);
    if (Alt == Unwrap) {
      if (Alt->hasPayload()) {
        Add(tok::l_paren);
        Add(tok::identifier, Var);
        Add(tok::r_paren);
        AddArrow();
        Add(tok::identifier, "rel");
        Add(tok::identifier, Var);
      } else {
        AddArrow();
        Add(tok::kw_void, "void");
        Add(tok::l_paren);
        Add(tok::r_paren);
      }
      Add(tok::semi);
      continue;
    }
    if (JumpKind != tok::kw_return) {
      if (Alt->hasPayload()) {
        Add(tok::l_paren);
        Add(tok::identifier, "_");
        Add(tok::r_paren);
      }
      AddArrow();
      Add(JumpKind, Spelling);
      Add(tok::semi);
      continue;
    }
    if (Alt->hasPayload()) {
      Add(tok::l_paren);
      Add(tok::identifier, Var);
      Add(tok::r_paren);
    }
    AddArrow();
    Add(tok::kw_return, "return");
    Add(tok::period);
    Add(tok::identifier, Name);
    if (Alt->hasPayload()) {
      Add(tok::l_paren);
      Add(tok::identifier, "rel");
      Add(tok::identifier, Var);
      Add(tok::r_paren);
    }
    Add(tok::semi);
  }
  Add(tok::r_brace);
  // The current token comes after the injected ones.
  Toks.push_back(Tok);
  PP.EnterTokenStream(Toks, TokenStreamMode::Reinject);
  ConsumeAnyToken();
  return ParseSafeCxxMatchArms(JumpLoc, QuestionLoc, OperandStmt.get(),
                               QuestionLoc, SourceLocation(),
                               /*ResultType=*/nullptr, /*Invalid=*/false);
}

ExprResult Parser::ParseSafeCxxMatchExpression() {
  SourceLocation MatchLoc = ConsumeToken();
  BalancedDelimiterTracker Parens(*this, tok::l_paren);
  Parens.consumeOpen();
  // The mutable context and an enclosing arm's guard don't extend into the
  // match.
  SafeCxxMutContextReset MutReset(*this);
  llvm::SaveAndRestore NotGuard(SafeCxxMatchGuard, false);

  ExprResult Operand = ParseExpression();
  StmtResult OperandStmt =
      Operand.isInvalid()
          ? StmtError()
          : Actions.ActOnSafeCxxMatchOperand(MatchLoc, Operand.get());
  if (OperandStmt.isInvalid()) {
    Parens.skipToEnd();
    if (TryConsumeToken(tok::arrow))
      SkipUntil(tok::l_brace, StopAtSemi | StopBeforeMatch);
    if (Tok.is(tok::l_brace)) {
      ConsumeBrace();
      SkipUntil(tok::r_brace);
    }
    return ExprError();
  }

  // The concise form: 'match' '(' expression ';' pattern guard[opt] ')'.
  if (TryConsumeToken(tok::semi)) {
    ParseScope ArmScope(this, Scope::DeclScope);
    SafeCxxMatchExpr::Arm Arm{};
    if (ParseSafeCxxMatchArmHead(OperandStmt.get(), Arm)) {
      Parens.skipToEnd();
      return ExprError();
    }
    if (Parens.consumeClose())
      return ExprError();
    return Actions.BuildSafeCxxMatchExpr(
        MatchLoc, Parens.getOpenLocation(), OperandStmt.get(),
        Parens.getCloseLocation(), SourceLocation(), /*ResultType=*/nullptr,
        SourceLocation(), Arm, /*Concise=*/true, SourceLocation());
  }

  if (Parens.consumeClose())
    return ExprError();

  bool Invalid = false;
  SourceLocation ArrowLoc;
  TypeSourceInfo *ResultType = nullptr;
  if (Tok.is(tok::arrow)) {
    ArrowLoc = ConsumeToken();
    TypeResult Ty = ParseTypeName();
    if (Ty.isInvalid()) {
      Invalid = true;
    } else {
      QualType T = Actions.GetTypeFromParser(Ty.get(), &ResultType);
      if (!ResultType)
        ResultType = Actions.Context.getTrivialTypeSourceInfo(T, ArrowLoc);
    }
  }

  return ParseSafeCxxMatchArms(MatchLoc, Parens.getOpenLocation(),
                               OperandStmt.get(), Parens.getCloseLocation(),
                               ArrowLoc, ResultType, Invalid);
}

ExprResult
Parser::ParseSafeCxxMatchArms(SourceLocation MatchLoc, SourceLocation LParenLoc,
                              Stmt *OperandStmt, SourceLocation RParenLoc,
                              SourceLocation ArrowLoc,
                              TypeSourceInfo *ResultType, bool Invalid) {
  BalancedDelimiterTracker Braces(*this, tok::l_brace);
  if (Braces.expectAndConsume())
    return ExprError();

  SmallVector<SafeCxxMatchExpr::Arm, 8> Arms;
  while (!Tok.isOneOf(tok::r_brace, tok::eof)) {
    // An arm's bindings are in scope in its guard and expression.
    ParseScope ArmScope(this, Scope::DeclScope);
    auto SkipArm = [&] {
      SkipUntil(tok::semi, tok::r_brace, StopBeforeMatch);
      TryConsumeToken(tok::semi);
      Invalid = true;
    };
    SafeCxxMatchExpr::Arm Arm{};
    if (ParseSafeCxxMatchArmHead(OperandStmt, Arm)) {
      SkipArm();
      continue;
    }
    if (!Tok.is(tok::equal) || !NextToken().is(tok::greater)) {
      Diag(Tok, diag::err_safecxx_match_expected_fat_arrow);
      SkipArm();
      continue;
    }
    ConsumeToken();
    ConsumeToken();
    // 'unsafe' before any form of body allows unsafe operations in it. Just
    // before the ';' it is the name of a variable.
    if (isSafeCxxKeyword(Tok, Ident_unsafe) && NextToken().isNot(tok::semi))
      Arm.UnsafeLoc = ConsumeToken();
    ExprResult Body;
    if (Tok.isOneOf(tok::kw_return, tok::kw_break, tok::kw_continue)) {
      // An arm that leaves the match: the statement, with its ';', is the
      // only statement of a statement expression, which needs an enclosing
      // function (a match in a namespace-scope or member initializer has
      // none).
      if (!getCurScope()->getFnParent() && !getCurScope()->getBlockParent()) {
        Diag(Tok, diag::err_safecxx_match_jump_outside_function)
            << tok::getKeywordSpelling(Tok.getKind());
        SkipArm();
        continue;
      }
      SourceLocation JumpLoc = Tok.getLocation();
      Actions.ActOnStartStmtExpr();
      StmtResult Compound;
      {
        ParseScope JumpScope(this, Scope::DeclScope | Scope::CompoundStmtScope);
        Sema::CompoundScopeRAII CompoundScope(Actions, /*IsStmtExpr=*/true);
        StmtResult Jump = ParseStatement();
        if (!Jump.isInvalid())
          Compound = Actions.ActOnCompoundStmt(JumpLoc, PrevTokLocation,
                                               Jump.get(), /*isStmtExpr=*/true);
        else
          Compound = StmtError();
      }
      if (Compound.isInvalid()) {
        Actions.ActOnStmtExprError();
        Invalid = true;
        continue;
      }
      Body = Actions.ActOnStmtExpr(getCurScope(), JumpLoc, Compound.get(),
                                   PrevTokLocation);
      if (Body.isInvalid()) {
        Invalid = true;
        continue;
      }
    } else if (Tok.is(tok::l_brace)) {
      // A block arm, as in Rust: a statement expression, whose value is
      // that of its last statement. The ';' after it may be left out.
      if (!getCurScope()->getFnParent() && !getCurScope()->getBlockParent()) {
        Diag(Tok, diag::err_safecxx_match_block_outside_function);
        SkipUntil(tok::r_brace);
        TryConsumeToken(tok::semi);
        Invalid = true;
        continue;
      }
      SourceLocation LBraceLoc = Tok.getLocation();
      Actions.ActOnStartStmtExpr();
      StmtResult Compound = [&] {
        llvm::SaveAndRestore InBlockArm(SafeCxxBlockArm, true);
        return ParseCompoundStatement(/*isStmtExpr=*/true);
      }();
      if (Compound.isInvalid()) {
        Actions.ActOnStmtExprError();
        TryConsumeToken(tok::semi);
        Invalid = true;
        continue;
      }
      Body = Actions.ActOnStmtExpr(getCurScope(), LBraceLoc, Compound.get(),
                                   PrevTokLocation);
      TryConsumeToken(tok::semi);
      if (Body.isInvalid()) {
        Invalid = true;
        continue;
      }
    } else {
      Body = ParseExpression();
      if (Body.isInvalid()) {
        SkipArm();
        continue;
      }
      if (ExpectAndConsume(tok::semi)) {
        SkipArm();
        continue;
      }
    }
    Arm.Body = Body.get();
    Arms.push_back(Arm);
  }
  if (Braces.consumeClose() || Invalid)
    return ExprError();

  return Actions.BuildSafeCxxMatchExpr(
      MatchLoc, LParenLoc, OperandStmt, RParenLoc, ArrowLoc, ResultType,
      Braces.getOpenLocation(), Arms, /*Concise=*/false,
      Braces.getCloseLocation());
}

bool Parser::ParseSafeCxxMatchArmHead(Stmt *Operand,
                                      SafeCxxMatchExpr::Arm &Arm) {
  SafeCxxPattern *Pattern = ParseSafeCxxPattern();
  if (!Pattern)
    return true;
  Arm.Pattern = Pattern;
  // The bindings are declared even if the pattern is invalid, so the guard
  // can be parsed.
  bool Invalid = Actions.ActOnSafeCxxMatchArmPattern(getCurScope(), Operand,
                                                     Pattern, Arm.Cond);
  if (TryConsumeToken(tok::kw_if)) {
    ExprResult Guard;
    {
      llvm::SaveAndRestore InGuard(SafeCxxMatchGuard, true);
      Guard = ParseExpression();
    }
    if (Guard.isUsable())
      Guard = Actions.ActOnSafeCxxMatchGuard(Guard.get());
    if (Guard.isInvalid())
      return true;
    Arm.Guard = Guard.get();
  }
  return Invalid;
}

SafeCxxPattern *Parser::ParseSafeCxxPattern() {
  SafeCxxPattern *First = ParseSafeCxxPrimaryPattern();
  if (!First || Tok.isNot(tok::pipe))
    return First;
  SmallVector<SafeCxxPattern *, 4> Branches = {First};
  while (TryConsumeToken(tok::pipe)) {
    SafeCxxPattern *Branch = ParseSafeCxxPrimaryPattern();
    if (!Branch)
      return nullptr;
    Branches.push_back(Branch);
  }
  return Actions.ActOnSafeCxxOrPattern(Branches);
}

SafeCxxPattern *Parser::ParseSafeCxxPrimaryPattern() {
  // A range such as '0..128' lexes as a single numeric literal, and '..0'
  // as '.' followed by '.0'.
  auto IsRangeLiteral = [&](const Token &T) {
    if (!T.is(tok::numeric_constant))
      return false;
    SmallString<16> Buffer;
    StringRef Spelling = PP.getSpelling(T, Buffer);
    return Spelling.contains("..") || Spelling.starts_with(".");
  };
  auto ExpectedPattern = [&]() -> SafeCxxPattern * {
    Diag(Tok, diag::err_safecxx_match_expected_pattern);
    return nullptr;
  };
  // The number spelled by characters [Begin, Begin + Len) of the numeric
  // literal T.
  auto ParseNumericPart = [&](const Token &T, unsigned Begin,
                              unsigned Len) -> ExprResult {
    if (!Len) {
      Diag(T, diag::err_safecxx_match_expected_pattern);
      return ExprError();
    }
    // The literal parser requires the byte after a number not to continue
    // it, as the '.' of '..' does in the source, so the part is spelled in
    // the preprocessor's scratch buffer, located at its place in T.
    SmallString<16> Buffer;
    StringRef Spelling = PP.getSpelling(T, Buffer).substr(Begin, Len);
    SourceLocation Loc = T.getLocation().getLocWithOffset(Begin);
    Token Part;
    Part.startToken();
    Part.setKind(tok::numeric_constant);
    PP.CreateString(Spelling, Part, Loc, Loc.getLocWithOffset(Len));
    return Actions.ActOnNumericConstant(Part, getCurScope());
  };
  // A bound of a range: an optionally negated numeric or character literal,
  // or '(constant-expression)'.
  auto ParseRangeBound = [&]() -> ExprResult {
    if (Tok.is(tok::l_paren)) {
      BalancedDelimiterTracker T(*this, tok::l_paren);
      T.consumeOpen();
      ExprResult Value;
      {
        llvm::SaveAndRestore NotGuard(SafeCxxMatchGuard, false);
        Value = ParseExpression();
      }
      if (Value.isInvalid()) {
        T.skipToEnd();
        return ExprError();
      }
      if (T.consumeClose())
        return ExprError();
      return Actions.ActOnParenExpr(T.getOpenLocation(), T.getCloseLocation(),
                                    Value.get());
    }
    SourceLocation MinusLoc;
    if (Tok.is(tok::minus))
      MinusLoc = ConsumeToken();
    ExprResult E;
    if (Tok.is(tok::numeric_constant) && !IsRangeLiteral(Tok))
      E = Actions.ActOnNumericConstant(Tok, getCurScope());
    else if (Tok.isOneOf(tok::char_constant, tok::wide_char_constant,
                         tok::utf8_char_constant, tok::utf16_char_constant,
                         tok::utf32_char_constant))
      E = Actions.ActOnCharacterConstant(Tok, getCurScope());
    else {
      ExpectedPattern();
      return ExprError();
    }
    ConsumeToken();
    if (E.isUsable() && MinusLoc.isValid())
      E = Actions.ActOnUnaryOp(getCurScope(), MinusLoc, tok::minus, E.get());
    return E;
  };
  // The rest of a range after its '..': '=' and an upper bound, an upper
  // bound, or nothing.
  auto FinishRange = [&](Expr *Lower,
                         SourceLocation DotDotLoc) -> SafeCxxPattern * {
    bool Inclusive = Tok.is(tok::equal) && !NextToken().is(tok::greater);
    if (Inclusive)
      ConsumeToken();
    Expr *Upper = nullptr;
    if (Inclusive ||
        Tok.isOneOf(tok::numeric_constant, tok::minus, tok::l_paren) ||
        tok::isLiteral(Tok.getKind())) {
      ExprResult E = ParseRangeBound();
      if (E.isInvalid())
        return nullptr;
      Upper = E.get();
    }
    if (!Lower && !Upper)
      return ExpectedPattern();
    return Actions.ActOnSafeCxxRangePattern(Lower, DotDotLoc, Inclusive, Upper);
  };
  // A range from '..', which lexes as two '.' tokens, or as '.' and a
  // numeric literal '.N' when the upper bound follows at once.
  auto IsDotDot = [&]() {
    return Tok.is(tok::period) &&
           (NextToken().is(tok::period) || IsRangeLiteral(NextToken()));
  };
  auto ParseDotDot = [&](Expr *Lower) -> SafeCxxPattern * {
    SourceLocation DotDotLoc = ConsumeToken();
    if (Tok.is(tok::numeric_constant)) {
      SmallString<16> Buffer;
      StringRef Spelling = PP.getSpelling(Tok, Buffer);
      if (Spelling.drop_front().contains("."))
        return ExpectedPattern();
      ExprResult Upper = ParseNumericPart(Tok, 1, Spelling.size() - 1);
      ConsumeToken();
      if (Upper.isInvalid())
        return nullptr;
      return Actions.ActOnSafeCxxRangePattern(Lower, DotDotLoc,
                                              /*Inclusive=*/false, Upper.get());
    }
    if (!TryConsumeToken(tok::period))
      return ExpectedPattern();
    // '..' as an element of an aggregate, or bound with '@' as one.
    if (!Lower && Tok.isOneOf(tok::comma, tok::r_square))
      return Actions.ActOnSafeCxxRestPattern(DotDotLoc);
    return FinishRange(Lower, DotDotLoc);
  };
  // A range whose lower bound is a numeric literal: 'lo..hi' lexes as one
  // numeric literal, and 'lo..' as one followed by the rest.
  auto ParseNumericRange = [&]() -> SafeCxxPattern * {
    SourceLocation MinusLoc;
    if (Tok.is(tok::minus))
      MinusLoc = ConsumeToken();
    Token Lit = Tok;
    SmallString<16> Buffer;
    StringRef Spelling = PP.getSpelling(Lit, Buffer);
    size_t Pos = Spelling.find("..");
    if (Pos == StringRef::npos || !Pos)
      return ExpectedPattern();
    StringRef Rest = Spelling.substr(Pos + 2);
    if (Rest.contains("."))
      return ExpectedPattern();
    ExprResult Lower = ParseNumericPart(Lit, 0, Pos);
    if (Lower.isUsable() && MinusLoc.isValid())
      Lower = Actions.ActOnUnaryOp(getCurScope(), MinusLoc, tok::minus,
                                   Lower.get());
    SourceLocation DotDotLoc = Lit.getLocation().getLocWithOffset(Pos);
    ExprResult Upper;
    if (!Rest.empty())
      Upper = ParseNumericPart(Lit, Pos + 2, Rest.size());
    ConsumeToken();
    if (Lower.isInvalid() || Upper.isInvalid())
      return nullptr;
    if (!Rest.empty())
      return Actions.ActOnSafeCxxRangePattern(Lower.get(), DotDotLoc,
                                              /*Inclusive=*/false, Upper.get());
    return FinishRange(Lower.get(), DotDotLoc);
  };

  // A binding mode: '^', '^const', '&', 'cpy' or 'rel' before a binding.
  SafeCxxPattern::BindingMode Mode = SafeCxxPattern::BindDefault;
  SourceLocation ModeLoc;
  if (Tok.is(tok::caret)) {
    ModeLoc = ConsumeToken();
    Mode = TryConsumeToken(tok::kw_const) ? SafeCxxPattern::BindConstBorrow
                                          : SafeCxxPattern::BindBorrow;
  } else if (Tok.is(tok::amp)) {
    ModeLoc = ConsumeToken();
    Mode = SafeCxxPattern::BindReference;
  } else if (Tok.is(tok::identifier) && NextToken().is(tok::identifier) &&
             (Tok.getIdentifierInfo() == Ident_cpy ||
              Tok.getIdentifierInfo() == Ident_rel)) {
    Mode = Tok.getIdentifierInfo() == Ident_cpy ? SafeCxxPattern::BindCopy
                                                : SafeCxxPattern::BindRelocate;
    ModeLoc = ConsumeToken();
  }
  if (Mode != SafeCxxPattern::BindDefault &&
      (Tok.isNot(tok::identifier) || Tok.getIdentifierInfo()->isStr("_") ||
       NextToken().is(tok::coloncolon))) {
    Diag(Tok, diag::err_expected) << tok::identifier;
    return nullptr;
  }

  // '_', a binding, or 'name @ pattern'.
  if (Tok.is(tok::identifier)) {
    if (NextToken().is(tok::coloncolon)) {
      Diag(Tok, diag::err_safecxx_match_value_parens);
      return nullptr;
    }
    IdentifierInfo *Name = Tok.getIdentifierInfo();
    SourceLocation NameLoc = ConsumeToken();
    if (Name->isStr("_"))
      return Actions.ActOnSafeCxxWildcardPattern(NameLoc);
    SourceLocation AtLoc;
    SafeCxxPattern *Sub = nullptr;
    // '@' is not a C++ token.
    if (Tok.is(tok::at) ||
        (Tok.is(tok::unknown) && PP.getSpelling(Tok) == "@")) {
      AtLoc = ConsumeToken();
      Sub = ParseSafeCxxPrimaryPattern();
      if (!Sub)
        return nullptr;
    }
    return Actions.ActOnSafeCxxBindingPattern(Mode, ModeLoc, Name, NameLoc,
                                              AtLoc, Sub);
  }

  if (Tok.is(tok::coloncolon)) {
    Diag(Tok, diag::err_safecxx_match_value_parens);
    return nullptr;
  }

  // '.' identifier ( '(' pattern ')' )[opt]
  if (Tok.is(tok::period)) {
    if (IsDotDot())
      return ParseDotDot(/*Lower=*/nullptr);
    SourceLocation DotLoc = ConsumeToken();
    if (Tok.isNot(tok::identifier)) {
      Diag(Tok, diag::err_expected) << tok::identifier;
      return nullptr;
    }
    IdentifierInfo *Name = Tok.getIdentifierInfo();
    SourceLocation NameLoc = ConsumeToken();
    SourceLocation LParenLoc, RParenLoc;
    SafeCxxPattern *Sub = nullptr;
    if (Tok.is(tok::l_paren)) {
      BalancedDelimiterTracker T(*this, tok::l_paren);
      T.consumeOpen();
      if (Tok.is(tok::r_paren)) {
        Diag(Tok, diag::err_safecxx_match_expected_pattern);
        T.consumeClose();
        return nullptr;
      }
      Sub = ParseSafeCxxPattern();
      if (!Sub) {
        T.skipToEnd();
        return nullptr;
      }
      if (T.consumeClose())
        return nullptr;
      LParenLoc = T.getOpenLocation();
      RParenLoc = T.getCloseLocation();
    }
    return Actions.ActOnSafeCxxAlternativePattern(DotLoc, Name, NameLoc,
                                                  LParenLoc, Sub, RParenLoc);
  }

  // '(' expression ')': a value.
  if (Tok.is(tok::l_paren)) {
    BalancedDelimiterTracker T(*this, tok::l_paren);
    T.consumeOpen();
    ExprResult Value;
    {
      llvm::SaveAndRestore NotGuard(SafeCxxMatchGuard, false);
      Value = ParseExpression();
    }
    if (Value.isInvalid()) {
      T.skipToEnd();
      return nullptr;
    }
    if (T.consumeClose())
      return nullptr;
    Value = Actions.ActOnParenExpr(T.getOpenLocation(), T.getCloseLocation(),
                                   Value.get());
    if (Value.isInvalid())
      return nullptr;
    if (IsDotDot())
      return ParseDotDot(Value.get());
    return Actions.ActOnSafeCxxValuePattern(Value.get());
  }

  // '{' type '}' ( '(' pattern ')' )[opt]
  if (Tok.is(tok::l_brace)) {
    BalancedDelimiterTracker Braces(*this, tok::l_brace);
    Braces.consumeOpen();
    TypeResult Ty = ParseTypeName();
    if (Ty.isInvalid()) {
      Braces.skipToEnd();
      return nullptr;
    }
    if (Braces.consumeClose())
      return nullptr;
    TypeSourceInfo *TInfo = nullptr;
    Actions.GetTypeFromParser(Ty.get(), &TInfo);
    if (!TInfo)
      return nullptr;
    SourceLocation LParenLoc, RParenLoc;
    SafeCxxPattern *Sub = nullptr;
    if (Tok.is(tok::l_paren)) {
      BalancedDelimiterTracker T(*this, tok::l_paren);
      T.consumeOpen();
      if (Tok.is(tok::r_paren)) {
        Diag(Tok, diag::err_safecxx_match_expected_pattern);
        T.consumeClose();
        return nullptr;
      }
      Sub = ParseSafeCxxPattern();
      if (!Sub) {
        T.skipToEnd();
        return nullptr;
      }
      if (T.consumeClose())
        return nullptr;
      LParenLoc = T.getOpenLocation();
      RParenLoc = T.getCloseLocation();
    }
    return Actions.ActOnSafeCxxTypePattern(Braces.getOpenLocation(), TInfo,
                                           Braces.getCloseLocation(), LParenLoc,
                                           Sub, RParenLoc);
  }

  // '[' pattern, ... ']': an aggregate, of which an element may be a rest
  // pattern.
  if (Tok.is(tok::l_square)) {
    BalancedDelimiterTracker T(*this, tok::l_square);
    T.consumeOpen();
    SmallVector<SafeCxxPattern *, 4> Elements;
    if (Tok.isNot(tok::r_square)) {
      while (true) {
        SafeCxxPattern *Element = ParseSafeCxxPattern();
        if (!Element) {
          T.skipToEnd();
          return nullptr;
        }
        Elements.push_back(Element);
        if (!TryConsumeToken(tok::comma))
          break;
      }
    }
    if (T.consumeClose())
      return nullptr;
    return Actions.ActOnSafeCxxAggregatePattern(T.getOpenLocation(), Elements,
                                                T.getCloseLocation());
  }

  // A literal, or '-' followed by a numeric literal: a value.
  bool IsNegative = Tok.is(tok::minus) && NextToken().is(tok::numeric_constant);
  if (IsNegative || tok::isLiteral(Tok.getKind()) ||
      Tok.isOneOf(tok::kw_true, tok::kw_false)) {
    if (IsRangeLiteral(IsNegative ? NextToken() : Tok))
      return ParseNumericRange();
    // A literal followed by '..' is the lower bound of a range.
    if ((IsNegative ? GetLookAheadToken(2) : NextToken()).is(tok::period)) {
      ExprResult Lower = ParseRangeBound();
      if (Lower.isInvalid())
        return nullptr;
      if (!IsDotDot())
        return ExpectedPattern();
      return ParseDotDot(Lower.get());
    }
    ExprResult Value;
    {
      llvm::SaveAndRestore NotGuard(SafeCxxMatchGuard, false);
      Value = ParseCastExpression(CastParseKind::AnyCastExpr);
    }
    if (Value.isInvalid())
      return nullptr;
    return Actions.ActOnSafeCxxValuePattern(Value.get());
  }

  Diag(Tok, diag::err_safecxx_match_expected_pattern);
  return nullptr;
}
