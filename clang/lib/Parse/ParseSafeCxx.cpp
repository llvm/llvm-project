//===--- ParseSafeCxx.cpp - Safe C++ syntax -------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file parses the syntax that Safe C++ adds, apart from match expressions:
// lifetimes, safe-specifiers, unsafe blocks, choices, interfaces and impls, and
// the types of tuples, arrays and slices.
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

/// Whether \p T can begin the operand of a Safe C++ prefix keyword (`mut`,
/// `addr`): a name, a literal, '(', '::', 'this' or a named cast.
static bool startsSafeCxxKeywordOperand(const Token &T) {
  switch (T.getKind()) {
  case tok::identifier:
  case tok::coloncolon:
  case tok::l_paren:
  case tok::kw_this:
  case tok::kw_static_cast:
  case tok::kw_dynamic_cast:
  case tok::kw_reinterpret_cast:
  case tok::kw_const_cast:
  case tok::annot_cxxscope:
  case tok::annot_typename:
  case tok::annot_template_id:
  case tok::annot_primary_expr:
  case tok::annot_non_type:
  case tok::annot_non_type_dependent:
  case tok::annot_non_type_undeclared:
  case tok::annot_overload_set:
    return true;
  default:
    return tok::isStringLiteral(T.getKind()) || T.isLiteral();
  }
}

bool Parser::isSafeCxxAddrKeyword() {
  if (!isSafeCxxKeyword(Tok, Ident_addr))
    return false;
  const Token &Next = NextToken();
  return startsSafeCxxKeywordOperand(Next) ||
         Next.isOneOf(tok::kw_const, tok::star);
}

bool Parser::isSafeCxxRelocationKeyword() {
  if (!isSafeCxxKeyword(Tok, Ident_rel) && !isSafeCxxKeyword(Tok, Ident_drp) &&
      !isSafeCxxKeyword(Tok, Ident_cpy))
    return false;
  const Token &Next = NextToken();
  return startsSafeCxxKeywordOperand(Next) || Next.is(tok::star);
}

ExprResult Parser::ParseSafeCxxTupleElementAccess(ExprResult LHS,
                                                  tok::TokenKind OpKind,
                                                  SourceLocation OpLoc) {
  assert(Tok.is(tok::numeric_constant) && "expected the element index");
  SmallString<16> Buffer;
  StringRef Spelling = PP.getSpelling(Tok, Buffer);
  SourceLocation NumLoc = Tok.getLocation();
  ConsumeToken();

  // The parts of '.0.1' (joined to the base) or '0.1' (after '.' or '->').
  size_t Pos = 0;
  if (OpKind == tok::unknown) {
    OpKind = tok::period;
    OpLoc = NumLoc;
    Pos = 1;
  }
  while (true) {
    size_t End = Spelling.find('.', Pos);
    StringRef Part = Spelling.slice(Pos, End);
    // 't.1.[:]' lexes '.1.' as one number: its last '.' begins a slice.
    if (Part.empty() && Pos == Spelling.size() && Tok.is(tok::l_square))
      return ParseSafeCxxSlice(LHS, OpLoc);
    SourceLocation PartLoc = PP.AdvanceToTokenCharacter(NumLoc, Pos);
    bool IsIndex = !Part.empty() && llvm::all_of(Part, isDigit);
    bool IsName =
        !Part.empty() && isAsciiIdentifierStart(Part[0]) &&
        llvm::all_of(Part, [](char C) { return isAsciiIdentifierContinue(C); });
    if (!IsIndex && !IsName) {
      Diag(PartLoc, diag::err_expected_unqualified_id)
          << getLangOpts().CPlusPlus;
      return ExprError();
    }
    if (LHS.isInvalid())
      return LHS;

    // An element is the tuple's field named by its index.
    ParsedType ObjectType;
    bool MayBePseudoDestructor = false;
    LHS = Actions.ActOnStartCXXMemberReference(getCurScope(), LHS.get(), OpLoc,
                                               OpKind, ObjectType,
                                               MayBePseudoDestructor);
    if (LHS.isInvalid())
      return LHS;
    CXXScopeSpec SS;
    UnqualifiedId Name;
    Name.setIdentifier(&PP.getIdentifierTable().get(Part), PartLoc);
    LHS = Actions.ActOnMemberAccessExpr(getCurScope(), LHS.get(), OpLoc, OpKind,
                                        SS, SourceLocation(), Name,
                                        /*ObjCImpDecl=*/nullptr);
    if (LHS.isInvalid() || End == StringRef::npos)
      return LHS;
    OpKind = tok::period;
    OpLoc = PP.AdvanceToTokenCharacter(NumLoc, End);
    Pos = End + 1;
  }
}

ExprResult Parser::ParseSafeCxxSlice(ExprResult LHS, SourceLocation PeriodLoc) {
  assert(Tok.is(tok::l_square) && "expected the slice's '['");
  BalancedDelimiterTracker Brackets(*this, tok::l_square);
  Brackets.consumeOpen();
  ExprResult Bounds[2];
  for (unsigned I = 0; I != 2; ++I) {
    if (Tok.isNot(I == 0 ? tok::colon : tok::r_square)) {
      Bounds[I] = ParseConstantExpression();
      if (Bounds[I].isInvalid()) {
        Brackets.skipToEnd();
        return ExprError();
      }
    }
    if (I == 0 && ExpectAndConsume(tok::colon)) {
      Brackets.skipToEnd();
      return ExprError();
    }
  }
  if (Brackets.consumeClose() || LHS.isInvalid())
    return ExprError();
  LHS = Actions.MaybeConvertParenListExprToParenExpr(getCurScope(), LHS.get());
  if (LHS.isInvalid())
    return LHS;
  return Actions.BuildSafeCxxSlice(LHS.get(), PeriodLoc, Bounds[0].get(),
                                   Bounds[1].get(),
                                   Brackets.getCloseLocation());
}

bool Parser::isSafeCxxMutKeyword() {
  if (!isSafeCxxKeyword(Tok, Ident_mut))
    return false;
  auto StartsOperand = startsSafeCxxKeywordOperand;
  const Token &Next = NextToken();
  // '*' dereferences a pointer or borrow whose target is to be mutated.
  if (StartsOperand(Next) || Next.is(tok::star))
    return true;
  // 'mut ++x' increments in the mutable context; 'mut++' is a postfix
  // increment of a variable named 'mut'.
  if (Next.isOneOf(tok::plusplus, tok::minusminus))
    return StartsOperand(GetLookAheadToken(2)) ||
           GetLookAheadToken(2).is(tok::star);
  return false;
}

bool Parser::ParseSafeCxxLifetimeArg(ParsedLifetimeArg &Arg) {
  assert(Tok.is(tok::slash) && "not a lifetime argument");
  SourceLocation SlashLoc = ConsumeToken();
  if (Tok.is(tok::kw_static)) {
    Arg = {LifetimeArg::getStatic(), SlashLoc, ConsumeToken()};
    return true;
  }
  if (Tok.isNot(tok::identifier)) {
    Diag(Tok, diag::err_lifetime_arg_expected);
    return false;
  }
  const IdentifierInfo *Name = Tok.getIdentifierInfo();
  SourceLocation NameLoc = ConsumeToken();
  std::optional<LifetimeArg> Resolved = Actions.ActOnLifetimeArg(Name, NameLoc);
  if (!Resolved)
    return false;
  Arg = {*Resolved, SlashLoc, NameLoc};
  return true;
}

bool Parser::ParseSafeCxxLifetimeParams(ParsedLifetimeParams &Params,
                                        bool OfClass) {
  assert(isSafeCxxLifetimeParamListStart() && "not a lifetime parameter list");
  Params.Loc = ConsumeToken();
  BalancedDelimiterTracker T(*this, tok::l_paren);
  T.consumeOpen();

  auto IsWhere = [&] {
    return Tok.is(tok::identifier) && Tok.getIdentifierInfo()->isStr("where");
  };
  auto Find = [&](const IdentifierInfo *Name) -> std::optional<unsigned> {
    auto It = llvm::find(Params.Names, Name);
    if (It == Params.Names.end())
      return std::nullopt;
    return It - Params.Names.begin();
  };

  bool Invalid = false;
  if (!IsWhere() && Tok.isNot(tok::r_paren)) {
    while (true) {
      if (Tok.isNot(tok::identifier) || IsWhere()) {
        Diag(Tok, diag::err_lifetime_param_expected);
        Invalid = true;
        break;
      }
      const IdentifierInfo *Name = Tok.getIdentifierInfo();
      SourceLocation NameLoc = ConsumeToken();
      if (Name->isStr("_")) {
        Diag(NameLoc, diag::err_lifetime_param_reserved) << Name->getName();
        Invalid = true;
      } else if (Find(Name)) {
        Diag(NameLoc, diag::err_lifetime_param_duplicate) << Name->getName();
        Invalid = true;
      } else {
        Params.Names.push_back(Name);
        Params.NameLocs.push_back(NameLoc);
      }
      if (Tok.is(tok::equal)) {
        SourceLocation EqualLoc = ConsumeToken();
        unsigned Index = Params.Names.size() - 1;
        if (OfClass && Tok.is(tok::kw_static) && Index < 32) {
          Params.StaticDefaults |= 1u << Index;
        } else {
          Diag(EqualLoc, diag::err_lifetime_param_default);
          Invalid = true;
        }
        if (Tok.isOneOf(tok::kw_static, tok::identifier))
          ConsumeToken();
      }
      if (!TryConsumeToken(tok::comma))
        break;
      // A comma may also separate the names from the where-clause.
      if (IsWhere())
        break;
    }
  }

  // One side of an outlives-constraint: a lifetime parameter of this list,
  // 'static' (only on the shorter side), or a template type parameter,
  // followed by '...' if it is a pack. Returns the lifetime index, or the
  // type in \p Ty.
  auto ParseOperand = [&](bool AllowStatic,
                          const Type *&Ty) -> std::optional<unsigned> {
    Ty = nullptr;
    if (AllowStatic && Tok.is(tok::kw_static)) {
      ConsumeToken();
      return LifetimeConstraint::Static;
    }
    if (Tok.isNot(tok::identifier)) {
      Diag(Tok, diag::err_lifetime_param_expected);
      return std::nullopt;
    }
    const IdentifierInfo *Name = Tok.getIdentifierInfo();
    SourceLocation Loc = ConsumeToken();
    if (auto Index = Find(Name))
      return Index;
    // A member function may bound its lifetimes by those of its class.
    if (AllowStatic && !OfClass)
      if (auto Index = Actions.findSafeCxxClassLifetime(Name))
        return LifetimeConstraint::forClassParam(*Index);
    ParsedType Parsed = Actions.getTypeName(*Name, Loc, getCurScope());
    if (!Parsed) {
      Diag(Loc, diag::err_lifetime_constraint_unknown) << Name->getName();
      return std::nullopt;
    }
    QualType ParamTy = Sema::GetTypeFromParser(Parsed);
    const auto *Parm = ParamTy->getAs<TemplateTypeParmType>();
    if (!Parm || ParamTy.hasLocalQualifiers()) {
      Diag(Loc, diag::err_lifetime_type_constraint_not_param) << ParamTy;
      return std::nullopt;
    }
    SourceLocation EllipsisLoc;
    TryConsumeToken(tok::ellipsis, EllipsisLoc);
    if (Parm->isParameterPack() != EllipsisLoc.isValid()) {
      Diag(EllipsisLoc.isValid() ? EllipsisLoc : Loc,
           diag::err_lifetime_type_constraint_pack)
          << EllipsisLoc.isValid() << ParamTy;
      return std::nullopt;
    }
    Ty = ParamTy.getTypePtr();
    return 0;
  };

  if (!Invalid && IsWhere()) {
    ConsumeToken();
    while (true) {
      const Type *LongerTy, *ShorterTy;
      std::optional<unsigned> Longer = ParseOperand(false, LongerTy);
      if (!Longer) {
        Invalid = true;
        break;
      }
      if (ExpectAndConsume(tok::colon)) {
        Invalid = true;
        break;
      }
      std::optional<unsigned> Shorter = ParseOperand(true, ShorterTy);
      if (!Shorter) {
        Invalid = true;
        break;
      }
      if (!LongerTy && !ShorterTy)
        Params.Constraints.push_back({*Longer, *Shorter});
      else
        Params.TypeConstraints.push_back({LongerTy, LongerTy ? 0u : *Longer,
                                          ShorterTy,
                                          ShorterTy ? 0u : *Shorter});
      if (!TryConsumeToken(tok::comma))
        break;
    }
  }

  if (Tok.isNot(tok::r_paren)) {
    if (!Invalid)
      Diag(Tok, diag::err_expected) << tok::r_paren;
    Invalid = true;
    SkipUntil(tok::r_paren, StopAtSemi | StopBeforeMatch);
  }
  T.consumeClose();
  if (!Invalid)
    Params.EndLoc = T.getCloseLocation();
  return !Invalid;
}

SourceLocation Parser::SplitCaretCaretToken() {
  assert(Tok.is(tok::caretcaret) && "not a '^^' token");
  SourceLocation TokLoc = Tok.getLocation();

  // The first '^' may be followed by an escaped newline, so find its length.
  unsigned FirstLength = Lexer::getTokenPrefixLength(
      TokLoc, 1, PP.getSourceManager(), getLangOpts());
  SourceLocation FirstLoc = PP.SplitToken(TokLoc, FirstLength);
  bool CachingTokens = PP.IsPreviousCachedToken(Tok);

  Token First = Tok;
  First.setKind(tok::caret);
  First.setLocation(FirstLoc);
  First.setLength(FirstLength);

  Tok.setKind(tok::caret);
  Tok.setLength(Tok.getLength() - FirstLength);
  Tok.setLocation(TokLoc.getLocWithOffset(FirstLength));

  // Keep a backtracking token cache in step with the split.
  if (CachingTokens)
    PP.ReplacePreviousCachedToken({First, Tok});

  PrevTokLocation = FirstLoc;
  return FirstLoc;
}

void Parser::ParseSafeSpecifier(SourceLocation &EndLoc, bool &SafeValue,
                                Expr *&SafeCondition) {
  assert(isSafeCxxKeyword(Tok, Ident_safe) && "not a safe-specifier");
  EndLoc = ConsumeToken();
  SafeValue = true;
  SafeCondition = nullptr;
  if (Tok.isNot(tok::l_paren))
    return;

  BalancedDelimiterTracker T(*this, tok::l_paren);
  T.consumeOpen();
  EnterExpressionEvaluationContext ConstantEvaluated(
      Actions, Sema::ExpressionEvaluationContext::ConstantEvaluated);
  ExprResult Cond = ParseConstantExpressionInExprEvalContext();
  T.consumeClose();
  EndLoc = T.getCloseLocation();
  if (Cond.isUsable())
    SafeCondition = Actions.ActOnSafeSpecifierCondition(Cond.get(), SafeValue);
  else
    SafeValue = false;
}

bool Parser::isSafeCxxSelfParameterStart() {
  if (!getLangOpts().CPlusPlus)
    return false;
  unsigned I = 0;
  bool Const = false;
  if (GetLookAheadToken(I).is(tok::kw_const)) {
    Const = true;
    ++I;
  }
  if (!isSafeCxxKeyword(GetLookAheadToken(I), Ident_self))
    return false;
  ++I;
  if (!Const && GetLookAheadToken(I).is(tok::kw_const))
    ++I;
  if (GetLookAheadToken(I).is(tok::caret)) {
    ++I;
    if (GetLookAheadToken(I).is(tok::slash) &&
        GetLookAheadToken(I + 1).isOneOf(tok::identifier, tok::kw_static))
      I += 2;
  }
  return GetLookAheadToken(I).isOneOf(tok::comma, tok::r_paren);
}

void Parser::ParseSafeCxxChoiceAlternatives(Decl *ChoiceDecl) {
  // A ';' with no alternatives before it ends an empty list.
  if (TryConsumeToken(tok::semi)) {
    Actions.ActOnSafeCxxChoiceAlternativesEnd(ChoiceDecl);
    return;
  }

  while (Tok.isNot(tok::r_brace) && Tok.isNot(tok::eof)) {
    ParsedAttributes Attrs(AttrFactory);
    MaybeParseCXX11Attributes(Attrs);

    SourceLocation DefaultLoc;
    TryConsumeToken(tok::kw_default, DefaultLoc);

    if (Tok.isNot(tok::identifier)) {
      Diag(Tok, diag::err_expected) << tok::identifier;
      SkipUntil(tok::comma, tok::semi, tok::r_brace,
                StopAtSemi | StopBeforeMatch);
    } else {
      IdentifierInfo *Name = Tok.getIdentifierInfo();
      SourceLocation NameLoc = ConsumeToken();

      TypeResult Payload;
      SourceLocation RParenLoc;
      if (Tok.is(tok::l_paren)) {
        BalancedDelimiterTracker Parens(*this, tok::l_paren);
        Parens.consumeOpen();
        // 'a(T, U)' and 'a(Ts...)' have the tuple payload '(T, U)' or
        // '(Ts..., )'.
        SmallVector<ParsedType, 4> Types;
        bool IsTuple = false, Invalid = false;
        while (true) {
          TypeResult T = ParseTypeName();
          if (Tok.is(tok::ellipsis)) {
            SourceLocation EllipsisLoc = ConsumeToken();
            IsTuple = true;
            if (T.isUsable())
              T = Actions.ActOnPackExpansion(T.get(), EllipsisLoc);
          }
          if (T.isUsable())
            Types.push_back(T.get());
          else
            Invalid = true;
          if (!TryConsumeToken(tok::comma))
            break;
          IsTuple = true;
        }
        Parens.consumeClose();
        RParenLoc = Parens.getCloseLocation();
        if (Invalid)
          Payload = true;
        else if (IsTuple)
          Payload = Actions.ActOnSafeCxxTupleType(Parens.getOpenLocation(),
                                                  Types, RParenLoc);
        else
          Payload = Types.front();
        if (!Payload.isUsable())
          Payload = true;
      }

      Actions.ActOnSafeCxxChoiceAlternative(getCurScope(), ChoiceDecl,
                                            DefaultLoc, NameLoc, Name, Payload,
                                            RParenLoc, Attrs);
    }

    if (TryConsumeToken(tok::comma)) {
      // A trailing ',' may end the list, before the ';' or the '}'.
      if (TryConsumeToken(tok::semi))
        break;
      continue;
    }
    if (TryConsumeToken(tok::semi) || Tok.is(tok::r_brace))
      break;

    Diag(Tok, diag::err_expected_either) << tok::comma << tok::semi;
    SkipUntil(tok::comma, tok::semi, tok::r_brace,
              StopAtSemi | StopBeforeMatch);
    if (TryConsumeToken(tok::comma))
      continue;
    TryConsumeToken(tok::semi);
    break;
  }

  Actions.ActOnSafeCxxChoiceAlternativesEnd(ChoiceDecl);
}

bool Parser::isSafeCxxInterfaceDeclStart() {
  // 'interface I<int> {' is diagnosed as a specialization.
  return isSafeCxxKeyword(Tok, Ident_interface) &&
         NextToken().is(tok::identifier) &&
         GetLookAheadToken(2).isOneOf(tok::l_brace, tok::colon, tok::less) &&
         Actions.isSafeCxxContextualKeyword(getCurScope(), Ident_interface,
                                            Tok.getLocation());
}

bool Parser::isSafeCxxImplDeclStart() {
  // 'impl (T, U) : I': a ':' follows the type's ')'. Anything else is a call
  // or a declarator.
  if (isSafeCxxKeyword(Tok, Ident_impl) && NextToken().is(tok::l_paren)) {
    unsigned Depth = 0;
    for (unsigned I = 1;; ++I) {
      const Token &T = GetLookAheadToken(I);
      if (T.isOneOf(tok::semi, tok::l_brace, tok::r_brace, tok::eof))
        return false;
      if (T.is(tok::l_paren))
        ++Depth;
      else if (T.is(tok::r_paren) && --Depth == 0)
        return GetLookAheadToken(I + 1).is(tok::colon) &&
               Actions.isSafeCxxContextualKeyword(getCurScope(), Ident_impl,
                                                  Tok.getLocation());
    }
  }
  return isSafeCxxKeyword(Tok, Ident_impl) &&
         !NextToken().isOneOf(tok::less, tok::coloncolon, tok::semi, tok::equal,
                              tok::l_paren, tok::comma, tok::r_paren,
                              tok::period, tok::arrow) &&
         Actions.isSafeCxxContextualKeyword(getCurScope(), Ident_impl,
                                            Tok.getLocation());
}

bool Parser::isSafeCxxImplTemplateStart() {
  return isSafeCxxKeyword(Tok, Ident_impl) && NextToken().is(tok::less) &&
         Actions.isSafeCxxContextualKeyword(getCurScope(), Ident_impl,
                                            Tok.getLocation());
}

bool Parser::TryAnnotateSafeCxxImplTemplateId() {
  if (!isSafeCxxImplTemplateStart())
    return false;
  UnqualifiedId Name;
  Name.setIdentifier(Tok.getIdentifierInfo(), Tok.getLocation());
  ConsumeToken();
  CXXScopeSpec SS;
  TemplateTy Template =
      TemplateTy::make(TemplateName(Actions.getSafeCxxImplTemplate()));
  // On an unrecoverable error the tokens are left as they are.
  AnnotateTemplateIdToken(Template, TNK_Type_template, SS,
                          /*TemplateKWLoc=*/SourceLocation(), Name,
                          /*AllowTypeAnnotation=*/false);
  return true;
}

bool Parser::isSafeCxxTypeTraitSuffix(const Token &Tilde, const Token &Name) {
  if (!Tilde.is(tok::tilde) || !Name.is(tok::identifier))
    return false;
  // After a type, '~' cannot otherwise begin anything (a destructor name
  // follows '::'), so every 'is_' name is taken as a trait; Sema rejects the
  // ones it does not know. 'T~string' is the name of the type.
  const IdentifierInfo *II = Name.getIdentifierInfo();
  return (II->getName().starts_with("is_") || II->isStr("string")) &&
         PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                    Tilde.getLocation());
}

bool Parser::isSafeCxxTypeComparison(const Token &Op) {
  return getLangOpts().CPlusPlus &&
         Op.isOneOf(tok::equalequal, tok::exclaimequal) &&
         PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                    Op.getLocation());
}

ExprResult Parser::ParseSafeCxxTypeComparison(DeclSpec &LHS) {
  bool IsNot = Tok.is(tok::exclaimequal);
  SourceLocation OpLoc = ConsumeToken();

  // The second type is a simple-type-specifier too, so that '&&' after it
  // is the logical operator ('T == int && U == int'), not a declarator.
  if (Tok.isOneOf(tok::identifier, tok::coloncolon, tok::kw_typename,
                  tok::kw_decltype, tok::annot_template_id) &&
      TryAnnotateTypeOrScopeToken())
    return ExprError();
  if (!Tok.isSimpleTypeSpecifier(getLangOpts())) {
    Diag(Tok, diag::err_expected_type);
    return ExprError();
  }
  DeclSpec RHS(AttrFactory);
  ParseCXXSimpleTypeSpecifier(RHS);

  auto TypeOf = [&](DeclSpec &DS) -> TypeSourceInfo * {
    Declarator D(DS, ParsedAttributesView::none(), DeclaratorContext::TypeName);
    TypeResult Ty = Actions.ActOnTypeName(D);
    if (Ty.isInvalid())
      return nullptr;
    TypeSourceInfo *TSI = nullptr;
    QualType T = Sema::GetTypeFromParser(Ty.get(), &TSI);
    return TSI ? TSI
               : Actions.Context.getTrivialTypeSourceInfo(T, DS.getBeginLoc());
  };
  TypeSourceInfo *L = TypeOf(LHS);
  TypeSourceInfo *R = TypeOf(RHS);
  if (!L || !R)
    return ExprError();
  ExprResult Res = Actions.BuildTypeTrait(BTT_IsSame, LHS.getBeginLoc(), {L, R},
                                          RHS.getEndLoc());
  if (IsNot && Res.isUsable())
    Res = Actions.BuildUnaryOp(getCurScope(), OpLoc, UO_LNot, Res.get());
  return Res;
}

void Parser::ParseSafeCxxInterfaceSpecifier(DeclSpec &DS,
                                            ParsedTemplateInfo &TemplateInfo,
                                            AccessSpecifier AS,
                                            DeclSpecContext DSC,
                                            ParsedAttributes &Attributes) {
  SourceLocation InterfaceLoc = ConsumeToken();
  if (TemplateInfo.Kind == ParsedTemplateKind::ExplicitSpecialization ||
      TemplateInfo.Kind == ParsedTemplateKind::ExplicitInstantiation ||
      NextToken().is(tok::less)) {
    Diag(InterfaceLoc, diag::err_safecxx_interface_template);
    DS.SetTypeSpecError();
    SkipUntil(tok::semi, StopBeforeMatch);
    return;
  }
  if (TemplateInfo.Kind == ParsedTemplateKind::Template) {
    // template<class T> interface I { ... } is the class template
    // template<class T> struct I { I() = delete; interface interface { ... }; }
    Token Name = Tok;
    CachedTokens Toks;
    auto Add = [&](tok::TokenKind Kind, IdentifierInfo *II = nullptr) {
      Token T;
      T.startToken();
      T.setKind(Kind);
      T.setLocation(Name.getLocation());
      if (II) {
        T.setIdentifierInfo(II);
        T.setLength(Name.getLength());
      }
      Toks.push_back(T);
    };
    Toks.push_back(Name);
    Add(tok::l_brace);
    Toks.push_back(Name);
    Add(tok::l_paren);
    Add(tok::r_paren);
    Add(tok::equal);
    Add(tok::kw_delete);
    Add(tok::semi);
    Add(tok::identifier, Ident_interface);
    Add(tok::identifier, Ident_interface);
    ConsumeToken();
    if (!ConsumeAndStoreUntil(tok::l_brace, Toks, /*StopAtSemi=*/true) ||
        !ConsumeAndStoreUntil(tok::r_brace, Toks, /*StopAtSemi=*/false)) {
      Diag(Tok, diag::err_expected) << tok::l_brace;
      DS.SetTypeSpecError();
      return;
    }
    Add(tok::semi);
    Add(tok::r_brace);
    Toks.push_back(Tok);
    PP.EnterTokenStream(Toks, TokenStreamMode::Reinject);
    PP.Lex(Tok);
    ParseClassSpecifier(tok::kw_struct, InterfaceLoc, DS, TemplateInfo, AS,
                        /*EnteringContext=*/true, DSC, Attributes);
    return;
  }

  // interface I { ... } is the class template
  // template <class self_type> struct I { ... }.
  TemplateParameterDepthRAII CurTemplateDepthTracker(TemplateParameterDepth);
  ParseScope TemplateParmScope(this, Scope::TemplateParamScope);
  NamedDecl *SelfParam = Actions.ActOnSafeCxxInterfaceSelfParameter(
      getCurScope(), InterfaceLoc, CurTemplateDepthTracker.getDepth());
  TemplateParameterLists ParamLists;
  ParamLists.push_back(Actions.ActOnTemplateParameterList(
      CurTemplateDepthTracker.getDepth(), /*ExportLoc=*/SourceLocation(),
      InterfaceLoc, InterfaceLoc, SelfParam, InterfaceLoc,
      /*RequiresClause=*/nullptr));
  ++CurTemplateDepthTracker;
  ParsedTemplateInfo InterfaceInfo(&ParamLists, /*isSpecialization=*/false);

  Actions.SafeCxxDeclaringInterface = true;
  ParseClassSpecifier(tok::kw_struct, InterfaceLoc, DS, InterfaceInfo, AS,
                      /*EnteringContext=*/true, DSC, Attributes);
  Actions.SafeCxxDeclaringInterface = false;
}

TemplateName Parser::ParseSafeCxxInterfaceName(CXXScopeSpec &SS,
                                               SourceLocation &NameLoc,
                                               SourceLocation &EndLoc) {
  if (ParseOptionalCXXScopeSpecifier(SS, /*ObjectType=*/nullptr,
                                     /*ObjectHasErrors=*/false,
                                     /*EnteringContext=*/false) ||
      SS.isInvalid())
    return TemplateName();
  if (Tok.is(tok::annot_template_id)) {
    TemplateIdAnnotation *TemplateId = takeTemplateIdAnnotation(Tok);
    NameLoc = TemplateId->TemplateNameLoc;
    EndLoc = TemplateId->RAngleLoc;
    ConsumeAnnotationToken();
    ASTTemplateArgsPtr Args(TemplateId->getTemplateArgs(), TemplateId->NumArgs);
    if (TemplateId->isInvalid() ||
        Actions.ActOnCXXNestedNameSpecifier(
            getCurScope(), SS, TemplateId->TemplateKWLoc, TemplateId->Template,
            NameLoc, TemplateId->LAngleLoc, Args, EndLoc, EndLoc,
            /*EnteringContext=*/false))
      return TemplateName();
    return Actions.ActOnSafeCxxInterfaceTemplateId(SS, NameLoc);
  }
  if (Tok.isNot(tok::identifier)) {
    Diag(Tok, diag::err_expected) << tok::identifier;
    return TemplateName();
  }
  IdentifierInfo *Name = Tok.getIdentifierInfo();
  EndLoc = NameLoc = ConsumeToken();
  return Actions.ActOnSafeCxxImplInterfaceName(getCurScope(), SS, Name,
                                               NameLoc);
}

void Parser::ParseSafeCxxImplSpecifier(DeclSpec &DS,
                                       ParsedTemplateInfo &TemplateInfo,
                                       AccessSpecifier AS, DeclSpecContext DSC,
                                       ParsedAttributes &Attributes) {
  SourceLocation ImplLoc = ConsumeToken();
  auto Fail = [&] {
    DS.SetTypeSpecError();
    if (Tok.is(tok::l_brace)) {
      ConsumeBrace();
      SkipUntil(tok::r_brace);
    } else {
      SkipUntil(tok::semi, StopBeforeMatch);
    }
  };

  SourceLocation SelfLoc = Tok.getLocation();
  TypeResult Self;
  {
    // In 'impl X : I', the ':' ends the type.
    ColonProtectionRAIIObject X(*this);
    Self = ParseTypeName();
  }
  if (Self.isInvalid()) {
    Fail();
    return;
  }
  if (!TryConsumeToken(tok::colon)) {
    Diag(Tok, diag::err_expected) << tok::colon;
    Fail();
    return;
  }
  CXXScopeSpec SS;
  SourceLocation NameLoc, EndLoc;
  TemplateName Interface = ParseSafeCxxInterfaceName(SS, NameLoc, EndLoc);
  if (Interface.isNull()) {
    Fail();
    return;
  }
  if (Tok.isNot(tok::l_brace)) {
    Diag(Tok, diag::err_expected) << tok::l_brace;
    Fail();
    return;
  }

  // The class is the specialization impl<X, I>, named by a template-id put
  // in front of the '{'.
  // The interface argument names the template itself, without the qualifier
  // it was written with: the resolved template name carries none. A
  // dependent name ('from<T>::conv') is its qualifier and identifier, so it
  // keeps the qualifier.
  ClassTemplateDecl *ImplTemplate = Actions.getSafeCxxImplTemplate();
  CXXScopeSpec NoQualifier;
  ParsedTemplateArgument Args[] = {
      ParsedTemplateArgument(ParsedTemplateArgument::Type,
                             Self.get().getAsOpaquePtr(), SelfLoc),
      ParsedTemplateArgument(
          /*TemplateKwLoc=*/SourceLocation(),
          Interface.getAsDependentTemplateName() ? SS : NoQualifier,
          TemplateTy::make(Interface), NameLoc)};
  TemplateIdAnnotation *TemplateId = TemplateIdAnnotation::Create(
      /*TemplateKWLoc=*/SourceLocation(), ImplLoc,
      ImplTemplate->getIdentifier(), OO_None,
      TemplateTy::make(TemplateName(ImplTemplate)), TNK_Type_template, SelfLoc,
      NameLoc, Args, /*ArgsInvalid=*/false, TemplateIds);
  Token Annot;
  Annot.startToken();
  Annot.setKind(tok::annot_template_id);
  Annot.setLocation(ImplLoc);
  Annot.setAnnotationEndLoc(NameLoc);
  Annot.setAnnotationValue(TemplateId);
  UnconsumeToken(Annot);

  // Without a template header, the impl is an explicit specialization.
  if (TemplateInfo.Kind == ParsedTemplateKind::NonTemplate) {
    ParseScope TemplateParmScope(this, Scope::TemplateParamScope);
    TemplateParameterLists ParamLists;
    ParamLists.push_back(Actions.ActOnTemplateParameterList(
        TemplateParameterDepth, /*ExportLoc=*/SourceLocation(), ImplLoc,
        ImplLoc, {}, ImplLoc, /*RequiresClause=*/nullptr));
    ParsedTemplateInfo ExplicitInfo(&ParamLists, /*isSpecialization=*/true,
                                    /*lastParameterListWasEmpty=*/true);
    ParseClassSpecifier(tok::kw_struct, ImplLoc, DS, ExplicitInfo, AS,
                        /*EnteringContext=*/true, DSC, Attributes);
    return;
  }
  ParseClassSpecifier(tok::kw_struct, ImplLoc, DS, TemplateInfo, AS,
                      /*EnteringContext=*/true, DSC, Attributes);
}

bool Parser::isSafeCxxTupleTypeAhead() {
  assert(Tok.is(tok::l_paren) && "a tuple type begins with '('");

  // A tuple type is '()' or has a comma directly inside its parentheses.
  // Look for one without annotating anything first: the tentative parse
  // below turns names into type annotations, which a declarator such as a
  // constructor's '(Foo)(int)' must still see as identifiers.
  if (NextToken().isNot(tok::r_paren)) {
    unsigned Depth = 0;
    bool SawComma = false;
    for (unsigned I = 1;; ++I) {
      const Token &T = GetLookAheadToken(I);
      if (T.isOneOf(tok::l_paren, tok::l_square, tok::l_brace)) {
        ++Depth;
      } else if (T.isOneOf(tok::r_paren, tok::r_square, tok::r_brace)) {
        if (Depth == 0)
          break;
        --Depth;
      } else if (T.isOneOf(tok::semi, tok::eof)) {
        return false;
      } else if (T.is(tok::comma) && Depth == 0) {
        SawComma = true;
        break;
      }
    }
    if (!SawComma)
      return false;
  }

  // Reverting does not restore PrevTokLocation, which the annotators use to
  // tell a type from a call or subscript.
  llvm::SaveAndRestore SavePrevTok(PrevTokLocation);
  RevertingTentativeParsingAction PA(*this);
  ConsumeParen();
  if (Tok.is(tok::r_paren))
    return true; // '()'

  for (unsigned Count = 1;; ++Count) {
    // type-specifier-seq
    TPResult TPR = isCXXDeclarationSpecifier(ImplicitTypenameContext::No);
    if (TPR == TPResult::False || TPR == TPResult::Error)
      return false;
    do {
      if (TryConsumeDeclarationSpecifier() == TPResult::Error)
        return false;
      TPR = isCXXDeclarationSpecifier(ImplicitTypenameContext::No);
      if (TPR == TPResult::Error)
        return false;
    } while (TPR != TPResult::False);

    // abstract-declarator[opt] '...'[opt]
    TPR = TryParseDeclarator(/*mayBeAbstract=*/true,
                             /*mayHaveIdentifier=*/false);
    if (TPR == TPResult::False || TPR == TPResult::Error)
      return false;
    TryConsumeToken(tok::ellipsis);

    // '(T)' is a parenthesized type; a tuple needs a comma.
    if (Tok.is(tok::r_paren))
      return Count > 1;
    if (!TryConsumeToken(tok::comma))
      return false;
    if (Tok.is(tok::r_paren))
      return true; // '(T, )'
  }
}

bool Parser::isSafeCxxPrevTokenTypeEnd() {
  // An identifier or simple type keyword ('T (int, int)', 'int (int, int)'),
  // or the last token of a template-id, decltype, tuple or array type ('>',
  // ')', ']'). Annotation tokens are recorded by their last token, so lexing
  // the source at PrevTokLocation classifies them too.
  SourceManager &SM = PP.getSourceManager();
  if (PrevTokLocation.isInvalid() || PrevTokLocation == SafeCxxAttributeEndLoc)
    return false;
  Token Prev;
  if (Lexer::getRawToken(SM.getSpellingLoc(PrevTokLocation), Prev, SM,
                         getLangOpts(), /*IgnoreWhiteSpace=*/true))
    return false;
  if (Prev.is(tok::raw_identifier)) {
    IdentifierInfo *II = PP.getIdentifierInfo(Prev.getRawIdentifier());
    Prev.setIdentifierInfo(II);
    Prev.setKind(II->getTokenID());
    return Prev.is(tok::identifier) ||
           Prev.isOneOf(tok::kw_auto, tok::kw_operator) ||
           Prev.isSimpleTypeSpecifier(getLangOpts());
  }
  return Prev.isOneOf(tok::greater, tok::greatergreater, tok::r_paren,
                      tok::r_square);
}

bool Parser::isSafeCxxArrayTypeAhead() {
  assert(Tok.is(tok::l_square) && "an array type begins with '['");

  // An array type has a ';' directly inside its brackets. Look for one
  // without annotating anything first, as for tuple types.
  unsigned Depth = 0;
  for (unsigned I = 1;; ++I) {
    const Token &T = GetLookAheadToken(I);
    if (T.isOneOf(tok::l_paren, tok::l_square, tok::l_brace)) {
      ++Depth;
    } else if (T.isOneOf(tok::r_paren, tok::r_square, tok::r_brace)) {
      if (Depth == 0)
        return false;
      --Depth;
    } else if (T.is(tok::eof)) {
      return false;
    } else if (T.is(tok::semi) && Depth == 0) {
      break;
    }
  }

  // '[' type-id ';'
  // Reverting does not restore PrevTokLocation, which the annotators use to
  // tell a type from a call or subscript.
  llvm::SaveAndRestore SavePrevTok(PrevTokLocation);
  RevertingTentativeParsingAction PA(*this);
  ConsumeBracket();
  TPResult TPR = isCXXDeclarationSpecifier(ImplicitTypenameContext::No);
  if (TPR == TPResult::False || TPR == TPResult::Error)
    return false;
  do {
    if (TryConsumeDeclarationSpecifier() == TPResult::Error)
      return false;
    TPR = isCXXDeclarationSpecifier(ImplicitTypenameContext::No);
    if (TPR == TPResult::Error)
      return false;
  } while (TPR != TPResult::False);
  TPR = TryParseDeclarator(/*mayBeAbstract=*/true,
                           /*mayHaveIdentifier=*/false);
  if (TPR == TPResult::False || TPR == TPResult::Error)
    return false;
  return Tok.is(tok::semi);
}

bool Parser::TryAnnotateSafeCxxArrayType(bool NoTypeYet) {
  if (Tok.isNot(tok::l_square) || !isSafeCxxBorrowCaret(Tok.getLocation()))
    return false;
  if (!NoTypeYet && isSafeCxxPrevTokenTypeEnd())
    return false;
  if (!isSafeCxxArrayTypeAhead())
    return false;

  SourceLocation StartLoc = Tok.getLocation();
  BalancedDelimiterTracker Brackets(*this, tok::l_square);
  Brackets.consumeOpen();
  TypeResult Element = ParseTypeName();
  ExpectAndConsume(tok::semi);
  // '[' type-id ';' 'dyn' ']' is a slice type.
  ExprResult Size;
  bool IsSlice = Tok.is(tok::identifier) &&
                 Tok.getIdentifierInfo()->isStr("dyn") &&
                 NextToken().is(tok::r_square);
  if (IsSlice) {
    ConsumeToken();
  } else {
    GreaterThanIsOperatorScope G(GreaterThanIsOperator, true);
    Size = ParseConstantExpression();
  }
  // The annotation ends at the last token consumed, which is not a ']' when
  // the ']' is missing.
  SourceLocation EndLoc =
      Brackets.consumeClose() ? PrevTokLocation : Brackets.getCloseLocation();

  TypeResult Array = true;
  if (IsSlice && Element.isUsable())
    Array = Actions.ActOnSafeCxxSliceType(Brackets.getOpenLocation(),
                                          Element.get(), EndLoc);
  else if (!IsSlice && Element.isUsable() && Size.isUsable())
    Array = Actions.ActOnSafeCxxArrayType(Brackets.getOpenLocation(),
                                          Element.get(), Size.get(), EndLoc);

  // Replace the tokens with the annotation, as for decltype.
  if (PP.isBacktrackEnabled())
    PP.RevertCachedTokens(1);
  else
    PP.EnterToken(Tok, /*IsReinject=*/true);
  Tok.setKind(tok::annot_typename);
  setTypeAnnotation(Tok, Array);
  Tok.setAnnotationEndLoc(EndLoc);
  Tok.setLocation(StartLoc);
  PP.AnnotateCachedTokens(Tok);
  return true;
}

bool Parser::isSafeCxxDynTypeStart() {
  return isSafeCxxKeyword(Tok, Ident_dyn) &&
         NextToken().isOneOf(tok::identifier, tok::coloncolon,
                             tok::annot_cxxscope) &&
         Actions.isSafeCxxContextualKeyword(getCurScope(), Ident_dyn,
                                            Tok.getLocation());
}

bool Parser::TryAnnotateSafeCxxDynType() {
  if (!isSafeCxxDynTypeStart())
    return false;

  SourceLocation StartLoc = ConsumeToken();
  SourceLocation NameLoc = StartLoc, EndLoc = StartLoc;
  auto ParseInterfaceName = [&]() -> TemplateName {
    CXXScopeSpec SS;
    return ParseSafeCxxInterfaceName(SS, NameLoc, EndLoc);
  };

  TemplateName Interface = ParseInterfaceName();
  bool Invalid = Interface.isNull();
  SourceLocation InterfaceLoc = NameLoc;
  bool Send = false, Sync = false;
  while (Tok.is(tok::plus) &&
         NextToken().isOneOf(tok::identifier, tok::coloncolon)) {
    ConsumeToken();
    // 'send' and 'sync' are std2's, which need not be visible.
    if (Tok.is(tok::identifier) && NextToken().isNot(tok::coloncolon) &&
        (Tok.getIdentifierInfo()->isStr("send") ||
         Tok.getIdentifierInfo()->isStr("sync"))) {
      (Tok.getIdentifierInfo()->isStr("send") ? Send : Sync) = true;
      EndLoc = ConsumeToken();
      continue;
    }
    TemplateName Marker = ParseInterfaceName();
    if (Marker.isNull() ||
        !Actions.ActOnSafeCxxDynMarker(Marker, NameLoc, Send, Sync))
      Invalid = true;
    if (Marker.isNull())
      break;
  }

  TypeResult Dyn = true;
  if (!Invalid)
    Dyn = Actions.ActOnSafeCxxDynType(StartLoc, Interface, InterfaceLoc, Send,
                                      Sync, EndLoc);
  else
    // The annotation ends at the last token consumed, which is not a name
    // when what follows a '::' or a '+' is missing or unknown.
    EndLoc = PrevTokLocation;

  // Replace the tokens with the annotation, as for decltype.
  if (PP.isBacktrackEnabled())
    PP.RevertCachedTokens(1);
  else
    PP.EnterToken(Tok, /*IsReinject=*/true);
  Tok.setKind(tok::annot_typename);
  setTypeAnnotation(Tok, Dyn);
  Tok.setAnnotationEndLoc(EndLoc);
  Tok.setLocation(StartLoc);
  PP.AnnotateCachedTokens(Tok);
  return true;
}

bool Parser::TryAnnotateSafeCxxTupleType(bool NoTypeYet) {
  if (Tok.isNot(tok::l_paren) || !isSafeCxxBorrowCaret(Tok.getLocation()))
    return false;
  if (!NoTypeYet && isSafeCxxPrevTokenTypeEnd())
    return false;
  if (!isSafeCxxTupleTypeAhead())
    return false;

  SourceLocation StartLoc = Tok.getLocation();
  BalancedDelimiterTracker Parens(*this, tok::l_paren);
  Parens.consumeOpen();
  SmallVector<ParsedType, 4> Elements;
  bool Invalid = false;
  while (Tok.isNot(tok::r_paren)) {
    TypeResult Element = ParseTypeName();
    if (Tok.is(tok::ellipsis)) {
      SourceLocation EllipsisLoc = ConsumeToken();
      if (Element.isUsable())
        Element = Actions.ActOnPackExpansion(Element.get(), EllipsisLoc);
    }
    if (Element.isUsable())
      Elements.push_back(Element.get());
    else
      Invalid = true;
    if (!TryConsumeToken(tok::comma))
      break;
  }
  // The annotation ends at the last token consumed, which is not a ')' when
  // the ')' is missing.
  SourceLocation EndLoc =
      Parens.consumeClose() ? PrevTokLocation : Parens.getCloseLocation();

  TypeResult Tuple = true;
  if (!Invalid)
    Tuple = Actions.ActOnSafeCxxTupleType(Parens.getOpenLocation(), Elements,
                                          EndLoc);

  // Replace the tokens with the annotation, as for decltype.
  if (PP.isBacktrackEnabled())
    PP.RevertCachedTokens(1);
  else
    PP.EnterToken(Tok, /*IsReinject=*/true);
  Tok.setKind(tok::annot_typename);
  setTypeAnnotation(Tok, Tuple);
  Tok.setAnnotationEndLoc(EndLoc);
  Tok.setLocation(StartLoc);
  PP.AnnotateCachedTokens(Tok);
  return true;
}

StmtResult Parser::ParseUnsafeBlock() {
  assert(isSafeCxxKeyword(Tok, Ident_unsafe) && NextToken().is(tok::l_brace));
  SourceLocation UnsafeLoc = ConsumeToken();

  BalancedDelimiterTracker T(*this, tok::l_brace);
  if (T.consumeOpen())
    return StmtError();

  // The unsafe-block does not open a scope, so its statements are parsed in
  // the enclosing scope and compound statement.
  StmtVector Stmts;
  while (!tryParseMisplacedModuleImport() && Tok.isNot(tok::r_brace) &&
         Tok.isNot(tok::eof)) {
    if (Tok.is(tok::annot_pragma_unused)) {
      HandlePragmaUnused();
      continue;
    }
    if (ConsumeNullStmt(Stmts))
      continue;
    StmtResult R =
        ParseStatementOrDeclaration(Stmts, ParsedStmtContext::Compound);
    if (R.isUsable())
      Stmts.push_back(R.get());
  }

  if (T.consumeClose())
    return StmtError();

  return Actions.ActOnUnsafeStmt(UnsafeLoc, T.getOpenLocation(), Stmts,
                                 T.getCloseLocation());
}

NamedDecl *
Parser::ParseSafeCxxInterfaceConstrainedParameter(unsigned Depth,
                                                  unsigned Position) {
  if (!isSafeCxxBorrowCaret(Tok.getLocation()))
    return nullptr;
  // The shape '[::] (identifier ::)* identifier identifier' followed by the
  // end of the parameter or its default argument.
  unsigned I = 0;
  if (GetLookAheadToken(I).is(tok::coloncolon))
    ++I;
  while (GetLookAheadToken(I).is(tok::identifier) &&
         GetLookAheadToken(I + 1).is(tok::coloncolon))
    I += 2;
  if (!GetLookAheadToken(I).is(tok::identifier))
    return nullptr;
  // A parameter pack has '...' between the interface and the name.
  auto IsNameAt = [&](unsigned At) {
    if (GetLookAheadToken(At).is(tok::ellipsis))
      ++At;
    return GetLookAheadToken(At).is(tok::identifier) &&
           GetLookAheadToken(At + 1).isOneOf(tok::comma, tok::greater,
                                             tok::greatergreater, tok::equal);
  };
  // What follows the arguments of 'from<int> T' is looked at once they are
  // parsed.
  bool HasTemplateArgs = GetLookAheadToken(I + 1).is(tok::less);
  if (!HasTemplateArgs && !IsNameAt(I + 1))
    return nullptr;

  TentativeParsingAction TPA(*this);
  CXXScopeSpec SS;
  TemplateName Interface;
  SourceLocation KeyLoc = Tok.getLocation();
  if (!ParseOptionalCXXScopeSpecifier(SS, /*ObjectType=*/nullptr,
                                      /*ObjectHasErrors=*/false,
                                      /*EnteringContext=*/false) &&
      !SS.isInvalid()) {
    if (Tok.is(tok::annot_template_id)) {
      const TemplateIdAnnotation *TemplateId = takeTemplateIdAnnotation(Tok);
      if (!TemplateId->isInvalid() && TemplateId->Template && IsNameAt(1) &&
          isSafeCxxInterfaceTemplate(
              TemplateId->Template.get().getAsTemplateDecl())) {
        SourceLocation EndLoc;
        Interface = ParseSafeCxxInterfaceName(SS, KeyLoc, EndLoc);
      }
    } else if (Tok.is(tok::identifier) && !HasTemplateArgs) {
      UnqualifiedId Name;
      Name.setIdentifier(Tok.getIdentifierInfo(), Tok.getLocation());
      TemplateTy Template;
      bool MemberOfUnknownSpecialization = false;
      if (Actions.isTemplateName(getCurScope(), SS,
                                 /*hasTemplateKeyword=*/false, Name,
                                 /*ObjectType=*/ParsedType(),
                                 /*EnteringContext=*/false, Template,
                                 MemberOfUnknownSpecialization,
                                 /*AllowTypoCorrection=*/false) ==
              TNK_Type_template &&
          Template && isSafeCxxInterface(Template.get().getAsTemplateDecl())) {
        Interface = TemplateName(Template.get().getAsTemplateDecl());
        KeyLoc = ConsumeToken();
      }
    }
  }
  if (Interface.isNull()) {
    TPA.Revert();
    return nullptr;
  }
  TPA.Commit();
  SourceLocation EllipsisLoc;
  TryConsumeToken(tok::ellipsis, EllipsisLoc);
  IdentifierInfo *ParamName = Tok.getIdentifierInfo();
  SourceLocation NameLoc = ConsumeToken();

  SourceLocation EqualLoc;
  ParsedType DefaultArg;
  if (TryConsumeToken(tok::equal, EqualLoc)) {
    TemplateParameterDepthRAII CurTemplateDepthTracker(TemplateParameterDepth);
    ++CurTemplateDepthTracker;
    DefaultArg =
        ParseTypeName(/*Range=*/nullptr, DeclaratorContext::TemplateTypeArg)
            .get();
  }

  NamedDecl *NewDecl = Actions.ActOnTypeParameter(
      getCurScope(), /*Typename=*/false, EllipsisLoc, KeyLoc, ParamName,
      NameLoc, Depth, Position, EqualLoc, DefaultArg,
      /*HasTypeConstraint=*/false);
  if (auto *Param = dyn_cast_or_null<TemplateTypeParmDecl>(NewDecl))
    SafeCxxInterfaceConstraints.push_back({Param, Interface, KeyLoc});
  return NewDecl;
}

ExprResult Parser::buildSafeCxxPrefixExpression(
    SourceLocation OpLoc, ExprResult Operand,
    llvm::function_ref<ExprResult(Expr *)> Build) {
  if (Operand.isInvalid())
    return Operand;
  ExprResult Res = Build(Operand.get());
  if (Res.isInvalid())
    return Actions.CreateRecoveryExpr(OpLoc, Operand.get()->getEndLoc(),
                                      Operand.get());
  return Res;
}

ExprResult Parser::ParseSafeCxxAddrOfOperand(SourceLocation OpLoc, bool IsAddr,
                                             bool IsConst) {
  return buildSafeCxxPrefixExpression(
      OpLoc,
      ParseCastExpression(CastParseKind::AnyCastExpr,
                          /*isAddressOfOperand=*/true),
      [&](Expr *Arg) {
        return Actions.BuildSafeCxxAddrOf(OpLoc, Arg, IsAddr, IsConst);
      });
}

ExprResult Parser::ParseSafeCxxBorrowExpression() {
  SourceLocation CaretLoc = ConsumeToken();
  bool IsShared = TryConsumeToken(tok::kw_const);
  return buildSafeCxxPrefixExpression(
      CaretLoc, ParseCastExpression(CastParseKind::AnyCastExpr),
      [&](Expr *Arg) {
        return Actions.ActOnBorrowExpr(CaretLoc, IsShared, Arg);
      });
}

bool Parser::ParseSafeCxxPrefixKeyword(
    ExprResult &Res, TypoCorrectionTypeBehavior CorrectionBehavior) {
  if (isSafeCxxAddrKeyword()) {
    SourceLocation AddrLoc = ConsumeToken();
    bool IsConst = TryConsumeToken(tok::kw_const);
    Res = ParseSafeCxxAddrOfOperand(AddrLoc, /*IsAddr=*/true, IsConst);
    return true;
  }
  if (isSafeCxxRelocationKeyword()) {
    bool IsDrop = Tok.getIdentifierInfo() == Ident_drp;
    bool IsCopy = Tok.getIdentifierInfo() == Ident_cpy;
    SourceLocation OpLoc = ConsumeToken();
    Res = buildSafeCxxPrefixExpression(
        OpLoc, ParseCastExpression(CastParseKind::AnyCastExpr), [&](Expr *Arg) {
          return IsCopy ? Actions.BuildSafeCxxCopy(OpLoc, Arg)
                        : Actions.BuildSafeCxxRelocation(OpLoc, Arg, IsDrop);
        });
    return true;
  }
  if (isSafeCxxMutKeyword()) {
    // The primary expression of the operand is marked when it has been parsed
    // (see ParseCastExpression), so that the postfix and unary operators
    // applied to it, and the conversion of the result, see an object in the
    // mutable context.
    SourceLocation MutLoc = ConsumeToken();
    SafeCxxMutContextReset Outer(*this);
    SafeCxxMutLoc = MutLoc;
    SafeCxxMutOperandLoc = Tok.getLocation();
    // 'mut' has been consumed, so a missing operand is diagnosed here rather
    // than reported through NotCastExpr.
    Res = ParseCastExpression(CastParseKind::AnyCastExpr,
                              /*isAddressOfOperand=*/false, CorrectionBehavior);
    return true;
  }
  return false;
}

ExprResult Parser::ParseSafeCxxChoiceDotExpression() {
  SourceLocation DotLoc = ConsumeToken();
  IdentifierInfo *Name = Tok.getIdentifierInfo();
  SourceLocation NameLoc = ConsumeToken();
  SourceLocation LParenLoc, RParenLoc;
  ExprVector Args;
  if (Tok.is(tok::l_paren)) {
    BalancedDelimiterTracker T(*this, tok::l_paren);
    T.consumeOpen();
    if (Tok.isNot(tok::r_paren) && ParseExpressionList(Args)) {
      T.skipToEnd();
      return ExprError();
    }
    if (T.consumeClose())
      return ExprError();
    LParenLoc = T.getOpenLocation();
    RParenLoc = T.getCloseLocation();
  }
  return Actions.ActOnSafeCxxChoiceDotExpr(DotLoc, Name, NameLoc, LParenLoc,
                                           Args, RParenLoc);
}

ExprResult Parser::ParseSafeCxxSafeExpression() {
  SourceLocation KeyLoc = ConsumeToken();
  BalancedDelimiterTracker T(*this, tok::l_paren);
  T.consumeOpen();
  // The operand is unevaluated, like the operand of noexcept.
  EnterExpressionEvaluationContext Unevaluated(
      Actions, Sema::ExpressionEvaluationContext::Unevaluated);
  ExprResult Res = ParseExpression();
  T.consumeClose();
  if (Res.isInvalid())
    return Res;
  return Actions.ActOnSafeExpr(KeyLoc, T.getOpenLocation(), Res.get(),
                               T.getCloseLocation());
}

ExprResult Parser::ParseSafeCxxTypeTraitSuffix(DeclSpec &DS) {
  Declarator DeclaratorInfo(DS, ParsedAttributesView::none(),
                            DeclaratorContext::TypeName);
  TypeResult Ty = Actions.ActOnTypeName(DeclaratorInfo);
  ConsumeToken(); // '~'
  IdentifierInfo *Trait = Tok.getIdentifierInfo();
  SourceLocation EndLoc = ConsumeToken();
  if (Ty.isInvalid())
    return ExprError();
  return Actions.ActOnSafeCxxTypeTraitSuffix(DS.getBeginLoc(), Ty.get(), Trait,
                                             EndLoc);
}

ExprResult Parser::ParseSafeCxxFormat(Expr *LHS, StringLiteral *Format) {
  ConsumeToken(); // '.'
  ConsumeToken(); // 'format'
  BalancedDelimiterTracker Parens(*this, tok::l_paren);
  Parens.consumeOpen();
  ExprVector Args;
  // The arguments are evaluated at compile time.
  EnterExpressionEvaluationContext ConstantEvaluated(
      Actions, Sema::ExpressionEvaluationContext::ConstantEvaluated);
  if (Tok.isNot(tok::r_paren) && ParseExpressionList(Args)) {
    Parens.skipToEnd();
    return ExprError();
  }
  if (Parens.consumeClose())
    return ExprError();
  return Actions.BuildSafeCxxFormat(
      Format, Args, SourceRange(LHS->getBeginLoc(), Parens.getCloseLocation()));
}

bool Parser::ParseSafeCxxPostfixSuffix(ExprResult &LHS) {
  if (!Tok.isOneOf(tok::amp, tok::caret, tok::period, tok::tilde,
                   tok::identifier) ||
      !isSafeCxxBorrowCaret(Tok.getLocation()))
    return false;

  // Applies \p Build to the operand, whose parentheses may still be a list.
  auto BuildOnOperand = [&](llvm::function_ref<ExprResult(Expr *)> Build) {
    if (!LHS.isInvalid())
      LHS = Actions.MaybeConvertParenListExprToParenExpr(getCurScope(),
                                                         LHS.get());
    if (!LHS.isInvalid())
      LHS = Build(LHS.get());
  };

  // Postfix '&' or '^' before '.' or '->': the member access sees its object
  // in the mutable context, as '(mut x).f()' would. ('x ^ .5' lexes '.5' as
  // one number, so '^' then '.' is never an operator.)
  if (Tok.isOneOf(tok::amp, tok::caret) &&
      NextToken().isOneOf(tok::period, tok::arrow)) {
    ConsumeToken();
    BuildOnOperand([&](Expr *E) {
      return Actions.BuildSafeCxxMutExpr(E->getBeginLoc(), E);
    });
    return true;
  }

  // Postfix 'rel' before '.': 'x rel.f()' relocates 'x' into the object of the
  // member access, as '(rel x).f()' would, and 'x rel.(args)' calls the
  // relocated 'x', as '(rel x)(args)' would.
  if (isSafeCxxKeyword(Tok, Ident_rel) && NextToken().is(tok::period)) {
    SourceLocation RelLoc = ConsumeToken();
    BuildOnOperand([&](Expr *E) {
      return Actions.BuildSafeCxxRelocation(RelLoc, E, /*IsDrop=*/false);
    });
    if (NextToken().is(tok::l_paren))
      ConsumeToken(); // '.'; the call is parsed next.
    return true;
  }

  // Slice of a tuple or array: postfix-expression '.' '['
  // constant-expression[opt] ':' constant-expression[opt] ']', a pack of the
  // selected elements. '.[' never begins a member access.
  if (Tok.is(tok::period) && NextToken().is(tok::l_square)) {
    SourceLocation PeriodLoc = ConsumeToken();
    LHS = ParseSafeCxxSlice(LHS, PeriodLoc);
    return true;
  }

  // Compile-time formatting: string-literal '.' 'format' '('
  // expression-list[opt] ')'. A string literal has no members, so this is
  // never a member access.
  if (Tok.is(tok::period) && NextToken().is(tok::identifier) &&
      NextToken().getIdentifierInfo()->isStr("format") &&
      GetLookAheadToken(2).is(tok::l_paren) && LHS.isUsable()) {
    if (auto *Format = dyn_cast<StringLiteral>(LHS.get()->IgnoreParens())) {
      LHS = ParseSafeCxxFormat(LHS.get(), Format);
      return true;
    }
  }

  // Postfix '~length' and '~as_pointer' of an array or slice. No C++
  // postfix-expression is followed by '~'.
  if (Tok.is(tok::tilde) && NextToken().is(tok::identifier)) {
    IdentifierInfo *Name = NextToken().getIdentifierInfo();
    if (Name->isStr("length") || Name->isStr("as_pointer")) {
      SourceLocation OpLoc = ConsumeToken();
      ConsumeToken();
      BuildOnOperand([&](Expr *E) {
        return Actions.BuildUnaryOp(
            getCurScope(), OpLoc,
            Name->isStr("length") ? UO_Length : UO_AsPointer, E);
      });
      return true;
    }
  }
  return false;
}

ExprResult Parser::ParseSafeCxxTupleElement(SmallVectorImpl<Expr *> &Elements,
                                            bool &IsTuple, bool &Invalid) {
  ExprResult E = ParseAssignmentExpression(
      Elements.empty() ? TypoCorrectionTypeBehavior::AllowBoth
                       : TypoCorrectionTypeBehavior::AllowNonTypes);
  // 'args...' expands a pack into elements.
  if (Tok.is(tok::ellipsis) && NextToken().isOneOf(tok::comma, tok::r_paren)) {
    SourceLocation EllipsisLoc = ConsumeToken();
    if (E.isUsable())
      E = Actions.ActOnPackExpansion(E.get(), EllipsisLoc);
    // A slice of a known tuple or array expands right away, and only a tuple
    // can hold its elements.
    bool ExpansionInvalid = false;
    if (E.isUsable() &&
        Actions.ExpandSafeCxxSlicePack(E.get(), Elements, ExpansionInvalid)) {
      IsTuple = true;
      Invalid |= ExpansionInvalid;
      return E;
    }
  }
  if (E.isUsable())
    Elements.push_back(E.get());
  else
    Invalid = true;
  return E;
}

ExprResult
Parser::ParseSafeCxxParenOrTupleExpression(ParenParseOption &ExprType,
                                           BalancedDelimiterTracker &T) {
  InMessageExpressionRAIIObject InMessage(*this, false);
  SourceLocation OpenLoc = T.getOpenLocation();
  ExprResult Result;
  ExprVector Elements;
  bool IsTuple = false;
  bool Invalid = false;

  if (Tok.is(tok::r_paren)) {
    IsTuple = true; // '()', the unit value
  } else if (Tok.is(tok::comma) && NextToken().is(tok::r_paren)) {
    ConsumeToken(); // '(,)'
    IsTuple = true;
  } else {
    Result = ParseSafeCxxTupleElement(Elements, IsTuple, Invalid);
    if (ExprType >= ParenParseOption::FoldExpr &&
        isFoldOperator(Tok.getKind()) && NextToken().is(tok::ellipsis)) {
      ExprType = ParenParseOption::FoldExpr;
      return ParseFoldExpression(Result, T);
    }
    while (Tok.is(tok::comma)) {
      IsTuple = true;
      ConsumeToken();
      if (Tok.is(tok::r_paren))
        break; // a trailing comma, as in '(a, )'
      ParseSafeCxxTupleElement(Elements, IsTuple, Invalid);
    }
  }
  ExprType = ParenParseOption::SimpleExpr;

  if (Invalid)
    return ExprError();
  if (Tok.isNot(tok::r_paren))
    return Result; // The caller diagnoses the missing ')'.
  if (IsTuple)
    return Actions.ActOnSafeCxxTupleExpr(OpenLoc, Elements, Tok.getLocation());
  return Actions.ActOnParenExpr(OpenLoc, Tok.getLocation(), Result.get());
}

void Parser::ParseSafeCxxTypeSpecifierLifetimes(Declarator &D) {
  while (isSafeCxxLifetimeArgStart()) {
    ParsedLifetimeArg Arg;
    if (ParseSafeCxxLifetimeArg(Arg))
      D.getMutableDeclSpec().addLifetimeArg(Arg);
  }
  // The qualifiers of the type can follow its lifetimes: 'S/a const^ p'.
  while (Tok.isOneOf(tok::kw_const, tok::kw_volatile)) {
    const char *PrevSpec = nullptr;
    unsigned DiagID = 0;
    if (D.getMutableDeclSpec().SetTypeQual(
            Tok.is(tok::kw_const) ? DeclSpec::TQ_const : DeclSpec::TQ_volatile,
            Tok.getLocation(), PrevSpec, DiagID, getLangOpts()))
      Diag(Tok, DiagID) << PrevSpec;
    D.SetRangeEnd(ConsumeToken());
  }
}

std::optional<Parser::SafeCxxSelfParameter>
Parser::ParseSafeCxxSelfParameter(DeclSpec &DS) {
  if (!isSafeCxxSelfParameterStart())
    return std::nullopt;
  QualType ClassTy = Actions.getSafeCxxSelfClassType();
  if (ClassTy.isNull())
    return std::nullopt;

  SafeCxxSelfParameter Self;
  const PrintingPolicy &Policy = Actions.getPrintingPolicy();
  const char *PrevSpec = nullptr;
  unsigned DiagID = 0;
  SourceLocation Start = Tok.getLocation();
  SourceLocation ConstLoc;
  if (Tok.is(tok::kw_const))
    ConstLoc = ConsumeToken();
  Self.Loc = ConsumeToken();
  if (Tok.is(tok::kw_const))
    ConstLoc = ConsumeToken();
  Self.EndLoc = PrevTokLocation;
  DS.SetTypeSpecType(DeclSpec::TST_typename, Self.Loc, PrevSpec, DiagID,
                     ParsedType::make(ClassTy), Policy);
  if (ConstLoc.isValid())
    DS.SetTypeQual(DeclSpec::TQ_const, ConstLoc, PrevSpec, DiagID,
                   getLangOpts());
  DS.SetRangeStart(Start);
  DS.SetRangeEnd(Self.EndLoc);
  if (Tok.is(tok::caret)) {
    Self.CaretLoc = ConsumeToken();
    Self.EndLoc = Self.CaretLoc;
    if (isSafeCxxLifetimeArgStart()) {
      ParsedLifetimeArg Arg;
      if (ParseSafeCxxLifetimeArg(Arg))
        Self.Lifetime = Arg;
      Self.EndLoc = PrevTokLocation;
    }
  }
  DS.Finish(Actions, Policy);
  return Self;
}

void Parser::setSafeCxxSelfDeclarator(Declarator &D,
                                      const SafeCxxSelfParameter &Self) {
  D.SetIdentifier(Ident_self, Self.Loc);
  if (Self.CaretLoc.isValid()) {
    DeclaratorChunk Chunk = DeclaratorChunk::getBorrow(
        0, Self.CaretLoc, SourceLocation(), SourceLocation());
    if (Self.Lifetime)
      Chunk.setBorrowLifetime(*Self.Lifetime);
    ParsedAttributes NoAttrs(AttrFactory);
    D.AddTypeInfo(Chunk, std::move(NoAttrs), Self.EndLoc);
  }
  D.SetRangeEnd(Self.EndLoc);
}
