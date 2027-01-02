//===--- ParseReflect.cpp - C++26 Reflection Parsing ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
//  This file implements parsing for reflection facilities.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/LocInfoType.h"
#include "clang/Basic/DiagnosticParse.h"
#include "clang/Parse/Parser.h"
#include "clang/Parse/RAIIObjectsForParser.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/ParsedTemplate.h"
using namespace clang;

ExprResult Parser::ParseCXXReflectExpression() {
  // TODO(reflection) : support parsing for global namespace,
  // reflection-name, id-expression and remaining supports for
  // type-id (placeholder type, alias template, etc.)
  assert(Tok.is(tok::caretcaret));
  SourceLocation CaretCaretLoc = ConsumeToken();
  SourceLocation OperandLoc = Tok.getLocation();

  TypeSourceInfo *TSI = nullptr;
  {
    // The operand is unevaluated, but not the reflect-expression itself.
    EnterExpressionEvaluationContext Unevaluated(
        Actions, Sema::ExpressionEvaluationContext::Unevaluated);

    if (isCXXTypeId(TentativeCXXTypeIdContext::AsReflectionOperand)) {
      TypeResult TR = ParseTypeName(/*TypeOf=*/nullptr);
      if (TR.isInvalid())
        return ExprError();

      QualType QT = Actions.GetTypeFromParser(TR.get(), &TSI);

      if (QT.isNull())
        return ExprError();

      if (!TSI)
        TSI = Actions.getASTContext().getTrivialTypeSourceInfo(QT, OperandLoc);

      // Only supports builtin types for now
      QT = QT.getCanonicalType().getUnqualifiedType();
      if (!QT.getTypePtr()->isBuiltinType())
        TSI = nullptr;
    }
  }

  if (!TSI) {
    Diag(OperandLoc, diag::err_cannot_reflect_operand);
    return ExprError();
  }
  return Actions.ActOnCXXReflectExpr(CaretCaretLoc, TSI);
}

bool Parser::ParseSpliceSpecifier() {
  assert(Tok.is(tok::l_splice));
  SourceLocation LSplice = ConsumeToken();
  SourceLocation EndLoc;
  SpliceResult SR = SpliceError();

  // C++26 [basic.splice]: The operand is a converted constant expression
  EnterExpressionEvaluationContext ConstantEvaluated(
      Actions, Sema::ExpressionEvaluationContext::ConstantEvaluated);

  ExprResult E = ParseConstantExpressionInExprEvalContext();
  if (E.isInvalid() || E.get()->containsErrors()) {
    SkipUntil(tok::r_splice, StopAtSemi | StopBeforeMatch);
    EndLoc = Tok.is(tok::r_splice) ? ConsumeToken() : PrevTokLocation;
  } else if (Tok.isNot(tok::r_splice)) {
    Diag(Tok, diag::err_expected) << tok::r_splice;
    Diag(LSplice, diag::note_matching) << tok::l_splice;
    EndLoc = PrevTokLocation;
  } else {
    EndLoc = ConsumeToken();
    SR = Actions.ActOnSpliceSpecifier(LSplice, E.get(), EndLoc);
  }

  if (PP.isBacktrackEnabled())
    PP.RevertCachedTokens(1);
  else
    PP.EnterToken(Tok, /*IsReinject=*/true);

  Tok.setKind(tok::annot_splice);
  setSpliceAnnotation(Tok, SR);
  Tok.setLocation(LSplice);
  Tok.setAnnotationEndLoc(EndLoc);
  PP.AnnotateCachedTokens(Tok);

  return SR.isInvalid();
}

void Parser::DiagnoseAndSkipSpliceTemplateArgs() {
  assert(Tok.is(tok::annot_splice) && "expected a splice annotation");
  if (NextToken().isNot(tok::less))
    return;

  SourceLocation SpliceLoc = Tok.getLocation();
  bool SpliceIsInvalid = getSpliceAnnotation(Tok).isInvalid();
  ConsumeAnnotationToken();
  if (!SpliceIsInvalid)
    Diag(SpliceLoc, diag::err_splice_specialization_unsupported)
        << SourceRange(SpliceLoc, Tok.getLocation());

  SourceLocation LAngleLoc, RAngleLoc;
  TemplateArgList TemplateArgs;
  ParseTemplateIdAfterTemplateName(/*ConsumeLastToken=*/false, LAngleLoc,
                                   TemplateArgs, RAngleLoc);

  SourceLocation EndLoc = RAngleLoc;
  if (EndLoc.isInvalid()) {
    EndLoc = PrevTokLocation;
    if (PP.isBacktrackEnabled())
      PP.RevertCachedTokens(1);
    else
      PP.EnterToken(Tok, /*IsReinject=*/true);
  }

  Tok.setKind(tok::annot_splice);
  setSpliceAnnotation(Tok, SpliceError());
  Tok.setLocation(SpliceLoc);
  Tok.setAnnotationEndLoc(EndLoc);
  PP.AnnotateCachedTokens(Tok);
}

TypeResult Parser::ParseCXXSpliceAsType(SourceLocation TypenameKWLoc) {
  assert(Tok.is(tok::annot_splice) && "expected a splice annotation");

  SpliceResult SR = getSpliceAnnotation(Tok);
  ConsumeAnnotationToken();
  if (SR.isInvalid())
    return TypeError();

  return Actions.ActOnCXXSpliceTypeSpecifier(TypenameKWLoc, SR.get());
}
