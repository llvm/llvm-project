//===--- CallUtils.cpp - Shared call emission queries ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/CodeGenUtils/CallUtils.h"
#include "clang/AST/Attr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Basic/TargetCXXABI.h"
#include "clang/Basic/TargetInfo.h"

namespace clang::CodeGenUtils {

CanQual<FunctionProtoType> getFormalType(const CXXMethodDecl *MD) {
  return MD->getType()
      ->getCanonicalTypeUnqualified()
      .getAs<FunctionProtoType>();
}

llvm::FPClassTest getNoFPClassTestMask(const LangOptions &LangOpts) {
  llvm::FPClassTest Mask = llvm::fcNone;
  if (LangOpts.NoHonorInfs)
    Mask |= llvm::fcInf;
  if (LangOpts.NoHonorNaNs)
    Mask |= llvm::fcNan;
  return Mask;
}

bool isArgumentMaybeUndef(const Decl *TargetDecl, unsigned NumRequiredArgs,
                          unsigned ArgNo) {
  const auto *FD = dyn_cast_or_null<FunctionDecl>(TargetDecl);
  if (!FD)
    return false;

  // Assume variadic arguments do not have maybe_undef attribute.
  if (ArgNo >= NumRequiredArgs)
    return false;

  // Check if argument has maybe_undef attribute.
  if (ArgNo < FD->getNumParams()) {
    const ParmVarDecl *Param = FD->getParamDecl(ArgNo);
    if (Param && Param->hasAttr<MaybeUndefAttr>())
      return true;
  }

  return false;
}

bool isConstOnlyWithoutErrno(const Decl *TargetDecl,
                             const LangOptions &LangOpts) {
  const FunctionDecl *FD = dyn_cast<FunctionDecl>(TargetDecl);
  if (LangOpts.MathErrno || !FD)
    return false;

  const ConstAttr *Const = FD->getAttr<ConstAttr>();
  if (!Const || !Const->isImplicit())
    return false;

  unsigned BuiltinID = FD->getBuiltinID();
  if (!BuiltinID)
    return false;

  const ASTContext &Ctx = FD->getASTContext();
  const llvm::Triple &TT = Ctx.getTargetInfo().getTriple();
  return Ctx.BuiltinInfo.isConstWithoutErrnoAndExceptions(BuiltinID) &&
         !Builtin::Context::isConstForTriple(BuiltinID, TT) &&
         TT.supportsMathErrno();
}

EvaluationOrder getCallArgEvaluationOrder(const CallExpr *E) {
  // Note that we allow this to override the order dictated by the calling
  // convention on the MS ABI, which means that parameter destruction order is
  // not necessarily reverse construction order.
  // FIXME: Revisit this based on C++ committee response to unimplementability.
  const auto *OCE = dyn_cast<CXXOperatorCallExpr>(E);
  if (!OCE)
    return EvaluationOrder::Default;

  // C++17 [over.match.oper]p2: the operands are sequenced in the order
  // prescribed for the built-in operator. Assignment evaluates the right
  // operand before the left; the operators below evaluate the left operand
  // before the right. The overloaded call operator sequences the
  // postfix-expression before every argument, but leaves the arguments
  // themselves unsequenced, so it is neither left-to-right nor
  // right-to-left. Every other operator leaves its operands unsequenced.
  switch (OCE->getOperator()) {
  case OO_Equal:
  case OO_PlusEqual:
  case OO_MinusEqual:
  case OO_StarEqual:
  case OO_SlashEqual:
  case OO_PercentEqual:
  case OO_CaretEqual:
  case OO_AmpEqual:
  case OO_PipeEqual:
  case OO_LessLessEqual:
  case OO_GreaterGreaterEqual:
    return EvaluationOrder::ForceRightToLeft;

  case OO_LessLess:
  case OO_GreaterGreater:
  case OO_AmpAmp:
  case OO_PipePipe:
  case OO_Comma:
  case OO_ArrowStar:
  case OO_Subscript:
    return EvaluationOrder::ForceLeftToRight;

  case OO_Call:
    return EvaluationOrder::ForceFirstBeforeRest;

  case OO_New:
  case OO_Delete:
  case OO_Array_New:
  case OO_Array_Delete:
  case OO_Plus:
  case OO_Minus:
  case OO_Star:
  case OO_Slash:
  case OO_Percent:
  case OO_Caret:
  case OO_Amp:
  case OO_Pipe:
  case OO_Tilde:
  case OO_Exclaim:
  case OO_Less:
  case OO_Greater:
  case OO_EqualEqual:
  case OO_ExclaimEqual:
  case OO_LessEqual:
  case OO_GreaterEqual:
  case OO_Spaceship:
  case OO_PlusPlus:
  case OO_MinusMinus:
  case OO_Arrow:
  case OO_Conditional:
  case OO_Coawait:
    return EvaluationOrder::Default;

  case OO_None:
  case NUM_OVERLOADED_OPERATORS:
    llvm_unreachable("not an overloaded operator");
  }
  llvm_unreachable("unhandled overloaded operator kind");
}

bool shouldEvaluateArgsLeftToRight(EvaluationOrder Order,
                                   const TargetCXXABI &ABI) {
  if (Order == EvaluationOrder::ForceFirstBeforeRest)
    Order = EvaluationOrder::Default;
  return ABI.areArgsDestroyedLeftToRightInCallee()
             ? Order == EvaluationOrder::ForceLeftToRight
             : Order != EvaluationOrder::ForceRightToLeft;
}

bool shouldEmitFirstArgFirst(EvaluationOrder Order) {
  return Order == EvaluationOrder::ForceFirstBeforeRest;
}

} // namespace clang::CodeGenUtils
