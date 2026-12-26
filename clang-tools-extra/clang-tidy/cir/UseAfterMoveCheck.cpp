//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "UseAfterMoveCheck.h"
#include "../ClangTidyDiagnosticConsumer.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/Basic/SourceManager.h"
#include "clang/CIR/CIRGenerator.h"
#include "clang/CIR/Dialect/Analysis/CIRUseAfterMoveAnalysis.h"

namespace clang::tidy::cir_check {

namespace {

/// Find the full-expression containing E. An initializer shared by several
/// expressions or belonging to a structured binding has no unique owner.
const Expr *getFullExpr(const Expr *E, ASTContext &AST) {
  while (true) {
    DynTypedNodeList Parents = AST.getParents(*E);
    if (Parents.size() == 1)
      if (const auto *Var = Parents[0].get<VarDecl>())
        Parents = AST.getParents(*Var);
    if (Parents.empty() || Parents[0].get<BindingDecl>() ||
        (Parents.size() != 1 && !Parents[0].get<InitListExpr>()))
      return nullptr;
    const auto *Parent = Parents[0].get<Expr>();
    if (!Parent)
      return E;
    E = Parent;
  }
}

/// An argument of a call, counted as the analysis counts them: the object of
/// a member function call, or the object that a constructor initializes,
/// comes first.
struct CallArgument {
  /// The CXXConstructExpr or CallExpr of the call.
  const Expr *Call = nullptr;
  const FunctionDecl *Callee = nullptr;
  /// The argument, or null for the object that a constructor initializes.
  const Expr *Arg = nullptr;
  /// The parameter that the argument initializes, if any.
  const ParmVarDecl *Param = nullptr;
  /// Whether the argument is the object of a member function call.
  bool IsObject = false;
};

} // namespace

/// Map `Event` back to the AST. Return no argument if CIRGen did not emit the
/// call with an operand for each argument, e.g. for a constructor that takes
/// a VTT.
static CallArgument getCallArgument(const cir::CIRGenerator &Generator,
                                    const cir::UseAfterMoveEvent &Event) {
  const Expr *E = Generator.getSourceExpr(Event.call);
  const FunctionDecl *Callee = nullptr;
  const Expr *Object = nullptr;
  ArrayRef<const Expr *> Args;
  // The number of operands before the first of `Args`, and before the
  // operand of the first parameter.
  unsigned ArgsBegin = 0, ParamsBegin = 0;
  if (const auto *Construct = dyn_cast_or_null<CXXConstructExpr>(E)) {
    Callee = Construct->getConstructor();
    Args = {Construct->getArgs(), Construct->getNumArgs()};
    ArgsBegin = ParamsBegin = 1;
  } else if (const auto *Member = dyn_cast_or_null<CXXMemberCallExpr>(E)) {
    Callee = Member->getMethodDecl();
    Object = Member->getImplicitObjectArgument();
    Args = {Member->getArgs(), Member->getNumArgs()};
    ArgsBegin = ParamsBegin = 1;
  } else if (const auto *Call = dyn_cast_or_null<CallExpr>(E)) {
    Callee = Call->getDirectCallee();
    Args = {Call->getArgs(), Call->getNumArgs()};
    // A member operator receives its object as its first argument.
    if (const auto *Method = dyn_cast_or_null<CXXMethodDecl>(Callee))
      ParamsBegin = Method->isImplicitObjectMemberFunction();
  }
  const unsigned Index = Event.argument;
  cir::CallOp CallOp = Event.call;
  if (!E || CallOp.getArgOperands().size() != ArgsBegin + Args.size())
    return {};
  CallArgument Result{E, Callee,
                      Index < ArgsBegin ? Object : Args[Index - ArgsBegin]};
  Result.IsObject = Callee && Index < ParamsBegin && !isa<CXXConstructExpr>(E);
  if (Callee && Index >= ParamsBegin &&
      Index - ParamsBegin < Callee->getNumParams())
    Result.Param = Callee->getParamDecl(Index - ParamsBegin);
  return Result;
}

/// Whether `Arg` is, or points to, an object that is null after a move, as
/// the standard smart pointers are, so that only dereferencing one relies on
/// its value.
static bool isStandardSmartPointer(const Expr *Arg) {
  // The object of a member function call with `->` is a pointer.
  QualType Type = Arg->IgnoreParenImpCasts()->getType();
  if (Type->isPointerType())
    Type = Type->getPointeeType();
  const CXXRecordDecl *Record = Type->getAsCXXRecordDecl();
  if (!Record || !Record->isInStdNamespace() || !Record->getIdentifier())
    return false;
  const StringRef Name = Record->getName();
  return Name == "unique_ptr" || Name == "shared_ptr" || Name == "weak_ptr";
}

/// Whether a call moves from the object that it receives as `A`, by binding
/// it to a non-const rvalue reference to a class. Some members of containers
/// with such a parameter only move from the object if they insert it, and
/// some functions pass the reference on, like `std::get`, which returns it,
/// or `std::forward_as_tuple`.
static bool isMove(const CallArgument &A) {
  if (!A.Param)
    return false;
  const QualType Type = A.Param->getType();
  if (!Type->isRValueReferenceType() ||
      Type.getNonReferenceType().isConstQualified() ||
      !Type.getNonReferenceType()->isRecordType() ||
      Type.getNonReferenceType().isTriviallyCopyableType(
          A.Callee->getASTContext()) ||
      A.Callee->getReturnType()->isRValueReferenceType() ||
      A.Callee->getOverloadedOperator() == OO_Subscript)
    return false;
  const IdentifierInfo *Name = A.Callee->getIdentifier();
  if (!Name)
    return true;
  if (isa<CXXMethodDecl>(A.Callee))
    return !llvm::is_contained({"insert", "emplace", "emplace_hint",
                                "try_emplace", "insert_or_assign"},
                               Name->getName());
  return !A.Callee->isInStdNamespace() || !Name->isStr("forward_as_tuple");
}

/// What a call does with the object that it receives as `A`. Dereferencing
/// the object reads it, even through a non-const operator. A call that takes
/// the object as const also reads it, but only dereferencing a smart pointer
/// relies on its value. Any other call can modify the object.
static cir::CallArgumentEffect classify(const CallArgument &A) {
  if (isMove(A))
    return cir::CallArgumentEffect::Consume;
  const bool SmartPointer = A.Arg && isStandardSmartPointer(A.Arg);
  if (const auto *Method = dyn_cast_or_null<CXXMethodDecl>(A.Callee);
      A.IsObject && Method) {
    const OverloadedOperatorKind Op = Method->getOverloadedOperator();
    if (Op == OO_Arrow || (Op == OO_Star && Method->getNumParams() == 0))
      return cir::CallArgumentEffect::Read;
    if (Method->isConst())
      return SmartPointer && Op != OO_Subscript
                 ? cir::CallArgumentEffect::Inspect
                 : cir::CallArgumentEffect::Read;
  }
  const QualType Pointee =
      A.Param ? A.Param->getType()->getPointeeType() : QualType();
  if (Pointee.isNull() || !Pointee.isConstQualified())
    return cir::CallArgumentEffect::Modify;
  return SmartPointer ? cir::CallArgumentEffect::Inspect
                      : cir::CallArgumentEffect::Read;
}

/// Whether one loop contains both the move and the use.
static bool shareLoop(cir::CallOp Move, cir::CallOp Use) {
  for (mlir::Operation *Parent = Move->getParentOp(); Parent;
       Parent = Parent->getParentOp())
    if (mlir::isa<cir::LoopOpInterface>(Parent) && Parent->isAncestor(Use))
      return true;
  return false;
}

void checkUseAfterMove(const cir::CIRGenerator &Generator, ASTContext &AST,
                       ClangTidyContext &Context) {
  static constexpr llvm::StringLiteral CheckName = "cir-use-after-move";
  const SourceManager &SM = AST.getSourceManager();
  cir::analyzeUseAfterMove(
      Generator.getModule(),
      [&](const cir::UseAfterMoveFinding &Finding) {
        const CallArgument Use = getCallArgument(Generator, Finding.use);
        if (!Use.Arg)
          return false;
        // A smart pointer is null after a move: copying or moving it again
        // does not rely on what it pointed to.
        if (Finding.kind != cir::UseAfterMoveKind::Call &&
            (!Use.Param || isStandardSmartPointer(Use.Arg)))
          return false;

        const Expr *UseExpr = getFullExpr(Use.Call, AST);
        const Expr *UseArg = Use.Arg->IgnoreParenImpCasts();
        const SourceLocation UseLoc = UseArg->getExprLoc();
        if (UseLoc.isInvalid() || !UseExpr)
          return false;

        struct Move {
          const Expr *Arg;
          bool InEarlierIteration;
        };
        SmallVector<Move, 1> Moves;
        for (const cir::UseAfterMoveEvent &Event : Finding.moves) {
          const CallArgument M = getCallArgument(Generator, Event);
          if (!isMove(M))
            return false;
          const bool SameCall = Event.call == Finding.use.call;
          const Expr *MoveExpr = getFullExpr(M.Call, AST);
          if (!MoveExpr || (MoveExpr == UseExpr && !SameCall))
            return false;
          const Expr *MoveArg = M.Arg->IgnoreParenImpCasts();
          // A macro whose body both moves and uses leaves nothing to fix at
          // the place where it is used, unlike code passed to it as arguments.
          if (!SameCall && SM.isMacroBodyExpansion(M.Call->getExprLoc()) &&
              SM.isMacroBodyExpansion(Use.Call->getExprLoc()) &&
              SM.getExpansionLoc(M.Call->getExprLoc()) ==
                  SM.getExpansionLoc(Use.Call->getExprLoc()))
            return false;
          Moves.push_back(
              {MoveArg, (Event.fromEarlierIteration || SameCall) &&
                            shareLoop(Event.call, Finding.use.call)});
        }
        llvm::sort(Moves, [&](const Move &A, const Move &B) {
          return SM.isBeforeInTranslationUnit(A.Arg->getExprLoc(),
                                              B.Arg->getExprLoc());
        });
        // The note can be in the main file even if the use is in a system
        // header, and would then let the warning through.
        if (!Context.getOptions().SystemHeaders.value_or(false) &&
            (SM.isInSystemHeader(UseLoc) || SM.isInSystemMacro(UseLoc)))
          return false;

        static constexpr llvm::StringLiteral Messages[] = {
            "copy of a moved-from object", "move from a moved-from object",
            "use of a moved-from object"};
        Context.diag(CheckName, UseLoc,
                     Messages[static_cast<unsigned>(Finding.kind)])
            << UseArg->getSourceRange();
        for (const Move &M : Moves)
          if (M.Arg->getExprLoc().isValid())
            Context.diag(CheckName, M.Arg->getExprLoc(),
                         M.InEarlierIteration
                             ? "object moved from here in an earlier "
                               "iteration of the loop"
                             : "object moved from here",
                         DiagnosticIDs::Note)
                << M.Arg->getSourceRange();
        return true;
      },
      [&](cir::CallOp Call, unsigned Argument) {
        return classify(getCallArgument(Generator, {Call, Argument}));
      },
      [&](cir::AllocaOp Alloca) { return Generator.getSourceDecl(Alloca); });
}

} // namespace clang::tidy::cir_check
