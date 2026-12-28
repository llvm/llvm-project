//===- MIR.cpp - Safe C++ mid-level IR ------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Textual form of the MIR, for -fsafecxx-dump-mir and debugging:
//
//   mir f
//     let _0: int;  // return
//     let _1: int ^ ['0];  // param p
//   bb0:
//     StorageLive(_2);
//     _2 = ^'1 _1;
//     _3 = call g(move _2);
//     goto -> bb1;
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/PrettyPrinter.h"
#include "clang/Basic/Builtins.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;
using namespace clang::safecxx::mir;

namespace {
class Printer {
public:
  Printer(const Body &B, const ASTContext &Ctx, llvm::raw_ostream &OS)
      : B(B), Policy(Ctx.getLangOpts()), OS(OS) {
    Policy.SuppressScope = false;
  }

  void print();

private:
  const Body &B;
  PrintingPolicy Policy;
  llvm::raw_ostream &OS;

  void printPlace(const Place &P);
  void printOperand(const Operand &O);
  void printRvalue(const Rvalue &RV);
  void printStatement(const Statement &S);
  void printTerminator(const Terminator &T);
};
} // namespace

/// Prints the qualified name of \p FD. Lambdas print their own name only:
/// a lambda in an unevaluated operand has no printable enclosing context.
static void printFunctionName(llvm::raw_ostream &OS, const FunctionDecl *FD,
                              const PrintingPolicy &Policy) {
  for (const DeclContext *DC = FD->getDeclContext(); DC; DC = DC->getParent())
    if (const auto *RD = dyn_cast<CXXRecordDecl>(DC); RD && RD->isLambda()) {
      FD->printName(OS, Policy);
      return;
    }
  FD->printQualifiedName(OS, Policy);
}

void Printer::printPlace(const Place &P) { safecxx::mir::printPlace(OS, P); }

std::optional<uint64_t>
safecxx::mir::constantArrayIndex(const ASTContext &Ctx,
                                 const ArraySubscriptExpr *E) {
  const auto *Decay =
      dyn_cast<ImplicitCastExpr>(E->getBase()->IgnoreParens());
  if (!Decay || Decay->getCastKind() != CK_ArrayToPointerDecay)
    return std::nullopt;
  const auto *AT =
      Ctx.getAsConstantArrayType(Decay->getSubExpr()->getType());
  if (!AT || E->getIdx()->isValueDependent())
    return std::nullopt;
  std::optional<llvm::APSInt> Idx = E->getIdx()->getIntegerConstantExpr(Ctx);
  if (!Idx || Idx->isNegative() || Idx->uge(AT->getZExtSize()))
    return std::nullopt;
  return Idx->getZExtValue();
}

bool safecxx::mir::isSlicePatternPlace(const CallExpr *E) {
  unsigned ID = E->getBuiltinCallee();
  return ID == Builtin::BI__slice_pattern_element ||
         ID == Builtin::BI__slice_pattern_rest;
}

const FieldDecl *safecxx::mir::getBoxContents(const CXXRecordDecl *RD) {
  if (!RD || !RD->getIdentifier() || RD->getName() != "box" ||
      !RD->hasDefinition())
    return nullptr;
  const auto *NS = dyn_cast<NamespaceDecl>(RD->getDeclContext());
  if (!NS || !NS->getIdentifier() || NS->getName() != "std2" ||
      !NS->getDeclContext()->getRedeclContext()->isTranslationUnit())
    return nullptr;
  for (const FieldDecl *FD : RD->getDefinition()->fields())
    if (FD->getIdentifier() && FD->getName() == "__phantom_data")
      return FD;
  return nullptr;
}

const FieldDecl *
safecxx::mir::getListElements(const CXXStdInitializerListExpr *E) {
  // std::initializer_list has only pointers and a size.
  for (const FieldDecl *FD : E->getType()->castAsCXXRecordDecl()->fields())
    if (FD->getType()->isBorrowType())
      return FD;
  return nullptr;
}

void safecxx::mir::printPlace(llvm::raw_ostream &OS, const Place &P) {
  // Derefs wrap everything before them: (*_1).f
  std::string S = "_" + std::to_string(P.Local);
  for (const Projection &Proj : P.Projections) {
    switch (Proj.K) {
    case Projection::Deref:
      S = "(*" + S + ")";
      break;
    case Projection::Field:
      S += "." + Proj.Member->getNameAsString();
      break;
    case Projection::Base:
      S += ".(" + Proj.BaseClass->getNameAsString() + ")";
      break;
    case Projection::Index:
      S += "[_" + std::to_string(Proj.IndexLocal) + "]";
      break;
    case Projection::ConstantIndex:
      S += (Proj.FromEnd ? "[-" : "[") + std::to_string(Proj.Offset) + "]";
      break;
    case Projection::Subslice:
      S += "[" + std::to_string(Proj.Offset) + ".." +
           (Proj.FromEnd ? "-" : "") + std::to_string(Proj.End) + "]";
      break;
    }
  }
  OS << S;
}

void Printer::printOperand(const Operand &O) {
  switch (O.K) {
  case Operand::Copy:
    OS << "copy ";
    printPlace(O.P);
    return;
  case Operand::Move:
    OS << "move ";
    printPlace(O.P);
    return;
  case Operand::Constant:
    OS << "const ";
    if (O.Value)
      O.Value->printPretty(OS, nullptr, Policy);
    return;
  }
}

void Printer::printRvalue(const Rvalue &RV) {
  auto PrintOperands = [&] {
    for (size_t I = 0; I < RV.Operands.size(); ++I) {
      if (I)
        OS << ", ";
      printOperand(RV.Operands[I]);
    }
  };
  switch (RV.K) {
  case Rvalue::Use:
    printOperand(RV.Operands.front());
    return;
  case Rvalue::Borrow:
    OS << "^'" << RV.LoanRegion << (RV.TwoPhase ? " two_phase " : " ");
    printPlace(RV.P);
    return;
  case Rvalue::SharedBorrow:
    OS << "^const'" << RV.LoanRegion << " ";
    printPlace(RV.P);
    return;
  case Rvalue::AddressOf:
    OS << (RV.Mutable ? "&raw mut " : "&raw const ");
    printPlace(RV.P);
    return;
  case Rvalue::Unary:
    OS << UnaryOperator::getOpcodeStr(
              static_cast<UnaryOperatorKind>(RV.Opcode))
       << "(";
    PrintOperands();
    OS << ")";
    return;
  case Rvalue::Binary:
    printOperand(RV.Operands[0]);
    OS << " "
       << BinaryOperator::getOpcodeStr(
              static_cast<BinaryOperatorKind>(RV.Opcode))
       << " ";
    printOperand(RV.Operands[1]);
    return;
  case Rvalue::Cast:
    OS << "cast<" << CastExpr::getCastKindName(static_cast<CastKind>(RV.Opcode))
       << ">(";
    PrintOperands();
    OS << ")";
    return;
  case Rvalue::Aggregate:
    OS << "aggregate {";
    PrintOperands();
    OS << "}";
    return;
  case Rvalue::Opaque:
    OS << "opaque " << (RV.Origin ? RV.Origin->getStmtClassName() : "")
       << "(";
    PrintOperands();
    OS << ")";
    return;
  }
}

void Printer::printStatement(const Statement &S) {
  OS << "  ";
  switch (S.K) {
  case Statement::Assign:
    printPlace(*S.Dest);
    OS << " = ";
    printRvalue(S.Value);
    break;
  case Statement::Call:
    if (S.Dest) {
      printPlace(*S.Dest);
      OS << " = ";
    }
    OS << "call ";
    if (S.Callee) {
      printFunctionName(OS, S.Callee, Policy);
    } else if (S.CalleeOperand) {
      OS << "(";
      printOperand(*S.CalleeOperand);
      OS << ")";
    }
    OS << "(";
    for (size_t I = 0; I < S.Args.size(); ++I) {
      if (I)
        OS << ", ";
      printOperand(S.Args[I]);
    }
    OS << ")";
    break;
  case Statement::StorageLive:
    OS << "StorageLive(";
    printPlace(S.Target);
    OS << ")";
    break;
  case Statement::StorageDead:
    OS << "StorageDead(";
    printPlace(S.Target);
    OS << ")";
    break;
  case Statement::Drop:
    OS << "drop(";
    printPlace(S.Target);
    OS << ")";
    break;
  }
  OS << ";\n";
}

void Printer::printTerminator(const Terminator &T) {
  OS << "  ";
  auto PrintTargets = [&] {
    OS << "[";
    for (size_t I = 0; I < T.Targets.size(); ++I)
      OS << (I ? ", " : "") << "bb" << T.Targets[I];
    OS << "]";
  };
  switch (T.K) {
  case Terminator::Goto:
    OS << "goto -> bb" << T.Targets.front();
    break;
  case Terminator::Switch:
    OS << "switch ";
    if (T.Condition) {
      printOperand(*T.Condition);
      OS << " ";
    }
    OS << "-> ";
    PrintTargets();
    break;
  case Terminator::Return:
    OS << "return";
    break;
  case Terminator::Unreachable:
    OS << "unreachable";
    break;
  }
  OS << ";\n";
}

void Printer::print() {
  OS << "mir ";
  if (B.Function)
    printFunctionName(OS, B.Function, Policy);
  OS << "\n";
  for (LocalId I = 0; I < B.Locals.size(); ++I) {
    const Local &L = B.Locals[I];
    OS << "  let _" << I << ": " << L.Type.getAsString(Policy);
    if (!L.Regions.empty()) {
      OS << " [";
      for (size_t R = 0; R < L.Regions.size(); ++R)
        OS << (R ? ", " : "") << "'" << L.Regions[R];
      OS << "]";
    }
    OS << ";";
    switch (L.K) {
    case Local::Return:
      OS << "  // return";
      break;
    case Local::Param:
      OS << "  // param " << (L.Decl ? L.Decl->getNameAsString() : "this");
      break;
    case Local::Var:
      OS << "  // " << L.Decl->getNameAsString();
      break;
    case Local::NonLocal:
      OS << "  // nonlocal";
      if (L.Decl)
        OS << " " << L.Decl->getNameAsString();
      break;
    case Local::Temp:
      break;
    }
    OS << "\n";
  }
  for (BlockId I = 0; I < B.Blocks.size(); ++I) {
    const BasicBlock &BB = B.Blocks[I];
    OS << "bb" << I << ":";
    if (!BB.Reachable)
      OS << "  // unreachable";
    OS << "\n";
    for (const Statement &S : BB.Statements)
      printStatement(S);
    printTerminator(BB.Term);
  }
}

void Body::print(llvm::raw_ostream &OS, const ASTContext &Ctx) const {
  Printer(*this, Ctx, OS).print();
}

void Body::dump(const ASTContext &Ctx) const { print(llvm::errs(), Ctx); }

bool Statement::isAssignmentDrop() const {
  return K == Drop && isa_and_nonnull<BinaryOperator>(Origin);
}

const UnaryOperator *Statement::getDrpExpr() const {
  const auto *UO = dyn_cast_or_null<UnaryOperator>(Origin);
  return K == Drop && UO && UO->getOpcode() == UO_Drp ? UO : nullptr;
}

QualType safecxx::mir::getProjectedType(QualType T, const Projection &Proj) {
  switch (Proj.K) {
  case Projection::Field:
    return Proj.Member->getType();
  case Projection::Base:
    return Proj.BaseClass->getASTContext().getCanonicalTagType(Proj.BaseClass);
  case Projection::Subslice:
    return T;
  case Projection::Deref:
    if (T.isNull())
      return T;
    if (const auto *BT = T->getAs<BorrowType>())
      return BT->getPointeeType();
    return T->getPointeeType();
  case Projection::Index:
  case Projection::ConstantIndex:
    if (T.isNull())
      return T;
    if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
      return AT->getElementType();
    if (const auto *ST = T->getAs<SafeCxxSliceType>())
      return ST->getElementType();
    return QualType();
  }
  llvm_unreachable("unknown projection kind");
}
