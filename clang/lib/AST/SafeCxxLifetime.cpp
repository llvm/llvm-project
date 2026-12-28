//===--- SafeCxxLifetime.cpp - Safe C++ lifetime arguments ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/SafeCxxLifetime.h"
#include "clang/AST/Type.h"
#include "clang/Basic/IdentifierTable.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;

void LifetimeArg::print(raw_ostream &OS) const {
  switch (K) {
  case Unbound:
    OS << "<unbound>";
    return;
  case Static:
    OS << "static";
    return;
  case Placeholder:
    OS << "_";
    return;
  case FunctionParam:
    if (Name)
      OS << Name->getName();
    else
      OS << '#' << unsigned(Depth) << '.' << Index;
    return;
  case ClassParam:
    if (Name)
      OS << Name->getName();
    else
      OS << "#class." << Index;
    return;
  }
  llvm_unreachable("unknown lifetime argument kind");
}

FunctionLifetimeInfo::FunctionLifetimeInfo(
    ArrayRef<const IdentifierInfo *> Names, unsigned NumParams,
    ArrayRef<LifetimeConstraint> Constraints,
    ArrayRef<LifetimeTypeConstraint> TypeConstraints,
    ArrayRef<LifetimeArg> Args)
    : NumParams(NumParams), NumConstraints(Constraints.size()),
      NumTypeConstraints(TypeConstraints.size()), NumArgs(Args.size()),
      HasNames(!Names.empty()) {
  llvm::uninitialized_copy(Names, getTrailingObjects<const IdentifierInfo *>());
  llvm::uninitialized_copy(Constraints,
                           getTrailingObjects<LifetimeConstraint>());
  llvm::uninitialized_copy(TypeConstraints,
                           getTrailingObjects<LifetimeTypeConstraint>());
  llvm::uninitialized_copy(Args, getTrailingObjects<LifetimeArg>());
}

bool FunctionLifetimeInfo::refersToOuterLifetimes() const {
  // A function type with no lifetime parameters is not a binder, so depth 0
  // already names an enclosing function type's parameters.
  unsigned OwnDepths = NumParams ? 1 : 0;
  return llvm::any_of(getArgs(), [&](LifetimeArg Arg) {
    return Arg.getKind() == LifetimeArg::FunctionParam &&
           Arg.getDepth() >= OwnDepths;
  });
}

void FunctionLifetimeInfo::Profile(
    llvm::FoldingSetNodeID &ID, ArrayRef<const IdentifierInfo *> Names,
    unsigned NumParams, ArrayRef<LifetimeConstraint> Constraints,
    ArrayRef<LifetimeTypeConstraint> TypeConstraints,
    ArrayRef<LifetimeArg> Args) {
  ID.AddInteger(NumParams);
  ID.AddInteger(Names.size());
  for (const IdentifierInfo *Name : Names)
    ID.AddPointer(Name);
  ID.AddInteger(Constraints.size());
  for (const LifetimeConstraint &C : Constraints) {
    ID.AddInteger(C.Longer);
    ID.AddInteger(C.Shorter);
  }
  ID.AddInteger(TypeConstraints.size());
  for (const LifetimeTypeConstraint &C : TypeConstraints) {
    ID.AddPointer(C.LongerType);
    ID.AddInteger(C.Longer);
    ID.AddPointer(C.ShorterType);
    ID.AddInteger(C.Shorter);
  }
  ID.AddInteger(Args.size());
  for (LifetimeArg Arg : Args) {
    ID.AddInteger(Arg.getOpaqueValue());
    ID.AddPointer(Arg.getName());
  }
}

void FunctionLifetimeInfo::printMangled(raw_ostream &OS) const {
  OS << "lt" << NumParams;
  for (const LifetimeConstraint &C : getConstraints()) {
    OS << 'c' << C.Longer << 'o';
    if (C.Shorter == LifetimeConstraint::Static)
      OS << 's';
    else if (LifetimeConstraint::isClassParam(C.Shorter))
      OS << 'k' << LifetimeConstraint::classParamIndex(C.Shorter);
    else
      OS << C.Shorter;
  }
  OS << '_';
  for (LifetimeArg Arg : getArgs()) {
    switch (Arg.getKind()) {
    case LifetimeArg::Unbound:
      OS << 'u';
      break;
    case LifetimeArg::Static:
      OS << 's';
      break;
    case LifetimeArg::Placeholder:
      OS << 'p';
      break;
    case LifetimeArg::FunctionParam:
      OS << 'f' << Arg.getDepth() << 'x' << Arg.getIndex();
      break;
    case LifetimeArg::ClassParam:
      OS << 'k' << Arg.getIndex();
      break;
    }
  }
}

void clang::printLifetimeConstraints(
    raw_ostream &OS, ArrayRef<LifetimeConstraint> Lifetimes,
    ArrayRef<LifetimeTypeConstraint> Types,
    llvm::function_ref<void(unsigned)> PrintLifetime,
    const PrintingPolicy &Policy) {
  auto PrintSide = [&](const Type *Ty, unsigned I) {
    if (!Ty) {
      PrintLifetime(I);
      return;
    }
    QualType(Ty, 0).print(OS, Policy);
    if (const auto *Parm = Ty->getAs<TemplateTypeParmType>();
        Parm && Parm->isParameterPack())
      OS << "...";
  };
  llvm::ListSeparator Comma;
  for (const LifetimeConstraint &C : Lifetimes) {
    OS << Comma;
    PrintLifetime(C.Longer);
    OS << " : ";
    PrintLifetime(C.Shorter);
  }
  for (const LifetimeTypeConstraint &C : Types) {
    OS << Comma;
    PrintSide(C.LongerType, C.Longer);
    OS << " : ";
    PrintSide(C.ShorterType, C.Shorter);
  }
}

void FunctionLifetimeInfo::printParams(raw_ostream &OS,
                                       const PrintingPolicy &Policy) const {
  // Parameters invented by lifetime elision have no name. With spelled names,
  // only the declared parameters are printed, so the type prints as written;
  // without names (a canonical type), every parameter is printed.
  SmallVector<unsigned, 4> Printed;
  for (unsigned I = 0; I != NumParams; ++I)
    if (!HasNames || getParamName(I))
      Printed.push_back(I);
  if (Printed.empty() && NumConstraints == 0 && NumTypeConstraints == 0)
    return;
  auto PrintLifetime = [&](unsigned I) {
    if (I == LifetimeConstraint::Static)
      OS << "static";
    else if (LifetimeConstraint::isClassParam(I))
      OS << "#class." << LifetimeConstraint::classParamIndex(I);
    else if (const IdentifierInfo *Name = getParamName(I))
      OS << Name->getName();
    else
      OS << '#' << I;
  };
  OS << "/(";
  for (unsigned I = 0; I != Printed.size(); ++I) {
    if (I)
      OS << ", ";
    PrintLifetime(Printed[I]);
  }
  if (NumConstraints || NumTypeConstraints) {
    OS << (Printed.empty() ? "where " : " where ");
    printLifetimeConstraints(OS, getConstraints(), getTypeConstraints(),
                             PrintLifetime, Policy);
  }
  OS << ')';
}
