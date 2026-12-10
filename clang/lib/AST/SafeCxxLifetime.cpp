//===--- SafeCxxLifetime.cpp - Safe C++ lifetime arguments ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/AST/SafeCxxLifetime.h"
#include "clang/Basic/IdentifierTable.h"
#include "llvm/ADT/STLExtras.h"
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
    ArrayRef<LifetimeConstraint> Constraints, ArrayRef<LifetimeArg> Args)
    : NumParams(NumParams), NumConstraints(Constraints.size()),
      NumArgs(Args.size()), HasNames(!Names.empty()) {
  llvm::uninitialized_copy(Names,
                           getTrailingObjects<const IdentifierInfo *>());
  llvm::uninitialized_copy(Constraints,
                           getTrailingObjects<LifetimeConstraint>());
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

void FunctionLifetimeInfo::Profile(llvm::FoldingSetNodeID &ID,
                                   ArrayRef<const IdentifierInfo *> Names,
                                   unsigned NumParams,
                                   ArrayRef<LifetimeConstraint> Constraints,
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
  ID.AddInteger(Args.size());
  for (LifetimeArg Arg : Args) {
    ID.AddInteger(Arg.getOpaqueValue());
    ID.AddPointer(Arg.getName());
  }
}

void FunctionLifetimeInfo::printParams(raw_ostream &OS) const {
  if (NumParams == 0 && NumConstraints == 0)
    return;
  auto PrintParam = [&](unsigned I) {
    if (const IdentifierInfo *Name = getParamName(I))
      OS << Name->getName();
    else
      OS << '#' << I;
  };
  OS << "/(";
  for (unsigned I = 0; I != NumParams; ++I) {
    if (I)
      OS << ", ";
    PrintParam(I);
  }
  if (NumConstraints) {
    OS << (NumParams ? " where " : "where ");
    for (unsigned I = 0; I != NumConstraints; ++I) {
      if (I)
        OS << ", ";
      const LifetimeConstraint &C = getConstraints()[I];
      PrintParam(C.Longer);
      OS << " : ";
      if (C.Shorter == LifetimeConstraint::Static)
        OS << "static";
      else
        PrintParam(C.Shorter);
    }
  }
  OS << ')';
}
