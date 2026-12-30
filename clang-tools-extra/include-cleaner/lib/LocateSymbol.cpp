//===--- LocateSymbol.cpp - Find locations providing a symbol -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AnalysisInternal.h"
#include "TypesInternal.h"
#include "clang-include-cleaner/Types.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclObjC.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/Tooling/Inclusions/StandardLibrary.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include <vector>

namespace clang::include_cleaner {
namespace {

template <typename T> Hints completeIfDefinition(T *D) {
  return D->isThisDeclarationADefinition() ? Hints::CompleteSymbol
                                           : Hints::None;
}

Hints declHints(const Decl *D) {
  // For C++, definition is only needed for classes and templates for
  // completeness. For Objective-C, definition is needed for classes and
  // protocols. TagDecl covers enums and structs.
  if (auto *TD = llvm::dyn_cast<TagDecl>(D))
    return completeIfDefinition(TD);
  else if (auto *CTD = llvm::dyn_cast<ClassTemplateDecl>(D))
    return completeIfDefinition(CTD);
  else if (auto *FTD = llvm::dyn_cast<FunctionTemplateDecl>(D))
    return completeIfDefinition(FTD);
  else if (auto *OID = llvm::dyn_cast<ObjCInterfaceDecl>(D))
    return completeIfDefinition(OID);
  else if (auto *OPD = llvm::dyn_cast<ObjCProtocolDecl>(D))
    return completeIfDefinition(OPD);
  // Any other declaration is assumed usable.
  return Hints::CompleteSymbol;
}

std::vector<Hinted<SymbolLocation>> locateDecl(const Decl &D) {
  std::vector<Hinted<SymbolLocation>> Result;
  // FIXME: Should we also provide physical locations?
  if (auto SS = tooling::stdlib::Recognizer()(&D))
    return {{*SS, Hints::CompleteSymbol}};
  // For Objective-C classes and protocols, if a full definition (@interface or
  // @protocol) is present in the TU, return only the definition so that
  // incidental forward declarations (@class or @protocol;) in unrelated headers
  // do not keep those headers alive.
  if (const auto *OID = llvm::dyn_cast<ObjCInterfaceDecl>(&D)) {
    if (const auto *Def = OID->getDefinition())
      return {{Def->getLocation(), Hints::CompleteSymbol}};
  } else if (const auto *OPD = llvm::dyn_cast<ObjCProtocolDecl>(&D)) {
    if (const auto *Def = OPD->getDefinition())
      return {{Def->getLocation(), Hints::CompleteSymbol}};
  }
  // FIXME: Signal foreign decls, e.g. a forward declaration not owned by a
  // library. Some useful signals could be derived by checking the DeclContext.
  // Most incidental forward decls look like:
  //   namespace clang {
  //   class SourceManager; // likely an incidental forward decl.
  //   namespace my_own_ns {}
  //   }
  for (auto *Redecl : D.redecls())
    Result.push_back({Redecl->getLocation(), declHints(Redecl)});
  return Result;
}

std::vector<Hinted<SymbolLocation>> locateMacro(const Macro &M,
                                                const tooling::stdlib::Lang L) {
  // FIXME: Should we also provide physical locations?
  if (auto SS = tooling::stdlib::Symbol::named("", M.Name->getName(), L))
    return {{*SS, Hints::CompleteSymbol}};
  return {{M.Definition, Hints::CompleteSymbol}};
}
} // namespace

std::vector<Hinted<SymbolLocation>> locateSymbol(const Symbol &S,
                                                 const LangOptions &LO) {
  const auto L = !LO.CPlusPlus && LO.C99 ? tooling::stdlib::Lang::C
                                         : tooling::stdlib::Lang::CXX;
  switch (S.kind()) {
  case Symbol::Declaration:
    return locateDecl(S.declaration());
  case Symbol::Macro:
    return locateMacro(S.macro(), L);
  }
  llvm_unreachable("Unknown Symbol::Kind enum");
}

} // namespace clang::include_cleaner
