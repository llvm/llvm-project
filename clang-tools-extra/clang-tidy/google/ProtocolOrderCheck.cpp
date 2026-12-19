//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ProtocolOrderCheck.h"
#include "clang/AST/DeclObjC.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>

using namespace clang::ast_matchers;

namespace clang::tidy::google::objc {

template <typename DeclT>
static void checkProtocolList(ClangTidyCheck &Check, const DeclT *D) {
  const auto &Protocols = D->getReferencedProtocols();
  if (Protocols.size() < 2)
    return;

  SmallVector<StringRef, 8> Names;
  SmallVector<SourceLocation, 8> Locs;
  Names.reserve(Protocols.size());
  Locs.reserve(Protocols.size());

  for (const ObjCProtocolDecl *Proto : Protocols)
    Names.push_back(Proto->getName());
  for (const SourceLocation Loc : D->protocol_locs())
    Locs.push_back(Loc);

  if (Names.size() != Locs.size())
    return;

  if (llvm::is_sorted(Names))
    return;

  if (llvm::any_of(Locs, [](SourceLocation Loc) {
        return Loc.isInvalid() || Loc.isMacroID();
      })) {
    Check.diag(Locs.front(), "protocol list is not sorted alphabetically");
    return;
  }

  SmallVector<StringRef, 8> SortedNames(Names);
  llvm::sort(SortedNames);

  const auto Diag =
      Check.diag(Locs.front(), "protocol list is not sorted alphabetically");
  for (size_t I = 0; I < Names.size(); ++I) {
    if (Names[I] != SortedNames[I]) {
      Diag << FixItHint::CreateReplacement(
          CharSourceRange::getTokenRange(Locs[I]), SortedNames[I]);
    }
  }
}

void ProtocolOrderCheck::registerMatchers(MatchFinder *Finder) {
  Finder->addMatcher(objcInterfaceDecl().bind("interface"), this);
  Finder->addMatcher(objcCategoryDecl().bind("category"), this);
  Finder->addMatcher(objcProtocolDecl().bind("protocol"), this);
}

void ProtocolOrderCheck::check(const MatchFinder::MatchResult &Result) {
  if (const auto *D = Result.Nodes.getNodeAs<ObjCInterfaceDecl>("interface");
      D && D->isThisDeclarationADefinition()) {
    checkProtocolList(*this, D);
  } else if (const auto *D =
                 Result.Nodes.getNodeAs<ObjCCategoryDecl>("category")) {
    checkProtocolList(*this, D);
  } else if (const auto *D =
                 Result.Nodes.getNodeAs<ObjCProtocolDecl>("protocol");
             D && D->isThisDeclarationADefinition()) {
    checkProtocolList(*this, D);
  }
}

} // namespace clang::tidy::google::objc
