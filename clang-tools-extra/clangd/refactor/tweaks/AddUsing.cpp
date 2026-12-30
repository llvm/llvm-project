//===--- AddUsing.cpp --------------------------------------------*- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "AST.h"
#include "Config.h"
#include "SourceCode.h"
#include "refactor/Tweak.h"
#include "support/Logger.h"
#include "clang/AST/CXXInheritance.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TypeLoc.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Tooling/Core/Replacement.h"
#include "clang/Tooling/Syntax/Tokens.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace clang {
namespace clangd {
namespace {

// Tweak for removing full namespace qualifier under cursor on DeclRefExpr and
// types and adding "using" statement instead.
//
// Only qualifiers that refer exclusively to namespaces (no record types) are
// supported. There is some guessing of appropriate place to insert the using
// declaration. If we find any existing usings, we insert it there. If not, we
// insert right after the inner-most relevant namespace declaration. If there is
// none, or there is, but it was declared via macro, we insert above the first
// top level decl.
//
// This removes the qualifier from all occurrences of the symbol in the scope
// where the using declaration becomes visible.
class AddUsing : public Tweak {
public:
  const char *id() const override;

  bool prepare(const Selection &Inputs) override;
  Expected<Effect> apply(const Selection &Inputs) override;
  std::string title() const override;
  llvm::StringLiteral kind() const override {
    return CodeAction::REFACTOR_KIND;
  }

private:
  // All of the following are set by prepare().
  // The qualifier to remove.
  NestedNameSpecifierLoc QualifierToRemove;
  // Qualified name to use when spelling the using declaration. This might be
  // different than SpelledQualifier in presence of error correction.
  std::string QualifierToSpell;
  // The name and qualifier as spelled in the code.
  llvm::StringRef SpelledQualifier;
  llvm::StringRef SpelledName;
  // If valid, the insertion point for "using" statement must come after this.
  // This is relevant when the type is defined in the main file, to make sure
  // the type/function is already defined at the point where "using" is added.
  SourceLocation MustInsertAfterLoc;
};
REGISTER_TWEAK(AddUsing)

std::string AddUsing::title() const {
  return std::string(llvm::formatv(
      "Add using-declaration for {0} and remove qualifier", SpelledName));
}

// Finds all "using" statements that affect the selection point, and the local
// scope in which they are visible (if any). The results are sorted by
// SourceLocation of the "using" statement.
struct FoundUsing {
  const UsingDecl *Decl = nullptr;
  const Stmt *LocalScope = nullptr;
};

// Locates all "using" statements relevant to SelectionDeclContext.
class UsingFinder : public RecursiveASTVisitor<UsingFinder> {
public:
  UsingFinder(std::vector<FoundUsing> &Results,
              const DeclContext *SelectionDeclContext, const SourceManager &SM)
      : Results(Results), SelectionDeclContext(SelectionDeclContext), SM(SM) {}

  bool VisitUsingDecl(UsingDecl *D) {
    if (auto Loc = D->getUsingLoc(); SM.getFileID(Loc) != SM.getMainFileID())
      return true;
    if (D->getDeclContext()->Encloses(SelectionDeclContext)) {
      const Stmt *LocalScope = nullptr;
      // If the UsingDecl is inside a local scope, we need to find the enclosing
      // Stmt in which the UsingDecl is visible. This is the second-to-last
      // Stmt on the StmtStack, since the last Stmt is the DeclStmt that
      // contains the UsingDecl.
      if (!D->getDeclContext()->isFileContext() && StmtStack.size() >= 2)
        if (const auto *DS = llvm::dyn_cast<DeclStmt>(StmtStack.back()))
          // The UsingDecl is inside a DeclStmt, which is inside a Stmt.
          // The Stmt is the local scope in which the UsingDecl is visible.
          if (llvm::is_contained(DS->decls(), D))
            LocalScope = StmtStack[StmtStack.size() - 2];
      Results.push_back({D, LocalScope});
    }
    return true;
  }

  bool TraverseDecl(Decl *Node) {
    if (!Node)
      return true;
    // There is no need to go deeper into nodes that do not enclose selection,
    // since "using" there will not affect selection, nor would it make a good
    // insertion point.
    if (!Node->getDeclContext() ||
        Node->getDeclContext()->Encloses(SelectionDeclContext)) {
      return RecursiveASTVisitor<UsingFinder>::TraverseDecl(Node);
    }
    return true;
  }

  // We need to track the stack of Stmts to find the local scope in which a
  // UsingDecl is visible. The local scope is the enclosing Stmt of the DeclStmt
  // that contains the UsingDecl.
  bool dataTraverseStmtPre(Stmt *S) {
    StmtStack.push_back(S);
    return true;
  }
  // Pop the Stmt from the stack after traversing it.
  // This is done in dataTraverseStmtPost to ensure that the Stmt is still on
  // the stack when traversing its children.
  bool dataTraverseStmtPost(Stmt *S) {
    StmtStack.pop_back();
    return true;
  }

private:
  std::vector<FoundUsing> &Results;
  const DeclContext *SelectionDeclContext;
  const SourceManager &SM;
  SmallVector<const Stmt *, 8> StmtStack;
};

const NamespaceDecl *getNamespaceFromQualifier(NestedNameSpecifier Qualifier) {
  if (!Qualifier || Qualifier.getKind() != NestedNameSpecifier::Kind::Namespace)
    return nullptr;
  return llvm::dyn_cast_or_null<NamespaceDecl>(
      Qualifier.getAsNamespaceAndPrefix().Namespace);
}

struct InsertionPointData {
  // Location to insert the "using" statement. If invalid then the statement
  // should not be inserted at all (it already exists).
  SourceLocation Loc;
  // Extra suffix to place after the "using" statement. Depending on what the
  // insertion point is anchored to, we may need one or more \n to ensure
  // proper formatting.
  std::string Suffix;
  // Whether using should be fully qualified, even if what the user typed was
  // not. This is based on our detection of the local style.
  bool AlwaysFullyQualify = false;
  // Scope in which the (inserted or already-existing) using-declaration is
  // visible, and the source location from which it takes effect.
  const DeclContext *EffectiveContext = nullptr;
  SourceLocation EffectiveLoc;
  // When anchored to a block-local UsingDecl, points to the enclosing Stmt
  // (e.g. CompoundStmt) in which that UsingDecl is visible.
  const Stmt *LocalScope = nullptr;
};

// Finds the best place to insert the "using" statement. Returns invalid
// SourceLocation if the "using" statement already exists.
//
// The insertion point might be a little awkward if the decl we're anchoring to
// has a comment in an unfortunate place (e.g. directly above function or using
// decl, or immediately following "namespace {". We should add some helpers for
// dealing with that and use them in other code modifications as well.
llvm::Expected<InsertionPointData>
findInsertionPoint(const Tweak::Selection &Inputs,
                   const NestedNameSpecifierLoc &QualifierToRemove,
                   const llvm::StringRef Name,
                   const SourceLocation MustInsertAfterLoc) {
  auto &SM = Inputs.AST->getSourceManager();
  const auto *TargetNS =
      getNamespaceFromQualifier(QualifierToRemove.getNestedNameSpecifier());
  if (!TargetNS)
    return error("Qualifier is not a namespace");
  const auto *CanonicalTargetNS = TargetNS->getCanonicalDecl();

  // Search for all using decls that affect this point in file. We need this for
  // two reasons: to skip adding "using" if one already exists and to find best
  // place to add it, if it doesn't exist.
  FoundUsing LastUsing;
  std::vector<FoundUsing> Usings;
  UsingFinder(Usings, &Inputs.ASTSelection.commonAncestor()->getDeclContext(),
              SM)
      .TraverseAST(Inputs.AST->getASTContext());

  auto IsValidPoint = [&](const SourceLocation Loc) {
    return MustInsertAfterLoc.isInvalid() ||
           SM.isBeforeInTranslationUnit(MustInsertAfterLoc, Loc);
  };

  bool AlwaysFullyQualify = true;
  for (auto &Entry : Usings) {
    const UsingDecl *U = Entry.Decl;
    // Only "upgrade" to fully qualified is all relevant using decls are fully
    // qualified. Otherwise trust what the user typed.
    if (!U->getQualifier().isFullyQualified())
      AlwaysFullyQualify = false;

    if (SM.isBeforeInTranslationUnit(Inputs.Cursor, U->getUsingLoc()))
      // "Usings" is sorted, so we're done.
      break;
    if (const auto *Namespace = getNamespaceFromQualifier(U->getQualifier())) {
      if (Namespace->getCanonicalDecl() == CanonicalTargetNS &&
          U->getName() == Name) {
        InsertionPointData Out;
        Out.EffectiveContext = U->getDeclContext();
        Out.EffectiveLoc = U->getEndLoc();
        Out.LocalScope = Entry.LocalScope;
        return Out;
      }
    }
    // Insertion point will be before last UsingDecl that affects cursor
    // position. For most cases this should stick with the local convention of
    // add using inside or outside namespace.
    LastUsing = Entry;
  }
  if (LastUsing.Decl && LastUsing.Decl->getUsingLoc().isValid() &&
      IsValidPoint(LastUsing.Decl->getUsingLoc())) {
    InsertionPointData Out;
    Out.Loc = LastUsing.Decl->getUsingLoc();
    Out.AlwaysFullyQualify = AlwaysFullyQualify;
    Out.EffectiveContext = LastUsing.Decl->getDeclContext();
    Out.EffectiveLoc = Out.Loc;
    Out.LocalScope = LastUsing.LocalScope;
    return Out;
  }

  // No relevant "using" statements. Try the nearest namespace level.
  const DeclContext *ParentDeclCtx =
      &Inputs.ASTSelection.commonAncestor()->getDeclContext();
  while (ParentDeclCtx && !ParentDeclCtx->isFileContext()) {
    ParentDeclCtx = ParentDeclCtx->getLexicalParent();
  }
  if (auto *ND = llvm::dyn_cast_or_null<NamespaceDecl>(ParentDeclCtx)) {
    auto Toks = Inputs.AST->getTokens().expandedTokens(ND->getSourceRange());
    const auto *Tok = llvm::find_if(Toks, [](const syntax::Token &Tok) {
      return Tok.kind() == tok::l_brace;
    });
    if (Tok == Toks.end() || Tok->endLocation().isInvalid()) {
      return error("Namespace with no {{");
    }
    if (!Tok->endLocation().isMacroID() && IsValidPoint(Tok->endLocation())) {
      InsertionPointData Out;
      Out.Loc = Tok->endLocation();
      Out.Suffix = "\n";
      Out.EffectiveContext = ND;
      Out.EffectiveLoc = Out.Loc;
      return Out;
    }
  }
  // No using, no namespace, no idea where to insert. Try above the first
  // top level decl after MustInsertAfterLoc.
  auto TLDs = Inputs.AST->getLocalTopLevelDecls();
  for (const auto &TLD : TLDs) {
    if (!IsValidPoint(TLD->getBeginLoc()))
      continue;
    InsertionPointData Out;
    Out.Loc = SM.getExpansionLoc(TLD->getBeginLoc());
    Out.Suffix = "\n\n";
    Out.EffectiveContext = Inputs.AST->getASTContext().getTranslationUnitDecl();
    Out.EffectiveLoc = Out.Loc;
    return Out;
  }
  return error("Cannot find place to insert \"using\"");
}

bool isNamespaceForbidden(const Tweak::Selection &Inputs,
                          NestedNameSpecifier Namespace) {
  const auto *NS = getNamespaceFromQualifier(Namespace);
  if (!NS)
    return true;
  std::string NamespaceStr = printNamespaceScope(*NS);

  for (StringRef Banned : Config::current().Style.FullyQualifiedNamespaces) {
    StringRef PrefixMatch = NamespaceStr;
    if (PrefixMatch.consume_front(Banned) && PrefixMatch.consume_front("::"))
      return true;
  }

  return false;
}

std::string getNNSLAsString(NestedNameSpecifierLoc NNSL,
                            const PrintingPolicy &Policy) {
  std::string Out;
  llvm::raw_string_ostream OutStream(Out);
  NNSL.getNestedNameSpecifier().print(OutStream, Policy);
  return OutStream.str();
}

struct ExtractedQualifiedRef {
  NestedNameSpecifierLoc Qualifier;
  // Closed token range [QualifierBegin, NameToken].
  SourceRange SpelledNameRange;
  SourceLocation MustInsertAfterLoc;
  const IdentifierInfo *Ident = nullptr;
};

std::optional<ExtractedQualifiedRef>
extractFromDeclRefExpr(const DeclRefExpr *D) {
  if (!D || !D->getDecl()->getIdentifier())
    return std::nullopt;
  NestedNameSpecifierLoc Qual = D->getQualifierLoc();
  if (!Qual)
    return std::nullopt;
  return ExtractedQualifiedRef{
      Qual, SourceRange(Qual.getBeginLoc(), D->getLocation()),
      D->getDecl()->getBeginLoc(), D->getDecl()->getIdentifier()};
}

std::optional<ExtractedQualifiedRef> extractFromTypeLoc(TypeLoc T) {
  if (!T)
    return std::nullopt;
  auto FromTemplateLoc = [](auto TL) -> std::optional<ExtractedQualifiedRef> {
    NestedNameSpecifierLoc Qual = TL.getQualifierLoc();
    SourceLocation NameLoc = TL.getTemplateNameLoc();
    if (!Qual || NameLoc.isInvalid())
      return std::nullopt;
    SourceLocation MustInsertAfter;
    IdentifierInfo *Ident = nullptr;
    if (auto *TD = TL.getTypePtr()->getTemplateName().getAsTemplateDecl(
            /*IgnoreDeduced=*/true)) {
      MustInsertAfter = TD->getBeginLoc();
      Ident = TD->getIdentifier();
    }
    return ExtractedQualifiedRef{Qual, SourceRange(Qual.getBeginLoc(), NameLoc),
                                 MustInsertAfter, Ident};
  };
  auto FromDeclLoc = [](auto TL) -> std::optional<ExtractedQualifiedRef> {
    NestedNameSpecifierLoc Qual = TL.getQualifierLoc();
    IdentifierInfo *Ident = TL.getDecl()->getIdentifier();
    SourceLocation NameLoc = TL.getNameLoc();
    if (!Qual || NameLoc.isInvalid())
      return std::nullopt;
    return ExtractedQualifiedRef{Qual, SourceRange(Qual.getBeginLoc(), NameLoc),
                                 TL.getDecl()->getBeginLoc(), Ident};
  };

  switch (T.getTypeLocClass()) {
  case TypeLoc::TemplateSpecialization:
    return FromTemplateLoc(T.castAs<TemplateSpecializationTypeLoc>());
  case TypeLoc::DeducedTemplateSpecialization:
    return FromTemplateLoc(T.castAs<DeducedTemplateSpecializationTypeLoc>());
  case TypeLoc::Enum:
  case TypeLoc::Record:
  case TypeLoc::InjectedClassName:
    return FromDeclLoc(T.castAs<TagTypeLoc>());
  case TypeLoc::Typedef:
    return FromDeclLoc(T.castAs<TypedefTypeLoc>());
  case TypeLoc::UnresolvedUsing:
    return FromDeclLoc(T.castAs<UnresolvedUsingTypeLoc>());
  case TypeLoc::Using:
    return FromDeclLoc(T.castAs<UsingTypeLoc>());
  default:
    return std::nullopt;
  }
}

// Returns true if `D` is declared inside `TargetNS` (unwrapping inline
// namespaces, unscoped enums, and UsingShadowDecls).
bool isFromTargetNamespace(const NamedDecl *D,
                           const NamespaceDecl *CanonicalTargetNS) {
  if (const auto *USD = llvm::dyn_cast<UsingShadowDecl>(D))
    D = USD->getTargetDecl();
  const DeclContext *DC = D->getDeclContext();
  while (DC && (DC->isInlineNamespace() || DC->isTransparentContext()))
    DC = DC->getParent();
  const auto *NS = llvm::dyn_cast_or_null<NamespaceDecl>(DC);
  return NS && NS->getCanonicalDecl() == CanonicalTargetNS;
}

// Collects replacements removing redundant namespace qualifiers from all
// visible, unshadowed references to `CanonicalTargetNS::TargetName` in the main
// file within `InsertionPoint.EffectiveContext`.
class QualifiedRefCollector
    : public RecursiveASTVisitor<QualifiedRefCollector> {
public:
  QualifiedRefCollector(ASTContext &ASTCtx, const syntax::TokenBuffer &TB,
                        const NamespaceDecl *CanonicalTargetNS,
                        llvm::StringRef TargetName,
                        const InsertionPointData &InsertionPoint,
                        tooling::Replacements &Repls)
      : SM(ASTCtx.getSourceManager()), TB(TB),
        CanonicalTargetNS(CanonicalTargetNS), TargetName(TargetName),
        TargetIdent(&ASTCtx.Idents.get(TargetName)),
        InsertionPoint(InsertionPoint), Repls(Repls),
        CurrentSemanticDC(InsertionPoint.LocalScope
                              ? InsertionPoint.EffectiveContext
                              : ASTCtx.getTranslationUnitDecl()),
        CurrentLexicalDC(CurrentSemanticDC) {}

  llvm::Error takeError() { return std::move(Err); }

  bool TraverseFriendDecl(FriendDecl *) { return true; }
  bool TraverseUsingDecl(UsingDecl *) { return true; }

  bool TraverseDecl(Decl *D) {
    if (!D)
      return true;

    const auto *DC = llvm::dyn_cast<DeclContext>(D);
    const DeclContext *SemDC = DC ? DC : D->getDeclContext();
    const DeclContext *LexDC = DC ? DC : D->getLexicalDeclContext();
    llvm::SaveAndRestore SaveSemantic(CurrentSemanticDC,
                                      SemDC ? SemDC : CurrentSemanticDC);
    llvm::SaveAndRestore SaveLexical(CurrentLexicalDC,
                                     LexDC ? LexDC : CurrentLexicalDC);
    const auto *DD = llvm::dyn_cast<DeclaratorDecl>(D);
    llvm::SaveAndRestore SaveOutOfLine(
        OutOfLineDecl, (DD && DD->getQualifierLoc()) ? DD : OutOfLineDecl);

    if ((!DC || DC->isTransparentContext()) &&
        !llvm::isa<RedeclarableTemplateDecl, ConceptDecl>(D))
      return RecursiveASTVisitor::TraverseDecl(D);

    size_t SavedLocals = LocalDecls.size();
    bool Res = RecursiveASTVisitor::TraverseDecl(D);
    LocalDecls.truncate(SavedLocals);
    return Res;
  }

  bool TraverseNestedNameSpecifierLoc(NestedNameSpecifierLoc NNS) {
    if (!NNS)
      return true;
    // Skip the inner TypeLoc of a type-qualified specifier (e.g. `ns::Foo` in
    // `ns::Foo::bar()` or `void ns::Foo::bar() {}`), while still traversing any
    // template arguments inside it (e.g. `ns::Vec<ns::Foo>::type`).
    if (NNS.getNestedNameSpecifier().getKind() ==
        NestedNameSpecifier::Kind::Type)
      SkippedTypeLocStarts.insert(NNS.castAsTypeLoc().getBeginLoc());
    return RecursiveASTVisitor::TraverseNestedNameSpecifierLoc(NNS);
  }

  bool dataTraverseStmtPre(Stmt *S) {
    if (isScopedStmt(S))
      ScopeStack.push_back(LocalDecls.size());
    return true;
  }
  bool dataTraverseStmtPost(Stmt *S) {
    if (isScopedStmt(S))
      LocalDecls.truncate(ScopeStack.pop_back_val());
    return true;
  }

  bool TraverseLambdaExpr(LambdaExpr *LE) {
    if (!LE)
      return true;
    const CXXMethodDecl *CallOp = LE->getCallOperator();
    llvm::SaveAndRestore SaveSemantic(CurrentSemanticDC,
                                      CallOp ? CallOp : CurrentSemanticDC);
    llvm::SaveAndRestore SaveLexical(CurrentLexicalDC,
                                     CallOp ? CallOp : CurrentLexicalDC);
    llvm::SaveAndRestore<const DeclaratorDecl *> SaveOutOfLine(OutOfLineDecl,
                                                               nullptr);
    size_t SavedLocals = LocalDecls.size();
    for (const LambdaCapture &Cap : LE->captures()) {
      if (Cap.capturesVariable())
        if (ValueDecl *VD = Cap.getCapturedVar(); VD && VD->getIdentifier())
          LocalDecls.push_back({VD->getIdentifier(), Cap.getLocation()});
    }
    bool Res = RecursiveASTVisitor::TraverseLambdaExpr(LE);
    LocalDecls.truncate(SavedLocals);
    return Res;
  }

  bool VisitNamedDecl(NamedDecl *ND) {
    // We only care about declarations that are visible in the current scope
    // and have the same name as the target identifier. We also skip
    // declarations that are not in the main file, since we only want to
    // remove qualifiers from references in the main file.
    if (!ND || ND->getIdentifier() != TargetIdent)
      return true;
    const DeclContext *DC = ND->getDeclContext();
    bool IsTemplateParam =
        llvm::isa<TemplateTypeParmDecl, NonTypeTemplateParmDecl,
                  TemplateTemplateParmDecl>(ND);
    if (IsTemplateParam ||
        (DC && !DC->isFileContext() && !DC->isRecord() &&
         !(llvm::isa<EnumDecl>(DC) && llvm::cast<EnumDecl>(DC)->isScoped())))
      LocalDecls.push_back({ND->getIdentifier(), ND->getLocation()});
    return true;
  }

  bool VisitDeclRefExpr(DeclRefExpr *D) {
    if (auto Ref = extractFromDeclRefExpr(D))
      maybeRewrite(*Ref);
    return !Err;
  }

  bool VisitOverloadExpr(OverloadExpr *OE) {
    if (OE->getName().getAsIdentifierInfo() && OE->getQualifierLoc()) {
      maybeRewrite(ExtractedQualifiedRef{
          OE->getQualifierLoc(),
          SourceRange(OE->getQualifierLoc().getBeginLoc(),
                      OE->getNameInfo().getLoc()),
          SourceLocation(), OE->getName().getAsIdentifierInfo()});
    }
    return !Err;
  }

  bool VisitTypeLoc(TypeLoc TL) {
    if (SkippedTypeLocStarts.contains(TL.getBeginLoc()))
      return true;
    if (auto Ref = extractFromTypeLoc(TL))
      maybeRewrite(*Ref);
    return !Err;
  }

private:
  struct LocalDeclEntry {
    const IdentifierInfo *Ident;
    SourceLocation Loc;
  };

  static bool isScopedStmt(const Stmt *S) {
    return llvm::isa<CompoundStmt, IfStmt, SwitchStmt, WhileStmt, ForStmt,
                     CXXForRangeStmt, CXXCatchStmt>(S);
  }

  // Returns true if the identifier is shadowed in any of the enclosing
  // DeclContexts up to (but not including) InsertionPoint.EffectiveContext.
  bool isShadowedInEnclosingContexts(const DeclContext *StartDC) const {
    if (!StartDC || !InsertionPoint.EffectiveContext ||
        !InsertionPoint.EffectiveContext->Encloses(StartDC))
      return false;
    // We cache the shadowing result for each DeclContext we visit, so that we
    // don't have to traverse the same DeclContext multiple times. This is
    // important for performance, since we might have many references to the
    // same symbol in the same DeclContext.
    llvm::SmallVector<const DeclContext *, 8> Visited;
    bool Shadowed = false;
    for (const DeclContext *DC = StartDC;
         DC && !DC->Equals(InsertionPoint.EffectiveContext);
         DC = DC->getParent()) {
      // Skip function/method contexts, since they don't introduce new
      // declarations that could shadow the target identifier.
      if (DC->isFunctionOrMethod())
        continue;
      // Skip the target namespace itself, since we don't want to consider
      // declarations in the target namespace as shadowing the target
      // identifier.
      if (const auto *NS = llvm::dyn_cast<NamespaceDecl>(DC);
          NS && NS->getCanonicalDecl() == CanonicalTargetNS)
        continue;
      // Check if we've already computed the shadowing result for this
      // DeclContext.
      const DeclContext *Key = DC->getPrimaryContext();
      if (auto It = ShadowCache.find(Key); It != ShadowCache.end()) {
        Shadowed = It->second;
        break;
      }
      Visited.push_back(Key);

      for (const NamedDecl *Found : DC->lookup(TargetIdent)) {
        if (!isFromTargetNamespace(Found, CanonicalTargetNS)) {
          Shadowed = true;
          break;
        }
      }
      // If the DeclContext is a CXXRecordDecl, we need to check if any of its
      // base classes have a member with the same name. If so, we consider it
      // shadowed.
      if (!Shadowed) {
        if (const auto *RD = llvm::dyn_cast<CXXRecordDecl>(DC);
            RD && RD->hasDefinition()) {
          CXXBasePaths Paths(/*FindAmbiguities=*/false, /*RecordPaths=*/false,
                             /*DetectVirtual=*/false);
          Shadowed = RD->lookupInBases(
              [&](const CXXBaseSpecifier *Spec, CXXBasePath &) {
                const auto *BaseRD = Spec->getType()->getAsCXXRecordDecl();
                return BaseRD && !BaseRD->lookup(TargetIdent).empty();
              },
              Paths);
        }
      }
      if (Shadowed)
        break;
    }
    // Cache the shadowing result for all DeclContexts we visited, so that we
    // don't have to traverse the same DeclContext multiple times.
    for (const DeclContext *Key : Visited)
      ShadowCache[Key] = Shadowed;
    return Shadowed;
  }

  bool isShadowed(SourceLocation SpelledBeginLoc,
                  const DeclContext *LookupDC) const {
    for (const LocalDeclEntry &Entry : LocalDecls) {
      if (Entry.Ident != TargetIdent)
        continue;
      if (Entry.Loc.isInvalid() ||
          !SM.isBeforeInTranslationUnit(SpelledBeginLoc, Entry.Loc))
        return true;
    }
    if (isShadowedInEnclosingContexts(LookupDC))
      return true;
    // Equality check is needed because the lexical context might be a parent
    // of the lookup context, in which case we don't need to check for
    // shadowing.
    if (LookupDC->Equals(CurrentLexicalDC))
      return false;
    return isShadowedInEnclosingContexts(CurrentLexicalDC);
  }

  void maybeRewrite(const ExtractedQualifiedRef &Ref) {
    if (Err || !InsertionPoint.EffectiveContext)
      return;

    const auto *RefNS =
        getNamespaceFromQualifier(Ref.Qualifier.getNestedNameSpecifier());
    if (!RefNS || RefNS->getCanonicalDecl() != CanonicalTargetNS)
      return;

    if (SM.isMacroBodyExpansion(Ref.Qualifier.getBeginLoc()) ||
        !SM.isWrittenInSameFile(Ref.Qualifier.getBeginLoc(),
                                Ref.Qualifier.getEndLoc()))
      return;

    // Skip references to other declarations in the target namespace.
    if (Ref.Ident && Ref.Ident != TargetIdent)
      return;

    SourceLocation BeginSpelling =
        SM.getSpellingLoc(Ref.SpelledNameRange.getBegin());
    SourceLocation EndSpelling =
        SM.getSpellingLoc(Ref.SpelledNameRange.getEnd());
    if (SM.getFileID(BeginSpelling) != SM.getMainFileID() ||
        SM.getFileID(EndSpelling) != SM.getMainFileID())
      return;

    // Leading specifiers/return types written before `Qual::` of an out-of-line
    // declaration are looked up in the lexical context rather than the
    // semantic context entered by `Qual::`.
    const DeclContext *LookupDC = CurrentSemanticDC;
    if (OutOfLineDecl &&
        SM.isBeforeInTranslationUnit(
            BeginSpelling, OutOfLineDecl->getQualifierLoc().getBeginLoc()))
      LookupDC = OutOfLineDecl->getLexicalDeclContext();
    if (!LookupDC || !InsertionPoint.EffectiveContext->Encloses(LookupDC))
      return;

    if (InsertionPoint.EffectiveLoc.isValid() &&
        SM.isBeforeInTranslationUnit(BeginSpelling,
                                     InsertionPoint.EffectiveLoc))
      return;

    auto SpelledTokens =
        TB.spelledForExpanded(TB.expandedTokens(Ref.SpelledNameRange));
    if (!SpelledTokens || SpelledTokens->empty())
      return;

    SourceLocation SpelledBegin = SpelledTokens->front().location();
    SourceLocation SpelledNameLoc = SpelledTokens->back().location();

    if (SpelledTokens->back().text(SM) != TargetName)
      return;

    unsigned BeginOffset = SM.getFileOffset(SpelledBegin);
    unsigned EndOffset = SM.getFileOffset(SpelledNameLoc);
    if (BeginOffset >= EndOffset)
      return; // Synthesized typo-correction qualifier with nothing spelled.

    if (isShadowed(SpelledBegin, LookupDC))
      return;

    if (!SeenOffsets.insert(BeginOffset).second)
      return;

    Err = Repls.add(
        tooling::Replacement(SM, SpelledBegin, EndOffset - BeginOffset, ""));
  }

  const SourceManager &SM;
  const syntax::TokenBuffer &TB;
  const NamespaceDecl *CanonicalTargetNS;
  llvm::StringRef TargetName;
  const IdentifierInfo *TargetIdent;
  const InsertionPointData &InsertionPoint;
  tooling::Replacements &Repls;
  const DeclContext *CurrentSemanticDC;
  const DeclContext *CurrentLexicalDC;
  const DeclaratorDecl *OutOfLineDecl = nullptr;
  llvm::SmallVector<LocalDeclEntry, 8> LocalDecls;
  llvm::SmallVector<size_t, 8> ScopeStack;
  llvm::DenseSet<SourceLocation> SkippedTypeLocStarts;
  llvm::DenseSet<unsigned> SeenOffsets;
  llvm::Error Err = llvm::Error::success();
  mutable llvm::DenseMap<const DeclContext *, bool> ShadowCache;
};

bool AddUsing::prepare(const Selection &Inputs) {
  auto &SM = Inputs.AST->getSourceManager();
  const auto &TB = Inputs.AST->getTokens();

  QualifierToRemove = NestedNameSpecifierLoc();
  QualifierToSpell.clear();
  SpelledQualifier = llvm::StringRef();
  SpelledName = llvm::StringRef();
  MustInsertAfterLoc = SourceLocation();

  // Do not suggest "using" in header files. That way madness lies.
  if (isHeaderFile(SM.getFileEntryRefForID(SM.getMainFileID())->getName(),
                   Inputs.AST->getLangOpts()))
    return false;

  auto *Node = Inputs.ASTSelection.commonAncestor();
  if (Node == nullptr)
    return false;

  // If we're looking at a type or NestedNameSpecifier, walk up the tree until
  // we find the "main" node we care about, which would be a qualified TypeLoc
  // or DeclRefExpr.
  for (; Node->Parent; Node = Node->Parent) {
    if (Node->ASTNode.get<NestedNameSpecifierLoc>()) {
      continue;
    }
    if (auto *T = Node->ASTNode.get<TypeLoc>()) {
      if (Node->Parent->ASTNode.get<NestedNameSpecifierLoc>())
        continue;
      if (isa<TagType, TemplateSpecializationType,
              DeducedTemplateSpecializationType, TypedefType, UsingType,
              UnresolvedUsingType>(T->getTypePtr()))
        break;
      // Find the outermost TypeLoc.
      if (Node->Parent->ASTNode.get<TypeLoc>())
        continue;
    }
    break;
  }
  if (Node == nullptr)
    return false;

  std::optional<ExtractedQualifiedRef> Extracted;
  if (auto *D = Node->ASTNode.get<DeclRefExpr>())
    Extracted = extractFromDeclRefExpr(D);
  else if (auto *T = Node->ASTNode.get<TypeLoc>())
    Extracted = extractFromTypeLoc(*T);

  if (!Extracted)
    return false;

  QualifierToRemove = Extracted->Qualifier;
  MustInsertAfterLoc = Extracted->MustInsertAfterLoc;

  if (!QualifierToRemove ||
      // FIXME: This only supports removing qualifiers that are made up of just
      // namespace names. If qualifier contains a type, we could take the
      // longest namespace prefix and remove that.
      QualifierToRemove.getNestedNameSpecifier().getKind() !=
          NestedNameSpecifier::Kind::Namespace ||
      // Respect user config.
      isNamespaceForbidden(Inputs, QualifierToRemove.getNestedNameSpecifier()))
    return false;
  // Macros are difficult. We only want to offer code action when what's spelled
  // under the cursor is a namespace qualifier. If it's a macro that expands to
  // a qualifier, user would not know what code action will actually change.
  // On the other hand, if the qualifier is part of the macro argument, we
  // should still support that.
  if (SM.isMacroBodyExpansion(QualifierToRemove.getBeginLoc()) ||
      !SM.isWrittenInSameFile(QualifierToRemove.getBeginLoc(),
                              QualifierToRemove.getEndLoc())) {
    return false;
  }

  auto SpelledTokens =
      TB.spelledForExpanded(TB.expandedTokens(Extracted->SpelledNameRange));
  if (!SpelledTokens || SpelledTokens->empty())
    return false;
  auto SpelledRange =
      syntax::Token::range(SM, SpelledTokens->front(), SpelledTokens->back());
  // We only drop qualifiers that're namespaces, so this is safe.
  std::tie(SpelledQualifier, SpelledName) =
      splitQualifiedName(SpelledRange.text(SM));
  QualifierToSpell = getNNSLAsString(
      QualifierToRemove, Inputs.AST->getASTContext().getPrintingPolicy());
  if (!llvm::StringRef(QualifierToSpell).ends_with(SpelledQualifier) ||
      SpelledName.empty())
    return false; // What's spelled doesn't match the qualifier.
  return true;
}

Expected<Tweak::Effect> AddUsing::apply(const Selection &Inputs) {
  auto &ASTCtx = Inputs.AST->getASTContext();
  auto &SM = ASTCtx.getSourceManager();

  const auto *TargetNS =
      getNamespaceFromQualifier(QualifierToRemove.getNestedNameSpecifier());
  if (!TargetNS)
    return error("Qualifier is not a namespace");

  auto InsertionPoint = findInsertionPoint(Inputs, QualifierToRemove,
                                           SpelledName, MustInsertAfterLoc);
  if (!InsertionPoint) {
    return InsertionPoint.takeError();
  }

  tooling::Replacements R;
  if (InsertionPoint->Loc.isValid()) {
    // Add the using statement at appropriate location.
    std::string UsingText;
    llvm::raw_string_ostream UsingTextStream(UsingText);
    UsingTextStream << "using ";
    if (InsertionPoint->AlwaysFullyQualify &&
        !QualifierToRemove.getNestedNameSpecifier().isFullyQualified())
      UsingTextStream << "::";
    UsingTextStream << QualifierToSpell << SpelledName << ";"
                    << InsertionPoint->Suffix;

    assert(SM.getFileID(InsertionPoint->Loc) == SM.getMainFileID());
    if (auto Err = R.add(tooling::Replacement(SM, InsertionPoint->Loc, 0,
                                              UsingTextStream.str()))) {
      return std::move(Err);
    }
  }

  QualifiedRefCollector Collector(ASTCtx, Inputs.AST->getTokens(),
                                  TargetNS->getCanonicalDecl(), SpelledName,
                                  *InsertionPoint, R);
  if (InsertionPoint->LocalScope) {
    Collector.TraverseStmt(const_cast<Stmt *>(InsertionPoint->LocalScope));
  } else {
    for (Decl *D : Inputs.AST->getLocalTopLevelDecls())
      if (!Collector.TraverseDecl(D))
        break;
  }
  if (auto Err = Collector.takeError())
    return std::move(Err);

  return Effect::mainFileEdit(SM, std::move(R));
}

} // namespace
} // namespace clangd
} // namespace clang
