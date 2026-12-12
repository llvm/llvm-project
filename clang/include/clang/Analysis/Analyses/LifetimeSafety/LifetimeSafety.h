//===- LifetimeSafety.h - C++ Lifetime Safety Analysis -*----------- C++-*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the main entry point and orchestrator for the C++ Lifetime
// Safety Analysis. It coordinates the entire analysis pipeline: fact
// generation, loan propagation, live origins analysis, and enforcement of
// lifetime safety policy.
//
// The analysis is based on the concepts of "origins" and "loans" to track
// pointer lifetimes and detect issues like use-after-free and dangling
// pointers. See the RFC for more details:
// https://discourse.llvm.org/t/rfc-intra-procedural-lifetime-analysis-in-clang/86291
//
//===----------------------------------------------------------------------===//
#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_H

#include "clang/AST/Decl.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Facts.h"
#include "clang/Analysis/Analyses/LifetimeSafety/LifetimeStats.h"
#include "clang/Analysis/Analyses/LifetimeSafety/LiveOrigins.h"
#include "clang/Analysis/Analyses/LifetimeSafety/LoanPropagation.h"
#include "clang/Analysis/Analyses/LifetimeSafety/MovedLoans.h"
#include "clang/Analysis/Analyses/LifetimeSafety/Origins.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/Support/Allocator.h"
#include <cstddef>
#include <memory>

namespace clang {
class LifetimeBoundAttr;
class LifetimeCaptureByAttr;
} // namespace clang

namespace clang::lifetimes {

struct LifetimeSafetyOpts {
  /// Maximum number of CFG blocks to analyze. Functions with larger CFGs will
  /// be skipped.
  size_t MaxCFGBlocks = 0;

  /// Whether to suggest lifetime annotations.
  bool SuggestAnnotations = false;

  bool CheckNoescapeViolations = false;
  bool CheckLifetimeboundViolations = false;
  bool CheckMisplacedLifetimebound = false;
  bool CheckInapplicableLifetimebound = false;
  bool CheckFieldOriginEscape = false;
  /// Whether to model non-trivial destructors at scope exit as uses.
  bool CheckDestructorUses = false;
  bool CheckCaptureByViolations = false;
};

/// Enum to track functions visible across or within TU.
enum class WarningScope {
  CrossTU, // For warnings on declarations visible across Translation Units.
  IntraTU  // For warnings on functions local to a Translation Unit.
};

/// Abstract interface for operations requiring Sema access.
///
/// This class exists to break a circular dependency: the LifetimeSafety
/// analysis target cannot directly depend on clangSema (which would create the
/// cycle: clangSema -> clangAnalysis -> clangAnalysisLifetimeSafety ->
/// clangSema).
///
/// Instead, this interface is implemented in AnalysisBasedWarnings.cpp (part of
/// clangSema), allowing the analysis to report diagnostics and modify the AST
/// through Sema without introducing a circular dependency.
class LifetimeSafetySemaHelper {
public:
  LifetimeSafetySemaHelper() = default;
  virtual ~LifetimeSafetySemaHelper() = default;

  virtual void reportUseAfterScope(const Expr *IssueExpr, const UseSite &Use,
                                   const Expr *MovedExpr,
                                   SourceLocation FreeLoc,
                                   llvm::ArrayRef<const Expr *> ExprChain) {}

  // TODO: Report where the object was destroyed when that happens before the
  // return (inner scopes, temporaries).
  virtual void reportUseAfterReturn(const Expr *IssueExpr,
                                    const Expr *ReturnExpr,
                                    const Expr *MovedExpr,
                                    llvm::ArrayRef<const Expr *> ExprChain) {}

  virtual void reportDanglingField(const Expr *IssueExpr,
                                   const FieldDecl *Field,
                                   const Expr *MovedExpr,
                                   bool IsCapturedByLambda,
                                   SourceLocation ExpiryLoc,
                                   llvm::ArrayRef<const Expr *> ExprChain) {}

  virtual void reportDanglingGlobal(const Expr *IssueExpr,
                                    const VarDecl *DanglingGlobal,
                                    const Expr *MovedExpr,
                                    SourceLocation ExpiryLoc,
                                    llvm::ArrayRef<const Expr *> ExprChain,
                                    bool IsMain = false) {}

  // Reports when a reference/iterator is used after the container operation
  // that invalidated it.
  virtual void
  reportUseAfterInvalidation(const Expr *IssueExpr, const UseSite &Use,
                             const Expr *InvalidationExpr,
                             llvm::ArrayRef<const Expr *> ExprChain) {}
  virtual void
  reportUseAfterInvalidation(const ParmVarDecl *PVD, const UseSite &Use,
                             const Expr *InvalidationExpr,
                             llvm::ArrayRef<const Expr *> ExprChain) {}
  virtual void reportInvalidatedField(const Expr *IssueExpr,
                                      const FieldDecl *Field,
                                      const Expr *InvalidationExpr,
                                      llvm::ArrayRef<const Expr *> ExprChain) {}
  virtual void reportInvalidatedField(const ParmVarDecl *PVD,
                                      const FieldDecl *Field,
                                      const Expr *InvalidationExpr,
                                      llvm::ArrayRef<const Expr *> ExprChain) {}
  virtual void reportInvalidatedGlobal(const Expr *IssueExpr,
                                       const VarDecl *Global,
                                       const Expr *InvalidationExpr,
                                       llvm::ArrayRef<const Expr *> ExprChain) {
  }
  virtual void reportInvalidatedGlobal(const ParmVarDecl *PVD,
                                       const VarDecl *Global,
                                       const Expr *InvalidationExpr,
                                       llvm::ArrayRef<const Expr *> ExprChain) {
  }

  using EscapingTarget =
      llvm::PointerUnion<const Expr *, const FieldDecl *, const VarDecl *,
                         const CXXMethodDecl *>;

  // Suggests lifetime bound annotations for function parameters.
  virtual void suggestLifetimeboundToParmVar(WarningScope Scope,
                                             const ParmVarDecl *ParmToAnnotate,
                                             EscapingTarget Target) {}

  // Reports misuse of [[clang::noescape]] when parameter escapes through return
  virtual void reportNoescapeViolation(const ParmVarDecl *ParmWithNoescape,
                                       const Expr *EscapeExpr) {}
  // Reports misuse of [[clang::noescape]] when parameter escapes through field
  virtual void reportNoescapeViolation(const ParmVarDecl *ParmWithNoescape,
                                       const FieldDecl *EscapeField) {}
  // Reports misuse of [[clang::noescape]] when parameter escapes through
  // assignment to a global variable
  virtual void reportNoescapeViolation(const ParmVarDecl *ParmWithNoescape,
                                       const VarDecl *EscapeGlobal) {}
  // Reports misuse of [[clang::noescape]] when parameter escapes into the
  // object of the method, e.g. through a base initializer or
  // [[clang::lifetime_capture_by_this]].
  virtual void reportNoescapeViolation(const ParmVarDecl *ParmWithNoescape,
                                       const CXXMethodDecl *EscapeMethod) {}

  // Reports misuse of [[clang::lifetimebound]] when parameter doesn't escape
  // through return.
  virtual void
  reportLifetimeboundViolation(const ParmVarDecl *ParmWithLifetimebound) {}

  // Reports misuse of [[clang::lifetimebound]] when implicit this parameter
  // doesn't escape through return.
  virtual void
  reportLifetimeboundViolation(const CXXMethodDecl *MDWithLifetimebound) {}

  // Reports a parameter captured by an entity that its
  // [[clang::lifetime_capture_by]] attributes do not name. \p CapturerIdx is
  // the index such an attribute uses for that entity, and \p CapturedBy is the
  // field, global or parameter it is captured by, if known.
  virtual void reportCaptureByViolation(const ParmVarDecl *PVD,
                                        const LifetimeCaptureByAttr *Attr,
                                        int CapturerIdx,
                                        const ValueDecl *CapturedBy) {}

  // Reports a member function definition that has [[clang::lifetimebound]] on
  // the implicit this parameter when the canonical declaration does not.
  virtual void reportMisplacedLifetimebound(WarningScope Scope,
                                            const CXXMethodDecl *FDef,
                                            const CXXMethodDecl *FDecl) {}

  // Reports a function definition parameter that has [[clang::lifetimebound]]
  // when the corresponding parameter in the canonical declaration.
  virtual void reportMisplacedLifetimebound(WarningScope Scope,
                                            const ParmVarDecl *PVDDef,
                                            const ParmVarDecl *PVDDecl) {}

  virtual void reportInapplicableLifetimebound(const ParmVarDecl *PVD) {}
  virtual void reportLifetimeboundReturn(const LifetimeBoundAttr &Attr,
                                         QualType Type, bool isCtor,
                                         bool IsStrict) {}

  // Suggests lifetime bound annotations for implicit this.
  virtual void suggestLifetimeboundToImplicitThis(WarningScope Scope,
                                                  const CXXMethodDecl *MD,
                                                  const Expr *EscapeExpr) {}

  // Reports when a member function returns an origin of a field.
  virtual void reportFieldOriginEscape(const CXXMethodDecl *MD,
                                       const FieldDecl *FD,
                                       const Expr *EscapeExpr) {}

  // Adds inferred lifetime bound attribute for implicit this to its
  // TypeSourceInfo.
  virtual void addLifetimeBoundToImplicitThis(const CXXMethodDecl *MD) {}
};

/// The main entry point for the analysis.
void runLifetimeSafetyAnalysis(AnalysisDeclContext &AC,
                               LifetimeSafetySemaHelper *SemaHelper,
                               const LifetimeSafetyOpts &Opts,
                               LifetimeSafetyStats &Stats, bool CollectStats);

namespace internal {

void collectLifetimeStats(AnalysisDeclContext &AC, OriginManager &OM,
                          LifetimeSafetyStats &Stats);

/// An object to hold the factories for immutable collections, ensuring
/// that all created states share the same underlying memory management.
struct LifetimeFactory {
  explicit LifetimeFactory(llvm::BumpPtrAllocator &Alloc)
      : OriginMapFactory(Alloc), LoanSetFactory(Alloc),
        MovedLoansMapFactory(Alloc), LivenessMapFactory(Alloc) {}

  OriginLoanMap::Factory OriginMapFactory;
  LoanSet::Factory LoanSetFactory;
  MovedLoansMap::Factory MovedLoansMapFactory;
  LivenessMap::Factory LivenessMapFactory;
};

/// Running the lifetime safety analysis and querying its results. It
/// encapsulates the various dataflow analyses.
class LifetimeSafetyAnalysis {
public:
  LifetimeSafetyAnalysis(AnalysisDeclContext &AC,
                         LifetimeSafetySemaHelper *SemaHelper,
                         const LifetimeSafetyOpts &LSOpts);

  void run();

  /// \note These are provided only for testing purposes.
  LoanPropagationAnalysis &getLoanPropagation() const {
    return *LoanPropagation;
  }
  LiveOriginsAnalysis &getLiveOrigins() const { return *LiveOrigins; }
  FactManager &getFactManager() { return *FactMgr; }

private:
  AnalysisDeclContext &AC;
  LifetimeSafetySemaHelper *SemaHelper;
  const LifetimeSafetyOpts LSOpts;
  /// Backs the facts, origins, loans and lattices of the analyzed function.
  /// Also backs the never-destroyed dataflow states of the analyses below.
  llvm::BumpPtrAllocator Allocator;
  LifetimeFactory Factory{Allocator};
  std::unique_ptr<FactManager> FactMgr;
  std::unique_ptr<LiveOriginsAnalysis> LiveOrigins;
  std::unique_ptr<LoanPropagationAnalysis> LoanPropagation;
  std::unique_ptr<MovedLoansAnalysis> MovedLoans;
};
} // namespace internal
} // namespace clang::lifetimes

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_LIFETIMESAFETY_H
