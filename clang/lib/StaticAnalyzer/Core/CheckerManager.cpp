//===- CheckerManager.cpp - Static Analyzer Checker Manager ---------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines the Static Analyzer Checker Manager.
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/CheckerManager.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/ProgramPoint.h"
#include "clang/Basic/JsonSupport.h"
#include "clang/Basic/LLVM.h"
#include "clang/Driver/DriverDiagnostic.h"
#include "clang/StaticAnalyzer/Core/Checker.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CallEvent.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CheckerContext.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CoreEngine.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/ExprEngine.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/SVals.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/TimeProfiler.h"
#include <cassert>
#include <optional>
#include <vector>

using namespace clang;
using namespace ento;

/// The checkers registered for each kind of callback.
struct CheckerManager::CallbackLists {
  struct DeclCheckerInfo {
    CheckDeclFunc CheckFn;
    HandlesDeclFunc IsForDeclFn;
  };
  std::vector<DeclCheckerInfo> DeclCheckers;

  std::vector<CheckDeclFunc> BodyCheckers;

  using CachedDeclCheckers = SmallVector<CheckDeclFunc, 4>;
  using CachedDeclCheckersMapTy = llvm::DenseMap<unsigned, CachedDeclCheckers>;
  CachedDeclCheckersMapTy CachedDeclCheckersMap;

  struct StmtCheckerInfo {
    CheckStmtFunc CheckFn;
    HandlesStmtFunc IsForStmtFn;
    bool IsPreVisit;
  };
  std::vector<StmtCheckerInfo> StmtCheckers;

  using CachedStmtCheckers = SmallVector<CheckStmtFunc, 4>;
  using CachedStmtCheckersMapTy = llvm::DenseMap<unsigned, CachedStmtCheckers>;
  CachedStmtCheckersMapTy CachedStmtCheckersMap;

  const CachedStmtCheckers &getCachedStmtCheckersFor(const Stmt *S,
                                                     bool isPreVisit);

  /// Returns the checkers that have registered for callbacks of the
  /// given \p Kind.
  const std::vector<CheckObjCMessageFunc> &
  getObjCMessageCheckers(ObjCMessageVisitKind Kind) const;

  std::vector<CheckObjCMessageFunc> PreObjCMessageCheckers;
  std::vector<CheckObjCMessageFunc> PostObjCMessageCheckers;
  std::vector<CheckObjCMessageFunc> ObjCMessageNilCheckers;

  std::vector<CheckCallFunc> PreCallCheckers;
  std::vector<CheckCallFunc> PostCallCheckers;

  std::vector<CheckLifetimeEndFunc> LifetimeEndCheckers;

  std::vector<CheckLocationFunc> LocationCheckers;

  std::vector<CheckBindFunc> BindCheckers;

  std::vector<CheckBlockEntranceFunc> BlockEntranceCheckers;

  std::vector<CheckEndAnalysisFunc> EndAnalysisCheckers;

  std::vector<CheckBeginFunctionFunc> BeginFunctionCheckers;
  std::vector<CheckEndFunctionFunc> EndFunctionCheckers;

  std::vector<CheckBranchConditionFunc> BranchConditionCheckers;

  std::vector<CheckNewAllocatorFunc> NewAllocatorCheckers;

  std::vector<CheckLiveSymbolsFunc> LiveSymbolsCheckers;

  std::vector<CheckDeadSymbolsFunc> DeadSymbolsCheckers;

  std::vector<CheckRegionChangesFunc> RegionChangesCheckers;

  std::vector<CheckPointerEscapeFunc> PointerEscapeCheckers;

  std::vector<EvalAssumeFunc> EvalAssumeCheckers;

  std::vector<EvalCallFunc> EvalCallCheckers;

  std::vector<CheckEndOfTranslationUnit> EndOfTranslationUnitCheckers;
};

void CheckerManager::CallbackListsDeleter::operator()(
    CallbackLists *Lists) const {
  delete Lists;
}

CheckerManager::CallbackLists *CheckerManager::createCallbackLists() {
  return new CallbackLists;
}

bool CheckerManager::hasPathSensitiveCheckers() const {
  const auto IfAnyAreNonEmpty = [](const auto &...Callbacks) -> bool {
    return (!Callbacks.empty() || ...);
  };
  return IfAnyAreNonEmpty(
      Lists->StmtCheckers, Lists->PreObjCMessageCheckers,
      Lists->ObjCMessageNilCheckers, Lists->PostObjCMessageCheckers,
      Lists->PreCallCheckers, Lists->PostCallCheckers,
      Lists->LifetimeEndCheckers, Lists->LocationCheckers, Lists->BindCheckers,
      Lists->BlockEntranceCheckers, Lists->EndAnalysisCheckers,
      Lists->BeginFunctionCheckers, Lists->EndFunctionCheckers,
      Lists->BranchConditionCheckers, Lists->NewAllocatorCheckers,
      Lists->LiveSymbolsCheckers, Lists->DeadSymbolsCheckers,
      Lists->RegionChangesCheckers, Lists->PointerEscapeCheckers,
      Lists->EvalAssumeCheckers, Lists->EvalCallCheckers,
      Lists->EndOfTranslationUnitCheckers);
}

void CheckerManager::reportInvalidCheckerOptionValue(
    const CheckerFrontend *Checker, StringRef OptionName,
    StringRef ExpectedValueDesc) const {

  getDiagnostics().Report(diag::err_analyzer_checker_option_invalid_input)
      << (llvm::Twine(Checker->getName()) + ":" + OptionName).str()
      << ExpectedValueDesc;
}

std::unique_ptr<CheckerBackend> &
CheckerManager::getCheckerSlot(CheckerTag Tag) {
  return CheckerTags[Tag];
}

bool CheckerManager::hasCheckerWithTag(CheckerTag Tag) const {
  return CheckerTags.contains(Tag);
}

//===----------------------------------------------------------------------===//
// Functions for running checkers for AST traversing..
//===----------------------------------------------------------------------===//

void CheckerManager::runCheckersOnASTDecl(const Decl *D, AnalysisManager& mgr,
                                          BugReporter &BR) {
  assert(D);

  unsigned DeclKind = D->getKind();
  auto [CCI, Inserted] = Lists->CachedDeclCheckersMap.try_emplace(DeclKind);
  CallbackLists::CachedDeclCheckers *checkers = &(CCI->second);
  if (Inserted) {
    // Find the checkers that should run for this Decl and cache them.
    for (const auto &info : Lists->DeclCheckers)
      if (info.IsForDeclFn(D))
        checkers->push_back(info.CheckFn);
  }

  assert(checkers);
  for (const auto &checker : *checkers)
    checker(D, mgr, BR);
}

void CheckerManager::runCheckersOnASTBody(const Decl *D, AnalysisManager& mgr,
                                          BugReporter &BR) {
  assert(D && D->hasBody());

  for (const auto &BodyChecker : Lists->BodyCheckers)
    BodyChecker(D, mgr, BR);
}

//===----------------------------------------------------------------------===//
// Functions for running checkers for path-sensitive checking.
//===----------------------------------------------------------------------===//

template <typename CHECK_CTX>
static void expandGraphWithCheckers(CHECK_CTX checkCtx, ExplodedNodeSet &Dst,
                                    const ExplodedNodeSet &Src) {
  if (Src.empty())
    return;

  typename CHECK_CTX::CheckersTy::const_iterator
      I = checkCtx.checkers_begin(), E = checkCtx.checkers_end();
  if (I == E) {
    Dst.insert(Src);
    return;
  }

  ExplodedNodeSet Tmp1, Tmp2;
  const ExplodedNodeSet *PrevSet = &Src;

  for (; I != E; ++I) {
    ExplodedNodeSet *CurrSet = nullptr;
    if (I+1 == E)
      CurrSet = &Dst;
    else {
      CurrSet = (PrevSet == &Tmp1) ? &Tmp2 : &Tmp1;
      CurrSet->clear();
    }

    CurrSet->insert(*PrevSet);
    for (const auto &NI : *PrevSet)
      checkCtx.runChecker(*I, NI, *CurrSet);

    // If all the produced transitions are sinks, stop.
    if (CurrSet->empty())
      return;

    // Update which NodeSet is the current one.
    PrevSet = CurrSet;
  }
}

namespace {

/// A time trace scope that only exists when -ftime-trace is enabled.
using CheckerTimeTraceScope = std::optional<llvm::TimeTraceScope>;

template <typename... ArgTys>
CheckerTimeTraceScope timeTraceScope(const CheckerManager &Mgr,
                                     ArgTys &&...Args) {
  if (!Mgr.isTimeTraceEnabled())
    return std::nullopt;
  return CheckerTimeTraceScope(std::in_place, std::forward<ArgTys>(Args)...);
}

/// Like timeTraceScope, but names the scope after the checker. The name is
/// only built when -ftime-trace is enabled, because getDebugTag is virtual.
CheckerTimeTraceScope checkerTimeTraceScope(const ExprEngine &Eng,
                                            StringRef Name,
                                            const CheckerBackend *Checker) {
  if (!Eng.getCheckerManager().isTimeTraceEnabled())
    return std::nullopt;
  StringRef CheckerTag = Checker ? Checker->getDebugTag() : "<unknown>";
  return CheckerTimeTraceScope(std::in_place, (Name + ":" + CheckerTag).str());
}

  struct CheckStmtContext {
    using CheckersTy = SmallVectorImpl<CheckerManager::CheckStmtFunc>;

    bool IsPreVisit;
    const CheckersTy &Checkers;
    const Stmt *S;
    ExprEngine &Eng;
    bool WasInlined;

    CheckStmtContext(bool isPreVisit, const CheckersTy &checkers,
                     const Stmt *s, ExprEngine &eng, bool wasInlined = false)
        : IsPreVisit(isPreVisit), Checkers(checkers), S(s), Eng(eng),
          WasInlined(wasInlined) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckStmtFunc checkFn, ExplodedNode *Pred,
                    ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "Stmt", checkFn.Checker);
      // FIXME: Remove respondsToCallback from CheckerContext;
      ProgramPoint::Kind K =  IsPreVisit ? ProgramPoint::PreStmtKind :
                                           ProgramPoint::PostStmtKind;
      const ProgramPoint &L = ProgramPoint::getProgramPoint(
          S, K, Pred->getStackFrame(), checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L, WasInlined);
      checkFn(S, C);
    }
  };

} // namespace

/// Run checkers for visiting Stmts.
void CheckerManager::runCheckersForStmt(bool isPreVisit,
                                        ExplodedNodeSet &Dst,
                                        const ExplodedNodeSet &Src,
                                        const Stmt *S,
                                        ExprEngine &Eng,
                                        bool WasInlined) {
  CheckStmtContext C(isPreVisit, Lists->getCachedStmtCheckersFor(S, isPreVisit),
                     S, Eng, WasInlined);
  auto TimeScope = timeTraceScope(
      *this, isPreVisit ? "CheckerManager::runCheckersForStmt (Pre)"
                        : "CheckerManager::runCheckersForStmt (Post)");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

  struct CheckObjCMessageContext {
    using CheckersTy = std::vector<CheckerManager::CheckObjCMessageFunc>;

    ObjCMessageVisitKind Kind;
    bool WasInlined;
    const CheckersTy &Checkers;
    const ObjCMethodCall &Msg;
    ExprEngine &Eng;

    CheckObjCMessageContext(ObjCMessageVisitKind visitKind,
                            const CheckersTy &checkers,
                            const ObjCMethodCall &msg, ExprEngine &eng,
                            bool wasInlined)
        : Kind(visitKind), WasInlined(wasInlined), Checkers(checkers), Msg(msg),
          Eng(eng) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckObjCMessageFunc checkFn,
                    ExplodedNode *Pred, ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "ObjCMsg", checkFn.Checker);
      bool IsPreVisit;

      switch (Kind) {
        case ObjCMessageVisitKind::Pre:
          IsPreVisit = true;
          break;
        case ObjCMessageVisitKind::MessageNil:
        case ObjCMessageVisitKind::Post:
          IsPreVisit = false;
          break;
      }

      const ProgramPoint &L = Msg.getProgramPoint(IsPreVisit,checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L, WasInlined);

      checkFn(*Msg.cloneWithState<ObjCMethodCall>(Pred->getState()), C);
    }
  };

} // namespace

/// Run checkers for visiting obj-c messages.
void CheckerManager::runCheckersForObjCMessage(ObjCMessageVisitKind visitKind,
                                               ExplodedNodeSet &Dst,
                                               const ExplodedNodeSet &Src,
                                               const ObjCMethodCall &msg,
                                               ExprEngine &Eng,
                                               bool WasInlined) {
  const auto &checkers = Lists->getObjCMessageCheckers(visitKind);
  CheckObjCMessageContext C(visitKind, checkers, msg, Eng, WasInlined);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForObjCMessage");
  expandGraphWithCheckers(C, Dst, Src);
}

const std::vector<CheckerManager::CheckObjCMessageFunc> &
CheckerManager::CallbackLists::getObjCMessageCheckers(
    ObjCMessageVisitKind Kind) const {
  switch (Kind) {
  case ObjCMessageVisitKind::Pre:
    return PreObjCMessageCheckers;
    break;
  case ObjCMessageVisitKind::Post:
    return PostObjCMessageCheckers;
  case ObjCMessageVisitKind::MessageNil:
    return ObjCMessageNilCheckers;
  }
  llvm_unreachable("Unknown Kind");
}

namespace {

  // FIXME: This has all the same signatures as CheckObjCMessageContext.
  // Is there a way we can merge the two?
  struct CheckCallContext {
    using CheckersTy = std::vector<CheckerManager::CheckCallFunc>;

    bool IsPreVisit, WasInlined;
    const CheckersTy &Checkers;
    const CallEvent &Call;
    ExprEngine &Eng;

    CheckCallContext(bool isPreVisit, const CheckersTy &checkers,
                     const CallEvent &call, ExprEngine &eng,
                     bool wasInlined)
        : IsPreVisit(isPreVisit), WasInlined(wasInlined), Checkers(checkers),
          Call(call), Eng(eng) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckCallFunc checkFn, ExplodedNode *Pred,
                    ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "Call", checkFn.Checker);
      const ProgramPoint &L = Call.getProgramPoint(IsPreVisit,checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L, WasInlined);

      checkFn(*Call.cloneWithState(Pred->getState()), C);
    }
  };

} // namespace

/// Run checkers for visiting an abstract call event.
void CheckerManager::runCheckersForCallEvent(bool isPreVisit,
                                             ExplodedNodeSet &Dst,
                                             const ExplodedNodeSet &Src,
                                             const CallEvent &Call,
                                             ExprEngine &Eng,
                                             bool WasInlined) {
  CheckCallContext C(
      isPreVisit, isPreVisit ? Lists->PreCallCheckers : Lists->PostCallCheckers,
      Call, Eng, WasInlined);
  auto TimeScope = timeTraceScope(
      *this, isPreVisit ? "CheckerManager::runCheckersForCallEvent (Pre)"
                        : "CheckerManager::runCheckersForCallEvent (Post)");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

struct CheckLifetimeEndContext {
  using CheckersTy = std::vector<CheckerManager::CheckLifetimeEndFunc>;

  const CheckersTy &Checkers;
  const VarDecl *Decl;
  ExprEngine &Eng;

  CheckLifetimeEndContext(const CheckersTy &checkers, const VarDecl *decl,
                          ExprEngine &eng)
      : Checkers(checkers), Decl(decl), Eng(eng) {}

  CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
  CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

  void runChecker(CheckerManager::CheckLifetimeEndFunc checkFn,
                  ExplodedNode *Pred, ExplodedNodeSet &Dst) {
    assert(Pred->getLocation().getAs<LifetimeEnd>().has_value());
    const ProgramPoint L = Pred->getLocation().withTag(checkFn.Checker);
    CheckerContext C(Eng, Pred, Dst, L);
    checkFn(Decl, C);
  }
};

} // namespace

/// Run checkers for end of variable lifetime
void CheckerManager::runCheckersForLifetimeEnd(ExplodedNodeSet &Dst,
                                               const ExplodedNodeSet &Src,
                                               const VarDecl *Decl,
                                               ExprEngine &Eng) {
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForLifetimeEnd");
  CheckLifetimeEndContext C(Lists->LifetimeEndCheckers, Decl, Eng);
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

  struct CheckLocationContext {
    using CheckersTy = std::vector<CheckerManager::CheckLocationFunc>;

    const CheckersTy &Checkers;
    SVal Loc;
    bool IsLoad;
    const Stmt *NodeEx; /* Will become a CFGStmt */
    const Stmt *BoundEx;
    ExprEngine &Eng;

    CheckLocationContext(const CheckersTy &checkers,
                         SVal loc, bool isLoad, const Stmt *NodeEx,
                         const Stmt *BoundEx,
                         ExprEngine &eng)
        : Checkers(checkers), Loc(loc), IsLoad(isLoad), NodeEx(NodeEx),
          BoundEx(BoundEx), Eng(eng) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckLocationFunc checkFn,
                    ExplodedNode *Pred, ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "Loc", checkFn.Checker);
      ProgramPoint::Kind K =  IsLoad ? ProgramPoint::PreLoadKind :
                                       ProgramPoint::PreStoreKind;
      const ProgramPoint &L = ProgramPoint::getProgramPoint(
          NodeEx, K, Pred->getStackFrame(), checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L);
      checkFn(Loc, IsLoad, BoundEx, C);
    }
  };

} // namespace

/// Run checkers for load/store of a location.

void CheckerManager::runCheckersForLocation(ExplodedNodeSet &Dst,
                                            const ExplodedNodeSet &Src,
                                            SVal location, bool isLoad,
                                            const Stmt *NodeEx,
                                            const Stmt *BoundEx,
                                            ExprEngine &Eng) {
  CheckLocationContext C(Lists->LocationCheckers, location, isLoad, NodeEx,
                         BoundEx, Eng);
  auto TimeScope = timeTraceScope(
      *this, isLoad ? "CheckerManager::runCheckersForLocation (Load)"
                    : "CheckerManager::runCheckersForLocation (Store)");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

  struct CheckBindContext {
    using CheckersTy = std::vector<CheckerManager::CheckBindFunc>;

    const CheckersTy &Checkers;
    SVal Loc;
    SVal Val;
    const Stmt *S;
    ExprEngine &Eng;
    const ProgramPoint &PP;
    bool AtDeclInit;

    CheckBindContext(const CheckersTy &checkers, SVal loc, SVal val,
                     const Stmt *s, bool AtDeclInit, ExprEngine &eng,
                     const ProgramPoint &pp)
        : Checkers(checkers), Loc(loc), Val(val), S(s), Eng(eng), PP(pp),
          AtDeclInit(AtDeclInit) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckBindFunc checkFn, ExplodedNode *Pred,
                    ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "Bind", checkFn.Checker);
      const ProgramPoint &L = PP.withTag(checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L);

      checkFn(Loc, Val, S, AtDeclInit, C);
    }
  };

  llvm::TimeTraceMetadata getTimeTraceBindMetadata(SVal Val) {
    assert(llvm::timeTraceProfilerEnabled());
    std::string Name;
    llvm::raw_string_ostream OS(Name);
    Val.dumpToStream(OS);
    return llvm::TimeTraceMetadata{OS.str(), ""};
  }

} // namespace

/// Run checkers for binding of a value to a location.
void CheckerManager::runCheckersForBind(ExplodedNodeSet &Dst,
                                        const ExplodedNodeSet &Src,
                                        SVal location, SVal val, const Stmt *S,
                                        bool AtDeclInit, ExprEngine &Eng,
                                        const ProgramPoint &PP) {
  CheckBindContext C(Lists->BindCheckers, location, val, S, AtDeclInit, Eng,
                     PP);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForBind",
                     [&val]() { return getTimeTraceBindMetadata(val); });
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {
struct CheckBlockEntranceContext {
  using CheckBlockEntranceFunc = CheckerManager::CheckBlockEntranceFunc;
  using CheckersTy = std::vector<CheckBlockEntranceFunc>;

  const CheckersTy &Checkers;
  const BlockEntrance &Entrance;
  ExprEngine &Eng;

  CheckBlockEntranceContext(const CheckersTy &Checkers,
                            const BlockEntrance &Entrance, ExprEngine &Eng)
      : Checkers(Checkers), Entrance(Entrance), Eng(Eng) {}

  auto checkers_begin() const { return Checkers.begin(); }
  auto checkers_end() const { return Checkers.end(); }

  void runChecker(CheckBlockEntranceFunc CheckFn, ExplodedNode *Pred,
                  ExplodedNodeSet &Dst) {
    auto TimeScope =
        checkerTimeTraceScope(Eng, "BlockEntrance", CheckFn.Checker);
    CheckerContext C(Eng, Pred, Dst, Entrance.withTag(CheckFn.Checker));
    CheckFn(Entrance, C);
  }
};

} // namespace

void CheckerManager::runCheckersForBlockEntrance(ExplodedNodeSet &Dst,
                                                 const ExplodedNodeSet &Src,
                                                 const BlockEntrance &Entrance,
                                                 ExprEngine &Eng) const {
  CheckBlockEntranceContext C(Lists->BlockEntranceCheckers, Entrance, Eng);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForBlockEntrance");
  expandGraphWithCheckers(C, Dst, Src);
}

void CheckerManager::runCheckersForEndAnalysis(ExplodedGraph &G,
                                               BugReporter &BR,
                                               ExprEngine &Eng) {
  for (const auto &EndAnalysisChecker : Lists->EndAnalysisCheckers)
    EndAnalysisChecker(G, BR, Eng);
}

namespace {

struct CheckBeginFunctionContext {
  using CheckersTy = std::vector<CheckerManager::CheckBeginFunctionFunc>;

  const CheckersTy &Checkers;
  ExprEngine &Eng;
  const ProgramPoint &PP;

  CheckBeginFunctionContext(const CheckersTy &Checkers, ExprEngine &Eng,
                            const ProgramPoint &PP)
      : Checkers(Checkers), Eng(Eng), PP(PP) {}

  CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
  CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

  void runChecker(CheckerManager::CheckBeginFunctionFunc checkFn,
                  ExplodedNode *Pred, ExplodedNodeSet &Dst) {
    auto TimeScope = checkerTimeTraceScope(Eng, "Begin", checkFn.Checker);
    const ProgramPoint &L = PP.withTag(checkFn.Checker);
    CheckerContext C(Eng, Pred, Dst, L);

    checkFn(C);
  }
};

} // namespace

void CheckerManager::runCheckersForBeginFunction(ExplodedNodeSet &Dst,
                                                 const BlockEdge &L,
                                                 ExplodedNode *Pred,
                                                 ExprEngine &Eng) {
  ExplodedNodeSet Src;
  Src.insert(Pred);
  CheckBeginFunctionContext C(Lists->BeginFunctionCheckers, Eng, L);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForBeginFunction");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

struct CheckEndFunctionContext {
  using CheckersTy = std::vector<CheckerManager::CheckEndFunctionFunc>;

  const CheckersTy &Checkers;
  const ReturnStmt *RS;
  ExprEngine &Eng;

  CheckEndFunctionContext(const CheckersTy &Checkers, const ReturnStmt *RS,
                          ExprEngine &Eng)
      : Checkers(Checkers), RS(RS), Eng(Eng) {}

  CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
  CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

  void runChecker(CheckerManager::CheckEndFunctionFunc checkFn,
                  ExplodedNode *Pred, ExplodedNodeSet &Dst) {
    auto TimeScope = checkerTimeTraceScope(Eng, "End", checkFn.Checker);
    const ProgramPoint &L =
        FunctionExitPoint(RS, Pred->getStackFrame(), checkFn.Checker);
    CheckerContext C(Eng, Pred, Dst, L);

    checkFn(RS, C);
  }
};

} // namespace

/// Run checkers for end of a function (either the entrypoint or another
/// function that was inlined).
void CheckerManager::runCheckersForEndFunction(ExplodedNodeSet &Dst,
                                               ExplodedNode *Pred,
                                               ExprEngine &Eng,
                                               const ReturnStmt *RS) {
  ExplodedNodeSet Src;
  Src.insert(Pred);
  CheckEndFunctionContext C(Lists->EndFunctionCheckers, RS, Eng);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForEndFunction");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

  struct CheckBranchConditionContext {
    using CheckersTy = std::vector<CheckerManager::CheckBranchConditionFunc>;

    const CheckersTy &Checkers;
    const Stmt *Condition;
    ExprEngine &Eng;

    CheckBranchConditionContext(const CheckersTy &checkers,
                                const Stmt *Cond, ExprEngine &eng)
        : Checkers(checkers), Condition(Cond), Eng(eng) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckBranchConditionFunc checkFn,
                    ExplodedNode *Pred, ExplodedNodeSet &Dst) {
      auto TimeScope =
          checkerTimeTraceScope(Eng, "BranchCond", checkFn.Checker);
      ProgramPoint L =
          PostCondition(Condition, Pred->getStackFrame(), checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L);
      checkFn(Condition, C);
    }
  };

} // namespace

/// Run checkers for branch condition.
void CheckerManager::runCheckersForBranchCondition(const Stmt *Condition,
                                                   ExplodedNodeSet &Dst,
                                                   ExplodedNode *Pred,
                                                   ExprEngine &Eng) {
  ExplodedNodeSet Src;
  Src.insert(Pred);
  CheckBranchConditionContext C(Lists->BranchConditionCheckers, Condition, Eng);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForBranchCondition");
  expandGraphWithCheckers(C, Dst, Src);
}

namespace {

  struct CheckNewAllocatorContext {
    using CheckersTy = std::vector<CheckerManager::CheckNewAllocatorFunc>;

    const CheckersTy &Checkers;
    const CXXAllocatorCall &Call;
    bool WasInlined;
    ExprEngine &Eng;

    CheckNewAllocatorContext(const CheckersTy &Checkers,
                             const CXXAllocatorCall &Call, bool WasInlined,
                             ExprEngine &Eng)
        : Checkers(Checkers), Call(Call), WasInlined(WasInlined), Eng(Eng) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckNewAllocatorFunc checkFn,
                    ExplodedNode *Pred, ExplodedNodeSet &Dst) {
      auto TimeScope = checkerTimeTraceScope(Eng, "Allocator", checkFn.Checker);
      ProgramPoint L = PostAllocatorCall(
          Call.getOriginExpr(), Pred->getStackFrame(), checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L, WasInlined);
      checkFn(cast<CXXAllocatorCall>(*Call.cloneWithState(Pred->getState())),
              C);
    }
  };

} // namespace

void CheckerManager::runCheckersForNewAllocator(const CXXAllocatorCall &Call,
                                                ExplodedNodeSet &Dst,
                                                ExplodedNode *Pred,
                                                ExprEngine &Eng,
                                                bool WasInlined) {
  ExplodedNodeSet Src;
  Src.insert(Pred);
  CheckNewAllocatorContext C(Lists->NewAllocatorCheckers, Call, WasInlined,
                             Eng);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForNewAllocator");
  expandGraphWithCheckers(C, Dst, Src);
}

/// Run checkers for live symbols.
void CheckerManager::runCheckersForLiveSymbols(ProgramStateRef state,
                                               SymbolReaper &SymReaper) {
  for (const auto &LiveSymbolsChecker : Lists->LiveSymbolsCheckers)
    LiveSymbolsChecker(state, SymReaper);
}

namespace {

  struct CheckDeadSymbolsContext {
    using CheckersTy = std::vector<CheckerManager::CheckDeadSymbolsFunc>;

    const CheckersTy &Checkers;
    SymbolReaper &SR;
    const Stmt *S;
    ExprEngine &Eng;
    ProgramPoint::Kind ProgramPointKind;

    CheckDeadSymbolsContext(const CheckersTy &checkers, SymbolReaper &sr,
                            const Stmt *s, ExprEngine &eng,
                            ProgramPoint::Kind K)
        : Checkers(checkers), SR(sr), S(s), Eng(eng), ProgramPointKind(K) {}

    CheckersTy::const_iterator checkers_begin() { return Checkers.begin(); }
    CheckersTy::const_iterator checkers_end() { return Checkers.end(); }

    void runChecker(CheckerManager::CheckDeadSymbolsFunc checkFn,
                    ExplodedNode *Pred, ExplodedNodeSet &Dst) {
      auto TimeScope =
          checkerTimeTraceScope(Eng, "DeadSymbols", checkFn.Checker);
      const ProgramPoint &L = ProgramPoint::getProgramPoint(
          S, ProgramPointKind, Pred->getStackFrame(), checkFn.Checker);
      CheckerContext C(Eng, Pred, Dst, L);

      // Note, do not pass the statement to the checkers without letting them
      // differentiate if we ran remove dead bindings before or after the
      // statement.
      checkFn(SR, C);
    }
  };

} // namespace

/// Run checkers for dead symbols.
void CheckerManager::runCheckersForDeadSymbols(ExplodedNodeSet &Dst,
                                               const ExplodedNodeSet &Src,
                                               SymbolReaper &SymReaper,
                                               const Stmt *S,
                                               ExprEngine &Eng,
                                               ProgramPoint::Kind K) {
  CheckDeadSymbolsContext C(Lists->DeadSymbolsCheckers, SymReaper, S, Eng, K);
  auto TimeScope =
      timeTraceScope(*this, "CheckerManager::runCheckersForDeadSymbols");
  expandGraphWithCheckers(C, Dst, Src);
}

/// Run checkers for region changes.
ProgramStateRef CheckerManager::runCheckersForRegionChanges(
    ProgramStateRef state, const InvalidatedSymbols *invalidated,
    ArrayRef<const MemRegion *> ExplicitRegions,
    ArrayRef<const MemRegion *> Regions, const StackFrame *SF,
    const CallEvent *Call) {
  for (const auto &RegionChangesChecker : Lists->RegionChangesCheckers) {
    // If any checker declares the state infeasible (or if it starts that way),
    // bail out.
    if (!state)
      return nullptr;
    state = RegionChangesChecker(state, invalidated, ExplicitRegions, Regions,
                                 SF, Call);
  }
  return state;
}

/// Run checkers to process symbol escape event.
ProgramStateRef
CheckerManager::runCheckersForPointerEscape(ProgramStateRef State,
                                   const InvalidatedSymbols &Escaped,
                                   const CallEvent *Call,
                                   PointerEscapeKind Kind,
                                   RegionAndSymbolInvalidationTraits *ETraits) {
  assert((Call != nullptr ||
          (Kind != PSK_DirectEscapeOnCall &&
           Kind != PSK_IndirectEscapeOnCall)) &&
         "Call must not be NULL when escaping on call");
  for (const auto &PointerEscapeChecker : Lists->PointerEscapeCheckers) {
    // If any checker declares the state infeasible (or if it starts that
    //  way), bail out.
    if (!State)
      return nullptr;
    State = PointerEscapeChecker(State, Escaped, Call, Kind, ETraits);
  }
  return State;
}

/// Run checkers for handling assumptions on symbolic values.
ProgramStateRef
CheckerManager::runCheckersForEvalAssume(ProgramStateRef state,
                                         SVal Cond, bool Assumption) {
  for (const auto &EvalAssumeChecker : Lists->EvalAssumeCheckers) {
    // If any checker declares the state infeasible (or if it starts that way),
    // bail out.
    if (!state)
      return nullptr;
    state = EvalAssumeChecker(state, Cond, Assumption);
  }
  return state;
}

/// Run checkers for evaluating a call.
/// Only one checker will evaluate the call.
void CheckerManager::runCheckersForEvalCall(ExplodedNodeSet &Dst,
                                            const ExplodedNodeSet &Src,
                                            const CallEvent &Call,
                                            ExprEngine &Eng,
                                            const EvalCallOptions &CallOpts) {
  for (auto *const Pred : Src) {
    std::optional<StringRef> evaluatorChecker;

    ExplodedNodeSet checkDst{Pred};

    ProgramStateRef State = Pred->getState();
    CallEventRef<> UpdatedCall = Call.cloneWithState(State);

    // Check if any of the EvalCall callbacks can evaluate the call.
    for (const auto &EvalCallChecker : Lists->EvalCallCheckers) {
      // TODO: Support the situation when the call doesn't correspond
      // to any Expr.
      ProgramPoint L = ProgramPoint::getProgramPoint(
          UpdatedCall->getOriginExpr(), ProgramPoint::PostStmtKind,
          Pred->getStackFrame(), EvalCallChecker.Checker);

      CheckerContext C(Eng, Pred, checkDst, L);
      bool evaluated = EvalCallChecker(*UpdatedCall, C);
#ifndef NDEBUG
      if (evaluated && evaluatorChecker) {
        const auto toString = [](const CallEvent &Call) -> std::string {
          std::string Buf;
          llvm::raw_string_ostream OS(Buf);
          Call.dump(OS);
          return Buf;
        };
        std::string AssertionMessage = llvm::formatv(
            "The '{0}' call has been already evaluated by the {1} checker, "
            "while the {2} checker also tried to evaluate the same call. At "
            "most one checker supposed to evaluate a call.",
            toString(Call), evaluatorChecker,
            EvalCallChecker.Checker->getDebugTag());
        llvm_unreachable(AssertionMessage.c_str());
      }
#endif
      if (evaluated) {
        evaluatorChecker = EvalCallChecker.Checker->getDebugTag();
        Dst.insert(checkDst);
#ifdef NDEBUG
        break; // on release don't check that no other checker also evals.
#endif
      }
    }

    // If none of the checkers evaluated the call, ask ExprEngine to handle it.
    if (!evaluatorChecker)
      Eng.defaultEvalCall(Dst, Pred, *UpdatedCall, CallOpts);
  }
}

/// Run checkers for the entire Translation Unit.
void CheckerManager::runCheckersOnEndOfTranslationUnit(
                                                  const TranslationUnitDecl *TU,
                                                  AnalysisManager &mgr,
                                                  BugReporter &BR) {
  for (const auto &EndOfTranslationUnitChecker :
       Lists->EndOfTranslationUnitCheckers)
    EndOfTranslationUnitChecker(TU, mgr, BR);
}

void CheckerManager::runCheckersForPrintStateJson(raw_ostream &Out,
                                                  ProgramStateRef State,
                                                  const char *NL,
                                                  unsigned int Space,
                                                  bool IsDot) const {
  Indent(Out, Space, IsDot) << "\"checker_messages\": ";

  // Create a temporary stream to see whether we have any message.
  SmallString<1024> TempBuf;
  llvm::raw_svector_ostream TempOut(TempBuf);
  unsigned int InnerSpace = Space + 2;

  // Create the new-line in JSON with enough space.
  SmallString<128> NewLine;
  llvm::raw_svector_ostream NLOut(NewLine);
  NLOut << "\", " << NL;                     // Inject the ending and a new line
  Indent(NLOut, InnerSpace, IsDot) << "\"";  // then begin the next message.

  ++Space;

  std::vector<std::pair<std::string, std::string>> CheckerMsgs;
  for (const auto &CT : CheckerTags) {
    CT.second->printState(TempOut, State, /*NL=*/NewLine.c_str(), /*Sep=*/"");
    const std::string Msg = TempBuf.str().trim().str();
    TempBuf.clear();

    if (!Msg.empty())
      CheckerMsgs.push_back({CT.second->getDebugTag().str(), Msg});
  }
  llvm::sort(CheckerMsgs);

  if (!CheckerMsgs.empty())
    Out << '[' << NL;

  llvm::interleave(
      CheckerMsgs,
      [&](const std::pair<std::string, std::string> &CM) {
        Indent(Out, Space, IsDot)
            << "{ \"checker\": \"" << CM.first << "\", \"messages\": [" << NL;
        Indent(Out, InnerSpace, IsDot) << '\"' << CM.second << '\"' << NL;
        Indent(Out, Space, IsDot) << "]}";
      },
      [&] { Out << ',' << NL; });

  // It is the last element of the 'program_state' so do not add a comma.
  if (!CheckerMsgs.empty()) {
    Out << NL;
    Indent(Out, --Space, IsDot) << "]";
  } else {
    Out << "null";
  }

  Out << NL;
}

//===----------------------------------------------------------------------===//
// Internal registration functions for AST traversing.
//===----------------------------------------------------------------------===//

void CheckerManager::_registerForDecl(CheckDeclFunc checkfn,
                                      HandlesDeclFunc isForDeclFn) {
  CallbackLists::DeclCheckerInfo info = {checkfn, isForDeclFn};
  Lists->DeclCheckers.push_back(info);
}

void CheckerManager::_registerForBody(CheckDeclFunc checkfn) {
  Lists->BodyCheckers.push_back(checkfn);
}

//===----------------------------------------------------------------------===//
// Internal registration functions for path-sensitive checking.
//===----------------------------------------------------------------------===//

void CheckerManager::_registerForPreStmt(CheckStmtFunc checkfn,
                                         HandlesStmtFunc isForStmtFn) {
  CallbackLists::StmtCheckerInfo info = {checkfn, isForStmtFn,
                                         /*IsPreVisit*/ true};
  Lists->StmtCheckers.push_back(info);
}

void CheckerManager::_registerForPostStmt(CheckStmtFunc checkfn,
                                          HandlesStmtFunc isForStmtFn) {
  CallbackLists::StmtCheckerInfo info = {checkfn, isForStmtFn,
                                         /*IsPreVisit*/ false};
  Lists->StmtCheckers.push_back(info);
}

void CheckerManager::_registerForPreObjCMessage(CheckObjCMessageFunc checkfn) {
  Lists->PreObjCMessageCheckers.push_back(checkfn);
}

void CheckerManager::_registerForObjCMessageNil(CheckObjCMessageFunc checkfn) {
  Lists->ObjCMessageNilCheckers.push_back(checkfn);
}

void CheckerManager::_registerForPostObjCMessage(CheckObjCMessageFunc checkfn) {
  Lists->PostObjCMessageCheckers.push_back(checkfn);
}

void CheckerManager::_registerForPreCall(CheckCallFunc checkfn) {
  Lists->PreCallCheckers.push_back(checkfn);
}
void CheckerManager::_registerForPostCall(CheckCallFunc checkfn) {
  Lists->PostCallCheckers.push_back(checkfn);
}

void CheckerManager::_registerForLifetimeEnd(CheckLifetimeEndFunc checkfn) {
  Lists->LifetimeEndCheckers.push_back(checkfn);
}

void CheckerManager::_registerForLocation(CheckLocationFunc checkfn) {
  Lists->LocationCheckers.push_back(checkfn);
}

void CheckerManager::_registerForBind(CheckBindFunc checkfn) {
  Lists->BindCheckers.push_back(checkfn);
}

void CheckerManager::_registerForBlockEntrance(CheckBlockEntranceFunc checkfn) {
  Lists->BlockEntranceCheckers.push_back(checkfn);
}

void CheckerManager::_registerForEndAnalysis(CheckEndAnalysisFunc checkfn) {
  Lists->EndAnalysisCheckers.push_back(checkfn);
}

void CheckerManager::_registerForBeginFunction(CheckBeginFunctionFunc checkfn) {
  Lists->BeginFunctionCheckers.push_back(checkfn);
}

void CheckerManager::_registerForEndFunction(CheckEndFunctionFunc checkfn) {
  Lists->EndFunctionCheckers.push_back(checkfn);
}

void CheckerManager::_registerForBranchCondition(
                                             CheckBranchConditionFunc checkfn) {
  Lists->BranchConditionCheckers.push_back(checkfn);
}

void CheckerManager::_registerForNewAllocator(CheckNewAllocatorFunc checkfn) {
  Lists->NewAllocatorCheckers.push_back(checkfn);
}

void CheckerManager::_registerForLiveSymbols(CheckLiveSymbolsFunc checkfn) {
  Lists->LiveSymbolsCheckers.push_back(checkfn);
}

void CheckerManager::_registerForDeadSymbols(CheckDeadSymbolsFunc checkfn) {
  Lists->DeadSymbolsCheckers.push_back(checkfn);
}

void CheckerManager::_registerForRegionChanges(CheckRegionChangesFunc checkfn) {
  Lists->RegionChangesCheckers.push_back(checkfn);
}

void CheckerManager::_registerForPointerEscape(CheckPointerEscapeFunc checkfn){
  Lists->PointerEscapeCheckers.push_back(checkfn);
}

void CheckerManager::_registerForConstPointerEscape(
                                          CheckPointerEscapeFunc checkfn) {
  Lists->PointerEscapeCheckers.push_back(checkfn);
}

void CheckerManager::_registerForEvalAssume(EvalAssumeFunc checkfn) {
  Lists->EvalAssumeCheckers.push_back(checkfn);
}

void CheckerManager::_registerForEvalCall(EvalCallFunc checkfn) {
  Lists->EvalCallCheckers.push_back(checkfn);
}

void CheckerManager::_registerForEndOfTranslationUnit(
                                            CheckEndOfTranslationUnit checkfn) {
  Lists->EndOfTranslationUnitCheckers.push_back(checkfn);
}

//===----------------------------------------------------------------------===//
// Implementation details.
//===----------------------------------------------------------------------===//

const CheckerManager::CallbackLists::CachedStmtCheckers &
CheckerManager::CallbackLists::getCachedStmtCheckersFor(const Stmt *S,
                                                        bool isPreVisit) {
  assert(S);

  unsigned Key = (S->getStmtClass() << 1) | unsigned(isPreVisit);
  auto [CCI, Inserted] = CachedStmtCheckersMap.try_emplace(Key);
  CachedStmtCheckers &Checkers = CCI->second;
  if (Inserted) {
    // Find the checkers that should run for this Stmt and cache them.
    for (const auto &Info : StmtCheckers)
      if (Info.IsPreVisit == isPreVisit && Info.IsForStmtFn(S))
        Checkers.push_back(Info.CheckFn);
  }
  return Checkers;
}
