//=== UnsequencedAccessChecker.cpp - Unsequenced access checker ---*- C++ -*--//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines a checker for finding unsequenced accesses on the same
// memory region. This checker can also detect indeterminately sequenced
// accesses behind function calls that can unexpectedly change program behavior.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ParentMapContext.h"
#include "clang/StaticAnalyzer/Checkers/BuiltinCheckerRegistration.h"
#include "clang/StaticAnalyzer/Core/Checker.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CheckerContext.h"

using namespace clang;
using namespace ento;

namespace {

class AncestorStmt {
  llvm::PointerIntPair<const Stmt *, 2, uint8_t> data;
  static const int IndeterminateBit = 0;
  static const int PreEvalBit = 1;

public:
  AncestorStmt(const Stmt *S, bool IsIndeterminate, bool IsPreEval)
      : data(S, IsIndeterminate << IndeterminateBit | IsPreEval << PreEvalBit) {
  }
  const Stmt *getStmt() const { return data.getPointer(); }

  bool isIndeterminate() const {
    return data.getInt() & (1 << IndeterminateBit);
  }

  bool isPreEval() const { return data.getInt() & (1 << PreEvalBit); }
};

using StmtVec = llvm::SmallVector<AncestorStmt>;

/// This class represents one variable access at a specific statement and in a
/// specific stack frame.
class AccessStmt {
  llvm::PointerIntPair<const Stmt *, 1, bool> StmtAndIsStore;
  const StackFrame *Frame;
  friend bool operator==(const AccessStmt &A, const AccessStmt &B);

public:
  AccessStmt(const Stmt *Stmt, bool isStore, const StackFrame *StackFrame)
      : StmtAndIsStore(Stmt, isStore), Frame(StackFrame) {}

  bool isStore() const { return StmtAndIsStore.getInt(); }
  const Stmt *getStmt() const { return StmtAndIsStore.getPointer(); }
  const Expr *getExpr() const { return dyn_cast<Expr>(getStmt()); }
  const StackFrame *getFrame() const { return Frame; }

  void Profile(llvm::FoldingSetNodeID &ID) const {
    ID.AddBoolean(isStore());
    ID.AddPointer(getStmt());
    ID.AddPointer(getFrame());
  }
};

bool operator==(const AccessStmt &A, const AccessStmt &B) {
  return A.StmtAndIsStore == B.StmtAndIsStore && A.Frame == B.Frame;
}

bool operator<(const AccessStmt &A, const AccessStmt &B) {
  return std::pair(A.isStore(), B.getStmt()) <
         std::pair(B.isStore(), B.getStmt());
}

// To decide whether two variable accesses are unsequenced, we walk up the
// abstract syntax tree together with the call stack. When there is no parent
// statement, we go to the call site of the parent stack frame. We do this for
// both variable accesses to find a common ancestor. Depending on the common
// ancestor, it can be determined if the compiler is allowed to change the order
// of the two accesses.
class AncestorStmtRange {
  ParentMapContext &ParentMap;
  const Stmt *BeginS;
  const StackFrame *BeginF;

public:
  class Iter {
    ParentMapContext &ParentMap;
    const Stmt *S;
    const StackFrame *F;

  public:
    Iter(ParentMapContext &ParentMap, const Stmt *S, const StackFrame *F)
        : ParentMap(ParentMap), S(S), F(F) {}

    bool operator!=(const Iter &Other) const {
      return std::pair(F, S) != std::pair(Other.F, Other.S);
    }

    std::pair<const Stmt *, const StackFrame *> operator*() const {
      return std::pair(S, F);
    }

    Iter &operator++() {
      DynTypedNodeList PL = ParentMap.getParents(*S);

      if (PL.size() == 1)
        // This could also yield a nullptr
        S = PL[0].get<Stmt>();
      else
        S = nullptr;

      if (!S) {
        if (F->inTopFrame() || F->getCallSite() == nullptr) {
          F = nullptr;
        } else {
          S = F->getCallSite();
          F = F->getParent();
        }
      }

      return *this;
    }
  };

  AncestorStmtRange(ParentMapContext &ParentMap, const Stmt *BeginS,
                    const StackFrame *BeginF)
      : ParentMap(ParentMap), BeginS(BeginS), BeginF(BeginF) {}

  Iter begin() const { return Iter(ParentMap, BeginS, BeginF); }

  Iter end() const { return Iter(ParentMap, nullptr, nullptr); }
};
} // namespace

REGISTER_SET_FACTORY_WITH_PROGRAMSTATE(AccessStmtSet, AccessStmt)

// We store the Load and Store accesses separately. Loads can not conflict with
// other loads, so the `Loads` set can sometimes be skipped.
REGISTER_MAP_WITH_PROGRAMSTATE(Loads, const MemRegion *, AccessStmtSet)
REGISTER_MAP_WITH_PROGRAMSTATE(Stores, const MemRegion *, AccessStmtSet)

// Keep these around to make sure we don't walk too far up the stack too often.
// When the highest unsequenced statement changes, we can safely clear the
// `Loads` and `Stores` maps.
REGISTER_TRAIT_WITH_PROGRAMSTATE(HighestUnseqFrame, const StackFrame *)
REGISTER_TRAIT_WITH_PROGRAMSTATE(HighestUnseqStmt, const Stmt *)

namespace {

class UnsequencedAccessChecker : public Checker<check::Location> {

  /// Walks up the AST and Stack frames and returns the statements found. If
  /// the highest unsequenced statement is not encountered, we will call
  /// resetState.
  static StmtVec
  getAllASTAncestors(const Stmt *CurrentS, const StackFrame *CurrentFrame,
                     ParentMapContext &ParentMap, const Stmt *HighestS,
                     const StackFrame *HighestFrame, const LangOptions &Opts,
                     bool *DidHitHighest = nullptr);

  /// Starts from the end of both vectors. Returns the index of the last
  /// element that is the same. This will be the index of the common ancestor.
  static int findCommonAncestorIdx(const StmtVec &A, const StmtVec &B);

  /// Used for heuristics in `checkAncestors`. When two assignments assign the
  /// same value, and are indeterminately sequenced. They can't cause
  /// unexpected behavior by themselves.
  static const BinaryOperator *findAssignExpr(const StmtVec &V);

  /// \p `Set` is either the `Loads` or `Stores` set. Checks for conflicting
  /// accesses on the same variable in the given set.
  void checkAgainstSet(const AccessStmtSet *Set, AccessStmt CurrentAccess,
                       const StmtVec &Ancestors, const Stmt *HighestStmt,
                       const StackFrame *HighestFrame, CheckerContext &C,
                       bool *FoundSame, const MemRegion *Region) const;

  /// \returns `true` iff the given accesses are conficting. Has some
  /// heuristics to reduce false positives.
  bool checkAncestors(size_t Common, AccessStmt A, const StmtVec &AVec,
                      AccessStmt B, const StmtVec &BVec,
                      const LangOptions &Opts, ProgramStateRef State) const;

  /// Called to determine the highest unsequenced statement. Walks up the
  /// abstract syntax tree and returns the last statement that has no
  /// sequencing.
  std::pair<const Stmt *, const StackFrame *> findHighestUnsequencedStmt(
      const Stmt *CurrentS, const StackFrame *CurrentFrame,
      const LangOptions &Opts, ParentMapContext &ParentMap) const;

  bool isUnsequencedStmt(const Stmt *S, const LangOptions &Opts) const;

  void reportBug(CheckerContext &C, const Stmt *Common, AccessStmt A,
                 AccessStmt B, const MemRegion *Region) const;

  /// Clears `Loads`, `Stores`.
  ProgramStateRef resetState(ProgramStateRef S) const;

  /// Records a load or a store.
  template <typename T>
  ProgramStateRef record(ProgramStateRef S, const MemRegion *Region,
                         AccessStmt A) const;

  /// Removes a load.
  ProgramStateRef removeLoad(ProgramStateRef S, const MemRegion *Region,
                             AccessStmt A) const;

  BugType BT{this, "Unsequenced-access", categories::LogicError};

public:
  /// Resolves the ancestors of the given variable access, then checks for any
  /// conflicts with the previously recorded accesses, then records the
  /// current access.
  void checkLocation(SVal Location, bool isLoad, const Stmt *S,
                     CheckerContext &C) const;
};
} // namespace

StmtVec UnsequencedAccessChecker::getAllASTAncestors(
    const Stmt *BeginS, const StackFrame *BeginFrame,
    ParentMapContext &ParentMap, const Stmt *HighestS,
    const StackFrame *HighestFrame, const LangOptions &Opts,
    bool *DidHitHighest) {

  assert(BeginS);
  assert(BeginFrame);

  StmtVec Ancestors;

  // `IsIndeterminate` will be true iff interleaving of instructions is not
  // possible with evaluations from sibling expressions.
  bool IsIndeterminate = false;

  // `IsPreEval` will be true iff the access is sequenced before the
  // evaluation of the current ancestor.
  bool IsPreEval = false;

  AncestorStmtRange Range(ParentMap, BeginS, BeginFrame);

  if (DidHitHighest)
    *DidHitHighest = false;

  for (const auto [S, F] : Range) {

    if (F != BeginFrame)
      IsIndeterminate = true;

    if (isa<CallExpr>(S))
      IsPreEval = true;

    // Since C++11, the incrementation by the pre-increment operator is
    // sequenced before its evaluation.
    if (const auto *Op = dyn_cast<UnaryOperator>(S)) {
      if (Opts.CPlusPlus11 && Op->isPrefix())
        IsPreEval = true;
    }

    // Since C++11, the modification of the left argument is sequenced
    // before the evaluation of the whole operator.
    if (const auto *Op = dyn_cast<BinaryOperator>(S)) {
      if (Opts.CPlusPlus11 && Op->isAssignmentOp())
        IsPreEval = true;
    }

    Ancestors.emplace_back(S, IsIndeterminate, IsPreEval);

    if (S == HighestS && F == HighestFrame) {
      if (DidHitHighest)
        *DidHitHighest = true;
      break;
    }
  }

  return Ancestors;
}

std::pair<const Stmt *, const StackFrame *>
UnsequencedAccessChecker::findHighestUnsequencedStmt(
    const Stmt *BeginS, const StackFrame *BeginFrame, const LangOptions &Opts,
    ParentMapContext &ParentMap) const {

  assert(BeginS);
  assert(BeginFrame);

  const Stmt *HighestUnseqS = BeginS;
  const StackFrame *HighestUnseqFrame = BeginFrame;
  const StackFrame *PrevFrame = BeginFrame;
  AncestorStmtRange Range(ParentMap, BeginS, BeginFrame);

  for (const auto [S, F] : Range) {
    // If we just changed the frame, then we landed on a call expression
    // the children of which are coming from the function body. These
    // children are sequenced as they are part of a block, so this call
    // expression can't be unsequenced.
    if (F == PrevFrame && isUnsequencedStmt(S, Opts)) {
      HighestUnseqS = S;
      HighestUnseqFrame = F;
    }
    PrevFrame = F;
  }

  return std::make_pair(HighestUnseqS, HighestUnseqFrame);
}

bool UnsequencedAccessChecker::isUnsequencedStmt(
    const Stmt *S, const LangOptions &Opts) const {

  if (isa<CallExpr>(S))
    return true;

  if (const auto *BO = dyn_cast<BinaryOperator>(S)) {
    if (BO->isLogicalOp() || BO->isCommaOp() || BO->isPtrMemOp())
      return false;

    if (Opts.CPlusPlus17 && BO->isShiftOp())
      return false;

    return true;
  }

  return false;
}

ProgramStateRef UnsequencedAccessChecker::resetState(ProgramStateRef S) const {
  auto &MapFactory = S->get_context<Loads>();
  return S->set<Loads>(MapFactory.getEmptyMap())
      ->set<Stores>(MapFactory.getEmptyMap());
}

template <typename T>
ProgramStateRef UnsequencedAccessChecker::record(ProgramStateRef S,
                                                 const MemRegion *Region,
                                                 AccessStmt AS) const {

  AccessStmtSet::Factory &SetFactory = S->get_context<AccessStmtSet>();
  AccessStmtSet CurrSet =
      S->contains<T>(Region) ? *S->get<T>(Region) : SetFactory.getEmptySet();

  AccessStmtSet Updated = SetFactory.add(CurrSet, AS);

  return S->set<T>(Region, Updated);
}

ProgramStateRef UnsequencedAccessChecker::removeLoad(ProgramStateRef S,
                                                     const MemRegion *Region,
                                                     AccessStmt AS) const {

  AccessStmtSet::Factory &SetFactory = S->get_context<AccessStmtSet>();
  AccessStmt LoadAccess(AS.getStmt(), /*isStore*/ false, AS.getFrame());
  AccessStmtSet LoadRemoved =
      SetFactory.remove(*S->get<Loads>(Region), LoadAccess);
  return S->set<Loads>(Region, LoadRemoved);
}

void UnsequencedAccessChecker::checkLocation(SVal Location, bool isLoad,
                                             const Stmt *S,
                                             CheckerContext &C) const {

  const MemRegion *Region = Location.getAsRegion();

  // Constant values and literals can't have conflicting accesses.
  if (!Region || Location.isConstant())
    return;

  ASTContext &ASTCtx = C.getASTContext();
  ParentMapContext &ParentMap = ASTCtx.getParentMapContext();

  ProgramStateRef State = C.getState();
  const Stmt *HighestStmt = State->get<HighestUnseqStmt>();
  const StackFrame *HighestFrame = State->get<HighestUnseqFrame>();

  AccessStmt CurrentAccess(S, !isLoad, C.getStackFrame());

  // We first get the ancestors of the current access.

  bool DidHitHighest = false;

  StmtVec Ancestors =
      getAllASTAncestors(S, C.getStackFrame(), ParentMap, HighestStmt,
                         HighestFrame, C.getLangOpts(), &DidHitHighest);

  if (!DidHitHighest) {
    // We didn't find the highest unsequenced statement, so we can safely
    // reset state.
    const std::pair<const Stmt *, const StackFrame *> Highest =
        findHighestUnsequencedStmt(S, C.getStackFrame(), C.getLangOpts(),
                                   ParentMap);
    HighestStmt = Highest.first;
    HighestFrame = Highest.second;

    Ancestors = getAllASTAncestors(S, C.getStackFrame(), ParentMap, HighestStmt,
                                   HighestFrame, C.getLangOpts());

    State = resetState(State);
    State = State->set<HighestUnseqStmt>(HighestStmt)
                ->set<HighestUnseqFrame>(HighestFrame);

    if (isLoad) {
      C.addTransition(record<Loads>(State, Region, CurrentAccess));
    } else {
      C.addTransition(record<Stores>(State, Region, CurrentAccess));
    }

    // Return early because this is the only access in the set.
    return;
  }

  // Check for any conflicts between the already recorded accesses and the
  // current access.

  bool FoundSameLoad = false;
  bool FoundSameStore = false;

  if (!isLoad && State->contains<Loads>(Region))
    checkAgainstSet(State->get<Loads>(Region), CurrentAccess, Ancestors,
                    HighestStmt, HighestFrame, C, &FoundSameLoad, Region);

  if (State->contains<Stores>(Region))
    checkAgainstSet(State->get<Stores>(Region), CurrentAccess, Ancestors,
                    HighestStmt, HighestFrame, C, &FoundSameStore, Region);

  // Record the current access if not already recorded.

  // If the load is already present in the sets, don't record.
  if (isLoad && !FoundSameStore &&
      (!State->contains<Loads>(Region) ||
       !State->get<Loads>(Region)->contains(CurrentAccess)))
    C.addTransition(record<Loads>(State, Region, CurrentAccess));

  // If the store is already present in the sets don't record.
  if (!isLoad && !FoundSameStore) {

    // If the store is present in the load set, we promote it to a store to
    // avoid duplicates. Stores can conflict with both loads and stores, so
    // keeping the load with the store would be unnecessary.
    if (FoundSameLoad)
      State = removeLoad(State, Region, CurrentAccess);

    C.addTransition(record<Stores>(State, Region, CurrentAccess));
  }
}

void UnsequencedAccessChecker::checkAgainstSet(
    const AccessStmtSet *Set, AccessStmt CurrentAccess,
    const StmtVec &Ancestors, const Stmt *HighestStmt,
    const StackFrame *HighestFrame, CheckerContext &C, bool *FoundSame,
    const MemRegion *Region) const {

  ASTContext &ASTCtx = C.getASTContext();
  ParentMapContext &ParentMap = ASTCtx.getParentMapContext();

  for (AccessStmt OtherAccess : *Set) {

    if (CurrentAccess.getStmt() == OtherAccess.getStmt() &&
        CurrentAccess.getFrame() == OtherAccess.getFrame()) {
      *FoundSame = true;

      // Retrun early, because we already have this access in the set.
      // It is already checked against other accesses.
      return;
    }

    const StmtVec OtherAncestors = getAllASTAncestors(
        OtherAccess.getStmt(), OtherAccess.getFrame(), ParentMap, HighestStmt,
        HighestFrame, C.getLangOpts());

    const int CommonIdx = findCommonAncestorIdx(Ancestors, OtherAncestors);

    // There must be a common ancestor, since the current highest
    // unsequenced statement is ancestor of both the current and the other
    // access.
    assert(CommonIdx != -1);

    if (checkAncestors(CommonIdx, OtherAccess, OtherAncestors, CurrentAccess,
                       Ancestors, C.getLangOpts(), C.getState())) {
      const Stmt *CommonS = Ancestors[Ancestors.size() - CommonIdx].getStmt();
      reportBug(C, CommonS, OtherAccess, CurrentAccess, Region);
    }
  }
}

int UnsequencedAccessChecker::findCommonAncestorIdx(const StmtVec &A,
                                                    const StmtVec &B) {
  size_t I = 1;
  while (I <= std::min(A.size(), B.size())) {
    if (A[A.size() - I].getStmt() != B[B.size() - I].getStmt())
      break;
    I++;
  }

  if (I == 1)
    return -1;

  return static_cast<int>(I - 1);
}

const BinaryOperator *
UnsequencedAccessChecker::findAssignExpr(const StmtVec &V) {

  int L = V.size();
  for (int I = 1; I < L; I++) {
    const AncestorStmt AS = V[I];
    const Stmt *S = AS.getStmt();

    if (const auto *Op = dyn_cast<BinaryOperator>(S)) {
      if (Op->isAssignmentOp())
        return Op;
      return nullptr;
    }

    if (!isa<ParenExpr>(S) || !isa<CastExpr>(S))
      return nullptr;
  }

  return nullptr;
}

bool UnsequencedAccessChecker::checkAncestors(size_t CommonIdx, AccessStmt A,
                                              const StmtVec &AVec, AccessStmt B,
                                              const StmtVec &BVec,
                                              const LangOptions &Opts,
                                              ProgramStateRef State) const {

  const Stmt *CommonS = AVec[AVec.size() - CommonIdx].getStmt();

  bool IsAIndeterminate = AVec[AVec.size() - CommonIdx].isIndeterminate();
  bool IsBIndeterminate = BVec[BVec.size() - CommonIdx].isIndeterminate();
  bool IsAPreEval = false;
  bool IsBPreEval = false;

  if (AVec.size() - CommonIdx > 0)
    IsAPreEval = AVec[AVec.size() - CommonIdx - 1].isPreEval();

  if (BVec.size() - CommonIdx > 0)
    IsBPreEval = BVec[BVec.size() - CommonIdx - 1].isPreEval();

  // Heuristics for assignments where the order doesn't matter.
  if (IsAIndeterminate && IsBIndeterminate) {
    const BinaryOperator *AStoreE = findAssignExpr(AVec);
    const BinaryOperator *BStoreE = findAssignExpr(BVec);

    if (AStoreE && BStoreE && AStoreE->getOpcode() == BStoreE->getOpcode()) {

      // The order of some compound assignments don't matter if they are
      // indeterminately sequenced.
      const BinaryOperator::Opcode Op = AStoreE->getOpcode();
      if (Op == BO_OrAssign || Op == BO_AndAssign || Op == BO_XorAssign ||
          Op == BO_AddAssign || Op == BO_SubAssign || Op == BO_MulAssign ||
          Op == BO_ShlAssign || Op == BO_ShrAssign)
        return false;

      // The order of simple assignments don't matter either if the same
      // value is assigned.
      if (Op == BO_Assign && A.isStore() && B.isStore()) {
        const SVal AV = State->getSVal(AStoreE->getRHS(), A.getFrame());
        const SVal BV = State->getSVal(BStoreE->getRHS(), B.getFrame());

        const llvm::APSInt *AI = AV.getAsInteger();
        const llvm::APSInt *BI = BV.getAsInteger();

        if (AI && BI && *AI == *BI)
          return false;
      }
    }
  }

  if (const auto *BO = dyn_cast<BinaryOperator>(CommonS)) {
    // Logical, comma, and pointer to member operators have always been
    // sequenced.
    if (BO->isLogicalOp() || BO->isCommaOp() || BO->isPtrMemOp())
      return false;

    // Since C++17, binary shift operators are also sequenced.
    if (Opts.CPlusPlus17 && BO->isShiftOp())
      return false;

    // Assignment operators are tricky. Until C++17, we want to warn against
    // expressions such as `i = i++`, but since C++11, `i = ++i` is safe.
    if (BO->isAssignmentOp()) {

      // Since C++17, assignment operators are sequenced.
      if (Opts.CPlusPlus17)
        return false;

      const Stmt *Accessed = BO->getLHS()->IgnoreParenCasts();

      // `Accessed` is either access `A` or access `B`. In both cases, if
      // the other access is behind a function (i.e. indeterminate) then
      // the two accesses don't conflict.
      // The same is true when the other access sequences its store before
      // its evaluation, as since C(++)11, the store of the assignment
      // expression is sequenced before the evaluation of the right hand
      // side.
      // If the other access is a load, then that must be either the
      // evaluation of the right hand side, or sequenced before it.

      if (Accessed == A.getExpr()->IgnoreParenCasts() &&
          (IsBIndeterminate || !B.isStore() ||
           ((Opts.CPlusPlus11 || Opts.C11) && IsBPreEval)))
        return false;

      if (Accessed == B.getExpr()->IgnoreParenCasts() &&
          (IsAIndeterminate || !A.isStore() ||
           ((Opts.CPlusPlus11 || Opts.C11) && IsAPreEval)))
        return false;
    }

    return true;
  }

  if (const auto *AS = dyn_cast<ArraySubscriptExpr>(CommonS)) {
    // Array subscript expressions are sequenced since C++17.
    if (Opts.CPlusPlus17)
      return false;

    // Make sure neither access is at the subscript operator.
    if (A.getStmt() == AS || B.getStmt() == AS)
      return false;

    return true;
  }

  if (const auto *CE = dyn_cast<CallExpr>(CommonS)) {
    // This shouldn't happen, but we make sure to guard against underflows
    // before we continue.
    if (CommonIdx >= AVec.size() || CommonIdx >= BVec.size())
      return false;

    // There is only one way two accesses can conflict with a call
    // expression as the common ancestor: both accesses have ancestors from
    // different argument expressions (or the function designator until
    // C++17) of the call expression. Another case is that one of the
    // accesses are coming from the body of the function which would be
    // sequenced.
    // To check for this, we loop through the arguments of the function, and
    // check if any of them is the same as the next ancestor of either A's
    // or B's ancestor list.

    bool AFound = false;
    bool BFound = false;

    const Stmt *AFirstChild = AVec[AVec.size() - CommonIdx - 1].getStmt();

    const Stmt *BFirstChild = BVec[BVec.size() - CommonIdx - 1].getStmt();

    if (!Opts.CPlusPlus17 && AFirstChild == CE->getCallee())
      AFound = true;

    if (!Opts.CPlusPlus17 && BFirstChild == CE->getCallee())
      BFound = true;

    for (const Stmt *Arg : CE->arguments()) {
      if (Arg == AFirstChild)
        AFound = true;

      if (Arg == BFirstChild)
        BFound = true;

      if (AFound && BFound)
        return true;
    }

    return false;
  }

  return false;
}

void UnsequencedAccessChecker::reportBug(CheckerContext &C, const Stmt *Common,
                                         AccessStmt A, AccessStmt B,
                                         const MemRegion *Region) const {
  const PathDiagnosticLocation CommonLoc(Common, C.getSourceManager(),
                                         C.getStackFrame());

  const PathDiagnosticLocation ALoc(A.getStmt(), C.getSourceManager(),
                                    C.getStackFrame());

  const PathDiagnosticLocation BLoc(B.getStmt(), C.getSourceManager(),
                                    C.getStackFrame());

  SmallString<256> Buf;
  llvm::raw_svector_ostream Out(Buf);
  const char *WriteNoteStr = "the write happens here";
  const char *ReadNoteStr = "the read happens here";

  Out << "unsequenced ";

  if (A.isStore() && B.isStore()) {
    Out << "writes to ";
  } else {
    Out << "write to and read from ";
  }

  Out << Region->getDescriptiveName(/*UseQuotes*/ true, /*AllowFallback*/ true);

  auto BR = std::make_unique<BasicBugReport>(BT, std::string(Buf), CommonLoc);

  BR->addNote(A.isStore() ? WriteNoteStr : ReadNoteStr, ALoc);
  BR->addNote(B.isStore() ? WriteNoteStr : ReadNoteStr, BLoc);

  C.emitReport(std::move(BR));
}

void ento::registerUnsequencedAccessChecker(CheckerManager &mgr) {
  mgr.registerChecker<UnsequencedAccessChecker>();
}

bool ento::shouldRegisterUnsequencedAccessChecker(const CheckerManager &mgr) {
  return !mgr.getLangOpts().ObjC;
}
