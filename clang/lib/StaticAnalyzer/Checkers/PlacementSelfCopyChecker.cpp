//===- PlacementSelfCopyChecker.cpp -----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines a checker that finds placement new expressions whose constructor
// gets a reference into the storage it constructs, e.g. `::new (p) T(*p)`,
// and initializer list elements that read an element initialized before them.
//
//===----------------------------------------------------------------------===//

#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/RecordLayout.h"
#include "clang/StaticAnalyzer/Checkers/BuiltinCheckerRegistration.h"
#include "clang/StaticAnalyzer/Core/BugReporter/BugType.h"
#include "clang/StaticAnalyzer/Core/Checker.h"
#include "clang/StaticAnalyzer/Core/CheckerManager.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CallEvent.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CheckerContext.h"
#include "llvm/Support/CheckedArithmetic.h"

using namespace clang;
using namespace ento;

using PlacementKey = std::pair<const CXXNewExpr *, const StackFrame *>;
REGISTER_MAP_WITH_PROGRAMSTATE(PlacementTargets, PlacementKey,
                               const MemRegion *)
// Self copies found in system headers, keyed by the call from user code.
using CallSiteKey = std::pair<const Expr *, const StackFrame *>;
REGISTER_MAP_WITH_PROGRAMSTATE(PendingSelfCopies, CallSiteKey,
                               const MemRegion *)

namespace {
class PlacementSelfCopyChecker
    : public Checker<check::PostCall, check::PreCall, check::Location,
                     check::PostStmt<CXXNewExpr>> {
  const BugType BT{this, "Placement new initialized from its own storage",
                   categories::MemoryError};
  const BugType ReadBT{this, "Placement new reads overwritten storage",
                       categories::MemoryError};

  void reportRead(const Expr *E, CheckerContext &C) const;
  void reportSelfCopy(const Expr *Arg, CheckerContext &C) const;
  void reportPendingSelfCopy(const CallEvent &Call, CheckerContext &C) const;
  bool checkInitListRead(const Stmt *S, const Expr *E, const MemRegion *Source,
                         CheckerContext &C) const;
  void checkSelfCopy(const CXXConstructorCall &Ctor, CheckerContext &C) const;

public:
  void checkPostCall(const CallEvent &Call, CheckerContext &C) const;
  void checkPreCall(const CallEvent &Call, CheckerContext &C) const;
  void checkLocation(SVal Loc, bool IsLoad, const Stmt *S,
                     CheckerContext &C) const;
  void checkPostStmt(const CXXNewExpr *NE, CheckerContext &C) const;
};
} // namespace

namespace {
struct MemorySpan {
  const MemRegion *Base;
  int64_t Begin;
  int64_t End;
};
} // namespace

static std::optional<int64_t> getTypeSize(QualType Ty, const ASTContext &Ctx) {
  if (Ty.isNull() || Ty->isIncompleteType() || !Ty->isConstantSizeType())
    return std::nullopt;
  return Ctx.getTypeSize(Ty);
}

static std::optional<int64_t> getRegionSize(const MemRegion *R, QualType Hint,
                                            const ASTContext &Ctx) {
  if (const auto *FR = dyn_cast<FieldRegion>(R)) {
    const FieldDecl *FD = FR->getDecl();
    if (FD->isBitField())
      return FD->getBitWidthValue();
    if (FD->isZeroSize(Ctx))
      return 0;
  }
  // Fields of a derived class may be placed in the tail padding of a base.
  if (const auto *BR = dyn_cast<CXXBaseObjectRegion>(R)) {
    const CXXRecordDecl *Base = BR->getDecl()->getDefinition();
    if (!Base)
      return std::nullopt;
    if (Base->isEmpty())
      return 0;
    const ASTRecordLayout &Layout = Ctx.getASTRecordLayout(Base);
    CharUnits Size = std::min(Layout.getDataSize(), Layout.getNonVirtualSize());
    return Size.getQuantity() * Ctx.getCharWidth();
  }
  if (const auto *TR = dyn_cast<TypedValueRegion>(R))
    return getTypeSize(TR->getValueType(), Ctx);
  return getTypeSize(Hint, Ctx);
}

// Hint is the type of a region that has none, e.g. the pointee of a pointer.
static std::optional<MemorySpan>
getMemorySpan(const MemRegion *R, ASTContext &Ctx, QualType Hint = QualType()) {
  RegionOffset Offset = R->getAsOffset();
  if (!Offset.isValid() || Offset.hasSymbolicOffset())
    return std::nullopt;
  std::optional<int64_t> Size = getRegionSize(R, Hint, Ctx);
  if (!Size)
    return std::nullopt;
  std::optional<int64_t> End = llvm::checkedAdd(Offset.getOffset(), *Size);
  if (!End)
    return std::nullopt;
  return MemorySpan{Offset.getRegion(), Offset.getOffset(), *End};
}

// The spans of A and B if both are known and share a base.
static std::optional<std::pair<MemorySpan, MemorySpan>>
getMemorySpans(const MemRegion *A, QualType HintA, const MemRegion *B,
               CheckerContext &C) {
  ASTContext &Ctx = C.getASTContext();
  std::optional<MemorySpan> SA = getMemorySpan(A, Ctx, HintA);
  std::optional<MemorySpan> SB = getMemorySpan(B, Ctx);
  if (!SA || !SB || SA->Base != SB->Base)
    return std::nullopt;
  return std::make_pair(*SA, *SB);
}

// An object enclosing the target, e.g. a pool with an inline buffer, isn't.
static bool overlapsTarget(const MemRegion *R, QualType HintR,
                           const MemRegion *Target, CheckerContext &C) {
  if (R == Target)
    return true;
  auto S = getMemorySpans(R, HintR, Target, C);
  if (!S)
    return R->isSubRegionOf(Target);
  const auto &[Source, Dest] = *S;
  if (Source.Begin >= Dest.End || Dest.Begin >= Source.End)
    return false;
  bool Encloses = Source.Begin <= Dest.Begin && Dest.End <= Source.End;
  return !Encloses || Source.End - Source.Begin == Dest.End - Dest.Begin;
}

// Limits R to the placed object instead of the whole buffer it lives in.
static const MemRegion *getPlacedRegion(const CXXNewExpr *NE,
                                        const MemRegion *R, CheckerContext &C) {
  ASTContext &Ctx = C.getASTContext();
  QualType Ty = NE->getAllocatedType();
  if (NE->isArray()) {
    std::optional<const Expr *> Size = NE->getArraySize();
    if (!Size || !*Size)
      return R;
    std::optional<llvm::APSInt> N = (*Size)->getIntegerConstantExpr(Ctx);
    if (!N)
      return R;
    Ty =
        Ctx.getConstantArrayType(Ty, *N, nullptr, ArraySizeModifier::Normal, 0);
  }
  const auto *SR = dyn_cast<SubRegion>(R);
  if (!SR)
    return R;
  const auto *TR = dyn_cast<TypedValueRegion>(R);
  if (TR && Ctx.hasSameUnqualifiedType(TR->getValueType(), Ty))
    return R;
  return C.getStoreManager().GetElementZeroRegion(SR, Ty);
}

static bool isInitList(const Stmt *S) {
  return isa<InitListExpr, CXXParenListInitExpr>(S);
}

static ArrayRef<Expr *> getInits(const Expr *List) {
  if (const auto *ILE = dyn_cast<InitListExpr>(List))
    return ILE->inits();
  return cast<CXXParenListInitExpr>(List)->getInitExprs();
}

using InitListPath = SmallVector<std::pair<const Expr *, unsigned>, 4>;

// The lists from Init down to S with the index leading to S, outermost first.
static std::optional<InitListPath>
getInitListPath(const Expr *Init, const Stmt *S, const ParentMap &PM) {
  InitListPath Path;
  for (const Stmt *Child = S, *Parent = PM.getParent(S); Parent;
       Child = Parent, Parent = PM.getParent(Parent)) {
    if (isInitList(Parent)) {
      const auto *List = cast<Expr>(Parent);
      ArrayRef<Expr *> Inits = getInits(List);
      const auto *It = llvm::find(Inits, Child);
      if (It == Inits.end())
        return std::nullopt;
      Path.emplace_back(List, It - Inits.begin());
    }
    if (Parent == Init) {
      if (Path.empty())
        return std::nullopt;
      std::reverse(Path.begin(), Path.end());
      return Path;
    }
  }
  return std::nullopt;
}

static const MemRegion *stepIntoElement(const ArrayType *AT, unsigned Index,
                                        const SubRegion *R, CheckerContext &C) {
  return C.getStoreManager().getRegionManager().getElementRegion(
      AT->getElementType(), C.getSValBuilder().makeArrayIndex(Index), R,
      C.getASTContext());
}

static const MemRegion *stepIntoField(const CXXRecordDecl *RD, unsigned Index,
                                      const SubRegion *R, CheckerContext &C) {
  unsigned I = 0;
  for (const FieldDecl *FD : RD->fields())
    if (!FD->isUnnamedBitField() && I++ == Index)
      return C.getStoreManager().getRegionManager().getFieldRegion(FD, R);
  return nullptr;
}

// The element of the initializer list of Key that S initializes.
static const MemRegion *walkInitList(PlacementKey Key, const MemRegion *Target,
                                     const Stmt *S, CheckerContext &C) {
  const auto &[NE, Frame] = Key;
  const Expr *Init = NE->getInitializer();
  if (Frame != C.getStackFrame() || !Init || !isInitList(Init))
    return nullptr;
  std::optional<InitListPath> Path = getInitListPath(
      Init, S, C.getCurrentAnalysisDeclContext()->getParentMap());
  if (!Path)
    return nullptr;

  const auto *R = cast<SubRegion>(Target);
  for (const auto &[List, Index] : *Path) {
    QualType Ty = List->getType();
    const MemRegion *Next = nullptr;
    if (const auto *AT = C.getASTContext().getAsArrayType(Ty)) {
      Next = stepIntoElement(AT, Index, R, C);
    } else {
      const auto *RD = Ty->getAsCXXRecordDecl();
      if (!RD || RD->isUnion() || RD->getNumBases())
        return nullptr;
      Next = stepIntoField(RD, Index, R, C);
    }
    if (!Next)
      return nullptr;
    R = cast<SubRegion>(Next);
  }
  return R;
}

static const MemRegion *getDestination(PlacementKey Key,
                                       const MemRegion *Target,
                                       const CXXConstructorCall &Ctor,
                                       CheckerContext &C) {
  const Stmt *S = Ctor.getOriginExpr();
  if (Key.first->getConstructExpr() != S)
    return walkInitList(Key, Target, S, C);
  if (Key.second != C.getStackFrame())
    return nullptr;
  return Target;
}

// The call from user code that a frame in the standard library serves.
static std::optional<CallSiteKey> getUserCallSite(const StackFrame *SF,
                                                  const SourceManager &SM) {
  for (; SF->getParent(); SF = SF->getParent()) {
    const Expr *Site = SF->getCallSite();
    if (!Site)
      return std::nullopt;
    if (!SM.isInSystemHeader(Site->getBeginLoc()))
      return CallSiteKey{Site, SF->getParent()};
  }
  return std::nullopt;
}

// Aggregates are initialized in layout order, so the elements before S take
// [Target, Dest). Returns true if a read of them was reported.
bool PlacementSelfCopyChecker::checkInitListRead(const Stmt *S, const Expr *E,
                                                 const MemRegion *Source,
                                                 CheckerContext &C) const {
  for (const auto &[Key, Target] : C.getState()->get<PlacementTargets>()) {
    const MemRegion *Dest = walkInitList(Key, Target, S, C);
    if (!Dest)
      continue;
    RegionOffset Start = Target->getAsOffset();
    auto Spans = getMemorySpans(Source, E->getType(), Dest, C);
    if (!Spans || !Start.isValid() || Start.hasSymbolicOffset())
      continue;
    const auto &[Read, Element] = *Spans;
    if (Read.Begin < Element.Begin && Start.getOffset() < Read.End) {
      reportRead(E, C);
      return true;
    }
  }
  return false;
}

// Values read through such a reference are unspecified ([class.cdtor]/2).
void PlacementSelfCopyChecker::checkSelfCopy(const CXXConstructorCall &Ctor,
                                             CheckerContext &C) const {
  ProgramStateRef State = C.getState();
  for (const auto &[Key, Target] : State->get<PlacementTargets>()) {
    const MemRegion *Dest = getDestination(Key, Target, Ctor, C);
    if (!Dest)
      continue;
    ArrayRef<ParmVarDecl *> Params = Ctor.parameters();
    for (unsigned I = 0, E = std::min<size_t>(Ctor.getNumArgs(), Params.size());
         I != E; ++I) {
      QualType ParamTy = Params[I]->getType();
      const MemRegion *Arg = Ctor.getArgSVal(I).getAsRegion();
      if (!ParamTy->isReferenceType() || !Arg ||
          !overlapsTarget(Arg, ParamTy->getPointeeType(), Dest, C))
        continue;
      const SourceManager &SM = C.getSourceManager();
      if (!SM.isInSystemHeader(Ctor.getOriginExpr()->getBeginLoc()))
        reportSelfCopy(Ctor.getArgExpr(I), C);
      else if (std::optional<CallSiteKey> Site =
                   getUserCallSite(C.getStackFrame(), SM))
        C.addTransition(State->set<PendingSelfCopies>(*Site, Dest));
      return;
    }
    return;
  }
}

// After a report, the path goes on without the targets it has.
void PlacementSelfCopyChecker::reportRead(const Expr *E,
                                          CheckerContext &C) const {
  ExplodedNode *N =
      C.generateNonFatalErrorNode(C.getState()->remove<PlacementTargets>());
  if (!N)
    return;
  auto R = std::make_unique<PathSensitiveBugReport>(
      ReadBT,
      "Placement new reads a part of its storage that it has already "
      "overwritten",
      N);
  R->addRange(E->getSourceRange());
  C.emitReport(std::move(R));
}

void PlacementSelfCopyChecker::reportSelfCopy(const Expr *Arg,
                                              CheckerContext &C) const {
  ExplodedNode *N = C.generateNonFatalErrorNode(
      C.getState()->remove<PlacementTargets>()->remove<PendingSelfCopies>());
  if (!N)
    return;
  auto R = std::make_unique<PathSensitiveBugReport>(
      BT,
      "Object constructed by placement new is initialized from the storage "
      "it is placed into",
      N);
  R->addRange(Arg->getSourceRange());
  bugreporter::trackExpressionValue(N, bugreporter::getDerefExpr(Arg), *R);
  C.emitReport(std::move(R));
}

// Reports inside the standard library are suppressed; report at the caller.
void PlacementSelfCopyChecker::reportPendingSelfCopy(const CallEvent &Call,
                                                     CheckerContext &C) const {
  const Expr *Origin = Call.getOriginExpr();
  if (!Origin)
    return;
  ProgramStateRef State = C.getState();
  CallSiteKey Key{Origin, C.getStackFrame()};
  const MemRegion *const *Dest = State->get<PendingSelfCopies>(Key);
  if (!Dest)
    return;
  for (unsigned I = 0, E = Call.getNumArgs(); I != E; ++I) {
    const MemRegion *Arg = Call.getArgSVal(I).getAsRegion();
    const Expr *ArgE = Call.getArgExpr(I);
    if (Arg && !ArgE->getType()->isPointerType() &&
        overlapsTarget(Arg, ArgE->getType(), *Dest, C)) {
      reportSelfCopy(ArgE, C);
      return;
    }
  }
  C.addTransition(State->remove<PendingSelfCopies>(Key));
}

void PlacementSelfCopyChecker::checkPostCall(const CallEvent &Call,
                                             CheckerContext &C) const {
  if (const auto *Alloc = dyn_cast<CXXAllocatorCall>(&Call)) {
    const CXXNewExpr *NE = Alloc->getOriginExpr();
    const FunctionDecl *OperatorNew = NE->getOperatorNew();
    if (!OperatorNew || !OperatorNew->isReservedGlobalPlacementOperator())
      return;
    // The operator may be declared without a body.
    const MemRegion *Target =
        Alloc->getArgSVal(Alloc->getNumImplicitArgs()).getAsRegion();
    if (!Target)
      return;
    Target = getPlacedRegion(
        NE, Target->StripCasts(/*StripBaseAndDerivedCasts=*/false), C);
    C.addTransition(
        C.getState()->set<PlacementTargets>({NE, C.getStackFrame()}, Target));
    return;
  }
  if (!isa<CXXConstructorCall>(Call))
    reportPendingSelfCopy(Call, C);
}

void PlacementSelfCopyChecker::checkPreCall(const CallEvent &Call,
                                            CheckerContext &C) const {
  const auto *Ctor = dyn_cast<CXXConstructorCall>(&Call);
  if (!Ctor || C.getState()->get<PlacementTargets>().isEmpty())
    return;
  ArrayRef<ParmVarDecl *> Params = Ctor->parameters();
  unsigned NumArgs = std::min<size_t>(Ctor->getNumArgs(), Params.size());
  for (unsigned I = 0; I != NumArgs; ++I) {
    const MemRegion *Source = Ctor->getArgSVal(I).getAsRegion();
    if (Params[I]->getType()->isReferenceType() && Source &&
        checkInitListRead(Ctor->getOriginExpr(), Ctor->getArgExpr(I), Source,
                          C))
      return;
  }
  checkSelfCopy(*Ctor, C);
}

void PlacementSelfCopyChecker::checkLocation(SVal Loc, bool IsLoad,
                                             const Stmt *S,
                                             CheckerContext &C) const {
  if (!IsLoad || C.getState()->get<PlacementTargets>().isEmpty())
    return;
  const auto *E = dyn_cast_if_present<Expr>(S);
  const MemRegion *R = Loc.getAsRegion();
  if (E && R)
    checkInitListRead(S, E, R, C);
}

void PlacementSelfCopyChecker::checkPostStmt(const CXXNewExpr *NE,
                                             CheckerContext &C) const {
  ProgramStateRef State = C.getState();
  PlacementKey Key{NE, C.getStackFrame()};
  if (State->get<PlacementTargets>(Key))
    C.addTransition(State->remove<PlacementTargets>(Key));
}

void ento::registerPlacementSelfCopyChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<PlacementSelfCopyChecker>();
}

bool ento::shouldRegisterPlacementSelfCopyChecker(const CheckerManager &) {
  return true;
}
