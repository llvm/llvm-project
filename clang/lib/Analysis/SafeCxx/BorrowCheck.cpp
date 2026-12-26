//===- BorrowCheck.cpp - Safe C++ borrow conflict checks ------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Accesses have a depth, as in rustc:
//  - Shallow: the place itself, not what it points to (assignment, the end
//    of storage). Loans of places reached through a dereference of it are
//    unaffected: overwriting or ending a borrow doesn't touch its referent.
//  - Deep: the place and everything reachable from it (reads, moves,
//    borrows).
//  - Drop: like Deep, but a destructor doesn't follow dereferences.
//
// Two places overlap when one is a prefix of the other, comparing
// projections pairwise: different fields of a struct, or different base
// classes, are disjoint; members of a union and array elements may overlap.
//
// Loans of places behind a shared borrow are not tracked, as in rustc: what
// a shared borrow refers to can't be written, moved or ended through it.
//
// Two-phase borrows, as in rustc: a mutable borrow made for a `self^`
// object argument is reserved where it is created and activated where its
// temporary is first used (the call). The reservation is a shared borrow,
// and until the activation the loan conflicts only with writes, so the
// other arguments may read the object. The activation is a mutable borrow
// of the place, checked against the other loans in scope there.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/BorrowCheck.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

using namespace clang;
using namespace clang::safecxx::mir;

namespace {
enum class Depth { Shallow, Deep, Drop };

struct Access {
  BorrowConflict::AccessKind Kind;
  const Place *P;
  Depth D;
  SourceLocation Loc;
  /// The reservation of a two-phase borrow: a mutable borrow that conflicts
  /// only as a shared one.
  bool Reservation = false;

  bool isRead() const {
    return Kind == BorrowConflict::Read ||
           Kind == BorrowConflict::SharedBorrow || Reservation;
  }
};
} // namespace

/// Whether the parts of one array or slice that \p A and \p B select have no
/// element in common, whatever a slice's length. An element at a run-time index
/// may be any of them. As rustc's place_projection_conflict.
static bool elementsDisjoint(const Projection &A, const Projection &B) {
  constexpr auto Element = Projection::ConstantIndex;
  constexpr auto Subslice = Projection::Subslice;
  if (A.K == Element && B.K == Element) {
    if (A.FromEnd == B.FromEnd)
      return A.Offset != B.Offset;
    // One counts from the start and the other from the end. They are furthest
    // from meeting when the slice is as short as both allow.
    const Projection &Front = A.FromEnd ? B : A, &Back = A.FromEnd ? A : B;
    uint64_t MinLength = std::max(A.MinLength, B.MinLength);
    return MinLength >= Back.Offset &&
           Front.Offset < MinLength - Back.Offset;
  }
  if (A.K == Subslice && B.K == Element)
    return elementsDisjoint(B, A);
  if (A.K == Element && B.K == Subslice) {
    if (A.FromEnd)
      return B.FromEnd && A.Offset <= B.End;
    return A.Offset < B.Offset || (!B.FromEnd && A.Offset >= B.End);
  }
  if (A.K == Subslice && B.K == Subslice)
    return !A.FromEnd && !B.FromEnd &&
           (A.End <= B.Offset || B.End <= A.Offset);
  return false;
}

/// Whether \p P and \p Q are reached by the same path.
static bool isSamePlace(const Place &P, const Place &Q) {
  return P.Local == Q.Local &&
         P.Projections.size() == Q.Projections.size() &&
         llvm::equal(P.Projections, Q.Projections,
                     [](const Projection &A, const Projection &C) {
                       return A.K == C.K && A.Member == C.Member &&
                              A.BaseClass == C.BaseClass &&
                              A.Offset == C.Offset && A.End == C.End &&
                              A.FromEnd == C.FromEnd;
                     });
}

/// Whether \p Loan, a loan of a place, and an access of \p Accessed with
/// depth \p D touch overlapping memory.
static bool placesConflict(const Body &B, const Place &Loan,
                           const Place &Accessed, Depth D) {
  if (Loan.Local != Accessed.Local)
    return false;
  size_t Common = std::min(Loan.Projections.size(),
                           Accessed.Projections.size());
  for (size_t I = 0; I < Common; ++I) {
    const Projection &L = Loan.Projections[I];
    const Projection &A = Accessed.Projections[I];
    if (elementsDisjoint(L, A))
      return false;
    // Places that overlap without being the same, as a subslice and one of its
    // elements: what the paths select inside them can't be compared.
    if (L.K != A.K || L.FromEnd != A.FromEnd ||
        (L.K == Projection::Subslice &&
         (L.Offset != A.Offset || L.End != A.End)))
      return true;
    switch (L.K) {
    case Projection::Field:
      // A choice's tag and its payload overlap: the tag says which
      // alternative the payload holds, so reading it while the payload is
      // mutably borrowed conflicts, as rustc's read of a discriminant does.
      if (L.Member != A.Member)
        return L.Member->getParent()->isUnion() ||
               L.Member->getParent()->isChoice();
      break;
    case Projection::Base:
      // Two base classes can have a virtual base in common.
      if (L.BaseClass != A.BaseClass)
        return L.BaseClass->getNumVBases() != 0 ||
               A.BaseClass->getNumVBases() != 0;
      break;
    case Projection::Deref:
    case Projection::Index:
    case Projection::ConstantIndex:
    case Projection::Subslice:
      break;
    }
  }
  // The loan is of a part of the accessed place: a shallow access doesn't
  // reach what the place points to, and drop glue doesn't follow pointers.
  // A user-provided destructor can, though: once the path enters a member
  // of a class that has one, the loan conflicts wherever it leads (rustc's
  // E0713). A destructor marked `[[unsafe::drop_only]]` only drops the
  // values of its class's type parameters, as drop glue does.
  QualType T;
  if (D == Depth::Drop) {
    T = B.Locals[Loan.Local].Type;
    for (size_t I = 0; I < Common; ++I)
      T = getProjectedType(T, Loan.Projections[I]);
  }
  for (size_t I = Common; I < Loan.Projections.size(); ++I) {
    const Projection &L = Loan.Projections[I];
    if (D == Depth::Drop) {
      const CXXRecordDecl *RD =
          T.isNull() || (L.K != Projection::Field && L.K != Projection::Base)
              ? nullptr
              : T->getAsCXXRecordDecl();
      T = getProjectedType(T, L);
      if (RD && RD->hasDefinition())
        if (const CXXDestructorDecl *Dtor = RD->getDestructor();
            Dtor && Dtor->isUserProvided() &&
            !Dtor->hasAttr<SafeCxxDropOnlyAttr>())
          return true;
    }
    if (L.K == Projection::Deref && D != Depth::Deep)
      return false;
  }
  return true;
}

/// Whether \p FD is the tag member of a choice, which says which alternative
/// its payload holds.
static bool isChoiceTag(const FieldDecl *FD) {
  return FD->isImplicit() && FD->getParent()->isChoice() &&
         !FD->getType()->isUnionType();
}

/// Whether \p P is reached through a shared borrow.
static bool isBehindSharedBorrow(const Body &B, const Place &P) {
  QualType T = B.Locals[P.Local].Type;
  for (const Projection &Proj : P.Projections) {
    if (T.isNull())
      return false;
    switch (Proj.K) {
    case Projection::Deref:
      if (const auto *BT = T->getAs<BorrowType>()) {
        if (BT->getPointeeType().isConstQualified())
          return true;
        T = BT->getPointeeType();
      } else if (T->isPointerType() || T->isReferenceType()) {
        T = T->getPointeeType();
      } else {
        T = QualType();
      }
      break;
    case Projection::Field:
      T = Proj.Member->getType();
      break;
    case Projection::Base:
      T = getProjectedType(T, Proj);
      break;
    case Projection::Subslice:
      // The elements have the same type as those of the array or slice.
      break;
    case Projection::Index:
    case Projection::ConstantIndex:
      if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
        T = AT->getElementType();
      else if (const auto *ST = T->getAs<SafeCxxSliceType>())
        T = ST->getElementType();
      else
        T = QualType();
      break;
    }
  }
  return false;
}

/// Whether \p L is a capture that the body of a lambda reaches through a
/// shared borrow: one by copy when the call operator is const, since the
/// closure object is reached through one there, and any by reference in a safe
/// lambda, whose closure holds a shared borrow of the variable.
static bool isSharedCapture(const Body &B, const Local &L) {
  if (L.K != Local::NonLocal || !L.Decl)
    return false;
  const auto *MD = dyn_cast_or_null<CXXMethodDecl>(B.Function);
  if (!MD || !MD->getParent()->isLambda())
    return false;
  for (const LambdaCapture &C : MD->getParent()->captures())
    if (C.capturesVariable() && C.getCapturedVar() == L.Decl)
      return C.getCaptureKind() == LCK_ByCopy
                 ? MD->isConst()
                 : MD->getASTContext().closureBorrowsReferences(MD->getParent());
  return false;
}

/// Whether \p P may not be changed because it is reached through a shared
/// borrow: a mutable borrow found behind a shared one gives no right to
/// write, since the shared borrow may have copies. What a pointer or a
/// reference refers to, and a mutable member, are outside this rule.
static bool isImmutableThroughSharedBorrow(const Body &B, const Place &P) {
  const Local &Root = B.Locals[P.Local];
  QualType T = Root.Type;
  bool Shared = isSharedCapture(B, Root);
  bool IsThis = Root.K == Local::Param && !Root.Decl;
  for (const Projection &Proj : P.Projections) {
    if (T.isNull())
      return false;
    switch (Proj.K) {
    case Projection::Deref:
      if (const auto *BT = T->getAs<BorrowType>()) {
        if (BT->getPointeeType().isConstQualified())
          Shared = true;
        T = BT->getPointeeType();
      } else if (T->isPointerType() || T->isReferenceType()) {
        // The implicit object of a const member function is a shared borrow
        // of it.
        Shared = IsThis && T->isPointerType() &&
                 T->getPointeeType().isConstQualified();
        T = T->getPointeeType();
      } else {
        return false;
      }
      break;
    case Projection::Field:
      if (Proj.Member->isMutable())
        Shared = false;
      T = Proj.Member->getType();
      break;
    case Projection::Base:
      T = getProjectedType(T, Proj);
      break;
    case Projection::Subslice:
      // The elements have the same type as those of the array or slice.
      break;
    case Projection::Index:
    case Projection::ConstantIndex:
      if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
        T = AT->getElementType();
      else if (const auto *ST = T->getAs<SafeCxxSliceType>())
        T = ST->getElementType();
      else
        return false;
      break;
    }
    IsThis = false;
  }
  return Shared;
}

namespace {
class Checker {
public:
  Checker(const RegionInference &RI,
          llvm::function_ref<void(const BorrowConflict &)> Report)
      : RI(RI), B(RI.getBody()), Report(Report),
        Ignored(RI.getLoans().size()) {
    for (LoanId L = 0; L < RI.getLoans().size(); ++L) {
      if (isBehindSharedBorrow(B, RI.getLoans()[L].P))
        Ignored.set(L);
      else if (RI.getLoans()[L].TwoPhase)
        findActivations(L);
    }
  }

  void run();
  /// Calls \p F for each access and each loan it conflicts with, at every
  /// reachable point, whatever loans are in scope.
  void forEachInvalidation(llvm::function_ref<void(PointId, LoanId)> F);

private:
  const RegionInference &RI;
  const Body &B;
  llvm::function_ref<void(const BorrowConflict &)> Report;
  /// The source locations of the accesses reported. As in Rust, each
  /// conflicting access is reported once, with the first loan it conflicts
  /// with, however many points or loans repeat it.
  llvm::DenseSet<SourceLocation> Reported;
  llvm::BitVector Ignored;
  llvm::SmallVector<Access, 8> Accesses;
  /// For each two-phase loan, the points in scope before its activation,
  /// where it acts as a shared loan.
  llvm::DenseMap<LoanId, llvm::BitVector> Reserved;
  /// The two-phase loans activated at each point.
  llvm::DenseMap<PointId, llvm::SmallVector<LoanId, 1>> Activations;

  void findActivations(LoanId L);
  /// Checks the activations of two-phase loans at \p P.
  void activate(PointId P);
  bool isReserved(LoanId L, PointId P) const {
    auto It = Reserved.find(L);
    return It != Reserved.end() && It->second.test(P);
  }
  void add(BorrowConflict::AccessKind K, const Place &P, Depth D,
           SourceLocation Loc) {
    Accesses.push_back({K, &P, D, Loc});
  }
  void addOperand(const Operand &O, SourceLocation Loc) {
    if (O.K == Operand::Copy)
      add(BorrowConflict::Read, O.P, Depth::Deep, Loc);
    else if (O.K == Operand::Move)
      add(BorrowConflict::Move, O.P, Depth::Deep, Loc);
  }
  void collect(const Statement &S);
  /// Whether access \p A at \p P conflicts with loan \p L, were the loan in
  /// scope there.
  bool conflicts(const Access &A, LoanId L, PointId P) const {
    const Loan &Ln = RI.getLoans()[L];
    if (A.isRead() && (!Ln.Mutable || isReserved(L, P)))
      return false;
    if (Ln.Shallow) {
      // Only an access of the place itself, or of one that holds it.
      size_t N = A.P->Projections.size();
      if (N > Ln.P.Projections.size())
        return false;
      Place Prefix = Ln.P;
      Prefix.Projections.truncate(N);
      return isSamePlace(Prefix, *A.P);
    }
    return placesConflict(B, Ln.P, *A.P, A.D);
  }
  /// Reports the collected accesses that change a place reached through a
  /// shared borrow.
  void checkMutability(PointId P);
  void check(PointId P, std::optional<LoanId> Except = std::nullopt);
  void findUse(LoanId L, PointId From, bool IncludeFrom, BorrowConflict &C);
};
} // namespace

void Checker::findActivations(LoanId L) {
  const Loan &Ln = RI.getLoans()[L];
  const Statement &Issue = B.Blocks[Ln.Where.Block].Statements[Ln.Where.Index];
  if (!Issue.Dest || !Issue.Dest->Projections.empty())
    return;
  LocalId Temp = Issue.Dest->Local;

  // Walk forward from the reservation through the points where the loan is
  // in scope; the first use of the temporary on each path activates it.
  llvm::BitVector &Points = Reserved[L];
  Points.resize(RI.getNumPoints());
  llvm::BitVector Seen(RI.getNumPoints());
  llvm::SmallVector<PointId, 16> Queue;
  RI.getSuccessors(RI.point(Ln.Where), Queue);
  llvm::SmallVector<LocalId, 4> Uses;
  for (size_t I = 0; I < Queue.size(); ++I) {
    PointId P = Queue[I];
    if (Seen.test(P) || !RI.getLoansInScope(P).test(L))
      continue;
    Seen.set(P);
    Uses.clear();
    RI.getUses(P, Uses);
    if (llvm::is_contained(Uses, Temp)) {
      Activations[P].push_back(L);
      continue;
    }
    Points.set(P);
    RI.getSuccessors(P, Queue);
  }
}

void Checker::collect(const Statement &S) {
  SourceLocation Loc = S.Loc;
  switch (S.K) {
  case Statement::Assign: {
    const Rvalue &RV = S.Value;
    for (const Operand &O : RV.Operands)
      addOperand(O, Loc);
    switch (RV.K) {
    case Rvalue::Borrow:
      add(BorrowConflict::MutableBorrow, RV.P, Depth::Deep, Loc);
      // A two-phase borrow is only reserved here.
      Accesses.back().Reservation = RV.TwoPhase;
      break;
    case Rvalue::SharedBorrow:
      if (RV.Shallow)
        break;
      add(BorrowConflict::SharedBorrow, RV.P, Depth::Deep, Loc);
      break;
    case Rvalue::AddressOf:
      // The object of an assignment operator is overwritten, its old value
      // dropped, as for an assignment.
      if (RV.Assigns)
        add(BorrowConflict::Write, RV.P, Depth::Drop, Loc);
      else if (!RV.Inspects)
        add(RV.Mutable ? BorrowConflict::MutableAddress : BorrowConflict::Read,
            RV.P, Depth::Deep, Loc);
      break;
    default:
      break;
    }
    if (S.Dest && !S.InitializesNonLocal)
      add(BorrowConflict::Write, *S.Dest, Depth::Shallow, Loc);
    break;
  }
  case Statement::Call:
    if (S.CalleeOperand)
      addOperand(*S.CalleeOperand, Loc);
    for (const Operand &O : S.Args)
      addOperand(O, Loc);
    if (S.Dest)
      add(BorrowConflict::Write, *S.Dest, Depth::Shallow, Loc);
    break;
  case Statement::StorageDead:
    add(BorrowConflict::StorageDead, S.Target, Depth::Shallow, Loc);
    break;
  case Statement::Drop:
    // The drop of the old value by an assignment is reported as the write.
    add(isa_and_nonnull<BinaryOperator>(S.Origin) ? BorrowConflict::Write
                                                   : BorrowConflict::Drop,
        S.Target, Depth::Drop, Loc);
    break;
  case Statement::StorageLive:
    break;
  }
}

void Checker::checkMutability(PointId P) {
  for (const Access &A : Accesses) {
    if (A.Kind != BorrowConflict::Write &&
        A.Kind != BorrowConflict::MutableBorrow &&
        A.Kind != BorrowConflict::MutableAddress)
      continue;
    if (Reported.contains(A.Loc) || !isImmutableThroughSharedBorrow(B, *A.P))
      continue;
    Reported.insert(A.Loc);
    BorrowConflict C{A.Kind, *A.P, A.Loc, 0, SourceLocation(), std::nullopt};
    C.ThroughSharedBorrow = true;
    C.Point = P;
    Report(C);
  }
}

void Checker::check(PointId P, std::optional<LoanId> Except) {
  const llvm::BitVector &InScope = RI.getLoansInScope(P);
  if (InScope.none())
    return;
  for (const Access &A : Accesses) {
    bool Repeat = Reported.contains(A.Loc);
    for (unsigned L : InScope.set_bits()) {
      if (Ignored.test(L) || L == Except || !conflicts(A, L, P))
        continue;
      Reported.insert(A.Loc);
      BorrowConflict C{A.Kind, *A.P, A.Loc, L, SourceLocation(),
                       std::nullopt};
      C.Point = P;
      C.Repeat = Repeat;
      // An activation is the call, which uses the other loan too.
      if (!Repeat)
        findUse(L, P, Except.has_value(), C);
      Report(C);
      break;
    }
  }
}

void Checker::findUse(LoanId L, PointId From, bool IncludeFrom,
                      BorrowConflict &C) {
  const Loan &Ln = RI.getLoans()[L];
  // The regions the loan's region outlives hold the borrow; so do the
  // locals that have one of them.
  llvm::BitVector Holds(RI.getNumRegions());
  llvm::SmallVector<RegionId, 8> Work{Ln.Region};
  Holds.set(Ln.Region);
  while (!Work.empty()) {
    RegionId R = Work.pop_back_val();
    for (const OutlivesConstraint &OC : RI.getConstraints())
      if (OC.Longer == R && !Holds.test(OC.Shorter)) {
        Holds.set(OC.Shorter);
        Work.push_back(OC.Shorter);
      }
  }
  llvm::BitVector Carriers(B.Locals.size());
  for (LocalId I = 0; I < B.Locals.size(); ++I)
    for (RegionId R : B.Locals[I].Regions)
      if (Holds.test(R))
        Carriers.set(I);

  auto StatementAt = [&](PointId P) -> const Statement * {
    Location L = RI.location(P);
    const BasicBlock &Block = B.Blocks[L.Block];
    return L.Index < Block.Statements.size() ? &Block.Statements[L.Index]
                                             : nullptr;
  };
  // The drop of an assignment's old value comes before the assignment
  // itself, which isn't a later use worth showing.
  const Stmt *Assignment = nullptr;
  const Statement *At = StatementAt(From);
  if (At && At->K == Statement::Drop &&
      isa_and_nonnull<BinaryOperator>(At->Origin))
    Assignment = At->Origin;

  // Search forward from the access, within the loan's region.
  const llvm::BitVector &Region = RI.getRegionValue(Ln.Region);
  llvm::BitVector Seen(RI.getNumPoints());
  llvm::SmallVector<PointId, 16> Queue;
  if (IncludeFrom)
    Queue.push_back(From);
  else
    RI.getSuccessors(From, Queue);
  llvm::SmallVector<LocalId, 4> Uses;
  llvm::SmallVector<PointId, 2> Succs;
  for (size_t I = 0; I < Queue.size(); ++I) {
    PointId P = Queue[I];
    if (Seen.test(P) || !Region.test(P))
      continue;
    Seen.set(P);
    Uses.clear();
    if (const Statement *S = StatementAt(P);
        !Assignment || !S || S->Origin != Assignment)
      RI.getUses(P, Uses);
    // The return terminator reads the return slot; the statement that
    // wrote it is the use worth showing, and it comes earlier.
    bool IsReturn = RI.location(P).Index ==
                        B.Blocks[RI.location(P).Block].Statements.size() &&
                    B.Blocks[RI.location(P).Block].Term.K == Terminator::Return;
    for (LocalId U : Uses)
      if (Carriers.test(U) && !(IsReturn && U == 0)) {
        C.UseLoc = RI.getSourceLocation(P);
        C.UseLocal = U;
        return;
      }
    Succs.clear();
    RI.getSuccessors(P, Succs);
    Queue.append(Succs.begin(), Succs.end());
  }
}

void Checker::run() {
  for (BlockId BB = 0; BB < B.Blocks.size(); ++BB) {
    const BasicBlock &Block = B.Blocks[BB];
    if (!Block.Reachable)
      continue;
    for (unsigned I = 0; I < Block.Statements.size(); ++I) {
      PointId P = RI.point({BB, I});
      activate(P);
      Accesses.clear();
      collect(Block.Statements[I]);
      checkMutability(P);
      check(P);
    }
    PointId P = RI.point({BB, (unsigned)Block.Statements.size()});
    activate(P);
    Accesses.clear();
    if (Block.Term.Condition)
      addOperand(*Block.Term.Condition, Block.Term.Loc);
    check(P);
  }
}

void Checker::activate(PointId P) {
  auto It = Activations.find(P);
  if (It == Activations.end())
    return;
  for (LoanId L : It->second) {
    const Loan &Ln = RI.getLoans()[L];
    Accesses.clear();
    add(BorrowConflict::MutableBorrow, Ln.P, Depth::Deep, Ln.Loc);
    check(P, L);
  }
}

void Checker::forEachInvalidation(
    llvm::function_ref<void(PointId, LoanId)> F) {
  unsigned NumLoans = RI.getLoans().size();
  auto Invalidate = [&](PointId P, std::optional<LoanId> Except) {
    for (const Access &A : Accesses)
      for (LoanId L = 0; L < NumLoans; ++L)
        if (!Ignored.test(L) && L != Except && conflicts(A, L, P))
          F(P, L);
  };
  for (BlockId BB = 0; BB < B.Blocks.size(); ++BB) {
    const BasicBlock &Block = B.Blocks[BB];
    if (!Block.Reachable)
      continue;
    for (unsigned I = 0; I <= Block.Statements.size(); ++I) {
      PointId P = RI.point({BB, I});
      // The activation of a two-phase borrow is a mutable borrow of its
      // place, which conflicts with the other loans.
      if (auto It = Activations.find(P); It != Activations.end())
        for (LoanId L : It->second) {
          Accesses.clear();
          add(BorrowConflict::MutableBorrow, RI.getLoans()[L].P, Depth::Deep,
              RI.getLoans()[L].Loc);
          Invalidate(P, L);
        }
      Accesses.clear();
      if (I < Block.Statements.size())
        collect(Block.Statements[I]);
      else if (Block.Term.Condition)
        addOperand(*Block.Term.Condition, Block.Term.Loc);
      Invalidate(P, std::nullopt);
    }
  }
}

void safecxx::mir::forEachInvalidation(
    const RegionInference &RI, llvm::function_ref<void(PointId, LoanId)> F) {
  Checker(RI, [](const BorrowConflict &) {}).forEachInvalidation(F);
}

bool safecxx::mir::isLoanIgnored(const RegionInference &RI, LoanId L) {
  return isBehindSharedBorrow(RI.getBody(), RI.getLoans()[L].P);
}

void safecxx::mir::checkBorrows(
    const RegionInference &RI,
    llvm::function_ref<void(const BorrowConflict &)> Report) {
  Checker(RI, Report).run();
}

std::string safecxx::mir::describePlace(const Body &B, const Place &P) {
  const Local &L = B.Locals[P.Local];
  // The parameter without a declaration is 'this'. That of a closure is not
  // one its body can name.
  bool IsThis = !L.Decl && L.K == Local::Param &&
                !isLambdaCallOperator(B.Function);
  if (L.K == Local::Return || (!L.Decl && !IsThis))
    return std::string();
  std::string S = IsThis ? "this" : L.Decl->getNameAsString();
  if (S.empty())
    return S;
  // The dereferences not printed yet. A dereference followed by a member
  // prints as `->`; the others before it are parenthesized: `(*p)->f`.
  unsigned PendingDerefs = 0;
  auto Wrap = [&](unsigned N) {
    if (N != 0)
      S = "(" + std::string(N, '*') + S + ")";
  };
  for (const Projection &Proj : P.Projections) {
    switch (Proj.K) {
    case Projection::Deref:
      ++PendingDerefs;
      continue;
    case Projection::Field:
      // The value a box owns prints as `*b`.
      if (Proj.Member == getBoxContents(dyn_cast<CXXRecordDecl>(
                             Proj.Member->getParent()))) {
        ++PendingDerefs;
        continue;
      }
      // The elements of an array `[T; N]` are its implicit member
      // `T __elems[N]`; `a[i]` is written without it.
      if (Proj.Member->isImplicit() &&
          isSafeCxxArrayRecord(Proj.Member->getParent()))
        continue;
      // `c.b` names the payload of a choice's alternative b, which is a
      // member of the choice's implicit storage member. A read of the tag
      // is a read of the choice.
      if (Proj.Member->isImplicit() && Proj.Member->getParent()->isChoice() &&
          (Proj.Member->getType()->isUnionType() || isChoiceTag(Proj.Member)))
        continue;
      if (PendingDerefs != 0) {
        Wrap(PendingDerefs - 1);
        S += "->";
      } else {
        S += ".";
      }
      S += Proj.Member->getNameAsString();
      break;
    case Projection::Base:
      Wrap(PendingDerefs);
      break;
    case Projection::Index:
      Wrap(PendingDerefs);
      S += "[...]";
      break;
    case Projection::ConstantIndex:
      Wrap(PendingDerefs);
      S += Proj.FromEnd ? "[...]" : "[" + std::to_string(Proj.Offset) + "]";
      break;
    case Projection::Subslice:
      Wrap(PendingDerefs);
      S += "[" + std::to_string(Proj.Offset) + "..]";
      break;
    }
    PendingDerefs = 0;
  }
  return std::string(PendingDerefs, '*') + S;
}
