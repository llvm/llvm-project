//===- InitAnalysis.cpp - Safe C++ initialization analysis ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Owned places form a tree of move paths, as in rustc: one root per local,
// with a child for each field and base class of a class-typed path that is
// projected somewhere in the body (all of its fields and bases at once, so
// that initializing every field initializes the whole). An array path that
// is subscripted at a constant index somewhere in the body has a child for
// each such element, and one more for all of its other elements together.
// Dereferences and run-time indexing end the owned part of a place.
//
// An array's rest path is initialized exactly when the array was initialized
// as a whole (relocating an element doesn't touch it). Arrays are strict: an
// element is written only into an array that was initialized as a whole, so
// writing an element that was relocated out re-initializes it, but writing
// an element of an array that was never initialized is an error.
//
// Two bits per path are propagated forward to a fixed point: "maybe
// initialized" and "maybe uninitialized". Initializing or uninitializing a
// path does the same to its whole subtree. A path is definitely initialized
// when no leaf of its subtree is maybe uninitialized.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/InitAnalysis.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"

using namespace clang;
using namespace clang::safecxx::mir;

namespace {

class MovePaths {
public:
  struct Path {
    LocalId Local = 0;
    int Parent = -1;
    llvm::SmallVector<unsigned, 4> Children;
    const FieldDecl *Field = nullptr;
    const CXXRecordDecl *Base = nullptr;
    /// An element of an array path, at index Offset.
    bool IsElement = false;
    uint64_t Offset = 0;
    /// The elements of an array path that have no path of their own.
    bool IsRest = false;
    /// A rest path standing for no elements, because every element has its
    /// own path. It still records whether the array was initialized as a
    /// whole, but it isn't a part of the array to report on.
    bool EmptyRest = false;
    QualType Type;
    bool Expanded = false;
  };

  explicit MovePaths(const Body &B) {
    for (LocalId L = 0; L < B.Locals.size(); ++L) {
      Path P;
      P.Local = L;
      P.Type = B.Locals[L].Type;
      Paths.push_back(std::move(P));
    }
  }

  /// The path of the owned prefix of \p P. \p Owned is set when the whole
  /// place is owned (no dereference or run-time index). \p ElementOfOwned
  /// is set when the owned prefix is followed by a run-time index: the
  /// place is an element of an owned array. \p OuterArray, when given, is
  /// set to the outermost array path whose element the owned prefix selects
  /// with a constant index, or -1.
  unsigned lookup(const Place &P, bool &Owned, bool *ElementOfOwned = nullptr,
                  int *OuterArray = nullptr) {
    unsigned Cur = P.Local;
    Owned = true;
    if (ElementOfOwned)
      *ElementOfOwned = false;
    if (OuterArray)
      *OuterArray = -1;
    for (const Projection &Proj : P.Projections) {
      if (Proj.K == Projection::ConstantIndex) {
        std::optional<unsigned> Elt = element(Cur, Proj.Offset);
        if (!Elt) {
          Owned = false;
          break;
        }
        if (OuterArray && *OuterArray < 0)
          *OuterArray = Cur;
        Cur = *Elt;
        continue;
      }
      if (Proj.K != Projection::Field && Proj.K != Projection::Base) {
        Owned = false;
        if (ElementOfOwned)
          *ElementOfOwned = Proj.K == Projection::Index;
        break;
      }
      std::optional<unsigned> Child = child(Cur, Proj);
      if (!Child) {
        // A union member: the union has a single state, so writing any
        // member initializes it and reading any member reads it.
        if (const auto *RD = Paths[Cur].Type->getAsRecordDecl();
            RD && RD->isUnion())
          continue;
        Owned = false;
        break;
      }
      Cur = *Child;
    }
    return Cur;
  }

  size_t size() const { return Paths.size(); }

  /// Stops creating paths (the bit vectors are sized), and marks the rest
  /// path of arrays all of whose elements have their own paths as empty.
  void freeze() {
    Frozen = true;
    for (Path &P : Paths) {
      const auto *AT = dyn_cast_or_null<ConstantArrayType>(
          P.Type.isNull() ? nullptr : P.Type->getAsArrayTypeUnsafe());
      if (!AT || P.Children.empty())
        continue;
      if (P.Children.size() - 1 == AT->getZExtSize())
        for (unsigned C : P.Children)
          if (Paths[C].IsRest)
            Paths[C].EmptyRest = true;
    }
  }

  /// The rest path of the array path \p P, which has element paths.
  unsigned rest(unsigned P) const {
    for (unsigned C : Paths[P].Children)
      if (Paths[C].IsRest)
        return C;
    llvm_unreachable("array path without a rest path");
  }
  const Path &operator[](unsigned I) const { return Paths[I]; }

  /// Every path in the subtree of \p P, including \p P.
  const std::vector<unsigned> &subtree(unsigned P) {
    auto It = Subtrees.find(P);
    if (It != Subtrees.end())
      return It->second;
    std::vector<unsigned> Out;
    std::vector<unsigned> Stack{P};
    while (!Stack.empty()) {
      unsigned Cur = Stack.back();
      Stack.pop_back();
      Out.push_back(Cur);
      for (unsigned C : Paths[Cur].Children)
        Stack.push_back(C);
    }
    return Subtrees[P] = std::move(Out);
  }

  /// The leaves of the subtree of \p P.
  std::vector<unsigned> leaves(unsigned P) {
    std::vector<unsigned> Out;
    for (unsigned S : subtree(P))
      if (Paths[S].Children.empty())
        Out.push_back(S);
    return Out;
  }

private:
  std::vector<Path> Paths;
  llvm::DenseMap<unsigned, std::vector<unsigned>> Subtrees;
  bool Frozen = false;

  /// The path of element \p Offset of the array path \p Parent, created
  /// (with the parent's rest path) on first use.
  std::optional<unsigned> element(unsigned Parent, uint64_t Offset) {
    for (unsigned C : Paths[Parent].Children)
      if (Paths[C].IsElement && Paths[C].Offset == Offset)
        return C;
    const ArrayType *AT = Paths[Parent].Type.isNull()
                              ? nullptr
                              : Paths[Parent].Type->getAsArrayTypeUnsafe();
    if (Frozen || !AT)
      return std::nullopt;
    LocalId L = Paths[Parent].Local;
    if (Paths[Parent].Children.empty()) {
      Path Rest;
      Rest.Local = L;
      Rest.Parent = Parent;
      Rest.IsRest = true;
      Rest.Type = Paths[Parent].Type;
      Rest.Expanded = true;
      Paths.push_back(std::move(Rest));
      Paths[Parent].Children.push_back(Paths.size() - 1);
    }
    Path C;
    C.Local = L;
    C.Parent = Parent;
    C.IsElement = true;
    C.Offset = Offset;
    C.Type = AT->getElementType();
    Paths.push_back(std::move(C));
    Paths[Parent].Children.push_back(Paths.size() - 1);
    return Paths.size() - 1;
  }

  std::optional<unsigned> child(unsigned Parent, const Projection &Proj) {
    expand(Parent);
    for (unsigned C : Paths[Parent].Children)
      if ((Proj.K == Projection::Field && Paths[C].Field == Proj.Member) ||
          (Proj.K == Projection::Base && Paths[C].Base &&
           Paths[C].Base->getCanonicalDecl() ==
               Proj.BaseClass->getCanonicalDecl()))
        return C;
    return std::nullopt;
  }

  void expand(unsigned P) {
    if (Paths[P].Expanded)
      return;
    Paths[P].Expanded = true;
    const auto *RD = Paths[P].Type->getAsCXXRecordDecl();
    if (!RD || RD->isUnion() || !RD->hasDefinition())
      return;
    RD = RD->getDefinition();
    LocalId L = Paths[P].Local;
    for (const CXXBaseSpecifier &BS : RD->bases()) {
      if (BS.isVirtual())
        continue;
      Path C;
      C.Local = L;
      C.Parent = P;
      C.Base = BS.getType()->getAsCXXRecordDecl();
      C.Type = BS.getType();
      Paths.push_back(std::move(C));
      Paths[P].Children.push_back(Paths.size() - 1);
    }
    for (const FieldDecl *F : RD->fields()) {
      if (F->isSafeCxxPhantomData())
        continue;
      Path C;
      C.Local = L;
      C.Parent = P;
      C.Field = F;
      C.Type = F->getType();
      Paths.push_back(std::move(C));
      Paths[P].Children.push_back(Paths.size() - 1);
    }
  }
};

struct State {
  llvm::BitVector MaybeInit, MaybeUninit;

  bool operator==(const State &O) const {
    return MaybeInit == O.MaybeInit && MaybeUninit == O.MaybeUninit;
  }
  void join(const State &O) {
    MaybeInit |= O.MaybeInit;
    MaybeUninit |= O.MaybeUninit;
  }
};

class InitChecker {
public:
  InitChecker(const Body &B,
              llvm::function_ref<void(const UninitializedUse &)> Report)
      : B(B), Paths(B), Report(Report) {}

  void run();

private:
  const Body &B;
  MovePaths Paths;
  llvm::function_ref<void(const UninitializedUse &)> Report;
  /// Whether uses are checked (the final pass) or only effects applied.
  bool Checking = false;
  llvm::DenseSet<unsigned> Reported;

  void createPaths();
  void visitPlace(const Place &P);

  void gen(State &S, unsigned P) {
    for (unsigned Sub : Paths.subtree(P)) {
      S.MaybeInit.set(Sub);
      S.MaybeUninit.reset(Sub);
    }
  }
  void kill(State &S, unsigned P) {
    for (unsigned Sub : Paths.subtree(P)) {
      S.MaybeInit.reset(Sub);
      S.MaybeUninit.set(Sub);
    }
  }

  /// A read of the owned prefix of \p P (and of any index locals in it).
  void use(const State &S, const Place &P, SourceLocation Loc);
  void usePath(const State &S, unsigned Path, SourceLocation Loc);
  void useOperand(State &S, const Operand &O, SourceLocation Loc);
  /// A write of \p P: initializes it when it is owned; otherwise its owned
  /// prefix is read to reach it.
  void write(State &S, const Place &P, SourceLocation Loc);
  void apply(State &S, const Statement &St);
  void applyTerminator(const State &S, const Terminator &T);
  std::string nameOf(unsigned Path) const;
};

} // namespace

void InitChecker::visitPlace(const Place &P) {
  bool Owned;
  Paths.lookup(P, Owned);
}

void InitChecker::createPaths() {
  // Paths are created up front so that the bit vectors have a fixed size.
  auto VisitOperand = [&](const Operand &O) {
    if (O.K != Operand::Constant)
      visitPlace(O.P);
  };
  for (const BasicBlock &BB : B.Blocks) {
    for (const Statement &St : BB.Statements) {
      if (St.Dest)
        visitPlace(*St.Dest);
      visitPlace(St.Target);
      for (const Operand &O : St.Value.Operands)
        VisitOperand(O);
      if (St.Value.K == Rvalue::Borrow || St.Value.K == Rvalue::SharedBorrow ||
          St.Value.K == Rvalue::AddressOf)
        visitPlace(St.Value.P);
      for (const Operand &O : St.Args)
        VisitOperand(O);
      if (St.CalleeOperand)
        VisitOperand(*St.CalleeOperand);
    }
    if (BB.Term.Condition)
      VisitOperand(*BB.Term.Condition);
  }
}

std::string InitChecker::nameOf(unsigned Path) const {
  std::string Suffix;
  unsigned Cur = Path;
  while (Paths[Cur].Parent >= 0) {
    // A choice's implicit storage member is omitted: `c.b` names the
    // payload of its alternative b.
    if (const FieldDecl *F = Paths[Cur].Field;
        F && !F->getName().empty() &&
        !(F->isImplicit() && F->getParent()->isChoice() &&
          F->getType()->isUnionType()))
      Suffix = "." + F->getNameAsString() + Suffix;
    else if (Paths[Cur].IsElement)
      Suffix = "[" + std::to_string(Paths[Cur].Offset) + "]" + Suffix;
    Cur = Paths[Cur].Parent;
  }
  const ValueDecl *D = B.Locals[Paths[Cur].Local].Decl;
  return (D ? D->getNameAsString() : std::string("<temporary>")) + Suffix;
}

void InitChecker::usePath(const State &S, unsigned Path, SourceLocation Loc) {
  if (!Checking)
    return;
  const Local &L = B.Locals[Paths[Path].Local];
  if ((L.K != Local::Var && L.K != Local::Param) || !L.Decl)
    return;

  bool AnyBoth = false, AnyInit = false, AllInit = true;
  for (unsigned Leaf : Paths.leaves(Path)) {
    if (Paths[Leaf].EmptyRest)
      continue;
    bool MI = S.MaybeInit.test(Leaf), MU = S.MaybeUninit.test(Leaf);
    AnyBoth |= MI && MU;
    AnyInit |= MI && !MU;
    AllInit &= !MU;
  }
  if (AllInit)
    return;

  // One error per place: later uses of it would repeat the same problem.
  if (!Reported.insert(Path).second)
    return;
  // Nor for a subobject or enclosing object of a place already reported.
  for (unsigned Up = Path; Paths[Up].Parent >= 0;) {
    Up = Paths[Up].Parent;
    if (Reported.count(Up))
      return;
  }
  for (unsigned Sub : Paths.subtree(Path))
    Reported.insert(Sub);

  UninitializedUse U;
  U.K = AnyBoth   ? UninitializedUse::PotentiallyUninitialized
        : AnyInit ? UninitializedUse::PartiallyInitialized
                  : UninitializedUse::Uninitialized;
  U.Loc = Loc;
  U.Decl = L.Decl;
  U.Name = nameOf(Path);
  U.Type = Paths[Path].Type;
  Report(U);
}

void InitChecker::use(const State &S, const Place &P, SourceLocation Loc) {
  bool Owned;
  unsigned Path = Paths.lookup(P, Owned);
  usePath(S, Path, Loc);
  for (const Projection &Proj : P.Projections)
    if (Proj.K == Projection::Index)
      usePath(S, Proj.IndexLocal, Loc);
}

void InitChecker::useOperand(State &S, const Operand &O, SourceLocation Loc) {
  if (O.K == Operand::Constant)
    return;
  use(S, O.P, Loc);
}

void InitChecker::write(State &S, const Place &P, SourceLocation Loc) {
  bool Owned;
  int OuterArray;
  unsigned Path = Paths.lookup(P, Owned, nullptr, &OuterArray);
  if (Owned) {
    // An element is written only into an array that was initialized as a
    // whole; it may have been relocated out since.
    if (OuterArray >= 0 && S.MaybeUninit.test(Paths.rest(OuterArray)))
      usePath(S, OuterArray, Loc);
    gen(S, Path);
    return;
  }
  // Writing through a dereference reads the pointer; writing an element or
  // a union member needs the enclosing object to be initialized already.
  use(S, P, Loc);
}

void InitChecker::apply(State &S, const Statement &St) {
  SourceLocation Loc = St.Loc;
  auto MoveOut = [&](const Operand &O) {
    if (O.K != Operand::Move)
      return;
    bool Owned;
    unsigned Path = Paths.lookup(O.P, Owned);
    if (Owned)
      kill(S, Path);
  };

  switch (St.K) {
  case Statement::Assign: {
    const Rvalue &RV = St.Value;
    for (const Operand &O : RV.Operands)
      useOperand(S, O, Loc);
    bool InitializesThroughAddress = false;
    switch (RV.K) {
    case Rvalue::Borrow:
    case Rvalue::SharedBorrow:
      use(S, RV.P, Loc);
      break;
    case Rvalue::AddressOf:
      // A mutable address may be used to initialize the object (an
      // out-parameter), so it isn't a read and the object counts as
      // initialized from here on. The address of an element of an owned
      // array (a buffer to be filled) initializes the array.
      if (RV.Mutable)
        InitializesThroughAddress = true;
      else
        use(S, RV.P, Loc);
      break;
    default:
      break;
    }
    for (const Operand &O : RV.Operands)
      MoveOut(O);
    if (InitializesThroughAddress) {
      bool Owned, Element;
      int OuterArray;
      unsigned Path = Paths.lookup(RV.P, Owned, &Element, &OuterArray);
      if (Owned || Element) {
        for (const Projection &Proj : RV.P.Projections)
          if (Proj.K == Projection::Index)
            usePath(S, Proj.IndexLocal, Loc);
        gen(S, OuterArray >= 0 ? unsigned(OuterArray) : Path);
      } else {
        use(S, RV.P, Loc);
      }
    }
    // An assignment to a member with a destructor destroys the member's old
    // value. In an object that holds no value (it was relocated as a whole,
    // or never initialized) there is none, and the object's drop flag is
    // for the whole object: the assignment is a use of the uninitialized
    // object, as in Rust. A member that was itself relocated out has a drop
    // flag of its own, and assigning to it puts a value back. Members
    // without a destructor can be assigned one at a time, which is how a
    // trivially default-constructed object is filled in.
    if (const auto *BO = dyn_cast_or_null<BinaryOperator>(St.Origin);
        BO && BO->isAssignmentOp() && BO->getLHS()->getType().isDestructedType()) {
      bool Owned;
      int OuterArray;
      unsigned Path = Paths.lookup(*St.Dest, Owned, nullptr, &OuterArray);
      // The state of a path that has members is its own: it says whether
      // the object may have lost its value as a whole (a relocation of a
      // member, or a value put back into one, changes only the member's).
      if (Owned && OuterArray < 0)
        for (int Up = Paths[Path].Parent; Up >= 0; Up = Paths[Up].Parent)
          if (S.MaybeUninit.test(Up)) {
            usePath(S, Up, Loc);
            break;
          }
    }
    write(S, *St.Dest, Loc);
    return;
  }
  case Statement::Call:
    if (St.CalleeOperand)
      useOperand(S, *St.CalleeOperand, Loc);
    for (const Operand &O : St.Args)
      useOperand(S, O, Loc);
    for (const Operand &O : St.Args)
      MoveOut(O);
    if (St.Dest)
      write(S, *St.Dest, Loc);
    return;
  case Statement::StorageLive:
  case Statement::StorageDead:
    kill(S, St.Target.Local);
    return;
  case Statement::Drop: {
    // A drop written in the source ('drp x') runs the destructor
    // unconditionally, so the object must be initialized: a second 'drp' of
    // the same object is a use of an uninitialized one. The drops at the end
    // of a scope are guarded by drop flags and need no such check.
    if (const auto *UO = dyn_cast_or_null<UnaryOperator>(St.Origin);
        UO && UO->getOpcode() == UO_Drp)
      use(S, St.Target, Loc);
    bool Owned;
    unsigned Path = Paths.lookup(St.Target, Owned);
    if (Owned)
      kill(S, Path);
    return;
  }
  }
}

void InitChecker::applyTerminator(const State &S, const Terminator &T) {
  if (T.Condition && T.Condition->K != Operand::Constant)
    use(S, T.Condition->P, T.Loc);
}

void InitChecker::run() {
  createPaths();
  Paths.freeze();
  size_t N = Paths.size();
  size_t NB = B.Blocks.size();

  State Bottom{llvm::BitVector(N), llvm::BitVector(N)};
  std::vector<State> Entry(NB, Bottom);
  std::vector<bool> Seen(NB, false);

  // At the entry, parameters and objects that aren't local are initialized;
  // everything else isn't.
  State Start = Bottom;
  for (LocalId L = 0; L < B.Locals.size(); ++L) {
    Local::Kind K = B.Locals[L].K;
    if (K == Local::Param || K == Local::NonLocal)
      gen(Start, L);
    else
      kill(Start, L);
  }
  Entry[B.Entry] = Start;
  Seen[B.Entry] = true;

  // Blocks are numbered in reverse post-order, so iterating in index order
  // converges quickly.
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (BlockId I = 0; I < NB; ++I) {
      if (!Seen[I])
        continue;
      State S = Entry[I];
      for (const Statement &St : B.Blocks[I].Statements)
        apply(S, St);
      for (BlockId Succ : B.Blocks[I].Term.Targets) {
        if (!Seen[Succ]) {
          Seen[Succ] = true;
          Entry[Succ] = S;
          Changed = true;
          continue;
        }
        State Joined = Entry[Succ];
        Joined.join(S);
        if (!(Joined == Entry[Succ])) {
          Entry[Succ] = std::move(Joined);
          Changed = true;
        }
      }
    }
  }

  Checking = true;
  for (BlockId I = 0; I < NB; ++I) {
    if (!Seen[I] || !B.Blocks[I].Reachable)
      continue;
    State S = Entry[I];
    for (const Statement &St : B.Blocks[I].Statements)
      apply(S, St);
    applyTerminator(S, B.Blocks[I].Term);
  }
}

void clang::safecxx::mir::checkInitialization(
    const Body &B,
    llvm::function_ref<void(const UninitializedUse &)> Report) {
  InitChecker(B, Report).run();
}
