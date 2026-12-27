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
// In a constructor, the object under construction ('*this') is an owned
// place too, with a root of its own. It starts uninitialized, apart from
// empty classes and unions; the member initializers (including the implicit
// ones for default member initializers and default construction) and
// assignments in the body initialize it. Using 'this' itself (calling a
// member function, passing or capturing it, borrowing '*this') needs every
// member initialized, as does the end of the constructor. Rust has the
// same rule in another form: a struct is created with all its fields.
//
// A use that isn't definitely initialized is reported with the 'rel' and
// 'drp' expressions it can be reached from, found as rustc does: searching
// backwards from the use, each path ends where the place was given a value,
// taken out, or had its storage started.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/InitAnalysis.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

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
    /// Stands for a class object as a whole, apart from its members: that a
    /// constructor or an assignment of the object gave it its value, with
    /// what no member holds (a pointer to a vtable, the class's invariants).
    bool IsWhole = false;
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
    // In a constructor, the object under construction is owned: '*this' is
    // a root of its own, expanded so that every member can be checked.
    if (const auto *Ctor = dyn_cast_or_null<CXXConstructorDecl>(B.Function);
        Ctor && B.This) {
      This = *B.This;
      Path P;
      P.Local = This;
      P.Type = Ctor->getThisType()->getPointeeType().getUnqualifiedType();
      Paths.push_back(std::move(P));
      Self = Paths.size() - 1;
      expand(Self);
    }
  }

  /// The path of the object under construction, or -1 outside constructors.
  int Self = -1;
  /// Whether \p P is the 'this' pointer of a constructor itself.
  bool isThisPointer(const Place &P) const {
    return Self >= 0 && P.Local == This && P.Projections.empty();
  }
  /// The root of the tree that \p P is in.
  unsigned root(unsigned P) const {
    while (Paths[P].Parent >= 0)
      P = Paths[P].Parent;
    return P;
  }
  /// The child of the object under construction (a member or base class)
  /// that holds \p P, or -1.
  int memberOf(unsigned P) const {
    if (Self < 0)
      return -1;
    for (int Cur = P; Cur >= 0; Cur = Paths[Cur].Parent)
      if (Paths[Cur].Parent == Self)
        return Cur;
    return -1;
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
    ArrayRef<Projection> Projs = P.Projections;
    if (Self >= 0 && P.Local == This && !Projs.empty() &&
        Projs.front().K == Projection::Deref) {
      Cur = Self;
      Projs = Projs.drop_front();
    }
    for (const Projection &Proj : Projs) {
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
        // The payloads of a choice's alternatives are told apart, so that a part of
        // one can be moved out: only the alternative the object holds is touched.
        if (std::optional<unsigned> Payload = payload(Cur, Proj)) {
          Cur = *Payload;
          continue;
        }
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

  /// Gives each class object that needs a constructor call to have a value,
  /// and whose members are named, a path for the object as a whole. The
  /// object under construction gets its value member by member.
  void addWholes(llvm::function_ref<bool(LocalId)> IsVariable) {
    for (unsigned I = 0, N = Paths.size(); I != N; ++I) {
      if (Paths[I].Children.empty() || Paths[I].Type.isNull() ||
          !IsVariable(Paths[I].Local) || (Self >= 0 && int(root(I)) == Self))
        continue;
      const auto *RD = Paths[I].Type->getAsCXXRecordDecl();
      if (!RD || !RD->hasDefinition() || isSafeCxxArrayRecord(RD) ||
          RD->getDefinition()->hasTrivialDefaultConstructor())
        continue;
      Path Whole;
      Whole.Local = Paths[I].Local;
      Whole.Parent = I;
      Whole.IsWhole = true;
      Whole.Type = Paths[I].Type;
      Whole.Expanded = true;
      Paths.push_back(std::move(Whole));
      Paths[I].Children.push_back(Paths.size() - 1);
    }
  }

  /// The path for the class object \p P as a whole, or -1.
  int whole(unsigned P) const {
    for (unsigned C : Paths[P].Children)
      if (Paths[C].IsWhole)
        return C;
    return -1;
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
  LocalId This = 0;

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

  /// The path of the payload \p Proj in the storage union \p Parent of a choice,
  /// created on first use.
  std::optional<unsigned> payload(unsigned Parent, const Projection &Proj) {
    const auto *Union =
        Paths[Parent].Type.isNull()
            ? nullptr
            : Paths[Parent].Type->getAsCXXRecordDecl();
    if (Frozen || !Union || !Union->isUnion() ||
        Proj.K != Projection::Field)
      return std::nullopt;
    const auto *Choice = dyn_cast<CXXRecordDecl>(Union->getDeclContext());
    if (!Choice || !Choice->isChoice())
      return std::nullopt;
    Path C;
    C.Local = Paths[Parent].Local;
    C.Parent = Parent;
    C.Field = Proj.Member;
    C.Type = Proj.Member->getType();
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
    auto AddBase = [&](const CXXBaseSpecifier &BS) {
      Path C;
      C.Local = L;
      C.Parent = P;
      C.Base = BS.getType()->getAsCXXRecordDecl();
      C.Type = BS.getType();
      Paths.push_back(std::move(C));
      Paths[P].Children.push_back(Paths.size() - 1);
    };
    // Virtual bases are parts of the complete object. The constructor of an
    // abstract class doesn't initialize them.
    if (!Paths[P].Base && !RD->isAbstract())
      for (const CXXBaseSpecifier &BS : RD->vbases())
        AddBase(BS);
    for (const CXXBaseSpecifier &BS : RD->bases())
      if (!BS.isVirtual())
        AddBase(BS);
    for (const FieldDecl *F : RD->fields()) {
      if (F->isSafeCxxPhantomData() || F->isUnnamedBitField())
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
  /// The places reported, and for each the causes: the location of the 'rel'
  /// or 'drp' that took its value, or an invalid location for a declaration
  /// that gave it none.
  llvm::DenseSet<unsigned> Reported;
  llvm::DenseSet<std::pair<unsigned, SourceLocation>> ReportedCauses;
  /// In the checking pass, the statement being applied: its block and index
  /// (the number of statements, for the terminator).
  BlockId CurBlock = 0;
  size_t CurStmt = 0;
  std::vector<llvm::SmallVector<BlockId, 2>> Preds;

  /// Whether \p P is \p Path or an object that contains it.
  bool covers(unsigned P, unsigned Path) const {
    for (int Up = Path; Up >= 0; Up = Paths[Up].Parent)
      if (unsigned(Up) == P)
        return true;
    return false;
  }
  /// Whether \p P and \p Path share storage.
  bool overlaps(unsigned P, unsigned Path) const {
    return covers(P, Path) || covers(Path, P);
  }
  enum class Origin { None, Initialized, Moved, Fresh };
  /// What statement \p St does to \p Path, read backwards from its end.
  Origin originAt(const Statement &St, unsigned Path,
                  UninitializedUse::Move &M);
  /// The moves the current use of \p Path can be reached from.
  void findMoves(unsigned Path, UninitializedUse &U);
  /// Records that \p Path is reported as uninitialized because of \p Cause.
  /// False if that was reported before, for it or an object that contains it.
  bool addReportedCause(unsigned Path, SourceLocation Cause);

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

  /// Whether \p Path is definitely initialized in \p S; if not, \p K says how.
  bool isInitialized(const State &S, unsigned Path,
                     UninitializedUse::Kind &K);
  /// A read of the owned prefix of \p P (and of any index locals in it).
  void use(const State &S, const Place &P, SourceLocation Loc);
  void usePath(const State &S, unsigned Path, SourceLocation Loc);
  /// In a constructor, a use of the object under construction as a whole.
  void useThis(const State &S, SourceLocation Loc);
  bool ReportedThis = false;
  /// At the end of a constructor, every member must be initialized.
  void checkConstructorEnd(const State &S, SourceLocation Loc);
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

/// Whether \p F is the implicit member `T __elems[N]` that holds the
/// elements of an array `[T; N]`; a place in it is written without it.
static bool isArrayElements(const FieldDecl *F) {
  return F && F->isImplicit() && isSafeCxxArrayRecord(F->getParent());
}

std::string InitChecker::nameOf(unsigned Path) const {
  std::string Suffix;
  unsigned Cur = Path;
  if (int(Path) == Paths.Self)
    return "*this";
  while (Paths[Cur].Parent >= 0) {
    // A choice's implicit storage member is omitted: `c.b` names the
    // payload of its alternative b.
    if (isArrayElements(Paths[Cur].Field)) {
      // An array's elements member is omitted: `a[1]`.
    } else if (const FieldDecl *F = Paths[Cur].Field;
               F && !F->getName().empty() &&
               !(F->isImplicit() && F->getParent()->isChoice() &&
                 F->getType()->isUnionType()))
      Suffix = "." + F->getNameAsString() + Suffix;
    else if (Paths[Cur].IsElement)
      Suffix = "[" + std::to_string(Paths[Cur].Offset) + "]" + Suffix;
    // A member or base class of the object under construction is named as
    // it is written in the constructor: 'x', 's.a'.
    if (Paths[Cur].Parent == Paths.Self) {
      if (const CXXRecordDecl *Base = Paths[Cur].Base)
        return Base->getNameAsString() + Suffix;
      return Suffix.empty() ? "<unnamed member>" : Suffix.substr(1);
    }
    Cur = Paths[Cur].Parent;
  }
  const ValueDecl *D = B.Locals[Paths[Cur].Local].Decl;
  return (D ? D->getNameAsString() : std::string("<matched value>")) + Suffix;
}

bool InitChecker::isInitialized(const State &S, unsigned Path,
                                UninitializedUse::Kind &K) {
  bool AnyBoth = false, AnyInit = false, AllInit = true;
  for (unsigned Leaf : Paths.leaves(Path)) {
    if (Paths[Leaf].EmptyRest)
      continue;
    bool MI = S.MaybeInit.test(Leaf), MU = S.MaybeUninit.test(Leaf);
    AnyBoth |= MI && MU;
    AnyInit |= MI && !MU && !Paths[Leaf].IsWhole;
    AllInit &= !MU;
  }
  K = AnyBoth   ? UninitializedUse::PotentiallyUninitialized
      : AnyInit ? UninitializedUse::PartiallyInitialized
                : UninitializedUse::Uninitialized;
  return AllInit;
}

/// The declaration a member or base class path of the object under
/// construction stands for.
static const NamedDecl *declOfMember(const FieldDecl *F,
                                     const CXXRecordDecl *Base) {
  if (F)
    return F;
  return Base;
}

bool InitChecker::addReportedCause(unsigned Path, SourceLocation Cause) {
  for (int Up = Path; Up >= 0; Up = Paths[Up].Parent)
    if (ReportedCauses.count({unsigned(Up), Cause}))
      return false;
  ReportedCauses.insert({Path, Cause});
  return true;
}

void InitChecker::usePath(const State &S, unsigned Path, SourceLocation Loc) {
  if (!Checking)
    return;
  if (int(Path) == Paths.Self) {
    useThis(S, Loc);
    return;
  }
  int Member = Paths.memberOf(Path);
  const Local &L = B.Locals[Paths[Path].Local];
  if (Member < 0 && !L.IsMatched &&
      ((L.K != Local::Var && L.K != Local::Param) || !L.Decl))
    return;

  UninitializedUse::Kind Kind;
  if (isInitialized(S, Path, Kind))
    return;

  UninitializedUse U;
  findMoves(Path, U);
  // One error per place and cause: another use that every path reaches from
  // causes already reported would repeat the same problem.
  bool IsNew = false;
  for (const UninitializedUse::Move &M : U.Moves)
    IsNew |= addReportedCause(Path, M.Loc);
  if (!U.OnlyMoved)
    IsNew |= addReportedCause(Path, SourceLocation());
  // If this use takes the value too ('rel x' of an 'x' that has none), what
  // follows is still the same problem.
  if (const auto &Statements = B.Blocks[CurBlock].Statements;
      CurStmt < Statements.size())
    if (UninitializedUse::Move M;
        originAt(Statements[CurStmt], Path, M) == Origin::Moved)
      addReportedCause(Path, M.Loc);
  if (!IsNew)
    return;
  for (unsigned Sub : Paths.subtree(Path))
    Reported.insert(Sub);

  U.K = Kind;
  U.Loc = Loc;
  U.Decl = Member < 0 ? L.Decl
                      : declOfMember(Paths[Member].Field, Paths[Member].Base);
  U.Name = nameOf(Path);
  // All the elements of an array are the array.
  U.Type = isArrayElements(Paths[Path].Field)
               ? Paths[Paths[Path].Parent].Type
               : Paths[Path].Type;
  Report(U);
}

void InitChecker::useThis(const State &S, SourceLocation Loc) {
  if (!Checking || ReportedThis)
    return;
  UninitializedUse U;
  U.S = UninitializedUse::ThisBeforeInit;
  for (unsigned C : Paths[Paths.Self].Children) {
    UninitializedUse::Kind Kind;
    if (!isInitialized(S, C, Kind))
      U.Members.push_back(
          {declOfMember(Paths[C].Field, Paths[C].Base), Kind});
  }
  if (U.Members.empty())
    return;
  ReportedThis = true;
  U.K = U.Members.front().K;
  U.Loc = Loc;
  U.Name = "this";
  U.Type = Paths[Paths.Self].Type;
  Report(U);
}

void InitChecker::checkConstructorEnd(const State &S, SourceLocation Loc) {
  for (unsigned C : Paths[Paths.Self].Children) {
    UninitializedUse::Kind Kind;
    // A member already reported at a use isn't reported again.
    if (isInitialized(S, C, Kind) ||
        llvm::any_of(Paths.subtree(C),
                     [&](unsigned P) { return Reported.count(P); }))
      continue;
    UninitializedUse U;
    U.S = UninitializedUse::ConstructorEnd;
    U.K = Kind;
    U.Loc = Loc;
    U.Decl = declOfMember(Paths[C].Field, Paths[C].Base);
    U.Members.push_back({U.Decl, Kind});
    U.Name = nameOf(C);
    U.Type = Paths[C].Type;
    findMoves(C, U);
    Report(U);
  }
}

InitChecker::Origin InitChecker::originAt(const Statement &St, unsigned Path,
                                          UninitializedUse::Move &M) {
  bool Owned;
  switch (St.K) {
  case Statement::StorageLive:
  case Statement::StorageDead:
    return St.Target.Local == Paths[Path].Local ? Origin::Fresh : Origin::None;
  case Statement::Drop: {
    // An assignment's drop of the old value is part of the assignment.
    if (isa_and_nonnull<BinaryOperator>(St.Origin))
      return Origin::None;
    unsigned P = Paths.lookup(St.Target, Owned);
    if (!Owned || !overlaps(P, Path))
      return Origin::None;
    // The drops at the end of a scope come with the end of the storage.
    const auto *UO = dyn_cast_or_null<UnaryOperator>(St.Origin);
    if (!UO || UO->getOpcode() != UO_Drp)
      return Origin::Fresh;
    M.Loc = UO->getOperatorLoc();
    M.Dropped = true;
    M.Name = nameOf(P);
    return Origin::Moved;
  }
  case Statement::Assign:
  case Statement::Call:
    break;
  }

  // The statement's write comes after its moves.
  if (St.Dest) {
    unsigned P = Paths.lookup(*St.Dest, Owned);
    if (Owned && covers(P, Path))
      return Origin::Initialized;
  }
  if (St.K == Statement::Assign && St.Value.K == Rvalue::AddressOf &&
      St.Value.Initializes) {
    unsigned P = Paths.lookup(St.Value.P, Owned);
    if (Owned && covers(P, Path))
      return Origin::Initialized;
  }
  ArrayRef<Operand> Operands = St.K == Statement::Assign
                                   ? ArrayRef<Operand>(St.Value.Operands)
                                   : ArrayRef<Operand>(St.Args);
  for (const Operand &O : Operands) {
    if (O.K != Operand::Move)
      continue;
    unsigned P = Paths.lookup(O.P, Owned);
    if (!Owned || !overlaps(P, Path))
      continue;
    M.Loc = O.Origin ? O.Origin->getExprLoc() : St.Loc;
    M.Dropped = false;
    M.Name = nameOf(P);
    return Origin::Moved;
  }
  return Origin::None;
}

void InitChecker::findMoves(unsigned Path, UninitializedUse &U) {
  if (Preds.empty()) {
    Preds.resize(B.Blocks.size());
    for (BlockId I = 0; I < B.Blocks.size(); ++I)
      for (BlockId Succ : B.Blocks[I].Term.Targets)
        Preds[Succ].push_back(I);
  }

  // Each path backwards from the use ends at the first statement that gives
  // the place a value, takes it away, or starts its storage.
  bool Fresh = false;
  llvm::DenseSet<BlockId> Visited;
  llvm::SmallVector<std::pair<BlockId, size_t>, 8> Work{{CurBlock, CurStmt}};
  while (!Work.empty()) {
    auto [Blk, End] = Work.pop_back_val();
    const auto &Statements = B.Blocks[Blk].Statements;
    bool Ended = false;
    for (size_t I = End; I-- > 0 && !Ended;) {
      UninitializedUse::Move M;
      switch (originAt(Statements[I], Path, M)) {
      case Origin::None:
        continue;
      case Origin::Moved:
        if (llvm::none_of(U.Moves, [&](const UninitializedUse::Move &Prev) {
              return Prev.Loc == M.Loc;
            }))
          U.Moves.push_back(M);
        break;
      case Origin::Fresh:
        Fresh = true;
        break;
      case Origin::Initialized:
        break;
      }
      Ended = true;
    }
    if (Ended)
      continue;
    // Locals other than parameters, and the object under construction,
    // start out without a value.
    if (Blk == B.Entry && (B.Locals[Paths[Path].Local].K != Local::Param ||
                           int(Paths.root(Path)) == Paths.Self))
      Fresh = true;
    for (BlockId P : Preds[Blk])
      if (Visited.insert(P).second)
        Work.push_back({P, B.Blocks[P].Statements.size()});
  }
  llvm::sort(U.Moves, [](const UninitializedUse::Move &L,
                         const UninitializedUse::Move &R) {
    return L.Loc.getRawEncoding() < R.Loc.getRawEncoding();
  });
  U.OnlyMoved = !U.Moves.empty() && !Fresh;
}

void InitChecker::use(const State &S, const Place &P, SourceLocation Loc) {
  // In a constructor, 'this' can reach any member, so using it needs them
  // all.
  if (Paths.isThisPointer(P)) {
    useThis(S, Loc);
    return;
  }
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
    // Likewise, a member is written only into an object that was given a
    // value as a whole and hasn't been moved out or dropped as a whole since.
    for (int Up = Paths[Path].Parent; Up >= 0; Up = Paths[Up].Parent)
      if (int Whole = Paths.whole(Up);
          Whole >= 0 && S.MaybeUninit.test(Whole)) {
        usePath(S, Up, Loc);
        break;
      }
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
      if (!RV.Shallow)
        use(S, RV.P, Loc);
      break;
    case Rvalue::AddressOf:
      // A mutable address taken in unsafe code may be used to initialize
      // the object (an out-parameter), so it isn't a read and the object
      // counts as initialized from here on. The address of an element of an
      // owned array (a buffer to be filled) initializes the array. The
      // object under construction as a whole is not filled in that way: its
      // address reaches members that need to be initialized already.
      if (RV.Initializes && !(Paths.Self >= 0 && RV.P.Local == B.This &&
                              RV.P.Projections.size() == 1))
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
        // An assignment operator writes the object as a built-in
        // assignment does: into an element only of an array that was
        // initialized as a whole.
        if (RV.Assigns)
          write(S, RV.P, Loc);
        else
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
    // An assignment's drop of the old value happens only where there is one
    // (CodeGen keeps drop flags); the assignment that follows decides what
    // is initialized.
    if (isa_and_nonnull<BinaryOperator>(St.Origin))
      return;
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
  if (T.K == Terminator::Return && Paths.Self >= 0 && Checking)
    checkConstructorEnd(S, T.Loc);
}

void InitChecker::run() {
  createPaths();
  Paths.addWholes([&](LocalId L) {
    return B.Locals[L].K == Local::Var || B.Locals[L].K == Local::Param ||
           B.Locals[L].IsMatched;
  });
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
  // The object under construction starts without a value, apart from parts
  // that hold no value to give: empty classes, and unions, whose members
  // may be left uninitialized as in Rust's MaybeUninit.
  if (Paths.Self >= 0) {
    kill(Start, Paths.Self);
    for (unsigned P : Paths.subtree(Paths.Self)) {
      const auto *RD = Paths[P].Type.isNull()
                           ? nullptr
                           : Paths[P].Type->getAsCXXRecordDecl();
      if (RD && RD->hasDefinition() &&
          (RD->isUnion() || RD->getDefinition()->isEmpty()))
        gen(Start, P);
    }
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
    CurBlock = I;
    for (CurStmt = 0; CurStmt < B.Blocks[I].Statements.size(); ++CurStmt)
      apply(S, B.Blocks[I].Statements[CurStmt]);
    applyTerminator(S, B.Blocks[I].Term);
  }
}

void clang::safecxx::mir::checkInitialization(
    const Body &B,
    llvm::function_ref<void(const UninitializedUse &)> Report) {
  InitChecker(B, Report).run();
}
