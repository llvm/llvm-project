//===- MIR.h - Safe C++ mid-level IR ----------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The mid-level IR on which Safe C++ runs initialization analysis and borrow
// checking. It follows rustc's MIR: a function is a set of locals and a
// control flow graph of basic blocks; statements read and write places (a
// local followed by field, base class, deref and index projections) through
// operands and rvalues. Every value with a lifetime in its type carries one
// region variable per lifetime position, and every borrow expression issues
// a loan with its own region.
//
// The IR is lowered from Clang's CFG (see buildMIR), which supplies the
// evaluation order of subexpressions, implicit destructor calls and the ends
// of storage duration.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_MIR_H
#define LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_MIR_H

#include "clang/AST/Type.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/SmallVector.h"
#include <memory>
#include <optional>
#include <vector>

namespace llvm {
class raw_ostream;
}

namespace clang {
class ASTContext;
class ArraySubscriptExpr;
class CallExpr;
class CXXRecordDecl;
class CXXStdInitializerListExpr;
class Expr;
class FieldDecl;
class FunctionDecl;
class FunctionProtoType;
class Stmt;
class ValueDecl;

namespace safecxx {
namespace mir {

using LocalId = unsigned;
using BlockId = unsigned;
using RegionId = unsigned;

/// A storage location of the function.
struct Local {
  enum Kind : uint8_t {
    /// The return slot, _0.
    Return,
    /// A function parameter, including the implicit object parameter.
    Param,
    /// A variable declared in the body.
    Var,
    /// A temporary introduced for the value of a subexpression.
    Temp,
    /// A variable that isn't local to the function (static storage, a
    /// captured variable) or a string literal. Always initialized; its
    /// storage doesn't end within the function, but that of a thread_local
    /// variable is taken to end as the function returns: the thread may end
    /// at any time after that, and other threads go on.
    NonLocal,
  };
  Kind K;
  QualType Type;
  /// The declaration a Return, Param, Var or NonLocal local stands for.
  const ValueDecl *Decl = nullptr;
  /// The expression whose value a Temp holds.
  const Expr *Origin = nullptr;
  /// Whether a Temp is the operand of a match, or holds it: the match's patterns
  /// name its parts, so its state is checked as a variable's is.
  bool IsMatched = false;
  /// One region per lifetime position of Type, in the order of
  /// ASTContext::collectLifetimeArgs.
  llvm::SmallVector<RegionId, 1> Regions;
};

struct Projection {
  enum Kind : uint8_t {
    /// Through a borrow, pointer or reference value.
    Deref,
    /// A non-static data member.
    Field,
    /// A base class subobject.
    Base,
    /// An element of an array; the index is the value of a local.
    Index,
    /// An element of an array at an index known at compile time and within
    /// the array's bounds. Like a field, it is part of an owned place.
    ConstantIndex,
    /// The elements of an array or slice but for a number at its start and a
    /// number at its end, as 'x @ ..' names in a pattern: a slice.
    Subslice,
  };
  Kind K;
  const FieldDecl *Member = nullptr;
  const CXXRecordDecl *BaseClass = nullptr;
  LocalId IndexLocal = 0;
  /// The index of a ConstantIndex, or the number of elements a Subslice leaves
  /// out at the start.
  uint64_t Offset = 0;
  /// For an element of a slice that a pattern names: whether Offset counts from
  /// the end, where 1 is the last element, and a length the slice is known to
  /// have at least. For a Subslice, whether End counts from the end.
  bool FromEnd = false;
  uint64_t MinLength = 0;
  /// The index of the element after a Subslice, or if FromEnd is set the number
  /// of elements it leaves out at the end.
  uint64_t End = 0;

  static Projection deref() { return {Deref}; }
  static Projection field(const FieldDecl *FD) {
    Projection P{Field};
    P.Member = FD;
    return P;
  }
  static Projection base(const CXXRecordDecl *RD) {
    Projection P{Base};
    P.BaseClass = RD;
    return P;
  }
  static Projection index(LocalId L) {
    Projection P{Index};
    P.IndexLocal = L;
    return P;
  }
  static Projection constantIndex(uint64_t Offset) {
    Projection P{ConstantIndex};
    P.Offset = Offset;
    return P;
  }
  static Projection sliceElement(uint64_t Offset, bool FromEnd,
                                 uint64_t MinLength) {
    Projection P{ConstantIndex};
    P.Offset = Offset;
    P.FromEnd = FromEnd;
    P.MinLength = MinLength;
    return P;
  }
  static Projection subslice(uint64_t Offset, uint64_t End, bool FromEnd) {
    Projection P{Subslice};
    P.Offset = Offset;
    P.End = End;
    P.FromEnd = FromEnd;
    return P;
  }
};

struct Place {
  LocalId Local = 0;
  llvm::SmallVector<Projection, 2> Projections;

  Place() = default;
  explicit Place(LocalId L) : Local(L) {}
  Place project(Projection P) const {
    Place R = *this;
    R.Projections.push_back(P);
    return R;
  }
  bool isLocal() const { return Projections.empty(); }
};

/// The type of what \p Proj selects in an object of type \p T; null if it isn't
/// known.
QualType getProjectedType(QualType T, const Projection &Proj);

/// Prints \p P as the MIR printer does: _1, (*_2).f, _3[_4], _3[1].
void printPlace(llvm::raw_ostream &OS, const Place &P);

/// The member of `std2::box<T>` that stands for the value the box owns, or
/// null when \p RD isn't a box. As Rust's Box, `*b` and `b->` on a box are
/// places, not calls: the value is an owned part of the box, so borrows of
/// different parts of it are disjoint, dropping the box drops it, and a
/// borrow reached through a borrow it holds doesn't borrow the box. The
/// member `__phantom_data` has type T and models that value.
const FieldDecl *getBoxContents(const CXXRecordDecl *RD);

/// The member of the `std2::initializer_list<T>` that \p E makes from a braced
/// list which stands for the list's borrow of the array that holds its
/// elements, or null when \p E makes a `std::initializer_list`. The list owns
/// the elements, and the array only gives them storage.
const FieldDecl *getListElements(const CXXStdInitializerListExpr *E);

/// The index of \p E when it subscripts an array (not a pointer) of known
/// size with an integer constant expression within the array's bounds: the
/// subscript names a fixed element, a ConstantIndex projection.
std::optional<uint64_t> constantArrayIndex(const ASTContext &Ctx,
                                           const ArraySubscriptExpr *E);

/// Whether \p E is a place that a slice pattern names: a call of
/// __slice_pattern_element or __slice_pattern_rest, whose first argument is the
/// array or slice.
bool isSlicePatternPlace(const CallExpr *E);

struct Operand {
  enum Kind : uint8_t {
    /// Reads the place, which stays initialized.
    Copy,
    /// Reads the place and leaves it uninitialized.
    Move,
    /// A value known without reading memory (a literal, an enumerator, the
    /// address of a function).
    Constant,
  };
  Kind K = Constant;
  Place P;
  /// For constants, the expression to print.
  const Expr *Value = nullptr;
  /// For a move written in the source ('rel x'), that expression; diagnostics
  /// about a later use of the place point at it.
  const Expr *Origin = nullptr;

  static Operand copy(Place P) { return {Copy, std::move(P), nullptr}; }
  static Operand move(Place P) { return {Move, std::move(P), nullptr}; }
  static Operand constant(const Expr *E) { return {Constant, Place(), E}; }
};

struct Rvalue {
  enum Kind : uint8_t {
    Use,
    /// `^place`: issues a mutable loan.
    Borrow,
    /// `^const place`: issues a shared loan.
    SharedBorrow,
    /// The address of a place, for pointers and legacy references. Mutable
    /// unless the pointee is const.
    AddressOf,
    Unary,
    Binary,
    Cast,
    /// A class, array or initializer-list value built from its elements.
    Aggregate,
    /// An expression the lowering doesn't model yet; it reads its operands.
    Opaque,
  };
  Kind K = Use;
  llvm::SmallVector<Operand, 2> Operands;
  /// The borrowed or addressed place.
  Place P;
  /// For borrows, the region of the loan.
  RegionId LoanRegion = 0;
  /// For Borrow, whether it is a two-phase borrow: the mutable `self^`
  /// object argument of a call. Until the borrow is first used (the call)
  /// it is only reserved and acts as a shared borrow, so the other
  /// arguments can read the object, as in `mut v.set(v.get())`.
  bool TwoPhase = false;
  /// For SharedBorrow, whether it only keeps the place as it is, as a fake
  /// borrow of rustc does: it reads nothing, and the loan conflicts with what
  /// replaces, moves, drops or mutably borrows the place or a place that holds
  /// it, but not with an access of what the place leads to.
  bool Shallow = false;
  /// For AddressOf, whether the address allows writes.
  bool Mutable = false;
  /// For a mutable AddressOf, whether the object counts as initialized once
  /// its address is taken: the address may be an out-parameter. It does in
  /// unsafe code, which can write through the address; in safe code the
  /// address can't be written through, so taking it reads the object.
  bool Initializes = false;
  /// For AddressOf, whether it is the object of a copy or move assignment
  /// operator, which replaces the object's value.
  bool Assigns = false;
  /// For AddressOf with Assigns, whether the assignment operator is trivial
  /// and the object has no destructor: the call overwrites the object
  /// without reading its old value, so taking the address isn't a use of it.
  bool Overwrites = false;
  /// For a shared AddressOf, whether it only inspects the place, as rustc's
  /// fake read of a match scrutinee: the place must be initialized, and the
  /// inspection is a use of it, but it conflicts with no loan. The match's
  /// pattern tests and bindings access the parts they use.
  bool Inspects = false;
  /// For Unary and Binary, the operator (UnaryOperatorKind or
  /// BinaryOperatorKind); for Cast, the CastKind.
  unsigned Opcode = 0;
  /// The expression this was lowered from.
  const Expr *Origin = nullptr;
};

struct Statement {
  enum Kind : uint8_t {
    /// Dest = Value.
    Assign,
    /// Dest = Callee(Args). Dest is absent for a discarded or void result.
    Call,
    StorageLive,
    StorageDead,
    /// Runs the destructor of the place.
    Drop,
  };
  Kind K;
  std::optional<Place> Dest;
  Rvalue Value;
  /// For calls: the function called directly, or null for an indirect call
  /// through CalleeOperand.
  const FunctionDecl *Callee = nullptr;
  std::optional<Operand> CalleeOperand;
  llvm::SmallVector<Operand, 4> Args;
  /// For calls, the type of the function called (its lifetime parameters
  /// constrain the regions of the arguments and the result).
  const FunctionProtoType *CalleeType = nullptr;
  /// For StorageLive, StorageDead and Drop.
  Place Target;
  SourceLocation Loc;
  const Stmt *Origin = nullptr;
  /// For a Call of a trivial assignment operator on a whole local without
  /// a destructor: that local, which the call gives a new value without
  /// reading the old one.
  std::optional<LocalId> Overwritten;
  /// For an Assign: it initializes a variable with static or thread storage
  /// duration. That happens once however often control passes it, so it
  /// doesn't overwrite a value that a borrow refers to.
  bool InitializesNonLocal = false;

  /// Whether this destroys the old value of an object that an assignment gives
  /// a new one.
  bool isAssignmentDrop() const;
  /// The 'drp' that this carries out, or null.
  const UnaryOperator *getDrpExpr() const;
};

struct Terminator {
  enum Kind : uint8_t {
    Goto,
    /// Branches on Condition (when known) to one of Targets.
    Switch,
    Return,
    Unreachable,
  };
  Kind K = Unreachable;
  std::optional<Operand> Condition;
  llvm::SmallVector<BlockId, 2> Targets;
  SourceLocation Loc;
};

struct BasicBlock {
  std::vector<Statement> Statements;
  Terminator Term;
  /// Whether the block is reachable from the entry block.
  bool Reachable = true;
  /// Whether the block is where a coroutine is destroyed at a suspension. It
  /// destroys what is in scope there.
  bool DestroysCoroutine = false;
};

/// The MIR of one function definition.
class Body {
public:
  const FunctionDecl *Function = nullptr;
  std::vector<Local> Locals;
  std::vector<BasicBlock> Blocks;
  BlockId Entry = 0;
  unsigned NumRegions = 0;
  /// The 'this' parameter of an implicit-object member function.
  std::optional<LocalId> This;
  /// Whether control can return to the caller, by a return statement or by
  /// reaching the end of the function.
  bool CanReturn = false;
  /// Whether control can reach the end of the function without passing a
  /// return statement.
  bool FallsOffEnd = false;
  /// If the only way to fall off the end is a value that is none of the
  /// enumerators, the first switch without a default that such a value would
  /// pass through.
  const SwitchStmt *FallsOffAtSwitch = nullptr;
  /// Whether the function is a coroutine. The body covers it from the call
  /// until its frame is destroyed, so its parameters live past the return of
  /// the call, for as long as the object it returned may be used.
  bool IsCoroutine = false;

  RegionId newRegion() { return NumRegions++; }

  /// Prints the body in a textual form for tests and debugging.
  void print(llvm::raw_ostream &OS, const ASTContext &Ctx) const;
  void dump(const ASTContext &Ctx) const;
};

/// Whether the lowering to MIR follows what \p S does, so that the
/// initialization analysis and the borrow checker see it. A statement or
/// declaration kind it has no case for, an expression it can only treat as
/// a value read from its operands when that expression names a place or
/// takes its value from a statement, and the coroutine constructs are not
/// followed: what they do with borrows goes unchecked, so a safe context
/// must not hold them. New kinds of statement are not followed until they
/// are added here.
bool isModelled(const ASTContext &Ctx, const Stmt *S);

/// Whether \p L stands for a thread_local variable, or for a temporary that
/// lives as long as one.
bool isThreadLocal(const Local &L);

/// Lowers the definition of \p FD, whose body is \p FnBody (\p FD must not
/// be in a dependent context), to MIR. The body is passed separately because
/// Sema checks a definition before attaching its body. Returns null if Clang
/// can't build a CFG for it.
std::unique_ptr<Body> buildMIR(ASTContext &Ctx, const FunctionDecl *FD,
                               Stmt *FnBody);

} // namespace mir
} // namespace safecxx
} // namespace clang

#endif // LLVM_CLANG_ANALYSIS_ANALYSES_SAFECXX_MIR_H
