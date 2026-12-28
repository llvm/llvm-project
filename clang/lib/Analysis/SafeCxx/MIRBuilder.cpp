//===- MIRBuilder.cpp - Lowering from Clang's CFG to Safe C++ MIR ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The CFG lists every subexpression as its own element, children before
// parents, so each expression is lowered once when its element is reached
// and its result (a place or an operand) is remembered for its parent.
// Blocks are lowered in reverse post-order, so a value is lowered before
// the blocks that use it.
//
// A prvalue that initializes an object (a variable, the return slot, a
// materialized temporary, a member in a constructor's initializer list) is
// written directly into that object, as C++'s guaranteed copy elision does.
// A pre-pass over the body records these targets before lowering starts.
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ExprConcepts.h"
#include "clang/AST/SafeCxxLifetime.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Analysis/CFG.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/PointerUnion.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/SaveAndRestore.h"
#include <deque>
#include <map>

using namespace clang;
using namespace clang::safecxx::mir;

static const UnaryOperator *boxOperatorObject(const Expr *E);

static bool isBaseCast(const CastExpr *Cast) {
  return Cast->getCastKind() == CK_DerivedToBase ||
         Cast->getCastKind() == CK_UncheckedDerivedToBase;
}

namespace {

/// The result of lowering an expression.
struct Value {
  enum Kind : uint8_t {
    /// No value: a bound member function, a discarded expression.
    None,
    /// A glvalue.
    PlaceValue,
    /// A prvalue.
    OperandValue,
    /// A prvalue already stored into the expression's initialization
    /// target.
    Written,
  };
  Kind K = None;
  Place P;
  Operand O;

  static Value place(Place P) {
    Value V;
    V.K = PlaceValue;
    V.P = std::move(P);
    return V;
  }
  static Value operand(Operand O) {
    Value V;
    V.K = OperandValue;
    V.O = std::move(O);
    return V;
  }
  static Value written() {
    Value V;
    V.K = Written;
    return V;
  }
};

/// The object a prvalue initializes.
struct Target {
  enum Kind : uint8_t { Var, Return, Temporary, Member } K;
  const VarDecl *Variable = nullptr;
  const MaterializeTemporaryExpr *MTE = nullptr;
  const CXXCtorInitializer *Init = nullptr;
};

class Builder {
public:
  Builder(ASTContext &Ctx, const FunctionDecl *FD, Body &B)
      : Ctx(Ctx), FD(FD), B(B) {}

  bool build(Stmt *BodyStmt);

private:
  ASTContext &Ctx;
  const FunctionDecl *FD;
  Body &B;

  /// The block statements are appended to.
  BasicBlock *Cur = nullptr;
  LocalId ThisLocal = 0;
  bool HasThis = false;

  llvm::DenseMap<const ValueDecl *, LocalId> DeclLocals;
  llvm::DenseMap<const Expr *, Value> Values;
  llvm::DenseMap<const Expr *, Target> Targets;
  llvm::DenseMap<const MaterializeTemporaryExpr *, LocalId> TemporaryLocals;
  llvm::DenseMap<const VarDecl *, llvm::SmallVector<LocalId, 1>>
      ExtendedTemporaries;
  llvm::DenseMap<const CXXBindTemporaryExpr *, Place> BoundTemporaries;
  /// The arms of conditional operators, and the operator they belong to.
  llvm::DenseMap<const Expr *, const AbstractConditionalOperator *> Arms;
  /// The operands of conditional operators that a constant condition never
  /// chooses, as in the 'true ? true : bool(expr)' of glibc's assert. They are
  /// lowered in the unreachable blocks that the CFG has for them.
  llvm::DenseSet<const Expr *> DeadArms;
  /// Loads of a borrow that is immediately dereferenced (`*a`, `a->f`).
  /// The dereference projects the borrow's own place, as in rustc's MIR,
  /// so that accesses through it are accesses through that place.
  llvm::DenseSet<const Expr *> DerefLoads;
  /// Loads of a mutable borrow that are converted straight to a shared
  /// borrow (`const int^ s = m;`): they reborrow `*m` shared.
  llvm::DenseSet<const Expr *> SharedReborrowLoads;
  /// Mutable borrows that are the `self^` object argument of a call: they
  /// lower to two-phase borrows.
  llvm::DenseSet<const Expr *> TwoPhaseBorrows;
  /// Whether the function is safe, and the statements of a safe function
  /// that are inside an unsafe block.
  bool SafeFunction = false;
  unsigned UnsafeDepth = 0;
  llvm::DenseSet<const Stmt *> UnsafeStmts;
  /// The outermost expression prepare is in, and for each such expression
  /// the temporaries in the operands of the matches in it. CodeGen destroys
  /// them at the end of the full-expression (CodeGenFunction::
  /// EmitSafeCxxMatch), which the CFG doesn't show: the operand variable is
  /// a reference whose scope it doesn't end.
  const Stmt *FullExpr = nullptr;
  llvm::DenseMap<const Stmt *,
                 llvm::SmallVector<const MaterializeTemporaryExpr *, 1>>
      MatchTemporaries;
  /// Temporaries whose storage has ended, and the locals of those this
  /// builder dropped, so that the CFG's own cleanups don't repeat them.
  llvm::DenseSet<const MaterializeTemporaryExpr *> EndedTemporaries;
  llvm::DenseSet<LocalId> DroppedTemporaries;
  /// The arrays that hold the elements of std2::initializer_list objects. The
  /// list destroys the elements, so the end of the array doesn't.
  llvm::DenseSet<LocalId> ListArrays;
  llvm::DenseMap<const AbstractConditionalOperator *, LocalId>
      ConditionalResults;
  /// The operand variables of match expressions. Such a variable names the
  /// place its initializer refers to, rather than a reference of its own,
  /// so that borrows through a match's bindings are loans on the matched
  /// object, as in rustc, where a match operates on a place.
  llvm::DenseSet<const ValueDecl *> MatchOperandVars;
  /// The expressions of match arms' pattern tests, with the location of the
  /// match's operand. As rustc does, an access a test makes is reported at
  /// the operand, once per match.
  llvm::DenseMap<const Stmt *, SourceLocation> MatchTestLocs;
  llvm::DenseMap<const ValueDecl *, Place> MatchOperandPlaces;
  /// The arm expressions of match expressions that have a value, and the
  /// match they belong to.
  llvm::DenseMap<const Expr *, const SafeCxxMatchExpr *> MatchArms;
  llvm::DenseMap<const SafeCxxMatchExpr *, LocalId> MatchResults;
  /// The conditional operators that choose an or-pattern binding's branch.
  /// Their result is a borrow of the chosen payload, not a reference, as a
  /// by-reference binding is in rustc: a borrow of the binding reborrows it,
  /// so the payload stays borrowed while that borrow is in use, whichever
  /// branch matched.
  llvm::DenseSet<const AbstractConditionalOperator *> OrBindings;
  /// The place expressions that are statements of their own (`x;`, `*p;`,
  /// `p[0];`, the increment of a for loop), whose value is discarded. Each
  /// is read, as rustc reads the place of an expression statement, so
  /// `p[0];` uses `p`. `(void)x` is not read: like Rust's `let _ = x;`, it is the
  /// idiom for naming a value without using it.
  llvm::DenseSet<const Expr *> StatementExprs;
  /// The glvalue conditional operators, and whether their result is used to
  /// change the object it names. The result is a borrow of the chosen
  /// operand, not an address: the operand stays loaned while the result is
  /// in use, so `^(c ? x : y)` keeps both x and y borrowed.
  llvm::DenseMap<const AbstractConditionalOperator *, bool>
      GlvalueConditionals;
  /// The promise of the coroutine being lowered, and the expression that
  /// makes the object its caller receives.
  const VarDecl *Promise = nullptr;
  const Expr *CoroutineResult = nullptr;
  /// The end of the coroutine's body as written.
  SourceLocation CoroutineEnd;
  /// The location at which \p VD ends, where the CFG gives \p Trigger as what
  /// ends its scope.
  SourceLocation scopeEndLoc(const Stmt *Trigger, const VarDecl *VD) const;
  /// Emits a use of the promise if \p VD is it.
  void usePromise(const VarDecl *VD, SourceLocation Loc);
  /// The glvalue conditional operators whose result is only read, as a
  /// value of a type that can carry lifetimes, and whether a mutable borrow
  /// read this way is converted straight to a shared one. The read is made
  /// in each arm, of the operand that arm names, and the result holds the
  /// value read: a loan of the operand would tie the value's lifetimes to
  /// the operand's storage.
  llvm::DenseMap<const AbstractConditionalOperator *, bool> ReadConditionals;
  /// Records \p E, if it is a glvalue conditional operator, and the
  /// conditional operators among its arms, as read by a load.
  void markReadConditional(const Expr *E, bool Shared);
  /// Records \p E, if it is a glvalue conditional operator, and the
  /// conditional operators among its arms.
  void markGlvalueConditional(const Expr *E, bool Mutable);
  /// The matches, by their operand variables.
  llvm::DenseMap<const VarDecl *, const SafeCxxMatchExpr *> Matches;
  /// The loans that keep a place reachable by the path it was found by, held
  /// in temporaries: those of each binding by name, which stands for a part of
  /// the match's operand, and those of the object of each call whose arguments
  /// may change what the object is.
  llvm::DenseMap<const BindingDecl *, llvm::SmallVector<LocalId, 1>>
      BindingPins;
  llvm::DenseMap<const CallExpr *, llvm::SmallVector<LocalId, 1>> ObjectPins;
  /// The object expressions of such calls.
  llvm::DenseMap<const Expr *, const CallExpr *> PinnedObjects;
  /// Whether the expression being lowered is a default member initializer that
  /// an aggregate initialization uses. Its 'this' is the aggregate.
  bool InAggregateDefaultInit = false;
  /// A full-expression, or the guard or body of a match arm, and the
  /// temporaries that end with it. A jump in a statement expression inside it
  /// ends them too, which the CFG doesn't show.
  struct TemporaryScope {
    const Expr *E;
    /// The number of statements around it that a break, and that a continue,
    /// can leave.
    unsigned Breakable, Loops;
    llvm::SmallVector<const MaterializeTemporaryExpr *, 2> Temporaries;
  };
  std::deque<TemporaryScope> TemporaryScopes;
  /// Those the statement being prepared is in, outermost first.
  llvm::SmallVector<TemporaryScope *, 4> ScopeStack;
  bool InExpr = false;
  unsigned Breakable = 0, Loops = 0;
  /// For each jump, the scopes it leaves.
  llvm::DenseMap<const Stmt *, llvm::SmallVector<TemporaryScope *, 1>>
      LeftScopes;
  /// Locals whose StorageLive has been emitted.
  llvm::DenseSet<LocalId> Started;

  // Locals.
  LocalId newLocal(Local::Kind K, QualType T, const ValueDecl *D,
                   const Expr *Origin);
  LocalId newTemp(QualType T, const Expr *Origin) {
    return newLocal(Local::Temp, T, nullptr, Origin);
  }
  /// The type of a temporary that holds the address of glvalue \p E.
  QualType referenceTo(const Expr *E);
  LocalId localFor(const VarDecl *VD);
  LocalId temporaryFor(const MaterializeTemporaryExpr *MTE);
  LocalId conditionalResult(const AbstractConditionalOperator *CO);
  LocalId matchResult(const SafeCxxMatchExpr *M);
  Place targetPlace(const Target &T);
  void start(LocalId L, SourceLocation Loc);

  // Pre-pass.
  void prepare(const Stmt *S);
  void prepareVar(const VarDecl *VD);
  void recordJump(const Stmt *S);
  void findTwoPhaseBorrow(const CallExpr *CE);
  void setTarget(const Expr *E, Target T);

  // Statements.
  void emit(Statement S) {
    if (auto It = MatchTestLocs.find(S.Origin); It != MatchTestLocs.end())
      S.Loc = It->second;
    Cur->Statements.push_back(std::move(S));
  }
  void emitAssign(Place Dest, Rvalue RV, SourceLocation Loc, const Stmt *S);
  void emitPlaceStatement(Statement::Kind K, Place P, SourceLocation Loc,
                          const Stmt *S);

  // Expressions.
  Value lower(const Expr *E);
  Value lowerImpl(const Expr *E);
  Value lowerCast(const CastExpr *CE);
  Value lowerUnary(const UnaryOperator *UO);
  Value lowerBinary(const BinaryOperator *BO);
  Value lowerCall(const CallExpr *CE);
  Value lowerConstruct(const CXXConstructExpr *CE);
  Value lowerOpaque(const Expr *E);
  /// Stores \p RV into the target of \p E, or into a new temporary.
  Value finishPrvalue(const Expr *E, Rvalue RV);
  /// The place of a call's result, or none for void.
  std::optional<Place> callDest(const Expr *E, bool &IsGlvalue);
  Operand toOperand(const Value &V, const Expr *E);
  Place toPlace(const Value &V, const Expr *E);
  Place derefOf(const Operand &O, const Expr *E);
  /// The place that the pointer or borrow \p Ptr refers to, for the expression
  /// \p E that dereferences it.
  Place pointeeOf(const Expr *Ptr, const Expr *E);
  /// \p P converted to the base class that \p Cast converts to.
  static Place toBase(Place P, const CastExpr *Cast);
  /// Loans the borrows that the path of \p P goes through and the tags of the
  /// choices whose payloads it is in, and adds the loans to \p Pins.
  void pinPath(const Place &P, const Expr *E,
               llvm::SmallVectorImpl<LocalId> &Pins,
               std::map<std::string, LocalId> *Known = nullptr);
  /// Emits a use of each of \p Pins.
  void usePins(llvm::ArrayRef<LocalId> Pins, const Expr *E);
  /// The part of a match's operand that the binding expression \p E names, or
  /// none if it can't be told before the arm is lowered.
  std::optional<Place> bindingPlace(const Expr *E);
  /// Ends the temporaries of the scopes that the jump \p S leaves.
  void leaveScopes(const Stmt *S);
  /// When \p E is `*b` or the base of `b->m` on a std2::box `b`, the place
  /// of the value the box owns (getBoxContents).
  std::optional<Place> boxContents(const Expr *E);
  /// The argument for a parameter of type \p ParamTy (null for a variadic
  /// argument).
  Operand argument(const Expr *Arg, QualType ParamTy);
  Operand addressOf(const Place &P, QualType PointeeTy, const Expr *E,
                    bool Assigns = false, bool Overwrites = false);
  void deliverArm(const Expr *E, const Value &V);
  void deliverMatchArm(const Expr *E, const Value &V);

  // CFG elements.
  void lowerElement(const CFGElement &Elt);
  void lowerDecl(const DeclStmt *DS);
  void lowerMatchOperand(const VarDecl *VD, const DeclStmt *DS);
  void lowerReturn(const ReturnStmt *RS);
  void lowerAsm(const GCCAsmStmt *AS);
  void lowerInitializer(const CXXCtorInitializer *I);
  /// Stores the value of an initializer into \p Dest unless it was written
  /// there already.
  void initialize(Place Dest, const Expr *Init, bool IsReference,
                  SourceLocation Loc, const Stmt *S);
};

} // namespace

//===----------------------------------------------------------------------===//
// Locals
//===----------------------------------------------------------------------===//

LocalId Builder::newLocal(Local::Kind K, QualType T, const ValueDecl *D,
                          const Expr *Origin) {
  Local L;
  L.K = K;
  L.Type = T;
  L.Decl = D;
  L.Origin = Origin;
  if (!T.isNull() && !T->isDependentType()) {
    llvm::SmallVector<LifetimeArg, 4> Args;
    Ctx.collectLifetimeArgs(T, Args);
    for (size_t I = 0; I < Args.size(); ++I)
      L.Regions.push_back(B.newRegion());
  }
  B.Locals.push_back(std::move(L));
  return B.Locals.size() - 1;
}

QualType Builder::referenceTo(const Expr *E) {
  QualType T = E->getType();
  if (T->isPlaceholderType())
    return T;
  return E->isLValue() ? Ctx.getLValueReferenceType(T)
                       : Ctx.getRValueReferenceType(T);
}

LocalId Builder::localFor(const VarDecl *VD) {
  auto It = DeclLocals.find(VD);
  if (It != DeclLocals.end())
    return It->second;
  // An init-capture belongs to the call operator but is a member of the
  // closure object, initialized before the body runs.
  bool IsLocal = VD->hasLocalStorage() && !VD->isInitCapture() &&
                 VD->getParentFunctionOrMethod() == FD;
  LocalId L = newLocal(IsLocal ? Local::Var : Local::NonLocal, VD->getType(),
                       VD, nullptr);
  DeclLocals[VD] = L;
  return L;
}

LocalId Builder::temporaryFor(const MaterializeTemporaryExpr *MTE) {
  auto It = TemporaryLocals.find(MTE);
  if (It != TemporaryLocals.end())
    return It->second;
  LocalId L = newTemp(MTE->getType(), MTE);
  TemporaryLocals[MTE] = L;
  if (const auto *VD =
          dyn_cast_or_null<VarDecl>(MTE->getExtendingDecl());
      VD && MTE->getStorageDuration() == SD_Automatic)
    ExtendedTemporaries[VD].push_back(L);
  return L;
}

LocalId Builder::conditionalResult(const AbstractConditionalOperator *CO) {
  auto It = ConditionalResults.find(CO);
  if (It != ConditionalResults.end())
    return It->second;
  QualType T = OrBindings.count(CO) || GlvalueConditionals.count(CO)
                   ? Ctx.getBorrowType(CO->getType())
               : ReadConditionals.count(CO) ? CO->getType().getUnqualifiedType()
               : CO->isGLValue() ? referenceTo(CO)
                                 : CO->getType();
  LocalId L = newTemp(T, CO);
  ConditionalResults[CO] = L;
  return L;
}

LocalId Builder::matchResult(const SafeCxxMatchExpr *M) {
  auto It = MatchResults.find(M);
  if (It != MatchResults.end())
    return It->second;
  LocalId L = newTemp(M->isGLValue() ? referenceTo(M) : M->getType(), M);
  MatchResults[M] = L;
  return L;
}

Place Builder::targetPlace(const Target &T) {
  switch (T.K) {
  case Target::Var:
    return Place(localFor(T.Variable));
  case Target::Return:
    return Place(0);
  case Target::Temporary:
    return Place(temporaryFor(T.MTE));
  case Target::Member: {
    assert(HasThis && "member initializer outside a constructor");
    Place P = Place(ThisLocal).project(Projection::deref());
    // A member of an anonymous struct or union.
    if (const IndirectFieldDecl *IFD = T.Init->getIndirectMember()) {
      for (const NamedDecl *D : IFD->chain())
        P = P.project(Projection::field(cast<FieldDecl>(D)));
      return P;
    }
    if (const FieldDecl *F = T.Init->getMember())
      return P.project(Projection::field(F));
    if (const Type *BT = T.Init->getBaseClass())
      return P.project(Projection::base(BT->getAsCXXRecordDecl()));
    return P;
  }
  }
  llvm_unreachable("unknown target kind");
}

void Builder::start(LocalId L, SourceLocation Loc) {
  if (B.Locals[L].K != Local::Var && B.Locals[L].K != Local::Temp)
    return;
  if (!Started.insert(L).second)
    return;
  emitPlaceStatement(Statement::StorageLive, Place(L), Loc, nullptr);
}

//===----------------------------------------------------------------------===//
// Pre-pass
//===----------------------------------------------------------------------===//

/// The operand of an expression that passes its prvalue operand through
/// unchanged, or null.
/// The expression whose value the statement expression \p E has, its last
/// statement; null if \p E isn't a statement expression with a value.
static const Expr *stmtExprValue(const Expr *E) {
  const auto *SE = dyn_cast<StmtExpr>(E);
  if (!SE || SE->getType()->isVoidType() || SE->getSubStmt()->body_empty())
    return nullptr;
  return dyn_cast<Expr>(SE->getSubStmt()->body_back());
}

/// \p E without the parentheses and the markers for the end of temporaries
/// around it.
static const Expr *ignoreParensAndCleanups(const Expr *E) {
  while (true) {
    E = E->IgnoreParens();
    const auto *EWC = dyn_cast<ExprWithCleanups>(E);
    if (!EWC)
      return E;
    E = EWC->getSubExpr();
  }
}

static const Expr *passThrough(const Expr *E) {
  if (const auto *PE = dyn_cast<ParenExpr>(E))
    return PE->getSubExpr();
  // The CFG has lowered what comes before the result: the awaiter and the
  // calls that suspend the coroutine.
  if (const auto *CSE = dyn_cast<CoroutineSuspendExpr>(E))
    return CSE->getResumeExpr();
  if (const auto *EWC = dyn_cast<ExprWithCleanups>(E))
    return EWC->getSubExpr();
  if (const auto *CE = dyn_cast<ConstantExpr>(E))
    return CE->hasAPValueResult() ? nullptr : CE->getSubExpr();
  if (const auto *BTE = dyn_cast<CXXBindTemporaryExpr>(E))
    return BTE->getSubExpr();
  if (const auto *NTTP = dyn_cast<SubstNonTypeTemplateParmExpr>(E))
    return NTTP->getReplacement();
  // An element of a pack chosen by index is that element.
  if (const auto *PIE = dyn_cast<PackIndexingExpr>(E))
    return PIE->isFullySubstituted() ? PIE->getSelectedExpr() : nullptr;
  if (const auto *Cast = dyn_cast<CastExpr>(E)) {
    if (!Cast->isPRValue() || !Cast->getSubExpr()->isPRValue())
      return nullptr;
    switch (Cast->getCastKind()) {
    case CK_NoOp:
    case CK_ConstructorConversion:
    case CK_UserDefinedConversion:
      return Cast->getSubExpr();
    default:
      return nullptr;
    }
  }
  return nullptr;
}

void Builder::setTarget(const Expr *E, Target T) {
  while (E) {
    Targets[E] = T;
    E = passThrough(E);
  }
}

/// A mutable borrow made for the `self^` object argument of a call is
/// two-phase, so the other arguments can still read the object. Only the
/// borrow that forms the argument qualifies: `^v` for an object, or the
/// reborrow of a borrow (`p.f(...)` with `p` a `T^`).
void Builder::findTwoPhaseBorrow(const CallExpr *CE) {
  const auto *Method = dyn_cast_or_null<CXXMethodDecl>(CE->getDirectCallee());
  if (!Method || !Method->isExplicitObjectMemberFunction() ||
      CE->getNumArgs() == 0)
    return;
  const Expr *Obj = CE->getArg(0);
  if (!Obj->getType()->isBorrowType() ||
      Obj->getType()->getPointeeType().isConstQualified())
    return;
  Obj = Obj->IgnoreParens();
  while (const auto *ICE = dyn_cast<ImplicitCastExpr>(Obj)) {
    if (ICE->getCastKind() == CK_LValueToRValue) {
      TwoPhaseBorrows.insert(ICE);
      return;
    }
    if (ICE->getCastKind() != CK_NoOp)
      return;
    Obj = ICE->getSubExpr()->IgnoreParens();
  }
  if (const auto *UO = dyn_cast<UnaryOperator>(Obj);
      UO && UO->getOpcode() == UO_Borrow)
    TwoPhaseBorrows.insert(UO);
}

void Builder::markGlvalueConditional(const Expr *E, bool Mutable) {
  llvm::SmallVector<const Expr *, 4> Work{E};
  while (!Work.empty()) {
    const auto *CO = dyn_cast_or_null<AbstractConditionalOperator>(
        Work.pop_back_val()->IgnoreParens());
    // A bit-field or an operand that isn't an object has no place to loan.
    if (!CO || !CO->isGLValue() || CO->getObjectKind() != OK_Ordinary ||
        CO->getType()->isFunctionType() || OrBindings.count(CO) ||
        ReadConditionals.count(CO))
      continue;
    if (!GlvalueConditionals.try_emplace(CO, Mutable).second)
      continue;
    Work.push_back(CO->getTrueExpr());
    Work.push_back(CO->getFalseExpr());
  }
}

void Builder::markReadConditional(const Expr *E, bool Shared) {
  llvm::SmallVector<const Expr *, 4> Work{E};
  while (!Work.empty()) {
    const auto *CO = dyn_cast_or_null<AbstractConditionalOperator>(
        Work.pop_back_val()->IgnoreParens());
    if (!CO || !CO->isGLValue() || OrBindings.count(CO) ||
        GlvalueConditionals.count(CO))
      continue;
    if (!ReadConditionals.try_emplace(CO, Shared).second)
      continue;
    Work.push_back(CO->getTrueExpr());
    Work.push_back(CO->getFalseExpr());
  }
}

void Builder::prepareVar(const VarDecl *VD) {
  if (!VD->getInit())
    return;
  const Expr *Init = VD->getInit();
  // lowerDecl assigns the initializer of any other variable, and marks the
  // assignment.
  if (VD->hasLocalStorage() && !VD->getType()->isReferenceType() &&
      Init->isPRValue())
    setTarget(Init, {Target::Var, VD});
  prepare(Init);
}

/// Whether \p E is what Rust calls a place expression: a variable, a
/// member, an element or a dereference. An assignment or increment, whose
/// result in C++ is the place it wrote, is not one (in Rust its value is
/// `()`), nor is a call that returns a reference.
static bool isPlaceExpr(const Expr *E) {
  E = E->IgnoreParens();
  if (isa<DeclRefExpr, MemberExpr, ArraySubscriptExpr>(E))
    return true;
  if (const auto *CE = dyn_cast<CallExpr>(E); CE && isSlicePatternPlace(CE))
    return true;
  const auto *UO = dyn_cast<UnaryOperator>(E);
  return UO && UO->getOpcode() == UO_Deref;
}

/// Adds \p S to \p Out if it is a place expression, as it is in a
/// statement's place: with its cleanups and parentheses, and without them,
/// since the CFG may hand the builder either.
static void addStatementExpr(const Stmt *S,
                             llvm::DenseSet<const Expr *> &Out) {
  const auto *E = dyn_cast_or_null<Expr>(S);
  if (!E)
    return;
  const Expr *Inner = E;
  if (const auto *EWC = dyn_cast<ExprWithCleanups>(E))
    Inner = EWC->getSubExpr();
  if (!isPlaceExpr(Inner))
    return;
  Out.insert(E);
  Out.insert(E->IgnoreParens());
  if (const auto *EWC = dyn_cast<ExprWithCleanups>(E)) {
    Out.insert(EWC->getSubExpr());
    Out.insert(EWC->getSubExpr()->IgnoreParens());
  }
}

/// The expressions in statement position among the children of \p S.
static void collectStatementExprs(const Stmt *S,
                                  llvm::DenseSet<const Expr *> &Out) {
  if (const auto *CS = dyn_cast<CompoundStmt>(S)) {
    for (const Stmt *Child : CS->body())
      addStatementExpr(Child, Out);
  } else if (const auto *If = dyn_cast<IfStmt>(S)) {
    addStatementExpr(If->getThen(), Out);
    addStatementExpr(If->getElse(), Out);
  } else if (const auto *For = dyn_cast<ForStmt>(S)) {
    addStatementExpr(For->getInc(), Out);
    addStatementExpr(For->getBody(), Out);
  } else if (const auto *While = dyn_cast<WhileStmt>(S)) {
    addStatementExpr(While->getBody(), Out);
  } else if (const auto *Do = dyn_cast<DoStmt>(S)) {
    addStatementExpr(Do->getBody(), Out);
  } else if (const auto *Range = dyn_cast<CXXForRangeStmt>(S)) {
    addStatementExpr(Range->getBody(), Out);
  } else if (const auto *Switch = dyn_cast<SwitchStmt>(S)) {
    addStatementExpr(Switch->getBody(), Out);
  } else if (const auto *Case = dyn_cast<SwitchCase>(S)) {
    addStatementExpr(Case->getSubStmt(), Out);
  } else if (const auto *Label = dyn_cast<LabelStmt>(S)) {
    addStatementExpr(Label->getSubStmt(), Out);
  } else if (const auto *Attributed = dyn_cast<AttributedStmt>(S)) {
    addStatementExpr(Attributed->getSubStmt(), Out);
  }
}

/// Whether \p S contains \p Target.
static bool containsStmt(const Stmt *S, const Stmt *Target) {
  if (!S || S == Target)
    return S == Target;
  return llvm::any_of(S->children(), [&](const Stmt *Child) {
    return containsStmt(Child, Target);
  });
}

/// Records which scopes the jump \p S leaves.
void Builder::recordJump(const Stmt *S) {
  llvm::SmallVector<TemporaryScope *, 1> Left;
  for (TemporaryScope *Scope : ScopeStack) {
    bool Leaves = true;
    if (isa<BreakStmt>(S))
      Leaves = Scope->Breakable == Breakable;
    else if (isa<ContinueStmt>(S))
      Leaves = Scope->Loops == Loops;
    else if (const auto *Goto = dyn_cast<GotoStmt>(S))
      Leaves = !containsStmt(Scope->E, Goto->getLabel()->getStmt());
    if (Leaves)
      Left.push_back(Scope);
  }
  if (!Left.empty())
    LeftScopes[S] = std::move(Left);
}

void Builder::prepare(const Stmt *S) {
  if (!S)
    return;
  // A match evaluates its operand as part of the expression it is in.
  const auto *Decls = dyn_cast<DeclStmt>(S);
  bool IsOperand = Decls && Decls->isSingleDecl() &&
                   MatchOperandVars.count(
                       dyn_cast<ValueDecl>(Decls->getSingleDecl()));
  bool NewScope = isa<Expr>(S) && !InExpr;
  if (NewScope) {
    TemporaryScopes.push_back({cast<Expr>(S), Breakable, Loops, {}});
    ScopeStack.push_back(&TemporaryScopes.back());
  }
  llvm::scope_exit EndScope([&] {
    if (NewScope)
      ScopeStack.pop_back();
  });
  llvm::SaveAndRestore Inside(InExpr, isa<Expr>(S) || (IsOperand && InExpr));
  bool IsLoop = isa<WhileStmt, DoStmt, ForStmt, CXXForRangeStmt>(S);
  llvm::SaveAndRestore InLoop(Loops, Loops + IsLoop);
  llvm::SaveAndRestore InBreakable(Breakable,
                                   Breakable + (IsLoop || isa<SwitchStmt>(S)));
  if (isa<BreakStmt, ContinueStmt, GotoStmt, ReturnStmt, CoreturnStmt>(S))
    recordJump(S);
  if (!isa<Expr>(S))
    collectStatementExprs(S, StatementExprs);
  if (UnsafeDepth)
    UnsafeStmts.insert(S);
  if (!FullExpr && isa<Expr>(S)) {
    FullExpr = ignoreParensAndCleanups(cast<Expr>(S));
    prepare(S);
    FullExpr = nullptr;
    return;
  }
  if (SafeFunction && isa<UnsafeStmt>(S)) {
    ++UnsafeDepth;
    for (const Stmt *Child : S->children())
      prepare(Child);
    --UnsafeDepth;
    return;
  }
  // Unevaluated operands are never lowered.
  if (isa<UnaryExprOrTypeTraitExpr, CXXSafeExpr, CXXNoexceptExpr,
          RequiresExpr, ConceptSpecializationExpr, BlockExpr>(S))
    return;
  // The operand as written is part of the common expression.
  if (const auto *CSE = dyn_cast<CoroutineSuspendExpr>(S)) {
    prepare(CSE->getCommonExpr());
    prepare(CSE->getReadyExpr());
    prepare(CSE->getSuspendExpr());
    prepare(CSE->getResumeExpr());
    return;
  }
  if (const auto *TE = dyn_cast<CXXTypeidExpr>(S);
      TE && !TE->isPotentiallyEvaluated())
    return;
  // A default member initializer isn't a child of the expression that uses it.
  if (const auto *DIE = dyn_cast<CXXDefaultInitExpr>(S)) {
    prepare(DIE->getExpr());
    return;
  }
  // A lambda's body is a separate function; only its captures are
  // evaluated here.
  if (const auto *LE = dyn_cast<LambdaExpr>(S)) {
    for (const Expr *Init : LE->capture_inits())
      prepare(Init);
    return;
  }

  // A match's patterns aren't evaluated; its bindings' expressions are, at
  // the start of their arm.
  if (const auto *M = dyn_cast<SafeCxxMatchExpr>(S)) {
    MatchOperandVars.insert(M->getOperandVar());
    Matches[M->getOperandVar()] = M;
    // A temporary the operand variable extends is ended there too: at
    // most as late as CodeGen destroys it, and where Rust ends the
    // temporaries of a scrutinee.
    const VarDecl *OperandVar = M->getOperandVar();
    llvm::SmallVector<const Stmt *, 8> Work{OperandVar->getInit()};
    while (!Work.empty()) {
      const Stmt *Sub = Work.pop_back_val();
      if (!Sub || isa<LambdaExpr, SafeCxxMatchExpr>(Sub))
        continue;
      if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(Sub);
          MTE && (!MTE->getExtendingDecl() ||
                  MTE->getExtendingDecl() == OperandVar))
        MatchTemporaries[FullExpr].push_back(MTE);
      Work.append(Sub->child_begin(), Sub->child_end());
    }
    prepare(M->getOperandDeclStmt());
    bool HasValue = !M->isConcise() && !M->getType()->isVoidType();
    SourceLocation OperandLoc =
        OperandVar->getInit()
            ? OperandVar->getInit()->IgnoreImplicit()->getExprLoc()
            : M->getExprLoc();
    for (unsigned I = 0; I < M->getNumArms(); ++I) {
      SafeCxxMatchExpr::Arm Arm = M->getArm(I);
      llvm::SmallVector<const Stmt *, 8> Tests{Arm.Cond};
      while (!Tests.empty()) {
        const Stmt *T = Tests.pop_back_val();
        if (!T || isa<LambdaExpr, SafeCxxMatchExpr>(T))
          continue;
        MatchTestLocs.try_emplace(T, OperandLoc);
        Tests.append(T->child_begin(), T->child_end());
      }
      prepare(Arm.Cond);
      llvm::SmallVector<BindingDecl *, 4> Bindings;
      Arm.Pattern->collectBindings(Bindings);
      for (const BindingDecl *BD : Bindings) {
        // A holding variable is declared at the start of the arm.
        if (const VarDecl *HV = SafeCxxPattern::getHoldingVar(BD)) {
          prepareVar(HV);
          continue;
        }
        // An or-pattern's binding chooses among its branches' bindings,
        // which may be or-pattern bindings themselves.
        llvm::SmallVector<const Expr *, 4> Work{BD->getBinding()};
        while (!Work.empty()) {
          const auto *CO = dyn_cast_or_null<ConditionalOperator>(Work.pop_back_val());
          if (!CO)
            continue;
          OrBindings.insert(CO);
          Work.push_back(CO->getTrueExpr());
          Work.push_back(CO->getFalseExpr());
        }
        prepare(BD->getBinding());
      }
      // The temporaries of a guard and of an arm end with it.
      auto PreparePart = [&](const Expr *Part) {
        llvm::SaveAndRestore Outer(FullExpr);
        llvm::SaveAndRestore OwnScope(InExpr, false);
        if (Part && isa<ExprWithCleanups>(Part))
          FullExpr = ignoreParensAndCleanups(Part);
        prepare(Part);
      };
      PreparePart(Arm.Guard);
      if (HasValue && Arm.Body && !SafeCxxMatchExpr::armDiverges(Arm.Body))
        MatchArms[ignoreParensAndCleanups(Arm.Body)] = M;
      bool Unsafe = SafeFunction && Arm.UnsafeLoc.isValid();
      llvm::SaveAndRestore InUnsafe(UnsafeDepth, UnsafeDepth + Unsafe);
      PreparePart(Arm.Body);
    }
    return;
  }

  if (const auto *DS = dyn_cast<DeclStmt>(S)) {
    for (const Decl *D : DS->decls())
      if (const auto *VD = dyn_cast<VarDecl>(D))
        prepareVar(VD);
    return;
  }

  // How the result of a glvalue conditional operator is used decides the
  // loan its arms take: reading it or borrowing it shared needs a shared
  // loan, and any other use (a mutable borrow, an assignment, the object of
  // a call) may change the operand. A parent is seen before its operands,
  // so the first mark is the use's.
  if (const auto *UO = dyn_cast<UnaryOperator>(S);
      UO && (UO->getOpcode() == UO_Borrow || UO->getOpcode() == UO_BorrowConst))
    markGlvalueConditional(UO->getSubExpr(), UO->getOpcode() == UO_Borrow);
  else if (const auto *Load = dyn_cast<ImplicitCastExpr>(S);
           Load && Load->getCastKind() == CK_LValueToRValue) {
    // A value that carries lifetimes (a borrow read out of one of two
    // variables) is not tied to the variable it was read from: each arm
    // reads its own operand. A conversion to a shared borrow is the load's
    // parent, so it has been recorded by now.
    const auto *CO = dyn_cast<AbstractConditionalOperator>(
        Load->getSubExpr()->IgnoreParens());
    if (CO && CO->isGLValue() && !CO->getType()->isArithmeticType() &&
        !CO->getType()->isEnumeralType())
      markReadConditional(CO, SharedReborrowLoads.count(Load));
    else
      markGlvalueConditional(Load->getSubExpr(), /*Mutable=*/false);
  }
  else if (const auto *CO = dyn_cast<AbstractConditionalOperator>(S))
    markGlvalueConditional(CO, !CO->getType().isConstQualified());
  if (const auto *RS = dyn_cast<ReturnStmt>(S)) {
    if (const Expr *RV = RS->getRetValue();
        RV && RV->isPRValue() && !FD->getReturnType()->isReferenceType())
      setTarget(RV, {Target::Return});
  } else if (const auto *FRS = dyn_cast<CXXForRangeStmt>(S)) {
    // The increment of a loop over a std2 iterator, 'next(^__iter)',
    // replaces '__next' (CodeGen destroys it and initializes it from the
    // call), so the old value is dead once the call is made.
    const auto *Begin = FRS->getBeginStmt();
    const auto *End = FRS->getEndStmt();
    const auto *IterVar = Begin && Begin->isSingleDecl()
                              ? dyn_cast<VarDecl>(Begin->getSingleDecl())
                              : nullptr;
    const auto *NextVar = End && End->isSingleDecl()
                              ? dyn_cast<VarDecl>(End->getSingleDecl())
                              : nullptr;
    const Expr *Inc = FRS->getInc();
    if (IterVar && NextVar && Inc && Inc->isPRValue() &&
        IterVar->getIdentifier() && IterVar->getName().starts_with("__iter") &&
        NextVar->getIdentifier() && NextVar->getName().starts_with("__next"))
      setTarget(Inc, {Target::Var, NextVar});
  } else if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(S)) {
    Target T{Target::Temporary};
    T.MTE = MTE;
    setTarget(MTE->getSubExpr(), T);
    if (!ScopeStack.empty() &&
        (!MTE->getExtendingDecl() ||
         MatchOperandVars.count(MTE->getExtendingDecl())))
      ScopeStack.back()->Temporaries.push_back(MTE);
    // The CFG has no destructor for the value of a match, only for the
    // temporaries its arms make on the way to it.
    if (!MTE->getExtendingDecl() &&
        isa<SafeCxxMatchExpr>(MTE->getSubExpr()->IgnoreParenImpCasts()))
      MatchTemporaries[FullExpr].push_back(MTE);
  } else if (const auto *CE = dyn_cast<CallExpr>(S)) {
    // The borrow of a box that is the object argument of its operator* or
    // operator-> isn't evaluated: the call is a place or a borrow of the
    // box's value (boxContents).
    if (const Expr *Arg = boxOperatorObject(CE))
      Values[Arg] = Value();
    // What the object is, is decided before the arguments are evaluated.
    const Expr *Object = nullptr;
    if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE))
      Object = MCE->getImplicitObjectArgument();
    else if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(CE);
             OCE && OCE->getNumArgs() > 1 && !OCE->isAssignmentOp() &&
             isa_and_nonnull<CXXMethodDecl>(OCE->getDirectCallee()) &&
             OCE->getArg(0)->isGLValue())
      Object = OCE->getArg(0);
    if (Object && llvm::any_of(CE->arguments(), [&](const Expr *Arg) {
          return Arg != Object && Arg->HasSideEffects(Ctx);
        }))
      PinnedObjects[Object->IgnoreParens()] = CE;
    // A member call through `b->` on a box: the call names the place.
    if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE))
      if (const auto *ME =
              dyn_cast<MemberExpr>(MCE->getCallee()->IgnoreParens());
          ME && ME->isArrow() && MCE->getImplicitObjectArgument() &&
          boxOperatorObject(MCE->getImplicitObjectArgument()))
        Values[MCE->getImplicitObjectArgument()->IgnoreParenImpCasts()] =
            Value();
    findTwoPhaseBorrow(CE);
  } else if (const auto *CO = dyn_cast<AbstractConditionalOperator>(S)) {
    Arms[CO->getTrueExpr()->IgnoreParens()] = CO;
    Arms[CO->getFalseExpr()->IgnoreParens()] = CO;
  } else if (const auto *Conv = dyn_cast<ImplicitCastExpr>(S);
             Conv && Conv->getCastKind() == CK_NoOp &&
             Conv->getType()->isBorrowType() &&
             Conv->getType()->getPointeeType().isConstQualified()) {
    if (const auto *Load =
            dyn_cast<ImplicitCastExpr>(Conv->getSubExpr()->IgnoreParens());
        Load && Load->getCastKind() == CK_LValueToRValue)
      SharedReborrowLoads.insert(Load);
  } else if (isa<UnaryOperator, MemberExpr>(S)) {
    // `*b` and `b->m` on a box name the place of the box's value; the call
    // of operator* or operator-> under them isn't evaluated.
    const Expr *BoxCall = nullptr;
    if (const auto *UO = dyn_cast<UnaryOperator>(S);
        UO && UO->getOpcode() == UO_Deref)
      BoxCall = UO->getSubExpr();
    else if (const auto *ME = dyn_cast<MemberExpr>(S);
             ME && ME->isArrow() && isa<FieldDecl>(ME->getMemberDecl()))
      BoxCall = ME->getBase();
    if (BoxCall && boxOperatorObject(BoxCall))
      Values[BoxCall->IgnoreParenImpCasts()] = Value();
    const Expr *Ptr = nullptr;
    if (const auto *UO = dyn_cast<UnaryOperator>(S);
        UO && UO->getOpcode() == UO_Deref)
      Ptr = UO->getSubExpr();
    else if (const auto *ME = dyn_cast<MemberExpr>(S); ME && ME->isArrow())
      Ptr = ME->getBase();
    // Conversions of the borrow to a pointer (`p->f` on a borrow) pass the
    // place through.
    llvm::SmallVector<const Expr *, 2> Chain;
    const auto *Cast =
        Ptr ? dyn_cast<ImplicitCastExpr>(Ptr->IgnoreParens()) : nullptr;
    while (Cast && (Cast->getCastKind() == CK_NoOp || isBaseCast(Cast))) {
      Chain.push_back(Cast);
      Cast = dyn_cast<ImplicitCastExpr>(Cast->getSubExpr()->IgnoreParens());
    }
    if (Cast && Cast->getCastKind() == CK_LValueToRValue &&
        Cast->getType()->isBorrowType()) {
      DerefLoads.insert(Cast);
      DerefLoads.insert(Chain.begin(), Chain.end());
    }
  } else if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(S)) {
    // The decay of a subscripted array isn't an access of its own; the
    // subscript indexes the array place.
    if (const auto *Decay = dyn_cast<ImplicitCastExpr>(
            ASE->getBase()->IgnoreParens());
        Decay && Decay->getCastKind() == CK_ArrayToPointerDecay)
      Values[Decay] = Value();
  }

  for (const Stmt *Child : S->children())
    prepare(Child);
}

//===----------------------------------------------------------------------===//
// Statements
//===----------------------------------------------------------------------===//

void Builder::emitAssign(Place Dest, Rvalue RV, SourceLocation Loc,
                         const Stmt *S) {
  Statement St;
  St.K = Statement::Assign;
  St.Dest = std::move(Dest);
  // An assignment operator replaces the object's value whatever the context.
  if (RV.K == Rvalue::AddressOf && RV.Mutable) {
    const Stmt *At = RV.Origin ? RV.Origin : S;
    RV.Initializes =
        RV.Assigns || !SafeFunction || (At && UnsafeStmts.count(At));
  }
  St.Value = std::move(RV);
  St.Loc = Loc;
  St.Origin = S;
  emit(std::move(St));
}

void Builder::emitPlaceStatement(Statement::Kind K, Place P,
                                 SourceLocation Loc, const Stmt *S) {
  Statement St;
  St.K = K;
  St.Target = std::move(P);
  St.Loc = Loc;
  St.Origin = S;
  emit(std::move(St));
}

//===----------------------------------------------------------------------===//
// Expressions
//===----------------------------------------------------------------------===//

static Rvalue useOf(Operand O, const Expr *E) {
  Rvalue RV;
  RV.K = Rvalue::Use;
  RV.Operands.push_back(std::move(O));
  RV.Origin = E;
  return RV;
}

Operand Builder::toOperand(const Value &V, const Expr *E) {
  switch (V.K) {
  case Value::OperandValue:
    return V.O;
  case Value::PlaceValue:
    return Operand::copy(V.P);
  case Value::Written: {
    auto It = Targets.find(E);
    assert(It != Targets.end() && "written value without a target");
    return Operand::move(targetPlace(It->second));
  }
  case Value::None:
    return Operand::constant(E);
  }
  llvm_unreachable("unknown value kind");
}

Place Builder::toPlace(const Value &V, const Expr *E) {
  switch (V.K) {
  case Value::PlaceValue:
    return V.P;
  case Value::Written: {
    auto It = Targets.find(E);
    assert(It != Targets.end() && "written value without a target");
    return targetPlace(It->second);
  }
  case Value::OperandValue:
    if (V.O.K != Operand::Constant)
      return V.O.P;
    [[fallthrough]];
  case Value::None: {
    LocalId T = newTemp(E->getType(), E);
    emitAssign(Place(T), useOf(toOperand(V, E), E), E->getExprLoc(), E);
    return Place(T);
  }
  }
  llvm_unreachable("unknown value kind");
}

Place Builder::derefOf(const Operand &O, const Expr *E) {
  if (O.K != Operand::Constant)
    return O.P.project(Projection::deref());
  LocalId T = newTemp(E->getType(), E);
  emitAssign(Place(T), useOf(O, E), E->getExprLoc(), E);
  return Place(T).project(Projection::deref());
}

/// When \p E is a call of a std2::box's operator* or operator-> whose object
/// argument is a borrow `^b`, that borrow.
static const UnaryOperator *boxOperatorObject(const Expr *E) {
  const auto *OCE = dyn_cast<CXXOperatorCallExpr>(E->IgnoreParenImpCasts());
  if (!OCE || OCE->getNumArgs() != 1 ||
      (OCE->getOperator() != OO_Star && OCE->getOperator() != OO_Arrow))
    return nullptr;
  const auto *MD = dyn_cast_or_null<CXXMethodDecl>(OCE->getCalleeDecl());
  if (!MD || !getBoxContents(MD->getParent()))
    return nullptr;
  const auto *UO = dyn_cast<UnaryOperator>(OCE->getArg(0)->IgnoreParenImpCasts());
  if (!UO ||
      (UO->getOpcode() != UO_Borrow && UO->getOpcode() != UO_BorrowConst))
    return nullptr;
  return UO;
}

std::optional<Place> Builder::boxContents(const Expr *E) {
  const UnaryOperator *Obj = boxOperatorObject(E);
  if (!Obj)
    return std::nullopt;
  const auto *OCE = cast<CXXOperatorCallExpr>(E->IgnoreParenImpCasts());
  const auto *MD = cast<CXXMethodDecl>(OCE->getCalleeDecl());
  // The place is in `b` itself, not in the borrow of it.
  const Expr *Box = Obj->getSubExpr();
  return toPlace(lower(Box), Box)
      .project(Projection::field(getBoxContents(MD->getParent())));
}

Place Builder::toBase(Place P, const CastExpr *Cast) {
  for (const CXXBaseSpecifier *Base : Cast->path()) {
    // A virtual base is part of the complete object, whichever base class of
    // that object leads to it.
    if (Base->isVirtual())
      while (!P.Projections.empty() &&
             P.Projections.back().K == Projection::Base)
        P.Projections.pop_back();
    P = P.project(Projection::base(Base->getType()->getAsCXXRecordDecl()));
  }
  return P;
}

Place Builder::pointeeOf(const Expr *Ptr, const Expr *E) {
  // A conversion to a base class of the object names part of the object.
  llvm::SmallVector<const CastExpr *, 2> Bases;
  const Expr *From = Ptr->IgnoreParens();
  while (const auto *Cast = dyn_cast<ImplicitCastExpr>(From)) {
    if (isBaseCast(Cast))
      Bases.push_back(Cast);
    else if (Cast->getCastKind() != CK_NoOp)
      break;
    From = Cast->getSubExpr()->IgnoreParens();
  }
  if (!From->isPRValue() ||
      !(From->getType()->isBorrowType() ||
        (isa<CXXThisExpr>(From) && HasThis && !InAggregateDefaultInit &&
         !isLambdaCallOperator(B.Function))))
    return derefOf(toOperand(lower(Ptr), Ptr), E);
  Place P = derefOf(toOperand(lower(From), From), E);
  for (const CastExpr *Cast : llvm::reverse(Bases))
    P = toBase(std::move(P), Cast);
  return P;
}

void Builder::pinPath(const Place &P, const Expr *E,
                      llvm::SmallVectorImpl<LocalId> &Pins,
                      std::map<std::string, LocalId> *Known) {
  auto Pin = [&](const Place &Part, QualType T) {
    std::string Name;
    llvm::raw_string_ostream OS(Name);
    printPlace(OS, Part);
    if (Known)
      if (auto It = Known->find(Name); It != Known->end()) {
        Pins.push_back(It->second);
        return;
      }
    Rvalue RV;
    RV.K = Rvalue::SharedBorrow;
    RV.Shallow = true;
    RV.P = Part;
    RV.LoanRegion = B.newRegion();
    RV.Origin = E;
    LocalId Tmp = newTemp(Ctx.getBorrowType(T.withConst()), E);
    emitAssign(Place(Tmp), std::move(RV), E->getExprLoc(), E);
    Pins.push_back(Tmp);
    if (Known)
      (*Known)[Name] = Tmp;
  };
  QualType T = B.Locals[P.Local].Type;
  bool IsThis = B.This && P.Local == *B.This;
  Place Prefix(P.Local);
  for (const Projection &Proj : P.Projections) {
    if (T.isNull())
      return;
    if (Proj.K == Projection::Deref && !IsThis && T->isBorrowType()) {
      Pin(Prefix, T);
    } else if (Proj.K == Projection::Field &&
               Proj.Member->getParent()->isChoice() &&
               Proj.Member->getType()->isUnionType()) {
      for (const FieldDecl *Tag : Proj.Member->getParent()->fields())
        if (Tag->isImplicit() && !Tag->getType()->isUnionType())
          Pin(Prefix.project(Projection::field(Tag)), Tag->getType());
    }
    T = getProjectedType(T, Proj);
    Prefix = Prefix.project(Proj);
    IsThis = false;
  }
}

void Builder::usePins(llvm::ArrayRef<LocalId> Pins, const Expr *E) {
  for (LocalId Pin : Pins)
    emitAssign(Place(newTemp(B.Locals[Pin].Type, E)),
               useOf(Operand::copy(Place(Pin)), E), E->getExprLoc(), E);
}

std::optional<Place> Builder::bindingPlace(const Expr *E) {
  E = E->IgnoreParens();
  auto Project = [&](const Expr *Sub,
                     Projection Proj) -> std::optional<Place> {
    std::optional<Place> P = bindingPlace(Sub);
    if (P)
      P = P->project(Proj);
    return P;
  };
  if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
    if (const auto *BD = dyn_cast<BindingDecl>(DRE->getDecl()))
      return BD->getBinding() ? bindingPlace(BD->getBinding()) : std::nullopt;
    auto It = MatchOperandPlaces.find(DRE->getDecl());
    if (It != MatchOperandPlaces.end())
      return It->second;
    return std::nullopt;
  }
  if (const auto *ME = dyn_cast<MemberExpr>(E)) {
    const auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl());
    if (!F || ME->isArrow() || F->getType()->isReferenceType())
      return std::nullopt;
    return Project(ME->getBase(), Projection::field(F));
  }
  if (const auto *Cast = dyn_cast<ImplicitCastExpr>(E)) {
    std::optional<Place> P = bindingPlace(Cast->getSubExpr());
    if (P && isBaseCast(Cast))
      P = toBase(std::move(*P), Cast);
    return P;
  }
  if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
    if (UO->getOpcode() != UO_Deref)
      return std::nullopt;
    if (const UnaryOperator *Box = boxOperatorObject(UO->getSubExpr())) {
      const auto *OCE = cast<CXXOperatorCallExpr>(
          UO->getSubExpr()->IgnoreParenImpCasts());
      return Project(Box->getSubExpr(),
                     Projection::field(getBoxContents(
                         cast<CXXMethodDecl>(OCE->getCalleeDecl())
                             ->getParent())));
    }
    if (!UO->getSubExpr()->getType()->isBorrowType())
      return std::nullopt;
    return Project(UO->getSubExpr(), Projection::deref());
  }
  // Which element it is doesn't matter to what the path goes through.
  if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E))
    return Project(ASE->getBase(), Projection::constantIndex(0));
  if (const auto *CE = dyn_cast<CallExpr>(E); CE && isSlicePatternPlace(CE))
    return Project(CE->getArg(0), Projection::constantIndex(0));
  return std::nullopt;
}

void Builder::leaveScopes(const Stmt *S) {
  auto It = LeftScopes.find(S);
  if (It == LeftScopes.end())
    return;
  for (const TemporaryScope *Scope : llvm::reverse(It->second))
    for (const MaterializeTemporaryExpr *MTE :
         llvm::reverse(Scope->Temporaries)) {
      auto T = TemporaryLocals.find(MTE);
      if (T == TemporaryLocals.end())
        continue;
      if (MTE->getType().isDestructedType() && !ListArrays.count(T->second))
        emitPlaceStatement(Statement::Drop, Place(T->second), S->getBeginLoc(),
                           nullptr);
      emitPlaceStatement(Statement::StorageDead, Place(T->second),
                         S->getBeginLoc(), nullptr);
    }
}

Operand Builder::addressOf(const Place &P, QualType PointeeTy,
                           const Expr *E, bool Assigns, bool Overwrites) {
  Rvalue RV;
  RV.K = Rvalue::AddressOf;
  RV.P = P;
  RV.Mutable = !PointeeTy.isConstQualified();
  RV.Assigns = Assigns;
  RV.Overwrites = Overwrites;
  RV.Origin = E;
  LocalId T = newTemp(Ctx.getPointerType(PointeeTy), E);
  emitAssign(Place(T), std::move(RV), E->getExprLoc(), E);
  return Operand::move(Place(T));
}

Value Builder::finishPrvalue(const Expr *E, Rvalue RV) {
  RV.Origin = E;
  auto It = Targets.find(E);
  if (It != Targets.end()) {
    Place Dest = targetPlace(It->second);
    start(Dest.Local, E->getExprLoc());
    emitAssign(std::move(Dest), std::move(RV), E->getExprLoc(), E);
    return Value::written();
  }
  LocalId T = newTemp(E->getType(), E);
  emitAssign(Place(T), std::move(RV), E->getExprLoc(), E);
  return Value::operand(Operand::move(Place(T)));
}

void Builder::deliverArm(const Expr *E, const Value &V) {
  auto It = Arms.find(E);
  if (It == Arms.end())
    return;
  const AbstractConditionalOperator *CO = It->second;
  Arms.erase(It);
  LocalId R = conditionalResult(CO);
  if (OrBindings.count(CO)) {
    Rvalue RV;
    RV.K = CO->getType().isConstQualified() ? Rvalue::SharedBorrow
                                            : Rvalue::Borrow;
    RV.P = toPlace(V, E);
    RV.LoanRegion = B.newRegion();
    // The branch's expression is implicit; the loan is the binding's.
    RV.Origin = CO;
    emitAssign(Place(R), std::move(RV), CO->getExprLoc(), CO);
  } else if (auto Marked = GlvalueConditionals.find(CO);
             Marked != GlvalueConditionals.end()) {
    Rvalue RV;
    RV.K = Marked->second ? Rvalue::Borrow : Rvalue::SharedBorrow;
    RV.P = toPlace(V, E);
    RV.LoanRegion = B.newRegion();
    RV.Origin = E;
    emitAssign(Place(R), std::move(RV), E->getExprLoc(), E);
  } else if (auto Read = ReadConditionals.find(CO);
             Read != ReadConditionals.end()) {
    // The read of the result is a read of the operand this arm names, so it
    // is checked against the loans of that operand. Reading a mutable
    // borrow reborrows what it refers to, as a load of the operand does.
    Place P = toPlace(V, E);
    QualType T = E->getType();
    if (T->isBorrowType() && !T->getPointeeType().isConstQualified()) {
      Rvalue RV;
      RV.K = Read->second ? Rvalue::SharedBorrow : Rvalue::Borrow;
      RV.P = P.project(Projection::deref());
      RV.LoanRegion = B.newRegion();
      RV.Origin = E;
      emitAssign(Place(R), std::move(RV), E->getExprLoc(), E);
    } else
      emitAssign(Place(R), useOf(Operand::copy(std::move(P)), E),
                 E->getExprLoc(), E);
  } else if (CO->isGLValue())
    emitAssign(Place(R),
               [&] {
                 Rvalue RV;
                 RV.K = Rvalue::AddressOf;
                 RV.P = toPlace(V, E);
                 RV.Mutable = !E->getType().isConstQualified();
                 RV.Origin = E;
                 return RV;
               }(),
               E->getExprLoc(), E);
  else
    emitAssign(Place(R), useOf(toOperand(V, E), E), E->getExprLoc(), E);
}

void Builder::deliverMatchArm(const Expr *E, const Value &V) {
  auto It = MatchArms.find(E);
  if (It == MatchArms.end())
    return;
  const SafeCxxMatchExpr *M = It->second;
  MatchArms.erase(It);
  LocalId R = matchResult(M);
  if (M->isGLValue()) {
    Rvalue RV;
    RV.K = Rvalue::AddressOf;
    RV.P = toPlace(V, E);
    RV.Mutable = !E->getType().isConstQualified();
    RV.Origin = E;
    emitAssign(Place(R), std::move(RV), E->getExprLoc(), E);
    return;
  }
  emitAssign(Place(R), useOf(toOperand(V, E), E), E->getExprLoc(), E);
}

Value Builder::lower(const Expr *E) {
  auto It = Values.find(E);
  if (It != Values.end())
    return It->second;
  Value V = lowerImpl(E);
  Values[E] = V;
  deliverArm(E, V);
  deliverMatchArm(E, V);
  return V;
}

Value Builder::lowerOpaque(const Expr *E) {
  Rvalue RV;
  RV.K = Rvalue::Opaque;
  for (const Stmt *Child : E->children()) {
    const auto *CE = dyn_cast_or_null<Expr>(Child);
    if (!CE)
      continue;
    Value V = lower(CE);
    if (V.K != Value::None)
      RV.Operands.push_back(toOperand(V, CE));
  }
  if (E->isGLValue()) {
    LocalId Tmp = newTemp(referenceTo(E), E);
    RV.Origin = E;
    emitAssign(Place(Tmp), std::move(RV), E->getExprLoc(), E);
    return Value::place(Place(Tmp).project(Projection::deref()));
  }
  if (E->getType()->isVoidType()) {
    LocalId Tmp = newTemp(E->getType(), E);
    RV.Origin = E;
    emitAssign(Place(Tmp), std::move(RV), E->getExprLoc(), E);
    return Value();
  }
  return finishPrvalue(E, std::move(RV));
}

Value Builder::lowerImpl(const Expr *E) {
  if (const Expr *Sub = passThrough(E))
    return lower(Sub);
  // A statement expression's value is that of its last statement, an
  // expression the CFG has already lowered.
  if (const Expr *Last = stmtExprValue(E))
    return lower(Last);

  if (isa<IntegerLiteral, FloatingLiteral, CharacterLiteral,
          CXXBoolLiteralExpr, CXXNullPtrLiteralExpr, GNUNullExpr,
          ImaginaryLiteral, FixedPointLiteral, UnaryExprOrTypeTraitExpr,
          TypeTraitExpr, ArrayTypeTraitExpr, ExpressionTraitExpr,
          CXXNoexceptExpr, CXXSafeExpr, SizeOfPackExpr, ImplicitValueInitExpr,
          CXXScalarValueInitExpr, OffsetOfExpr, SourceLocExpr, ConstantExpr>(
          E))
    return Value::operand(Operand::constant(E));

  if (isa<StringLiteral, PredefinedExpr>(E))
    return Value::place(
        Place(newLocal(Local::NonLocal, E->getType(), nullptr, E)));

  if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
    if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl())) {
      if (auto It = MatchOperandPlaces.find(VD);
          It != MatchOperandPlaces.end())
        return Value::place(It->second);
      Place P(localFor(VD));
      if (VD->getType()->isReferenceType())
        P = P.project(Projection::deref());
      return Value::place(std::move(P));
    }
    // A binding names the subobject its expression does: a member or an
    // element of the object a structured binding declaration decomposes, or
    // of a match's operand. Uses of it are uses of that place.
    if (const auto *BD = dyn_cast<BindingDecl>(DRE->getDecl())) {
      // In a lambda that captures it, it is a member of the closure.
      if (isLambdaCallOperator(B.Function) &&
          DRE->refersToEnclosingVariableOrCapture()) {
        auto [It, New] = DeclLocals.try_emplace(BD, 0);
        if (New)
          It->second = newLocal(Local::NonLocal,
                                BD->getType().getNonReferenceType(), BD,
                                nullptr);
        return Value::place(Place(It->second));
      }
      if (auto Pins = BindingPins.find(BD); Pins != BindingPins.end())
        usePins(Pins->second, E);
      if (const Expr *Binding = BD->getBinding())
        return lower(Binding);
      return lowerOpaque(E);
    }
    return Value::operand(Operand::constant(E));
  }

  if (const auto *ME = dyn_cast<MemberExpr>(E)) {
    if (const auto *F = dyn_cast<FieldDecl>(ME->getMemberDecl())) {
      std::optional<Place> Boxed;
      if (ME->isArrow())
        Boxed = boxContents(ME->getBase());
      Place P;
      if (Boxed) {
        P = std::move(*Boxed);
      } else {
        P = ME->isArrow() ? pointeeOf(ME->getBase(), E)
                          : toPlace(lower(ME->getBase()), ME->getBase());
      }
      P = P.project(Projection::field(F));
      if (F->getType()->isReferenceType())
        P = P.project(Projection::deref());
      return Value::place(std::move(P));
    }
    if (const auto *VD = dyn_cast<VarDecl>(ME->getMemberDecl())) {
      Place P(localFor(VD));
      if (VD->getType()->isReferenceType())
        P = P.project(Projection::deref());
      return Value::place(std::move(P));
    }
    // A bound member function: the call lowers the object argument.
    return Value();
  }

  if (isa<CXXThisExpr>(E)) {
    // The aggregate being built, which has no place yet.
    if (InAggregateDefaultInit)
      return lowerOpaque(E);
    // In the body of a lambda, 'this' is a pointer that the closure holds.
    if (HasThis && isLambdaCallOperator(B.Function)) {
      Rvalue RV;
      RV.K = Rvalue::Opaque;
      RV.Operands.push_back(Operand::copy(Place(ThisLocal)));
      return finishPrvalue(E, std::move(RV));
    }
    if (HasThis)
      return Value::operand(Operand::copy(Place(ThisLocal)));
    return lowerOpaque(E);
  }

  if (const auto *Cast = dyn_cast<CastExpr>(E))
    return lowerCast(Cast);
  if (const auto *UO = dyn_cast<UnaryOperator>(E))
    return lowerUnary(UO);
  if (const auto *BO = dyn_cast<BinaryOperator>(E))
    return lowerBinary(BO);
  if (const auto *CE = dyn_cast<CallExpr>(E)) {
    if (isSlicePatternPlace(CE)) {
      const Expr *Object = CE->getArg(0);
      Place P = toPlace(lower(Object), Object);
      auto Operand = [&](unsigned I) {
        return cast<IntegerLiteral>(CE->getArg(I))->getValue().getZExtValue();
      };
      if (CE->getBuiltinCallee() == Builtin::BI__slice_pattern_element)
        return Value::place(P.project(
            Projection::sliceElement(Operand(1), Operand(2), Operand(3))));
      QualType Element;
      uint64_t Size;
      if (Ctx.getSafeCxxArrayElements(Object->getType(), Element, Size))
        return Value::place(P.project(Projection::subslice(
            Operand(1), Size - Operand(2), /*FromEnd=*/false)));
      return Value::place(P.project(
          Projection::subslice(Operand(1), Operand(2), /*FromEnd=*/true)));
    }
    // `b->` on a box used as the borrow it returns (the object argument of a
    // `self^` member function) is a borrow of the box's value.
    if (std::optional<Place> Boxed = boxContents(CE)) {
      const auto *BT = CE->getType()->getAs<BorrowType>();
      Rvalue RV;
      RV.K = BT && BT->getPointeeType().isConstQualified()
                 ? Rvalue::SharedBorrow
                 : Rvalue::Borrow;
      RV.P = std::move(*Boxed);
      RV.LoanRegion = B.newRegion();
      return finishPrvalue(CE, std::move(RV));
    }
    return lowerCall(CE);
  }
  if (const auto *CE = dyn_cast<CXXConstructExpr>(E))
    return lowerConstruct(CE);

  if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(E)) {
    LocalId L = temporaryFor(MTE);
    start(L, E->getExprLoc());
    const Expr *Sub = MTE->getSubExpr();
    Value V = lower(Sub);
    if (V.K != Value::Written)
      emitAssign(Place(L), useOf(toOperand(V, Sub), Sub), E->getExprLoc(), E);
    return Value::place(Place(L));
  }

  if (const auto *BTE = dyn_cast<CXXBindTemporaryExpr>(E)) {
    // Only reached when the bind isn't a pass-through (never in practice).
    return lower(BTE->getSubExpr());
  }

  if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
    const Expr *Base = ASE->getBase()->IgnoreParens();
    // An array subscripted at a constant index within its bounds names
    // that element, as a field names a member.
    if (std::optional<uint64_t> Offset = constantArrayIndex(Ctx, ASE)) {
      const Expr *Array = cast<ImplicitCastExpr>(Base)->getSubExpr();
      return Value::place(toPlace(lower(Array), Array)
                              .project(Projection::constantIndex(*Offset)));
    }
    Value Idx = lower(ASE->getIdx());
    Operand IdxOp = toOperand(Idx, ASE->getIdx());
    auto IndexLocal = [&]() -> LocalId {
      if (IdxOp.K != Operand::Constant && IdxOp.P.isLocal())
        return IdxOp.P.Local;
      LocalId IdxLocal = newTemp(ASE->getIdx()->getType(), ASE->getIdx());
      emitAssign(Place(IdxLocal), useOf(IdxOp, ASE->getIdx()),
                 E->getExprLoc(), E);
      return IdxLocal;
    };
    if (const auto *Decay = dyn_cast<ImplicitCastExpr>(Base);
        Decay && Decay->getCastKind() == CK_ArrayToPointerDecay) {
      Place Array = toPlace(lower(Decay->getSubExpr()), Decay->getSubExpr());
      return Value::place(Array.project(Projection::index(IndexLocal())));
    }
    // A slice is indexed in place, as an array is.
    if (Base->getType()->isSafeCxxSliceType()) {
      Place Slice = toPlace(lower(Base), Base);
      return Value::place(Slice.project(Projection::index(IndexLocal())));
    }
    // Pointer arithmetic: *(base + idx).
    Value BaseV = lower(ASE->getBase());
    Rvalue Sum;
    Sum.K = Rvalue::Binary;
    Sum.Opcode = BO_Add;
    Sum.Operands.push_back(toOperand(BaseV, ASE->getBase()));
    Sum.Operands.push_back(IdxOp);
    Sum.Origin = E;
    LocalId T = newTemp(ASE->getBase()->getType(), E);
    emitAssign(Place(T), std::move(Sum), E->getExprLoc(), E);
    return Value::place(Place(T).project(Projection::deref()));
  }

  if (const auto *CO = dyn_cast<AbstractConditionalOperator>(E)) {
    // Each arm stored its value into the result when it was lowered. An arm
    // the CFG didn't list is lowered here.
    for (const Expr *Arm : {CO->getTrueExpr(), CO->getFalseExpr()})
      if (Arms.count(Arm->IgnoreParens()) &&
          !DeadArms.contains(Arm->IgnoreParens()))
        lower(Arm->IgnoreParens());
    LocalId R = conditionalResult(CO);
    // A result that is only read holds the value its arm read.
    if (ReadConditionals.count(CO))
      return Value::place(Place(R));
    if (CO->isGLValue())
      return Value::place(Place(R).project(Projection::deref()));
    return finishPrvalue(E, useOf(Operand::move(Place(R)), E));
  }

  if (const auto *M = dyn_cast<SafeCxxMatchExpr>(E)) {
    // A concise match's bool only decides control flow, like '&&'.
    if (M->isConcise()) {
      Rvalue RV;
      RV.K = Rvalue::Opaque;
      return finishPrvalue(E, std::move(RV));
    }
    if (M->getType()->isVoidType())
      return Value();
    // Each arm stored its value into the result when it was lowered.
    LocalId R = matchResult(M);
    if (M->isGLValue())
      return Value::place(Place(R).project(Projection::deref()));
    return finishPrvalue(E, useOf(Operand::move(Place(R)), E));
  }

  if (const auto *OVE = dyn_cast<OpaqueValueExpr>(E)) {
    if (const Expr *Src = OVE->getSourceExpr())
      return lower(Src);
    return lowerOpaque(E);
  }
  if (const auto *CE = dyn_cast<ChooseExpr>(E))
    return lower(CE->getChosenSubExpr());
  if (const auto *GSE = dyn_cast<GenericSelectionExpr>(E);
      GSE && !GSE->isResultDependent())
    return lower(GSE->getResultExpr());
  if (const auto *DIE = dyn_cast<CXXDefaultInitExpr>(E)) {
    const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
    bool IsMember =
        Ctor && llvm::any_of(Ctor->inits(), [&](const CXXCtorInitializer *I) {
          return I->getInit() && I->getInit()->IgnoreImplicit() == DIE;
        });
    llvm::SaveAndRestore OfAggregate(InAggregateDefaultInit,
                                     InAggregateDefaultInit || !IsMember);
    return lower(DIE->getExpr());
  }

  if (const auto *ILE = dyn_cast<InitListExpr>(E)) {
    if (const InitListExpr *Semantic = ILE->getSemanticForm())
      ILE = Semantic;
    if (ILE->isTransparent())
      return lower(ILE->getInit(0));
    Rvalue RV;
    RV.K = Rvalue::Aggregate;
    for (const Expr *Init : ILE->inits()) {
      Value V = lower(Init);
      if (Init->isGLValue())
        RV.Operands.push_back(addressOf(toPlace(V, Init), Init->getType(), Init));
      else
        RV.Operands.push_back(toOperand(V, Init));
    }
    return finishPrvalue(E, std::move(RV));
  }
  // A std2::initializer_list borrows the array that holds its elements, so it
  // can't be used once the array's storage ends.
  if (const auto *List = dyn_cast<CXXStdInitializerListExpr>(E);
      List && getListElements(List)) {
    const Expr *Elements = List->getSubExpr();
    Rvalue Borrow;
    Borrow.K = Rvalue::Borrow;
    Borrow.P = toPlace(lower(Elements), Elements);
    Borrow.LoanRegion = B.newRegion();
    Borrow.Origin = E;
    ListArrays.insert(Borrow.P.Local);
    LocalId T = newTemp(Ctx.getBorrowType(Elements->getType()), E);
    emitAssign(Place(T), std::move(Borrow), E->getExprLoc(), E);
    Rvalue RV;
    RV.K = Rvalue::Aggregate;
    RV.Operands.push_back(Operand::move(Place(T)));
    return finishPrvalue(E, std::move(RV));
  }
  // A choice constructed from an alternative is an aggregate of its payload.
  if (const auto *Choice = dyn_cast<SafeCxxChoiceExpr>(E)) {
    Rvalue RV;
    RV.K = Rvalue::Aggregate;
    if (const Expr *Payload = Choice->getPayload()) {
      Value V = lower(Payload);
      if (Payload->isGLValue())
        RV.Operands.push_back(
            addressOf(toPlace(V, Payload), Payload->getType(), Payload));
      else
        RV.Operands.push_back(toOperand(V, Payload));
    }
    return finishPrvalue(E, std::move(RV));
  }
  if (const auto *PLE = dyn_cast<CXXParenListInitExpr>(E)) {
    Rvalue RV;
    RV.K = Rvalue::Aggregate;
    for (const Expr *Init : PLE->getInitExprs()) {
      Value V = lower(Init);
      if (Init->isGLValue())
        RV.Operands.push_back(addressOf(toPlace(V, Init), Init->getType(), Init));
      else
        RV.Operands.push_back(toOperand(V, Init));
    }
    return finishPrvalue(E, std::move(RV));
  }

  if (const auto *LE = dyn_cast<LambdaExpr>(E)) {
    Rvalue RV;
    RV.K = Rvalue::Aggregate;
    bool Borrows = Ctx.closureBorrowsReferences(LE->getLambdaClass());
    for (const Expr *Init : LE->capture_inits()) {
      if (!Init)
        continue;
      Value V = lower(Init);
      if (Init->isGLValue() && Borrows) {
        Rvalue Borrow;
        Borrow.K = Rvalue::SharedBorrow;
        Borrow.P = toPlace(V, Init);
        Borrow.LoanRegion = B.newRegion();
        Borrow.Origin = Init;
        LocalId T =
            newTemp(Ctx.getBorrowType(Init->getType().withConst()), Init);
        emitAssign(Place(T), std::move(Borrow), Init->getExprLoc(), Init);
        RV.Operands.push_back(Operand::move(Place(T)));
      } else if (Init->isGLValue()) {
        RV.Operands.push_back(addressOf(toPlace(V, Init), Init->getType(), Init));
      } else {
        RV.Operands.push_back(toOperand(V, Init));
      }
    }
    return finishPrvalue(E, std::move(RV));
  }

  // Default arguments are shared between calls, so they aren't lowered
  // through the per-expression map; new and delete, throw, statement
  // expressions and the rest aren't modeled yet.
  if (isa<CXXDefaultArgExpr>(E)) {
    Rvalue RV;
    RV.K = Rvalue::Opaque;
    if (E->isGLValue()) {
      LocalId T = newTemp(referenceTo(E), E);
      RV.Origin = E;
      emitAssign(Place(T), std::move(RV), E->getExprLoc(), E);
      return Value::place(Place(T).project(Projection::deref()));
    }
    return finishPrvalue(E, std::move(RV));
  }
  return lowerOpaque(E);
}

Value Builder::lowerCast(const CastExpr *CE) {
  const Expr *Sub = CE->getSubExpr();
  if (CE->isGLValue()) {
    Place P = toPlace(lower(Sub), Sub);
    if (isBaseCast(CE))
      P = toBase(std::move(P), CE);
    return Value::place(std::move(P));
  }

  if (DerefLoads.count(CE)) {
    if (CE->getCastKind() == CK_LValueToRValue)
      return Value::place(toPlace(lower(Sub), Sub));
    return lower(Sub);
  }

  // Reading a mutable borrow reborrows what it refers to, as in Rust: the
  // new borrow is a loan on `*a`, so `a` can't be used while it is in use,
  // and two usable mutable borrows of one object can't arise from a copy.
  if (CE->getCastKind() == CK_LValueToRValue && Sub->getType()->isBorrowType() &&
      !Sub->getType()->getPointeeType().isConstQualified()) {
    Rvalue RV;
    RV.K = SharedReborrowLoads.count(CE) ? Rvalue::SharedBorrow
                                          : Rvalue::Borrow;
    RV.TwoPhase = RV.K == Rvalue::Borrow && TwoPhaseBorrows.count(CE);
    RV.P = toPlace(lower(Sub), Sub).project(Projection::deref());
    RV.LoanRegion = B.newRegion();
    return finishPrvalue(CE, std::move(RV));
  }

  // A borrow of an object converted to a borrow of its base class is a borrow
  // of that part of the object.
  if (isBaseCast(CE) && CE->getType()->isBorrowType() &&
      Sub->getType()->isBorrowType()) {
    Rvalue RV;
    RV.K = CE->getType()->getPointeeType().isConstQualified()
               ? Rvalue::SharedBorrow
               : Rvalue::Borrow;
    RV.P = toBase(pointeeOf(Sub, CE), CE);
    RV.LoanRegion = B.newRegion();
    return finishPrvalue(CE, std::move(RV));
  }

  switch (CE->getCastKind()) {
  case CK_LValueToRValue:
    return finishPrvalue(CE, useOf(Operand::copy(toPlace(lower(Sub), Sub)), CE));
  case CK_ArrayToPointerDecay: {
    Rvalue RV;
    RV.K = Rvalue::AddressOf;
    RV.P = toPlace(lower(Sub), Sub);
    QualType Elt = Ctx.getAsArrayType(Sub->getType())
                       ? Ctx.getAsArrayType(Sub->getType())->getElementType()
                       : QualType();
    RV.Mutable = !Elt.isNull() && !Elt.isConstQualified();
    return finishPrvalue(CE, std::move(RV));
  }
  case CK_FunctionToPointerDecay:
  case CK_BuiltinFnToFnPtr:
    return Value::operand(Operand::constant(Sub));
  case CK_ToVoid:
    lower(Sub);
    return Value();
  case CK_NoOp:
  case CK_ConstructorConversion:
  case CK_UserDefinedConversion:
    if (Sub->isPRValue())
      return lower(Sub);
    [[fallthrough]];
  default: {
    Value V = lower(Sub);
    Rvalue RV;
    RV.K = Rvalue::Cast;
    RV.Opcode = CE->getCastKind();
    RV.Operands.push_back(toOperand(V, Sub));
    return finishPrvalue(CE, std::move(RV));
  }
  }
}

Value Builder::lowerUnary(const UnaryOperator *UO) {
  const Expr *Sub = UO->getSubExpr();
  switch (UO->getOpcode()) {
  case UO_Deref:
    if (std::optional<Place> Boxed = boxContents(Sub))
      return Value::place(std::move(*Boxed));
    return Value::place(pointeeOf(Sub, UO));
  case UO_Borrow:
  case UO_BorrowConst: {
    Rvalue RV;
    // '^' on a const operand gives a shared borrow.
    bool Shared = UO->getOpcode() == UO_BorrowConst ||
                  (UO->getType()->isBorrowType() &&
                   UO->getType()->getPointeeType().isConstQualified());
    RV.K = Shared ? Rvalue::SharedBorrow : Rvalue::Borrow;
    RV.TwoPhase = RV.K == Rvalue::Borrow && TwoPhaseBorrows.count(UO);
    RV.P = toPlace(lower(Sub), Sub);
    RV.LoanRegion = B.newRegion();
    return finishPrvalue(UO, std::move(RV));
  }
  case UO_AddrOf: {
    // The address of a function or a pointer to member is a constant.
    if (UO->getType()->isMemberPointerType() ||
        Sub->getType()->isFunctionType() || !Sub->isGLValue())
      return Value::operand(Operand::constant(UO));
    Rvalue RV;
    RV.K = Rvalue::AddressOf;
    RV.P = toPlace(lower(Sub), Sub);
    RV.Mutable = !Sub->getType().isConstQualified();
    return finishPrvalue(UO, std::move(RV));
  }
  case UO_PreInc:
  case UO_PreDec:
  case UO_PostInc:
  case UO_PostDec: {
    Place P = toPlace(lower(Sub), Sub);
    Value Old;
    if (UO->isPostfix()) {
      LocalId T = newTemp(Sub->getType(), UO);
      emitAssign(Place(T), useOf(Operand::copy(P), UO), UO->getExprLoc(), UO);
      Old = Value::operand(Operand::move(Place(T)));
    }
    Rvalue RV;
    RV.K = Rvalue::Unary;
    RV.Opcode = UO->getOpcode();
    RV.Operands.push_back(Operand::copy(P));
    RV.Origin = UO;
    emitAssign(P, std::move(RV), UO->getExprLoc(), UO);
    if (UO->isPostfix())
      return Old;
    return Value::place(std::move(P));
  }
  case UO_Extension:
    return lower(Sub);
  case UO_Rel: {
    // Relocation moves the place out, leaving it uninitialized.
    Operand Moved = Operand::move(toPlace(lower(Sub), Sub));
    Moved.Origin = UO;
    return finishPrvalue(UO, useOf(std::move(Moved), UO));
  }
  case UO_Drp: {
    Place P = toPlace(lower(Sub), Sub);
    // 'drp r' uses the borrow r, as passing it to Rust's 'drop' does. (What a
    // destructor uses is up to the drop itself.)
    if (Sub->getType()->isBorrowType()) {
      LocalId T = newTemp(Sub->getType(), Sub);
      emitAssign(Place(T), useOf(Operand::copy(P), Sub), UO->getExprLoc(), Sub);
    }
    // Its destructor runs now; the place is uninitialized afterwards.
    emitPlaceStatement(Statement::Drop, std::move(P), UO->getExprLoc(), UO);
    return Value();
  }
  case UO_Length:
  case UO_AsPointer: {
    // Both read only where the array or slice is, as '&' does.
    if (!Sub->isGLValue())
      return lowerOpaque(UO);
    Rvalue RV;
    RV.K = Rvalue::AddressOf;
    RV.P = toPlace(lower(Sub), Sub);
    RV.Mutable = UO->getOpcode() == UO_AsPointer &&
                 !UO->getType()->getPointeeType().isConstQualified();
    return finishPrvalue(UO, std::move(RV));
  }
  case UO_Real:
  case UO_Imag:
  case UO_Coawait:
    return lowerOpaque(UO);
  default: {
    Rvalue RV;
    RV.K = Rvalue::Unary;
    RV.Opcode = UO->getOpcode();
    RV.Operands.push_back(toOperand(lower(Sub), Sub));
    return finishPrvalue(UO, std::move(RV));
  }
  }
}

Value Builder::lowerBinary(const BinaryOperator *BO) {
  const Expr *L = BO->getLHS(), *R = BO->getRHS();
  BinaryOperatorKind Op = BO->getOpcode();
  if (Op == BO_Assign) {
    Operand RHS = toOperand(lower(R), R);
    Place P = toPlace(lower(L), L);
    // A built-in assignment of class type relocates the new value in after
    // destroying the old one (CodeGenFunction::EmitSafeCxxRelocatingAssign),
    // so the old value's destructor may still use the borrows it holds.
    if (L->getType()->isRecordType() && L->getType().isDestructedType())
      emitPlaceStatement(Statement::Drop, P, BO->getOperatorLoc(), BO);
    emitAssign(P, useOf(std::move(RHS), BO), BO->getOperatorLoc(), BO);
    return Value::place(std::move(P));
  }
  if (BO->isCompoundAssignmentOp()) {
    Operand RHS = toOperand(lower(R), R);
    Place P = toPlace(lower(L), L);
    Rvalue RV;
    RV.K = Rvalue::Binary;
    RV.Opcode = BinaryOperator::getOpForCompoundAssignment(Op);
    RV.Operands.push_back(Operand::copy(P));
    RV.Operands.push_back(std::move(RHS));
    RV.Origin = BO;
    emitAssign(P, std::move(RV), BO->getOperatorLoc(), BO);
    return Value::place(std::move(P));
  }
  if (Op == BO_Comma) {
    lower(L);
    return lower(R);
  }
  if (Op == BO_LAnd || Op == BO_LOr) {
    // The operands are evaluated in blocks of their own and only decide
    // control flow; the bool result carries no lifetimes.
    Rvalue RV;
    RV.K = Rvalue::Opaque;
    return finishPrvalue(BO, std::move(RV));
  }
  if (Op == BO_PtrMemD || Op == BO_PtrMemI)
    return lowerOpaque(BO);
  Rvalue RV;
  RV.K = Rvalue::Binary;
  RV.Opcode = Op;
  RV.Operands.push_back(toOperand(lower(L), L));
  RV.Operands.push_back(toOperand(lower(R), R));
  return finishPrvalue(BO, std::move(RV));
}

Operand Builder::argument(const Expr *Arg, QualType ParamTy) {
  Value V = lower(Arg);
  // A parameter of a builtin such as __builtin_addressof is a 'void &', which
  // says nothing of the argument.
  if (!ParamTy.isNull() && ParamTy->isReferenceType() &&
      !ParamTy->getPointeeType()->isVoidType())
    return addressOf(toPlace(V, Arg), ParamTy->getPointeeType(), Arg);
  if (Arg->isGLValue())
    return addressOf(toPlace(V, Arg), Arg->getType(), Arg);
  return toOperand(V, Arg);
}

std::optional<Place> Builder::callDest(const Expr *E, bool &IsGlvalue) {
  IsGlvalue = E->isGLValue();
  if (IsGlvalue)
    return Place(newTemp(referenceTo(E), E));
  if (E->getType()->isVoidType())
    return std::nullopt;
  auto It = Targets.find(E);
  if (It != Targets.end()) {
    Place Dest = targetPlace(It->second);
    start(Dest.Local, E->getExprLoc());
    return Dest;
  }
  return Place(newTemp(E->getType(), E));
}

/// Where the scope of \p VD ends: the closing brace of its block, or the
/// statement that leaves it (return, break, continue, goto).
SourceLocation Builder::scopeEndLoc(const Stmt *Trigger,
                                    const VarDecl *VD) const {
  if (const auto *CS = dyn_cast_or_null<CompoundStmt>(Trigger))
    return CS->getRBracLoc();
  // What a coroutine does after its body has the location of its name.
  if (const auto *Coreturn = dyn_cast_or_null<CoreturnStmt>(Trigger);
      Coreturn && Coreturn->isImplicit())
    return CoroutineEnd;
  if (Trigger)
    return Trigger->getBeginLoc();
  return VD->getEndLoc();
}

static const FunctionProtoType *calleeProtoType(QualType T) {
  if (const auto *PT = T->getAs<PointerType>())
    T = PT->getPointeeType();
  else if (const auto *MPT = T->getAs<MemberPointerType>())
    T = MPT->getPointeeType();
  else if (const auto *RT = T->getAs<ReferenceType>())
    T = RT->getPointeeType();
  return T->getAs<FunctionProtoType>();
}

Value Builder::lowerCall(const CallExpr *CE) {
  Statement St;
  St.K = Statement::Call;
  St.Loc = CE->getExprLoc();
  St.Origin = CE;
  const FunctionDecl *Callee = CE->getDirectCallee();
  St.Callee = Callee;
  St.CalleeType = Callee ? Callee->getType()->getAs<FunctionProtoType>()
                         : calleeProtoType(CE->getCallee()->getType());

  ArrayRef<const Expr *> Args(CE->getArgs(), CE->getNumArgs());
  const auto *Method = dyn_cast_or_null<CXXMethodDecl>(Callee);

  if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE)) {
    const Expr *Obj = MCE->getImplicitObjectArgument();
    const auto *ME = dyn_cast<MemberExpr>(MCE->getCallee()->IgnoreParens());
    std::optional<Place> Boxed;
    if (Obj && ME && ME->isArrow())
      Boxed = boxContents(Obj);
    if (Boxed) {
      // `b->f()` on a box is `(*b).f()`; Obj is the call of operator->.
      QualType T = Obj->getType()->getAs<BorrowType>()
                       ? Obj->getType()->getAs<BorrowType>()->getPointeeType()
                       : Obj->getType()->getPointeeType();
      St.Args.push_back(addressOf(*Boxed, Method && Method->isConst()
                                              ? T.withConst()
                                              : T,
                                  Obj));
    } else if (Obj) {
      Value OV = lower(Obj);
      const Expr *From = Obj->IgnoreParenImpCasts();
      if (ME && ME->isArrow() &&
          (From->getType()->isBorrowType() ||
           (isa<CXXThisExpr>(From) && HasThis && !InAggregateDefaultInit &&
            !isLambdaCallOperator(B.Function)))) {
        // The call borrows the object, as `(*p).f()` does.
        QualType T = Obj->getType()->getPointeeType();
        St.Args.push_back(addressOf(
            pointeeOf(Obj, Obj),
            Method && Method->isConst() ? T.withConst() : T, Obj));
      } else if (ME && ME->isArrow())
        St.Args.push_back(toOperand(OV, Obj));
      else
        St.Args.push_back(addressOf(
            toPlace(OV, Obj),
            Method && Method->isConst() ? Obj->getType().withConst()
                                        : Obj->getType(),
            Obj));
    }
    if (!Callee)
      St.CalleeOperand = toOperand(lower(MCE->getCallee()), MCE->getCallee());
  } else if (isa<CXXOperatorCallExpr>(CE) && Method &&
             Method->isImplicitObjectMemberFunction() && !Args.empty()) {
    const Expr *Obj = Args.front();
    bool Assigns = Method->isCopyAssignmentOperator() ||
                   Method->isMoveAssignmentOperator();
    Place ObjPlace = toPlace(lower(Obj), Obj);
    // A trivial assignment to a whole variable that has no destructor
    // replaces its value without reading it.
    bool Overwrites = Assigns && Method->isTrivial() && ObjPlace.isLocal() &&
                      !Obj->getType().isDestructedType();
    St.Args.push_back(addressOf(
        ObjPlace,
        Method->isConst() ? Obj->getType().withConst() : Obj->getType(), Obj,
        Assigns, Overwrites));
    if (Overwrites)
      St.Overwritten = ObjPlace.Local;
    Args = Args.drop_front();
  } else if (!Callee) {
    St.CalleeOperand = toOperand(lower(CE->getCallee()), CE->getCallee());
  } else {
    lower(CE->getCallee());
  }

  const FunctionProtoType *FPT = St.CalleeType;
  for (unsigned I = 0; I < Args.size(); ++I) {
    QualType ParamTy;
    if (FPT && I < FPT->getNumParams())
      ParamTy = FPT->getParamType(I);
    St.Args.push_back(argument(Args[I], ParamTy));
  }

  if (auto It = ObjectPins.find(CE); It != ObjectPins.end())
    usePins(It->second, CE);

  bool IsGlvalue;
  St.Dest = callDest(CE, IsGlvalue);
  std::optional<Place> Dest = St.Dest;
  emit(std::move(St));
  if (!Dest)
    return Value();
  if (IsGlvalue)
    return Value::place(Dest->project(Projection::deref()));
  if (Targets.count(CE))
    return Value::written();
  return Value::operand(Operand::move(*Dest));
}

Value Builder::lowerConstruct(const CXXConstructExpr *CE) {
  // Default-initialization by a trivial default constructor leaves the
  // object uninitialized, as for a scalar declared without an initializer.
  // An empty class has nothing to leave uninitialized.
  if (const CXXConstructorDecl *Ctor = CE->getConstructor();
      Ctor->isDefaultConstructor() && Ctor->isTrivial() &&
      !CE->requiresZeroInitialization() && !Ctor->getParent()->isEmpty()) {
    auto It = Targets.find(CE);
    if (It != Targets.end()) {
      start(targetPlace(It->second).Local, CE->getExprLoc());
      return Value::written();
    }
    return Value::operand(Operand::move(Place(newTemp(CE->getType(), CE))));
  }

  Statement St;
  St.K = Statement::Call;
  St.Loc = CE->getExprLoc();
  St.Origin = CE;
  St.Callee = CE->getConstructor();
  St.CalleeType = CE->getConstructor()->getType()->getAs<FunctionProtoType>();
  const FunctionProtoType *FPT = St.CalleeType;
  for (unsigned I = 0; I < CE->getNumArgs(); ++I) {
    const Expr *Arg = CE->getArg(I);
    QualType ParamTy;
    if (FPT && I < FPT->getNumParams())
      ParamTy = FPT->getParamType(I);
    St.Args.push_back(argument(Arg, ParamTy));
  }
  bool IsGlvalue;
  St.Dest = callDest(CE, IsGlvalue);
  std::optional<Place> Dest = St.Dest;
  emit(std::move(St));
  if (Targets.count(CE))
    return Value::written();
  return Value::operand(Operand::move(*Dest));
}

//===----------------------------------------------------------------------===//
// CFG elements
//===----------------------------------------------------------------------===//

void Builder::initialize(Place Dest, const Expr *Init, bool IsReference,
                         SourceLocation Loc, const Stmt *S) {
  Value V = lower(Init);
  if (V.K == Value::Written)
    return;
  if (IsReference) {
    Rvalue RV;
    RV.K = Rvalue::AddressOf;
    RV.P = toPlace(V, Init);
    RV.Mutable = !Init->getType().isConstQualified();
    RV.Origin = Init;
    emitAssign(std::move(Dest), std::move(RV), Loc, S);
    return;
  }
  emitAssign(std::move(Dest), useOf(toOperand(V, Init), Init), Loc, S);
}

void Builder::lowerDecl(const DeclStmt *DS) {
  for (const Decl *D : DS->decls()) {
    const auto *VD = dyn_cast<VarDecl>(D);
    if (!VD)
      continue;
    if (!VD->hasLocalStorage()) {
      const Expr *Init = VD->getInit();
      if (!Init)
        continue;
      initialize(Place(localFor(VD)), Init, VD->getType()->isReferenceType(),
                 VD->getLocation(), DS);
      if (!Cur->Statements.empty() && Cur->Statements.back().Origin == DS)
        Cur->Statements.back().InitializesNonLocal = true;
      continue;
    }
    if (MatchOperandVars.count(VD)) {
      lowerMatchOperand(VD, DS);
      continue;
    }
    LocalId L = localFor(VD);
    start(L, VD->getLocation());
    if (const Expr *Init = VD->getInit())
      initialize(Place(L), Init, VD->getType()->isReferenceType(),
                 VD->getLocation(), DS);
  }
}

void Builder::lowerMatchOperand(const VarDecl *VD, const DeclStmt *DS) {
  const Expr *Init = VD->getInit();
  if (!Init)
    return;
  Place P = toPlace(lower(Init), Init);
  // The match inspects its operand as it starts, as rustc's fake read of the
  // scrutinee does, even when no arm tests or binds anything: so matching a
  // relocated object is an error. A borrow of the operand doesn't conflict
  // with the inspection, only with the tests and bindings that touch it.
  Rvalue RV;
  RV.K = Rvalue::AddressOf;
  RV.P = P;
  RV.Mutable = false;
  RV.Inspects = true;
  RV.Origin = Init;
  LocalId T = newTemp(Ctx.getPointerType(Init->getType().withConst()), Init);
  emitAssign(Place(T), std::move(RV), Init->getExprLoc(), DS);
  if (B.Locals[P.Local].K == Local::Temp &&
      llvm::none_of(P.Projections, [](const Projection &Proj) {
        return Proj.K == Projection::Deref;
      }))
    B.Locals[P.Local].IsMatched = true;
  MatchOperandPlaces[VD] = std::move(P);

  // A binding by name stands for a part of the operand for as long as it is
  // used, so the operand must not come to hold another alternative meanwhile.
  std::map<std::string, LocalId> Known;
  const SafeCxxMatchExpr *M = Matches.lookup(VD);
  for (unsigned I = 0, N = M ? M->getNumArms() : 0; I != N; ++I) {
    llvm::SmallVector<BindingDecl *, 4> Bindings;
    M->getArm(I).Pattern->collectBindings(Bindings);
    for (const BindingDecl *BD : Bindings)
      if (!SafeCxxPattern::getHoldingVar(BD) && BD->getBinding())
        if (std::optional<Place> Part = bindingPlace(BD->getBinding()))
          pinPath(*Part, Init, BindingPins[BD], &Known);
  }
}

void Builder::lowerReturn(const ReturnStmt *RS) {
  const Expr *RV = RS->getRetValue();
  if (!RV)
    return;
  if (RV->getType()->isVoidType()) {
    lower(RV);
    return;
  }
  initialize(Place(0), RV, FD->getReturnType()->isReferenceType(),
             RS->getReturnLoc(), RS);
}

void Builder::lowerInitializer(const CXXCtorInitializer *I) {
  if (!HasThis)
    return;
  Target T{Target::Member};
  T.Init = I;
  const FieldDecl *F = I->getAnyMember();
  initialize(targetPlace(T), I->getInit(),
             F && F->getType()->isReferenceType(), I->getSourceLocation(),
             nullptr);
}

/// An asm statement reads its inputs and its read-write ('+') outputs, then
/// writes every output, so an output initializes the object it names.
void Builder::lowerAsm(const GCCAsmStmt *AS) {
  SmallVector<Operand, 4> Reads;
  for (const Expr *In : AS->inputs())
    Reads.push_back(toOperand(lower(In), In));
  SmallVector<std::pair<Place, const Expr *>, 4> Outputs;
  for (unsigned I = 0, N = AS->getNumOutputs(); I != N; ++I) {
    const Expr *Out = AS->getOutputExpr(I);
    Place P = toPlace(lower(Out), Out);
    if (AS->isOutputPlusConstraint(I))
      Reads.push_back(Operand::copy(P));
    Outputs.emplace_back(std::move(P), Out);
  }
  for (auto &[P, Out] : Outputs) {
    Rvalue RV;
    RV.K = Rvalue::Opaque;
    RV.Operands.assign(Reads.begin(), Reads.end());
    RV.Origin = Out;
    emitAssign(std::move(P), std::move(RV), Out->getExprLoc(), AS);
  }
}

/// The last thing a coroutine does with its promise. After its body,
/// 'final_suspend' is called on it, and at any suspension the caller may use
/// it, so what the promise borrows must live until the coroutine ends.
void Builder::usePromise(const VarDecl *VD, SourceLocation Loc) {
  if (!Promise || VD != Promise)
    return;
  Rvalue RV;
  RV.K = Rvalue::AddressOf;
  RV.P = Place(localFor(VD));
  RV.Mutable = true;
  LocalId T = newTemp(Ctx.getPointerType(VD->getType()), nullptr);
  Statement S;
  S.K = Statement::Assign;
  S.Dest = Place(T);
  S.Value = std::move(RV);
  S.Loc = Loc;
  emit(std::move(S));
}

void Builder::lowerElement(const CFGElement &Elt) {
  switch (Elt.getKind()) {
  case CFGElement::Statement:
  case CFGElement::Constructor:
  case CFGElement::CXXRecordTypedCall: {
    const Stmt *S = Elt.castAs<CFGStmt>().getStmt();
    if (const auto *E = dyn_cast<Expr>(S)) {
      Value V = lower(E);
      if (E == CoroutineResult && !E->getType()->isVoidType())
        initialize(Place(0), E, FD->getReturnType()->isReferenceType(),
                   E->getExprLoc(), E);
      if (auto It = PinnedObjects.find(E); It != PinnedObjects.end()) {
        const CallExpr *Call = It->second;
        PinnedObjects.erase(It);
        if (V.K == Value::PlaceValue)
          pinPath(E->isGLValue() ? V.P : V.P.project(Projection::deref()), E,
                  ObjectPins[Call]);
      }
      // An expression statement reads the place it names.
      if (V.K == Value::PlaceValue && StatementExprs.contains(E) &&
          !E->getType()->isVoidType() && !E->getType()->isFunctionType()) {
        LocalId T = newTemp(E->getType(), E);
        emitAssign(Place(T), useOf(Operand::copy(V.P), E), E->getExprLoc(),
                   E);
      }
      if (auto It = MatchTemporaries.find(E); It != MatchTemporaries.end()) {
        for (const MaterializeTemporaryExpr *MTE : It->second) {
          auto T = TemporaryLocals.find(MTE);
          if (T == TemporaryLocals.end() || !EndedTemporaries.insert(MTE).second)
            continue;
          if (MTE->getType().isDestructedType()) {
            emitPlaceStatement(Statement::Drop, Place(T->second),
                               MTE->getEndLoc(), nullptr);
            DroppedTemporaries.insert(T->second);
          }
          emitPlaceStatement(Statement::StorageDead, Place(T->second),
                             MTE->getEndLoc(), nullptr);
        }
        MatchTemporaries.erase(It);
      }
    }
    else if (const auto *DS = dyn_cast<DeclStmt>(S))
      lowerDecl(DS);
    else if (const auto *RS = dyn_cast<ReturnStmt>(S))
      lowerReturn(RS);
    else if (const auto *AS = dyn_cast<GCCAsmStmt>(S))
      lowerAsm(AS);
    if (isa<ReturnStmt, CoreturnStmt>(S))
      leaveScopes(S);
    return;
  }
  case CFGElement::Initializer:
    lowerInitializer(Elt.castAs<CFGInitializer>().getInitializer());
    return;
  case CFGElement::AutomaticObjectDtor: {
    const VarDecl *VD = Elt.castAs<CFGAutomaticObjDtor>().getVarDecl();
    usePromise(VD, scopeEndLoc(
                       Elt.castAs<CFGAutomaticObjDtor>().getTriggerStmt(), VD));
    Place P(localFor(VD));
    if (VD->getType()->isReferenceType()) {
      // The destructor is the lifetime-extended temporary's.
      auto It = ExtendedTemporaries.find(VD);
      if (It == ExtendedTemporaries.end() || It->second.empty())
        return;
      P = Place(It->second.back());
    }
    emitPlaceStatement(
        Statement::Drop, std::move(P),
        scopeEndLoc(Elt.castAs<CFGAutomaticObjDtor>().getTriggerStmt(), VD),
        nullptr);
    return;
  }
  case CFGElement::LifetimeEnds: {
    const VarDecl *VD = Elt.castAs<CFGLifetimeEnds>().getVarDecl();
    SourceLocation End =
        scopeEndLoc(Elt.castAs<CFGLifetimeEnds>().getTriggerStmt(), VD);
    if (!VD->getType().isDestructedType())
      usePromise(VD, End);
    LocalId L = localFor(VD);
    if (isa<ParmVarDecl>(VD))
      if (const CXXRecordDecl *RD = VD->getType()->getAsCXXRecordDecl();
          RD && RD->hasDefinition() && !RD->hasTrivialDestructor())
        emitPlaceStatement(Statement::Drop, Place(L), End,
                           nullptr);
    emitPlaceStatement(Statement::StorageDead, Place(L), End,
                       nullptr);
    auto It = ExtendedTemporaries.find(VD);
    if (It == ExtendedTemporaries.end())
      return;
    bool Destroyed = VD->getType()->isReferenceType();
    for (LocalId T : llvm::reverse(It->second)) {
      // The CFG has a destructor only for the last temporary of a reference.
      if (!std::exchange(Destroyed, false) && !ListArrays.count(T) &&
          B.Locals[T].Type.isDestructedType())
        emitPlaceStatement(Statement::Drop, Place(T), End, nullptr);
      emitPlaceStatement(Statement::StorageDead, Place(T), End, nullptr);
    }
    return;
  }
  case CFGElement::TemporaryDtor: {
    const CXXBindTemporaryExpr *BTE =
        Elt.castAs<CFGTemporaryDtor>().getBindTemporaryExpr();
    // A temporary lowered into a variable (the increment of a loop over a
    // std2 iterator) lives on as that variable, and one lowered into a
    // member by a member initializer lives on as part of the object.
    if (auto It = Targets.find(BTE);
        It != Targets.end() &&
        (It->second.K == Target::Var || It->second.K == Target::Member))
      return;
    Value V = lower(BTE);
    if (V.K == Value::None)
      return;
    Place P = toPlace(V, BTE);
    if (P.isLocal() &&
        (DroppedTemporaries.count(P.Local) || ListArrays.count(P.Local)))
      return;
    emitPlaceStatement(Statement::Drop, P, BTE->getEndLoc(), BTE);
    return;
  }
  case CFGElement::MemberDtor: {
    if (!HasThis)
      return;
    const FieldDecl *F = Elt.castAs<CFGMemberDtor>().getFieldDecl();
    emitPlaceStatement(Statement::Drop,
                       Place(ThisLocal)
                           .project(Projection::deref())
                           .project(Projection::field(F)),
                       FD->getEndLoc(), nullptr);
    return;
  }
  case CFGElement::BaseDtor: {
    if (!HasThis)
      return;
    const CXXBaseSpecifier *BS = Elt.castAs<CFGBaseDtor>().getBaseSpecifier();
    emitPlaceStatement(
        Statement::Drop,
        Place(ThisLocal)
            .project(Projection::deref())
            .project(Projection::base(BS->getType()->getAsCXXRecordDecl())),
        FD->getEndLoc(), nullptr);
    return;
  }
  case CFGElement::FullExprCleanup:
    for (const MaterializeTemporaryExpr *MTE :
         Elt.castAs<CFGFullExprCleanup>().getExpiringMTEs()) {
      auto It = TemporaryLocals.find(MTE);
      if (It != TemporaryLocals.end() && EndedTemporaries.insert(MTE).second)
        emitPlaceStatement(Statement::StorageDead, Place(It->second),
                           MTE->getEndLoc(), nullptr);
    }
    return;
  default:
    return;
  }
}

/// The block that control passes to from \p Blk along the edge \p Succ, or
/// null if it doesn't. The CFG ties a block that ends in a noreturn call, or
/// in a throw that no handler catches, to the exit block. The exit block
/// stands for the function's return, which such a path doesn't reach.
static const CFGBlock *followedSuccessor(const CFG &Cfg, const CFGBlock *Blk,
                                         const CFGBlock::AdjacentBlock &Succ) {
  if (Blk->hasNoReturnElement())
    return nullptr;
  const CFGBlock *S = Succ.getReachableBlock();
  if (S != &Cfg.getExit())
    return S;
  if (isa_and_nonnull<CXXTryStmt>(Blk->getTerminatorStmt()))
    return nullptr;
  if (!Blk->empty())
    if (std::optional<CFGStmt> Last = Blk->back().getAs<CFGStmt>();
        Last && isa<CXXThrowExpr>(Last->getStmt()))
      return nullptr;
  return S;
}

/// Finds out how control leaves the function: B.CanReturn, B.FallsOffEnd and
/// B.FallsOffAtSwitch.
static void computeReturns(const CFG &Cfg, Body &B) {
  // Whether the exit block can be reached, if \p PastReturn is false only
  // without passing a return statement. \p Uncovered collects the switches
  // with a case for every enumerator whose missing default is on the way, or
  // is null to leave out those edges.
  auto ReachesExit = [&](bool PastReturn,
                         SmallVectorImpl<const SwitchStmt *> *Uncovered) {
    llvm::DenseSet<const CFGBlock *> Visited;
    SmallVector<const CFGBlock *, 16> Work;
    auto Add = [&](const CFGBlock *Blk) {
      if (Visited.insert(Blk).second)
        Work.push_back(Blk);
    };
    Add(&Cfg.getEntry());
    // The CFG has no edges for exceptions from calls, so handlers are
    // entered on their own.
    for (const CFGBlock *Try :
         llvm::make_range(Cfg.try_blocks_begin(), Cfg.try_blocks_end()))
      Add(Try);
    while (!Work.empty()) {
      const CFGBlock *Blk = Work.pop_back_val();
      if (Blk == &Cfg.getExit())
        return true;
      if (!PastReturn && llvm::any_of(*Blk, [](const CFGElement &E) {
            std::optional<CFGStmt> S = E.getAs<CFGStmt>();
            return S && isa<ReturnStmt, CoreturnStmt>(S->getStmt());
          }))
        continue;
      const auto *Switch =
          dyn_cast_or_null<SwitchStmt>(Blk->getTerminatorStmt());
      if (Switch && !Switch->isAllEnumCasesCovered())
        Switch = nullptr;
      // A coroutine destroyed at a suspension doesn't reach its end.
      bool Suspends =
          isa_and_nonnull<CoroutineSuspendExpr>(Blk->getTerminatorStmt());
      for (const CFGBlock::AdjacentBlock &Succ : Blk->succs()) {
        if (Suspends && &Succ != &*Blk->succ_begin())
          continue;
        const CFGBlock *S = followedSuccessor(Cfg, Blk, Succ);
        if (!S)
          continue;
        if (Switch && !isa_and_nonnull<SwitchCase>(S->getLabel())) {
          if (!Uncovered)
            continue;
          Uncovered->push_back(Switch);
        }
        Add(S);
      }
    }
    return false;
  };

  SmallVector<const SwitchStmt *, 2> Uncovered;
  B.CanReturn = ReachesExit(/*PastReturn=*/true, &Uncovered);
  Uncovered.clear();
  B.FallsOffEnd = ReachesExit(/*PastReturn=*/false, &Uncovered);
  if (B.FallsOffEnd && !Uncovered.empty() &&
      !ReachesExit(/*PastReturn=*/false, nullptr))
    B.FallsOffAtSwitch = Uncovered.front();
}

/// The statements that a coroutine runs, in order: it makes its promise and
/// the object its caller receives, suspends for the first time, runs the body
/// as written with what follows its end, and suspends for the last time. The
/// expression that makes the object is stored in \p Result.
static Stmt *coroutineStatements(ASTContext &Ctx, const CoroutineBodyStmt *S,
                                 const Expr *&Result) {
  llvm::SmallVector<Stmt *, 8> Stmts{S->getPromiseDeclStmt()};
  if (Stmt *Decl = S->getResultDecl())
    Stmts.push_back(Decl);
  if (Expr *Returned = S->getReturnValue()) {
    Stmts.push_back(Returned);
    Result = ignoreParensAndCleanups(Returned);
  }
  Stmts.push_back(S->getInitSuspendStmt());
  Stmts.push_back(S->getBody());
  if (Stmt *Handler = S->getFallthroughHandler())
    Stmts.push_back(Handler);
  Stmts.push_back(S->getFinalSuspendStmt());
  return CompoundStmt::Create(Ctx, Stmts, FPOptionsOverride(),
                              S->getBeginLoc(), S->getEndLoc());
}

bool Builder::build(Stmt *BodyStmt) {
  if (!BodyStmt)
    return false;

  // The copies a coroutine makes of its parameters, in order.
  ArrayRef<const Stmt *> ParamCopies;
  if (const auto *Coroutine = dyn_cast<CoroutineBodyStmt>(BodyStmt)) {
    B.IsCoroutine = true;
    ParamCopies = Coroutine->getParamMoves();
    Promise = Coroutine->getPromiseDecl();
    CoroutineEnd = Coroutine->getEndLoc();
    BodyStmt = coroutineStatements(Ctx, Coroutine, CoroutineResult);
    if (CoroutineResult && CoroutineResult->isPRValue() &&
        !FD->getReturnType()->isReferenceType() &&
        !CoroutineResult->getType()->isVoidType())
      setTarget(CoroutineResult, {Target::Return});
  }

  CFG::BuildOptions Opts;
  Opts.PruneTriviallyFalseEdges = true;
  Opts.PruneByComparisons = false;
  Opts.AddImplicitDtors = true;
  Opts.AddTemporaryDtors = true;
  Opts.AddLifetime = true;
  Opts.AddParameterLifetimes = true;
  Opts.AddInitializers = true;
  Opts.AddCXXDefaultInitExprInCtors = true;
  // Such a function can return, so what follows a call to it is checked.
  Opts.IgnoreAnalyzerNoReturn = true;
  // A coroutine can be destroyed wherever it is suspended, which ends the
  // borrows and the objects in scope there.
  Opts.AddCoroutineDestroyEdges = true;
  Opts.EndTemporariesAfterDtors = true;
  // An enumeration can hold values that are none of its enumerators, so a
  // switch with a case for each may still match none.
  Opts.AssumeReachableDefaultInSwitchStatements = true;
  Opts.setAllAlwaysAdd();
  std::unique_ptr<CFG> Cfg = CFG::buildCFG(FD, BodyStmt, &Ctx, Opts);
  if (!Cfg)
    return false;

  B.Function = FD;
  if (const auto *FPT = FD->getType()->getAs<FunctionProtoType>())
    SafeFunction = FPT->isSafe();
  newLocal(Local::Return, FD->getReturnType(), nullptr, nullptr);
  if (const auto *MD = dyn_cast<CXXMethodDecl>(FD);
      MD && MD->isImplicitObjectMemberFunction()) {
    ThisLocal = newLocal(Local::Param, MD->getThisType(), nullptr, nullptr);
    HasThis = true;
    B.This = ThisLocal;
  }
  for (const ParmVarDecl *P : FD->parameters())
    DeclLocals[P] = newLocal(Local::Param, P->getType(), P, nullptr);
  // A parameter and its copy are one variable: the promise's constructor is
  // given the copies, and the body names the parameters.
  if (ParamCopies.size() == FD->getNumParams())
    for (auto [Copy, P] : llvm::zip(ParamCopies, FD->parameters()))
      DeclLocals[cast<VarDecl>(cast<DeclStmt>(Copy)->getSingleDecl())] =
          DeclLocals[P];

  if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD))
    for (const CXXCtorInitializer *I : Ctor->inits()) {
      const FieldDecl *F = I->getAnyMember();
      if (I->getInit() && I->getInit()->isPRValue() &&
          !(F && F->getType()->isReferenceType())) {
        Target T{Target::Member};
        T.Init = I;
        setTarget(I->getInit(), T);
      }
      prepare(I->getInit());
    }
  prepare(BodyStmt);

  computeReturns(*Cfg, B);

  // Number blocks in reverse post-order from the entry; unreachable blocks
  // follow.
  std::vector<const CFGBlock *> Order;
  llvm::DenseMap<const CFGBlock *, BlockId> Ids;
  {
    llvm::DenseSet<const CFGBlock *> Visited;
    std::vector<const CFGBlock *> PostOrder;
    std::vector<std::pair<const CFGBlock *, CFGBlock::const_succ_iterator>>
        Stack;
    const CFGBlock *Entry = &Cfg->getEntry();
    Visited.insert(Entry);
    Stack.push_back({Entry, Entry->succ_begin()});
    while (!Stack.empty()) {
      auto &[Blk, It] = Stack.back();
      if (It == Blk->succ_end()) {
        PostOrder.push_back(Blk);
        Stack.pop_back();
        continue;
      }
      const CFGBlock *Succ = followedSuccessor(*Cfg, Blk, *It);
      ++It;
      if (Succ && Visited.insert(Succ).second)
        Stack.push_back({Succ, Succ->succ_begin()});
    }
    Order.assign(PostOrder.rbegin(), PostOrder.rend());
    for (const CFGBlock *Blk : *Cfg)
      if (!Visited.count(Blk))
        Order.push_back(Blk);
    for (BlockId I = 0; I < Order.size(); ++I)
      Ids[Order[I]] = I;
    B.Blocks.resize(Order.size());
    for (BlockId I = 0; I < Order.size(); ++I)
      B.Blocks[I].Reachable = Visited.count(Order[I]);
  }
  B.Entry = Ids[&Cfg->getEntry()];

  for (const CFGBlock *Blk : *Cfg)
    if (const auto *CO = dyn_cast_or_null<AbstractConditionalOperator>(
            Blk->getTerminatorStmt());
        CO && Blk->getTerminator().isStmtBranch() &&
        Blk->succ_size() == 2) {
      if (!Blk->succ_begin()->getReachableBlock())
        DeadArms.insert(CO->getTrueExpr()->IgnoreParens());
      if (!std::next(Blk->succ_begin())->getReachableBlock())
        DeadArms.insert(CO->getFalseExpr()->IgnoreParens());
    }

  for (const CFGBlock *Blk : Order) {
    BlockId Id = Ids[Blk];
    Cur = &B.Blocks[Id];
    // A handler starts with its variable initialized from the exception.
    if (const auto *Handler = dyn_cast_or_null<CXXCatchStmt>(Blk->getLabel());
        Handler && Handler->getExceptionDecl()) {
      LocalId L = localFor(Handler->getExceptionDecl());
      start(L, Handler->getCatchLoc());
      Rvalue Exception;
      Exception.K = Rvalue::Opaque;
      emitAssign(Place(L), std::move(Exception), Handler->getCatchLoc(),
                 Handler);
    }
    for (const CFGElement &Elt : *Blk)
      lowerElement(Elt);
    if (const Stmt *Jump = Blk->getTerminatorStmt();
        isa_and_nonnull<BreakStmt, ContinueStmt, GotoStmt>(Jump))
      leaveScopes(Jump);

    Terminator &T = B.Blocks[Id].Term;
    if (Blk == &Cfg->getExit()) {
      T.K = Terminator::Return;
      // The function's own end location isn't set until its body is
      // attached, after this check.
      T.Loc = BodyStmt->getEndLoc();
      continue;
    }
    for (const CFGBlock::AdjacentBlock &Succ : Blk->succs())
      if (const CFGBlock *S = followedSuccessor(*Cfg, Blk, Succ))
        T.Targets.push_back(Ids[S]);
    if (const Stmt *TS = Blk->getTerminatorStmt()) {
      T.Loc = TS->getBeginLoc();
      // Such a block goes to where the coroutine resumes, then to where it is
      // destroyed.
      if (isa<CoroutineSuspendExpr>(TS) && T.Targets.size() == 2 &&
          T.Targets[1] != Ids[&Cfg->getExit()])
        B.Blocks[T.Targets[1]].DestroysCoroutine = true;
    }
    if (T.Targets.empty()) {
      T.K = Terminator::Unreachable;
    } else if (T.Targets.size() == 1) {
      T.K = Terminator::Goto;
    } else {
      T.K = Terminator::Switch;
      if (const auto *Cond =
              dyn_cast_or_null<Expr>(Blk->getTerminatorCondition())) {
        auto It = Values.find(Cond);
        if (It != Values.end() && It->second.K != Value::None)
          T.Condition = toOperand(It->second, Cond);
      }
    }
  }

  // A borrow of a thread_local variable, or of a temporary that lives as long
  // as one, ends by the time the function returns.
  Cur = &B.Blocks[Ids[&Cfg->getExit()]];
  for (LocalId L = 0, E = B.Locals.size(); L != E; ++L)
    if (isThreadLocal(B.Locals[L]))
      emitPlaceStatement(Statement::StorageDead, Place(L),
                         BodyStmt->getEndLoc(), nullptr);
  return true;
}

bool clang::safecxx::mir::isThreadLocal(const Local &L) {
  if (const auto *VD = dyn_cast_or_null<VarDecl>(L.Decl))
    return L.K == Local::NonLocal && VD->getTLSKind() != VarDecl::TLS_None;
  const auto *MTE = dyn_cast_or_null<MaterializeTemporaryExpr>(L.Origin);
  return MTE && MTE->getStorageDuration() == SD_Thread;
}

// Keep this in step with Builder::lowerImpl and with the statements the CFG
// hands to the builder: it answers for both.
bool clang::safecxx::mir::isModelled(const ASTContext &Ctx, const Stmt *S) {
  const auto *E = dyn_cast<Expr>(S);
  if (!E) {
    if (const auto *DS = dyn_cast<DeclStmt>(S)) {
      // Declarations that are variables or that declare nothing to run. An
      // expansion statement is rejected by Sema where the safety feature is
      // on, with an error of its own.
      for (const Decl *D : DS->decls())
        if (!isa<VarDecl, BindingDecl, TypedefNameDecl, TagDecl, FunctionDecl,
                 UsingDecl, UsingShadowDecl, UsingDirectiveDecl,
                 UsingEnumDecl, NamespaceAliasDecl, StaticAssertDecl,
                 EmptyDecl, LabelDecl, TemplateDecl, CXXExpansionStmtDecl>(D))
          return false;
      return true;
    }
    return isa<CompoundStmt, NullStmt, IfStmt, SwitchStmt, SwitchCase,
               WhileStmt, DoStmt, ForStmt, CXXForRangeStmt, ReturnStmt,
               BreakStmt, ContinueStmt, GotoStmt, LabelStmt, AttributedStmt,
               CXXTryStmt, CXXCatchStmt, UnsafeStmt, SafeCxxPattern, AsmStmt,
               CoroutineBodyStmt, CoreturnStmt>(S);
  }

  // An expression that holds an error has been diagnosed, and the function
  // is not lowered. Outside a template, an unresolved or dependent
  // expression is what is left of one.
  if (E->containsErrors() || E->isTypeDependent() || isa<OverloadExpr>(E))
    return true;

  // A block is a function of its own.
  if (isa<DependentCoawaitExpr, BlockExpr, PseudoObjectExpr>(E))
    return false;
  if (const auto *UO = dyn_cast<UnaryOperator>(E))
    return UO->getOpcode() != UO_Coawait &&
           !((UO->getOpcode() == UO_Real || UO->getOpcode() == UO_Imag) &&
             UO->isGLValue());
  // A member reached through a pointer to member is a place the lowering
  // can't name.
  if (const auto *BO = dyn_cast<BinaryOperator>(E))
    return !(BO->isPtrMemOp() && BO->isGLValue());
  if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
    const auto *BD = dyn_cast<BindingDecl>(DRE->getDecl());
    return !BD || BD->getBinding();
  }
  if (const auto *OVE = dyn_cast<OpaqueValueExpr>(E))
    return OVE->getSourceExpr() || !OVE->isGLValue();
  // The expressions Builder::lowerImpl has a case for, and the two whose
  // lvalue is an object that lives for the whole program.
  if (isa<ParenExpr, ExprWithCleanups, ConstantExpr, CXXBindTemporaryExpr,
          SubstNonTypeTemplateParmExpr, PackIndexingExpr, StringLiteral,
          PredefinedExpr, MemberExpr, CXXThisExpr, CastExpr, CallExpr,
          CXXConstructExpr, MaterializeTemporaryExpr, ArraySubscriptExpr,
          AbstractConditionalOperator, SafeCxxMatchExpr, ChooseExpr,
          GenericSelectionExpr, CXXDefaultInitExpr, CXXDefaultArgExpr,
          InitListExpr, SafeCxxChoiceExpr, CXXParenListInitExpr, LambdaExpr,
          CXXTypeidExpr, CXXUuidofExpr, CoroutineSuspendExpr>(E))
    return true;

  // Anything else is lowered as a value read from its operands, which is
  // right only for a value all of whose inputs are operands: not for a
  // place, and not when a statement inside the expression supplies the
  // value.
  if (E->isGLValue())
    return false;
  if (stmtExprValue(E))
    return true;
  if (isa<StmtExpr>(E)) {
    llvm::SmallVector<LifetimeArg, 4> Lifetimes;
    if (!E->getType()->isDependentType())
      Ctx.collectLifetimeArgs(E->getType(), Lifetimes);
    return Lifetimes.empty();
  }
  for (const Stmt *Child : E->children())
    if (Child && !isa<Expr>(Child))
      return false;
  return true;
}

std::unique_ptr<Body> clang::safecxx::mir::buildMIR(ASTContext &Ctx,
                                                    const FunctionDecl *FD,
                                                    Stmt *FnBody) {
  auto B = std::make_unique<Body>();
  Builder Bld(Ctx, FD, *B);
  if (!Bld.build(FnBody))
    return nullptr;
  return B;
}
