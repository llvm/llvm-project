//===--- ExprSafeCxx.h - Safe C++ expressions ---------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the expression nodes that Safe C++ adds. ExprCXX.h includes
// it, so that whatever knows the C++ expressions knows these.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_EXPRSAFECXX_H
#define LLVM_CLANG_AST_EXPRSAFECXX_H

#include "clang/AST/ExprCXX.h"

namespace clang {

/// Represents a Safe C++ safe-operator, 'safe' '(' expression ')'.
///
/// The safe-operator tests whether its unevaluated operand contains no unsafe
/// operations, such as calls to functions that are not declared 'safe'. Its
/// result is a boolean constant.
class CXXSafeExpr : public Expr {
  friend class ASTStmtReader;

  Stmt *Operand;
  SourceRange Range;
  bool Value = false;

public:
  /// \p IsSafe is ignored when \p Operand is instantiation-dependent.
  CXXSafeExpr(QualType Ty, Expr *Operand, bool IsSafe, SourceLocation Keyword,
              SourceLocation RParen)
      : Expr(CXXSafeExprClass, Ty, VK_PRValue, OK_Ordinary), Operand(Operand),
        Range(Keyword, RParen),
        Value(IsSafe && !Operand->isInstantiationDependent()) {
    setDependence(computeDependence(this));
  }

  CXXSafeExpr(EmptyShell Empty) : Expr(CXXSafeExprClass, Empty) {}

  Expr *getOperand() const { return static_cast<Expr *>(Operand); }

  SourceLocation getBeginLoc() const { return Range.getBegin(); }
  SourceLocation getEndLoc() const { return Range.getEnd(); }
  SourceRange getSourceRange() const { return Range; }

  bool getValue() const { return Value; }

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == CXXSafeExprClass;
  }

  // Iterators
  child_range children() { return child_range(&Operand, &Operand + 1); }

  const_child_range children() const {
    return const_child_range(&Operand, &Operand + 1);
  }
};

/// [Safe C++] Circle's compile-time string formatting, while it depends on a
/// template parameter: 'T~string' (the name of type T) or
/// '"fmt".format(args...)' (the format string with each '{}' replaced by the
/// next argument). Once nothing is dependent, Sema replaces it with the
/// resulting string literal, so this node only appears in templates.
class SafeCxxFormatExpr final
    : public Expr,
      private llvm::TrailingObjects<SafeCxxFormatExpr, Stmt *> {
  friend class ASTStmtReader;
  friend TrailingObjects;

  /// The type named by 'T~string'; null for '.format'.
  TypeSourceInfo *TypeOperand = nullptr;
  SourceRange Range;
  /// For '.format', the format string followed by the arguments.
  unsigned NumChildren = 0;

  SafeCxxFormatExpr(QualType Ty, TypeSourceInfo *TypeOperand,
                    ArrayRef<Expr *> Children, SourceRange Range);
  SafeCxxFormatExpr(EmptyShell Empty, unsigned NumChildren)
      : Expr(SafeCxxFormatExprClass, Empty), NumChildren(NumChildren) {}

public:
  /// 'T~string'.
  static SafeCxxFormatExpr *
  CreateTypeName(const ASTContext &C, TypeSourceInfo *T, SourceRange Range);
  /// '"fmt".format(args...)'.
  static SafeCxxFormatExpr *CreateFormat(const ASTContext &C,
                                         StringLiteral *Format,
                                         ArrayRef<Expr *> Args,
                                         SourceRange Range);
  static SafeCxxFormatExpr *CreateEmpty(const ASTContext &C,
                                        unsigned NumChildren);

  bool isTypeName() const { return TypeOperand != nullptr; }
  TypeSourceInfo *getTypeOperand() const { return TypeOperand; }

  StringLiteral *getFormat() const {
    return isTypeName()
               ? nullptr
               : reinterpret_cast<StringLiteral *>(getTrailingObjects()[0]);
  }
  unsigned getNumArgs() const { return isTypeName() ? 0 : NumChildren - 1; }
  Expr **getArgs() {
    return reinterpret_cast<Expr **>(getTrailingObjects() + 1);
  }
  ArrayRef<Expr *> arguments() const {
    if (isTypeName())
      return {};
    return {reinterpret_cast<Expr *const *>(getTrailingObjects() + 1),
            getNumArgs()};
  }

  SourceLocation getBeginLoc() const { return Range.getBegin(); }
  SourceLocation getEndLoc() const { return Range.getEnd(); }
  SourceRange getSourceRange() const { return Range; }

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == SafeCxxFormatExprClass;
  }

  // Iterators
  child_range children() {
    return child_range(getTrailingObjects(),
                       getTrailingObjects() + NumChildren);
  }
  const_child_range children() const {
    return const_child_range(getTrailingObjects(),
                             getTrailingObjects() + NumChildren);
  }
};

/// [Safe C++] Circle's slice of a tuple or array, 'base.[begin:end]': an
/// unexpanded pack of the elements from 'begin' up to 'end', which a pack
/// expansion expands into 'base.i' for a tuple or 'base[i]' for an array.
/// Either bound may be omitted. A negative bound counts from one past the
/// end, so '[:-1]' is every element and '[-2:]' the last one.
///
/// The node only appears unexpanded: in a template, or in a pattern before
/// Sema expands it. Its type is dependent because each element has its own.
///
/// The alignment gives a pointer to it the three spare bits that
/// UnexpandedParameterPack's PointerUnion needs, also on a 32-bit host.
class alignas(8) SafeCxxSliceExpr : public Expr {
  friend class ASTStmtReader;

  enum { BASE, BEGIN, END, NUM_SUBEXPRS };
  Stmt *SubExprs[NUM_SUBEXPRS] = {};
  SourceLocation PeriodLoc, RBracketLoc;

public:
  SafeCxxSliceExpr(const ASTContext &C, Expr *Base, SourceLocation PeriodLoc,
                   Expr *Begin, Expr *End, SourceLocation RBracketLoc);
  explicit SafeCxxSliceExpr(EmptyShell Empty)
      : Expr(SafeCxxSliceExprClass, Empty) {}

  Expr *getBase() const { return cast<Expr>(SubExprs[BASE]); }
  /// The first bound, or null when omitted (0).
  Expr *getBegin() const { return cast_or_null<Expr>(SubExprs[BEGIN]); }
  /// The second bound, or null when omitted (the size).
  Expr *getEnd() const { return cast_or_null<Expr>(SubExprs[END]); }
  SourceLocation getPeriodLoc() const { return PeriodLoc; }
  SourceLocation getRBracketLoc() const { return RBracketLoc; }

  SourceLocation getBeginLoc() const { return getBase()->getBeginLoc(); }
  SourceLocation getEndLoc() const { return RBracketLoc; }

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == SafeCxxSliceExprClass;
  }

  // Iterators
  child_range children() {
    return child_range(SubExprs, SubExprs + NUM_SUBEXPRS);
  }
  const_child_range children() const {
    return const_child_range(SubExprs, SubExprs + NUM_SUBEXPRS);
  }
};

/// [Safe C++] Construction of a choice from one of its alternatives:
/// 'C::a(args)', or '.a(args)' where the choice type comes from the
/// initialization the expression appears in.
///
/// The expression is in one of three states:
/// - resolved: the alternative is known and its payload, if any, has been
///   initialized from the arguments; the only child is that payload;
/// - arguments as written: the alternative is known but the payload can't be
///   initialized yet (in a template); the children are the arguments;
/// - unresolved: a '.a(args)' whose choice type isn't known yet;
///   getAlternative() is null, the children are the arguments and the type is
///   the SafeCxxChoiceAlternative placeholder (or dependent).
class SafeCxxChoiceExpr final
    : public Expr,
      private llvm::TrailingObjects<SafeCxxChoiceExpr, Stmt *> {
  friend class ASTStmtReader;
  friend class ASTStmtWriter;
  friend TrailingObjects;

  ChoiceAlternativeDecl *Alt = nullptr;
  IdentifierInfo *Name = nullptr;
  SourceLocation BeginLoc, NameLoc, LParenLoc, RParenLoc;
  unsigned NumSubExprs = 0;
  bool Implicit = false;
  bool ArgsAsWritten = false;

  SafeCxxChoiceExpr(QualType Ty, ChoiceAlternativeDecl *Alt,
                    IdentifierInfo *Name, SourceLocation BeginLoc,
                    SourceLocation NameLoc, bool Implicit,
                    SourceLocation LParenLoc, ArrayRef<Expr *> SubExprs,
                    SourceLocation RParenLoc, bool ArgsAsWritten);
  SafeCxxChoiceExpr(EmptyShell Empty, unsigned NumSubExprs)
      : Expr(SafeCxxChoiceExprClass, Empty), NumSubExprs(NumSubExprs) {}

public:
  /// \p SubExprs is the initialized payload (at most one expression) when
  /// \p ArgsAsWritten is false, otherwise the arguments as written.
  static SafeCxxChoiceExpr *
  Create(const ASTContext &Ctx, QualType Ty, ChoiceAlternativeDecl *Alt,
         IdentifierInfo *Name, SourceLocation BeginLoc, SourceLocation NameLoc,
         bool Implicit, SourceLocation LParenLoc, ArrayRef<Expr *> SubExprs,
         SourceLocation RParenLoc, bool ArgsAsWritten);
  static SafeCxxChoiceExpr *CreateEmpty(const ASTContext &Ctx,
                                        unsigned NumSubExprs);

  /// \p E if it is, in parentheses or not, an '.a(args)' whose choice type
  /// isn't known yet; null otherwise.
  static SafeCxxChoiceExpr *getUnresolved(Expr *E) {
    auto *Choice = dyn_cast<SafeCxxChoiceExpr>(E->IgnoreParens());
    return Choice && !Choice->getAlternative() &&
                   Choice->getType()->isPlaceholderType()
               ? Choice
               : nullptr;
  }

  /// The alternative constructed; null while the choice type is unknown.
  ChoiceAlternativeDecl *getAlternative() const { return Alt; }
  IdentifierInfo *getName() const { return Name; }

  /// Whether this is the '.a' form rather than 'C::a'.
  bool isImplicit() const { return Implicit; }
  /// Whether the children are the arguments as written rather than the
  /// initialized payload.
  bool hasArgsAsWritten() const { return ArgsAsWritten; }
  bool hasParens() const { return LParenLoc.isValid(); }

  ArrayRef<Expr *> getSubExprs() const {
    return {reinterpret_cast<Expr *const *>(getTrailingObjects()), NumSubExprs};
  }
  /// The initialized payload of a resolved expression; null if the
  /// alternative has none.
  Expr *getPayload() const {
    assert(!ArgsAsWritten && "payload not initialized yet");
    return NumSubExprs ? getSubExprs()[0] : nullptr;
  }

  SourceLocation getNameLoc() const { return NameLoc; }
  SourceLocation getLParenLoc() const { return LParenLoc; }
  SourceLocation getRParenLoc() const { return RParenLoc; }
  SourceLocation getBeginLoc() const { return BeginLoc; }
  SourceLocation getEndLoc() const {
    return RParenLoc.isValid() ? RParenLoc : NameLoc;
  }
  SourceLocation getExprLoc() const { return NameLoc; }

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == SafeCxxChoiceExprClass;
  }

  child_range children() {
    Stmt **Begin = getTrailingObjects();
    return child_range(Begin, Begin + NumSubExprs);
  }
  const_child_range children() const {
    Stmt *const *Begin = getTrailingObjects();
    return const_child_range(Begin, Begin + NumSubExprs);
  }
};

/// [Safe C++] A pattern of a match arm.
///
/// - wildcard: '_', matches anything;
/// - binding: [mode] 'x' or [mode] 'x @ pattern', names the object matched
///   (a BindingDecl) and, with '@', also tests it against the sub-pattern.
///   The mode is how 'x' is bound to the object (see BindingMode);
/// - alternative: '.a' or '.a(pattern)', tests that a choice holds the
///   alternative 'a' and its payload against the sub-pattern;
/// - value: a literal or '(constant-expression)', tests an integral or
///   enumeration object for equality;
/// - or: 'p | q | ...', matches if any branch does;
/// - aggregate: '[p, q, ...]', tests the elements of a tuple, the elements
///   of an array or slice, or the fields of an aggregate class, in order,
///   against the element patterns. One element may be a rest pattern;
/// - rest: '..', only as an element of an aggregate or, as 'x @ ..', bound to
///   a name there. It matches however many elements the others leave;
/// - range: 'lo..hi' (half-open), 'lo..=hi' (closed), 'lo..', '..hi' or
///   '..=hi', tests an integer against constant bounds;
/// - type: '{T}' or '{T}(pattern)', tests that a choice holds any
///   alternative whose payload has type T, and that payload against the
///   sub-pattern.
///
/// A pattern is first built as written; Sema then resolves it against the
/// type it matches, setting the binding and alternative declarations and
/// converting value and range expressions to that type. A type pattern is
/// resolved to an or-pattern of the alternatives it names, each with its own
/// copy of the sub-pattern; that pattern stands in for the type pattern in
/// tests, bindings and exhaustiveness, while the type pattern keeps the
/// sub-pattern as written as its child. Patterns in a match
/// whose operand is type-dependent stay as written. The tests themselves are
/// expressions built by Sema for each arm (SafeCxxMatchExpr::getArmCond).
class SafeCxxPattern final
    : public Stmt,
      private llvm::TrailingObjects<SafeCxxPattern, Stmt *> {
  friend class ASTStmtReader;
  friend class ASTStmtWriter;
  friend TrailingObjects;

public:
  enum PatternKind {
    Wildcard,
    Binding,
    Alternative,
    Value,
    Or,
    Aggregate,
    Range,
    Type,
    Rest
  };

  /// How a binding names the object it matches, as in Circle:
  /// - BindDefault 'x': the object itself, with its declared type;
  /// - BindReference '&x': the object, as an lvalue reference;
  /// - BindBorrow '^x': a borrow of the object, const if the object is;
  /// - BindConstBorrow '^const x': a shared borrow of the object;
  /// - BindCopy 'cpy x': a copy of the object;
  /// - BindRelocate 'rel x': the object, relocated out of the operand.
  /// The last four are variables of their own (holding variables, as for
  /// tuple-like structured bindings), initialized when the arm's test passes,
  /// before its guard.
  enum BindingMode {
    BindDefault,
    BindReference,
    BindBorrow,
    BindConstBorrow,
    BindCopy,
    BindRelocate
  };

private:
  PatternKind Kind;
  BindingMode Mode = BindDefault;
  IdentifierInfo *Name = nullptr;
  /// The BindingDecl of a binding, the ChoiceAlternativeDecl of a resolved
  /// alternative.
  ValueDecl *D = nullptr;
  /// The type of a type pattern.
  TypeSourceInfo *TInfo = nullptr;
  /// The or-pattern a type pattern is resolved to; null until resolved.
  SafeCxxPattern *Resolved = nullptr;
  /// Loc is the '_' of a wildcard, the '.' of an alternative, the mode (or
  /// else the name) of a binding, the '[' of an aggregate, the '..' of a
  /// range or rest pattern and the '{' of a type pattern; NameLoc is the name
  /// of a binding or alternative, or the '}' of a type pattern. LParenLoc and
  /// RParenLoc are the brackets of an aggregate, or the parentheses of an
  /// alternative or type pattern.
  SourceLocation Loc, NameLoc, AtLoc, LParenLoc, RParenLoc;
  /// The bounds a range has; its children are the lower bound, if it has
  /// one, then the upper bound, if it has one.
  bool HasLower = false, HasUpper = false, Inclusive = false;
  unsigned NumChildren;

  SafeCxxPattern(PatternKind Kind, IdentifierInfo *Name, SourceLocation Loc,
                 SourceLocation NameLoc, SourceLocation AtLoc,
                 SourceLocation LParenLoc, ArrayRef<Stmt *> Children,
                 SourceLocation RParenLoc);
  SafeCxxPattern(EmptyShell Empty, unsigned NumChildren)
      : Stmt(SafeCxxPatternClass, Empty), Kind(Wildcard),
        NumChildren(NumChildren) {}

  static void *allocate(const ASTContext &C, unsigned NumChildren);

public:
  static SafeCxxPattern *CreateWildcard(const ASTContext &C,
                                        SourceLocation Loc);
  /// \p ModeLoc is the first token of the mode, invalid for BindDefault;
  /// \p Sub is the pattern after '@', or null.
  static SafeCxxPattern *
  CreateBinding(const ASTContext &C, BindingMode Mode, SourceLocation ModeLoc,
                IdentifierInfo *Name, SourceLocation NameLoc,
                SourceLocation AtLoc, SafeCxxPattern *Sub);
  /// \p Loc is the '.'; \p Sub is the payload pattern, or null.
  static SafeCxxPattern *
  CreateAlternative(const ASTContext &C, SourceLocation DotLoc,
                    IdentifierInfo *Name, SourceLocation NameLoc,
                    SourceLocation LParenLoc, SafeCxxPattern *Sub,
                    SourceLocation RParenLoc);
  static SafeCxxPattern *CreateRest(const ASTContext &C,
                                    SourceLocation DotDotLoc);
  static SafeCxxPattern *CreateValue(const ASTContext &C, Expr *E);
  static SafeCxxPattern *CreateOr(const ASTContext &C,
                                  ArrayRef<SafeCxxPattern *> Branches);
  static SafeCxxPattern *CreateAggregate(const ASTContext &C,
                                         SourceLocation LSquareLoc,
                                         ArrayRef<SafeCxxPattern *> Elements,
                                         SourceLocation RSquareLoc);
  /// \p Lower and \p Upper are the bounds, either of which may be null;
  /// \p Inclusive is whether the upper bound is ('..=').
  static SafeCxxPattern *CreateRange(const ASTContext &C, Expr *Lower,
                                     SourceLocation DotDotLoc, bool Inclusive,
                                     Expr *Upper);
  /// \p Sub is the pattern in the parentheses after '{T}', or null.
  static SafeCxxPattern *
  CreateType(const ASTContext &C, SourceLocation LBraceLoc,
             TypeSourceInfo *TInfo, SourceLocation RBraceLoc,
             SourceLocation LParenLoc, SafeCxxPattern *Sub,
             SourceLocation RParenLoc);
  static SafeCxxPattern *CreateEmpty(const ASTContext &C, unsigned NumChildren);

  PatternKind getPatternKind() const { return Kind; }
  bool isBinding() const { return Kind == Binding; }
  bool isAlternative() const { return Kind == Alternative; }
  bool isOr() const { return Kind == Or; }
  bool isAggregate() const { return Kind == Aggregate; }
  bool isRange() const { return Kind == Range; }
  bool isType() const { return Kind == Type; }
  bool isRest() const { return Kind == Rest; }
  /// Whether this is an element of an aggregate that matches the elements
  /// the others leave: '..' or 'x @ ..'.
  bool isRestElement() const {
    return isRest() ||
           (isBinding() && getSubPattern() && getSubPattern()->isRest());
  }

  /// The mode of a binding (BindDefault for other patterns).
  BindingMode getBindingMode() const { return Mode; }
  /// Whether a binding of mode \p M is a variable of its own.
  static bool hasHoldingVar(BindingMode M) {
    return M != BindDefault && M != BindReference;
  }
  /// The spelling of mode \p M, empty for BindDefault.
  static StringRef getBindingModeSpelling(BindingMode M);
  /// The holding variable of match binding \p BD, or null if it names a
  /// subobject of the match's operand.
  static VarDecl *getHoldingVar(const BindingDecl *BD);

  /// The name of a binding or alternative.
  IdentifierInfo *getName() const { return Name; }
  /// The name of a binding, or the name after the '.' of an alternative.
  SourceLocation getNameLoc() const { return NameLoc; }
  /// The '.' of an alternative.
  SourceLocation getDotLoc() const {
    return Kind == Alternative ? Loc : SourceLocation();
  }
  SourceLocation getAtLoc() const { return AtLoc; }
  SourceLocation getLParenLoc() const { return LParenLoc; }
  SourceLocation getRParenLoc() const { return RParenLoc; }

  /// The declaration a binding introduces; null until resolved.
  BindingDecl *getBindingDecl() const;
  void setBindingDecl(BindingDecl *BD);
  /// The alternative an alternative pattern tests for; null until resolved.
  ChoiceAlternativeDecl *getAlternative() const;
  void setAlternative(ChoiceAlternativeDecl *Alt);

  /// The pattern after '@' of a binding or in the parentheses of an
  /// alternative or type pattern, as written; null if there is none.
  SafeCxxPattern *getSubPattern() const {
    return (Kind == Binding || Kind == Alternative || Kind == Type) &&
                   NumChildren
               ? static_cast<SafeCxxPattern *>(getTrailingObjects()[0])
               : nullptr;
  }

  /// The lower bound of a range, or null if it has none.
  Expr *getLower() const {
    assert(Kind == Range);
    return HasLower ? reinterpret_cast<Expr *>(getTrailingObjects()[0])
                    : nullptr;
  }
  /// The upper bound of a range, or null if it has none.
  Expr *getUpper() const {
    assert(Kind == Range);
    return HasUpper ? reinterpret_cast<Expr *>(getTrailingObjects()[HasLower])
                    : nullptr;
  }
  void setLower(Expr *E) {
    assert(Kind == Range && HasLower);
    getTrailingObjects()[0] = E;
  }
  void setUpper(Expr *E) {
    assert(Kind == Range && HasUpper);
    getTrailingObjects()[HasLower] = E;
  }
  /// Whether a range includes its upper bound ('..=').
  bool isInclusive() const { return Inclusive; }
  /// The '..' or '..=' of a range.
  SourceLocation getDotDotLoc() const {
    return Kind == Range ? Loc : SourceLocation();
  }
  /// Whether this is a value or range pattern, whose children are
  /// expressions rather than patterns.
  bool hasExprChildren() const { return Kind == Value || Kind == Range; }

  /// The type a type pattern names.
  TypeSourceInfo *getTypeSourceInfo() const { return TInfo; }
  /// The or-pattern of alternatives a type pattern is resolved to; null
  /// until resolved.
  SafeCxxPattern *getResolvedPattern() const { return Resolved; }
  void setResolvedPattern(SafeCxxPattern *P) {
    assert(Kind == Type);
    Resolved = P;
  }
  /// The expression of a value pattern: as written, or converted to the
  /// matched type once resolved.
  Expr *getValue() const {
    assert(Kind == Value);
    return reinterpret_cast<Expr *>(getTrailingObjects()[0]);
  }
  void setValue(Expr *E) {
    assert(Kind == Value);
    getTrailingObjects()[0] = reinterpret_cast<Stmt *>(E);
  }
  ArrayRef<SafeCxxPattern *> getBranches() const {
    assert(Kind == Or);
    return {reinterpret_cast<SafeCxxPattern *const *>(getTrailingObjects()),
            NumChildren};
  }
  /// The element patterns of an aggregate, in order.
  ArrayRef<SafeCxxPattern *> getElements() const {
    assert(Kind == Aggregate);
    return {reinterpret_cast<SafeCxxPattern *const *>(getTrailingObjects()),
            NumChildren};
  }

  /// Appends the bindings the pattern declares in its arm, outermost first.
  /// An or-pattern's are its first branch's, which are bound to the binding
  /// of the branch that matches.
  void collectBindings(SmallVectorImpl<BindingDecl *> &Out) const;

  SourceLocation getBeginLoc() const LLVM_READONLY;
  SourceLocation getEndLoc() const LLVM_READONLY;

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == SafeCxxPatternClass;
  }

  child_range children() {
    Stmt **Begin = getTrailingObjects();
    return child_range(Begin, Begin + NumChildren);
  }
  const_child_range children() const {
    Stmt *const *Begin = getTrailingObjects();
    return const_child_range(Begin, Begin + NumChildren);
  }
};

/// [Safe C++] A match expression:
///
///   match ( operand ) [-> type] {
///     pattern [if guard] => [unsafe] expression ; ...
///   }
///   match ( operand ; pattern [if guard] )
///
/// The operand initializes an implicit reference variable (an unnamed
/// DecompositionDecl with no bindings, held in a DeclStmt) that the arms'
/// tests and bindings refer to. Each arm has its pattern, the test Sema built
/// from it (null if the pattern matches anything), an optional guard and the
/// expression evaluated when it is chosen. Arms are tried in order. The
/// second form is a boolean test with a single arm and no expression.
///
/// While the operand is type-dependent, the variable's type is dependent,
/// its initializer is the operand as written, and the arms have no tests.
class SafeCxxMatchExpr final
    : public Expr,
      private llvm::TrailingObjects<SafeCxxMatchExpr, Stmt *, SourceLocation> {
  friend class ASTStmtReader;
  friend class ASTStmtWriter;
  friend TrailingObjects;

  // The operand and the parts of each arm, then each arm's 'unsafe' location.
  enum { PatternOffset, CondOffset, GuardOffset, BodyOffset, StmtsPerArm };
  size_t numTrailingObjects(OverloadToken<Stmt *>) const {
    return 1 + NumArms * StmtsPerArm;
  }

  TypeSourceInfo *ResultTypeInfo = nullptr;
  SourceLocation MatchLoc, LParenLoc, RParenLoc, ArrowLoc, LBraceLoc, RBraceLoc;
  unsigned NumArms = 0;
  bool Concise = false;

  SafeCxxMatchExpr(QualType Ty, ExprValueKind VK, SourceLocation MatchLoc,
                   SourceLocation LParenLoc, Stmt *Operand,
                   SourceLocation RParenLoc, SourceLocation ArrowLoc,
                   TypeSourceInfo *ResultTypeInfo, SourceLocation LBraceLoc,
                   unsigned NumArms, bool Concise, SourceLocation RBraceLoc);
  SafeCxxMatchExpr(EmptyShell Empty, unsigned NumArms)
      : Expr(SafeCxxMatchExprClass, Empty), NumArms(NumArms) {}

public:
  struct Arm {
    SafeCxxPattern *Pattern;
    Expr *Cond;
    Expr *Guard;
    Expr *Body;
    /// The 'unsafe' before the body, which allows unsafe operations in it;
    /// invalid if there is none.
    SourceLocation UnsafeLoc;
  };

  /// \p Operand is the DeclStmt declaring the operand variable. A concise
  /// match has one arm, without a body, and no braces.
  static SafeCxxMatchExpr *
  Create(const ASTContext &C, QualType Ty, ExprValueKind VK,
         SourceLocation MatchLoc, SourceLocation LParenLoc, Stmt *Operand,
         SourceLocation RParenLoc, SourceLocation ArrowLoc,
         TypeSourceInfo *ResultTypeInfo, SourceLocation LBraceLoc,
         ArrayRef<Arm> Arms, bool Concise, SourceLocation RBraceLoc);
  static SafeCxxMatchExpr *CreateEmpty(const ASTContext &C, unsigned NumArms);

  /// The operand: the initializer of the operand variable.
  Expr *getOperand() const;
  /// The operand as written: getOperand() without the mutable-context
  /// marker that Sema places, at the match keyword, around an lvalue that
  /// may be mutated only through 'mut'.
  Expr *getWrittenOperand() const;
  /// Whether the initializer of the operand variable \p Var has that
  /// marker: the operand is mutated only through 'mut', so borrow and
  /// reference bindings are const.
  static bool isOperandImplicitlyConst(const DecompositionDecl *Var);
  /// The return, break or continue statement that the arm expression
  /// \p Body is ('=> return x;'), or null. Such an arm is a statement
  /// expression that holds only that statement.
  static const Stmt *getArmJump(const Expr *Body);
  /// The block of a block arm ('=> { ... }'), a statement expression whose
  /// last statement doesn't complete, so that the arm has no value; or
  /// null.
  static const CompoundStmt *getDivergingArmBlock(const Expr *Body);
  /// Whether the arm expression \p Body never completes: a throw, a call to
  /// a [[noreturn]] function, a jump (getArmJump) or a block arm whose last
  /// statement doesn't complete (getDivergingArmBlock). Such an arm takes
  /// no part in the match's result type.
  static bool armDiverges(const Expr *Body);
  /// The variable the operand initializes.
  DecompositionDecl *getOperandVar() const;
  /// The DeclStmt declaring getOperandVar().
  DeclStmt *getOperandDeclStmt() const;

  bool isConcise() const { return Concise; }
  /// The type written after '->', or null.
  TypeSourceInfo *getResultTypeInfo() const { return ResultTypeInfo; }

  unsigned getNumArms() const { return NumArms; }
  Arm getArm(unsigned I) const {
    assert(I < NumArms);
    Stmt *const *S = getTrailingObjects<Stmt *>() + 1 + I * StmtsPerArm;
    return {cast<SafeCxxPattern>(S[PatternOffset]),
            cast_or_null<Expr>(S[CondOffset]),
            cast_or_null<Expr>(S[GuardOffset]),
            cast_or_null<Expr>(S[BodyOffset]),
            getTrailingObjects<SourceLocation>()[I]};
  }
  SafeCxxPattern *getArmPattern(unsigned I) const { return getArm(I).Pattern; }
  /// The test of an arm's pattern; null if it matches anything, or while the
  /// operand or a value in the pattern is dependent.
  Expr *getArmCond(unsigned I) const { return getArm(I).Cond; }
  Expr *getArmGuard(unsigned I) const { return getArm(I).Guard; }
  /// The expression an arm evaluates; null in a concise match.
  Expr *getArmBody(unsigned I) const { return getArm(I).Body; }
  /// Whether 'unsafe' comes before an arm's body.
  bool isArmUnsafe(unsigned I) const { return getArm(I).UnsafeLoc.isValid(); }

  SourceLocation getMatchLoc() const { return MatchLoc; }
  SourceLocation getLParenLoc() const { return LParenLoc; }
  SourceLocation getRParenLoc() const { return RParenLoc; }
  SourceLocation getArrowLoc() const { return ArrowLoc; }
  SourceLocation getLBraceLoc() const { return LBraceLoc; }
  SourceLocation getRBraceLoc() const { return RBraceLoc; }
  SourceLocation getBeginLoc() const { return MatchLoc; }
  SourceLocation getEndLoc() const { return Concise ? RParenLoc : RBraceLoc; }
  SourceLocation getExprLoc() const { return MatchLoc; }

  static bool classof(const Stmt *T) {
    return T->getStmtClass() == SafeCxxMatchExprClass;
  }

  child_range children() {
    Stmt **Begin = getTrailingObjects<Stmt *>();
    return child_range(Begin, Begin + 1 + NumArms * StmtsPerArm);
  }
  const_child_range children() const {
    Stmt *const *Begin = getTrailingObjects<Stmt *>();
    return const_child_range(Begin, Begin + 1 + NumArms * StmtsPerArm);
  }
};

/// [Safe C++] If \p E is a tuple expression, `(a, b)`, `(a, )` or `(,)`, the
/// init list of its elements as written; otherwise null. Sema represents a
/// tuple expression as the list-initialization of its tuple type,
/// `(A, B){a, b}` (a CXXFunctionalCastExpr, or a CXXUnresolvedConstructExpr
/// while an element is dependent), whose type and braces are both located at
/// the '(', which no written expression can be.
const InitListExpr *getSafeCxxTupleExprElements(const Expr *E);

} // namespace clang

#endif // LLVM_CLANG_AST_EXPRSAFECXX_H
