//===--- SemaSafeCxx.cpp - Semantic analysis for Safe C++ -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the Safe C++ extensions
// (P3390): the safe-operator, the safe-specifier condition, unsafe blocks, and
// the checks on operations that are not allowed in a safe context.
//
//===----------------------------------------------------------------------===//

#include "TreeTransform.h"
#include "TypeLocBuilder.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/EvaluatedExprVisitor.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Analysis/Analyses/SafeCxx/BorrowCheck.h"
#include "clang/Analysis/Analyses/SafeCxx/InitAnalysis.h"
#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/Analysis/Analyses/SafeCxx/PoloniusFacts.h"
#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/EnterExpressionEvaluationContext.h"
#include "clang/Sema/Initialization.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/ScopeInfo.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/Template.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/ConvertUTF.h"
#include "llvm/Support/SaveAndRestore.h"
#include <deque>
#include <functional>

using namespace clang;

/// Returns whether calling a function of type \p FPT is allowed in a safe
/// context.
static bool isSafeFunctionType(const FunctionProtoType *FPT) {
  return FPT && FPT->isSafe();
}

/// Returns whether the builtin \p BuiltinID is allowed in a safe context: it
/// has no undefined behaviour for any argument, and neither dereferences nor
/// offsets pointers. Builtins such as __builtin_abs and __builtin_clz are
/// missing because some arguments are undefined (INT_MIN, zero).
static bool isSafeBuiltin(unsigned BuiltinID) {
  switch (BuiltinID) {
  // Hints and queries with no run-time effect.
  case Builtin::BI__builtin_expect:
  case Builtin::BI__builtin_expect_with_probability:
  case Builtin::BI__builtin_constant_p:
  case Builtin::BI__builtin_is_constant_evaluated:
  // Taking an address is safe; using the pointer is what is checked.
  case Builtin::BI__builtin_addressof:
  case Builtin::BIaddressof:
  case Builtin::BI__addressof:
  // Casts to references, with no run-time effect.
  case Builtin::BImove:
  case Builtin::BIforward:
  case Builtin::BIas_const:
  case Builtin::BImove_if_noexcept:
  case Builtin::BIforward_like:
  // Terminates the program in a defined way.
  case Builtin::BI__builtin_trap:
  // Bit manipulation defined for every value.
  case Builtin::BI__builtin_popcount:
  case Builtin::BI__builtin_popcountl:
  case Builtin::BI__builtin_popcountll:
  case Builtin::BI__builtin_popcountg:
  case Builtin::BI__builtin_parity:
  case Builtin::BI__builtin_parityl:
  case Builtin::BI__builtin_parityll:
  case Builtin::BI__builtin_bswap16:
  case Builtin::BI__builtin_bswap32:
  case Builtin::BI__builtin_bswap64:
  case Builtin::BI__builtin_rotateleft8:
  case Builtin::BI__builtin_rotateleft16:
  case Builtin::BI__builtin_rotateleft32:
  case Builtin::BI__builtin_rotateleft64:
  case Builtin::BI__builtin_rotateright8:
  case Builtin::BI__builtin_rotateright16:
  case Builtin::BI__builtin_rotateright32:
  case Builtin::BI__builtin_rotateright64:
  // Floating point, defined for every value including NaN and infinity.
  case Builtin::BI__builtin_isnan:
  case Builtin::BI__builtin_isinf:
  case Builtin::BI__builtin_isfinite:
  case Builtin::BI__builtin_signbit:
  case Builtin::BI__builtin_signbitf:
  case Builtin::BI__builtin_signbitl:
  case Builtin::BI__builtin_fabs:
  case Builtin::BI__builtin_fabsf:
  case Builtin::BI__builtin_fabsl:
  case Builtin::BI__builtin_sqrt:
  case Builtin::BI__builtin_sqrtf:
  case Builtin::BI__builtin_sqrtl:
  case Builtin::BI__builtin_huge_val:
  case Builtin::BI__builtin_huge_valf:
  case Builtin::BI__builtin_huge_vall:
  case Builtin::BI__builtin_inf:
  case Builtin::BI__builtin_inff:
  case Builtin::BI__builtin_infl:
  case Builtin::BI__builtin_copysign:
  case Builtin::BI__builtin_copysignf:
  case Builtin::BI__builtin_copysignl:
  case Builtin::BI__builtin_fmin:
  case Builtin::BI__builtin_fminf:
  case Builtin::BI__builtin_fminl:
  case Builtin::BI__builtin_fmax:
  case Builtin::BI__builtin_fmaxf:
  case Builtin::BI__builtin_fmaxl:
  case Builtin::BI__builtin_floor:
  case Builtin::BI__builtin_floorf:
  case Builtin::BI__builtin_floorl:
  case Builtin::BI__builtin_ceil:
  case Builtin::BI__builtin_ceilf:
  case Builtin::BI__builtin_ceill:
  case Builtin::BI__builtin_trunc:
  case Builtin::BI__builtin_truncf:
  case Builtin::BI__builtin_truncl:
  case Builtin::BI__builtin_round:
  case Builtin::BI__builtin_roundf:
  case Builtin::BI__builtin_roundl:
    return true;
  default:
    return false;
  }
}

/// Returns whether \p Name is a function of <cmath> that is defined for every
/// value of its parameters. Missing are the ones that write through a pointer
/// (frexp, modf, remquo, nan's reading one) and lgamma, which writes the
/// global signgam.
static bool isSafeMathName(StringRef Name) {
  return llvm::StringSwitch<bool>(Name)
      .Cases({"abs", "fabs", "sqrt", "cbrt", "hypot", "pow", "fma"}, true)
      .Cases({"floor", "ceil", "trunc", "round", "rint", "nearbyint"}, true)
      .Cases({"lround", "llround", "lrint", "llrint"}, true)
      .Cases({"fmod", "remainder", "fmin", "fmax", "fdim"}, true)
      .Cases({"exp", "exp2", "expm1", "log", "log2", "log10", "log1p"}, true)
      .Cases({"sin", "cos", "tan", "asin", "acos", "atan", "atan2"}, true)
      .Cases({"sinh", "cosh", "tanh", "asinh", "acosh", "atanh"}, true)
      .Cases({"erf", "erfc", "tgamma"}, true)
      .Cases({"copysign", "nextafter", "nexttoward"}, true)
      .Cases({"ldexp", "scalbn", "scalbln", "ilogb", "logb"}, true)
      .Default(false);
}

/// Returns whether \p T is one of the result types of the operator '<=>', such
/// as std::strong_ordering, which are values.
static bool isComparisonCategory(QualType T) {
  const CXXRecordDecl *RD = T.getNonReferenceType()->getAsCXXRecordDecl();
  if (!RD || !RD->isInStdNamespace() || !RD->getDeclName().isIdentifier())
    return false;
  return llvm::StringSwitch<bool>(RD->getName())
      .Cases({"partial_ordering", "weak_ordering", "strong_ordering"}, true)
      .Default(false);
}

/// Returns whether \p T is the class that the operators of the comparison
/// categories use for the literal zero, in libstdc++, libc++ and Microsoft's
/// library. Its constructor accepts nothing else.
static bool isComparisonLiteralZero(QualType T) {
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD || !RD->getDeclName().isIdentifier())
    return false;
  return RD->getName() == "__literal_zero" ||
         RD->getName() == "_CmpUnspecifiedParam" ||
         RD->getName() == "_Literal_zero";
}

/// Returns whether \p FD compares or converts a comparison category, or tests
/// one against the literal zero.
static bool isComparisonCategoryFunction(const FunctionDecl *FD) {
  if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD))
    return isComparisonLiteralZero(
        Ctor->getThisType()->getPointeeType().getUnqualifiedType());
  if (const auto *Conv = dyn_cast<CXXConversionDecl>(FD))
    return isComparisonCategory(Conv->getThisType()->getPointeeType()) &&
           isComparisonCategory(Conv->getConversionType());
  if (isa<CXXMethodDecl>(FD) || !FD->getNumParams())
    return false;
  bool SawCategory = false;
  for (const ParmVarDecl *P : FD->parameters()) {
    if (isComparisonCategory(P->getType()))
      SawCategory = true;
    else if (!isComparisonLiteralZero(P->getType()))
      return false;
  }
  return SawCategory && (FD->isOverloadedOperator() ||
                         llvm::StringSwitch<bool>(FD->getName())
                             .Cases({"is_eq", "is_neq", "is_lt"}, true)
                             .Cases({"is_lteq", "is_gt", "is_gteq"}, true)
                             .Default(false));
}

/// Whether \p RD is the class \p Name of the standard library, or a
/// specialization of it.
static bool isStdClass(const CXXRecordDecl *RD, StringRef Name) {
  return RD && RD->isInStdNamespace() && RD->getDeclName().isIdentifier() &&
         RD->getName() == Name;
}

/// Whether \p FD is a member of <coroutine>'s classes that only answers a
/// constant or copies a handle. A handle is a pointer to a coroutine: it can
/// be copied, but resuming or destroying the coroutine is unsafe.
static bool isSafeCoroutineFunction(const FunctionDecl *FD) {
  const auto *MD = dyn_cast<CXXMethodDecl>(FD);
  if (!MD)
    return false;
  const CXXRecordDecl *RD = MD->getParent();
  if (isStdClass(RD, "suspend_always") || isStdClass(RD, "suspend_never"))
    return true;
  if (!isStdClass(RD, "coroutine_handle"))
    return false;
  if (isa<CXXConstructorDecl, CXXConversionDecl>(MD))
    return true;
  return MD->getDeclName().isIdentifier() &&
         MD->getName() == "address";
}

/// Returns whether \p FD is a function of the C++ standard library that a safe
/// context may call although it isn't declared 'safe': every call is free of
/// undefined behaviour, for every argument. It takes and returns numbers or
/// std::byte, or ends the program. The function's type stays as the library
/// declares it.
static bool isSafeStdFunction(Sema &S, const FunctionDecl *FD) {
  const FunctionDecl *First = FD->getCanonicalDecl();
  if (!S.getSourceManager().isInSystemHeader(First->getLocation()))
    return false;
  if (isComparisonCategoryFunction(FD) || isSafeCoroutineFunction(FD))
    return true;

  const DeclContext *DC = First->getDeclContext()->getRedeclContext();
  bool InNumericLimits = false;
  if (const auto *RD = dyn_cast<CXXRecordDecl>(DC)) {
    InNumericLimits = RD->getDeclName().isIdentifier() &&
                      RD->getName() == "numeric_limits";
    DC = RD->getDeclContext()->getRedeclContext();
    if (!InNumericLimits || !cast<CXXMethodDecl>(FD)->isStatic())
      return false;
  }
  // libc++ declares its <cmath> functions in std::__math.
  if (const auto *NS = dyn_cast<NamespaceDecl>(DC);
      NS && NS->getDeclName().isIdentifier() && NS->getName() == "__math")
    DC = NS->getParent()->getRedeclContext();
  // Whether it is a member of std, rather than of the global namespace, where
  // the C library declares its functions.
  bool InStd = DC->isStdNamespace();
  if (!InStd && !DC->isTranslationUnit())
    return false;

  auto IsNumber = [](QualType T) {
    return T->isArithmeticType() && !T->isAnyComplexType();
  };
  QualType Result = FD->getReturnType();
  bool TakesNumbers = llvm::all_of(FD->parameters(), [&](const ParmVarDecl *P) {
    return IsNumber(P->getType());
  });
  auto IsByte = [](QualType T) { return T->isStdByteType(); };
  bool TakesBytes = FD->getNumParams() &&
                    llvm::all_of(FD->parameters(), [&](const ParmVarDecl *P) {
                      return IsByte(P->getType());
                    });

  if (InStd && TakesBytes && IsByte(Result)) {
    // Not '<<' and '>>', which leave a count out of range undefined.
    OverloadedOperatorKind Op = FD->getOverloadedOperator();
    return Op == OO_Pipe || Op == OO_Amp || Op == OO_Caret || Op == OO_Tilde;
  }
  if (!FD->getDeclName().isIdentifier())
    return false;
  StringRef Name = FD->getName();
  if (InStd && TakesBytes)
    return Name == "to_integer" && IsNumber(Result);

  if (InNumericLimits)
    return !FD->getNumParams();
  // These end the program in a defined way.
  if (!FD->getNumParams() && FD->isNoReturn())
    return Name == "abort" || (InStd && Name == "terminate");
  if (Name == "_Exit")
    return FD->isNoReturn();
  if (!TakesNumbers || !IsNumber(Result))
    return false;

  // The absolute value of the lowest integer doesn't fit.
  if (Name == "abs")
    return Result->isFloatingType();
  if (isSafeMathName(Name))
    return true;
  // The C functions for float and long double, such as sqrtf and sqrtl.
  if ((Name.ends_with("f") || Name.ends_with("l")) &&
      isSafeMathName(Name.drop_back()))
    return true;
  if (llvm::StringSwitch<bool>(Name)
          .Cases({"isnan", "isinf", "isfinite", "isnormal", "signbit"}, true)
          .Cases({"fpclassify", "isunordered", "isgreater", "isless"}, true)
          .Cases({"isgreaterequal", "islessequal", "islessgreater"}, true)
          .Default(false))
    return true;
  // Not bit_ceil, whose result may not be representable.
  return InStd && llvm::StringSwitch<bool>(Name)
                      .Cases({"lerp", "midpoint", "byteswap"}, true)
                      .Cases({"popcount", "has_single_bit"}, true)
                      .Cases({"countl_zero", "countl_one"}, true)
                      .Cases({"countr_zero", "countr_one"}, true)
                      .Cases({"bit_width", "bit_floor", "rotl", "rotr"}, true)
                      .Cases({"cmp_equal", "cmp_not_equal"}, true)
                      .Cases({"cmp_less", "cmp_greater"}, true)
                      .Cases({"cmp_less_equal", "cmp_greater_equal"}, true)
                      .Cases({"in_range", "is_constant_evaluated"}, true)
                      .Default(false);
}

/// Returns whether \p CE is the call that a failed 'assert' makes, which
/// prints its arguments and ends the program. Called by name, the function
/// could be given any pointers.
static bool isFailedAssert(Sema &S, const CallExpr *CE,
                           const FunctionDecl *FD) {
  if (!FD->getDeclName().isIdentifier() || !FD->isExternC() ||
      !FD->isNoReturn() ||
      !S.getSourceManager().isInSystemHeader(
          FD->getCanonicalDecl()->getLocation()))
    return false;
  StringRef Name = FD->getName();
  if (Name != "__assert_fail" && Name != "__assert_rtn" && Name != "__assert")
    return false;
  return llvm::all_of(CE->arguments(), [](const Expr *Arg) {
    const Expr *E = Arg->IgnoreParenImpCasts();
    while (const auto *UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() != UO_Extension)
        return false;
      E = UO->getSubExpr()->IgnoreParenImpCasts();
    }
    return !Arg->getType()->isPointerType() ||
           isa<StringLiteral, PredefinedExpr, SourceLocExpr>(E);
  });
}

static const CXXDestructorDecl *findDestructionInCall(Sema &S,
                                                      const FunctionDecl *FD,
                                                      SourceLocation Loc);
static bool isSafeDefaultedSpecialMember(Sema &S, const FunctionDecl *FD);
static bool destroysUnsafeElement(Sema &S, const CXXDestructorDecl *Dtor);

/// Whether copying an object of class \p RD with its copy constructor, or
/// assigning one with its assignment operator (\p IsAssignment), copies the
/// bytes of an object that a destructor written by hand then destroys twice:
/// a class with such a destructor whose copy the language declared, or a class
/// with a base or member like that. C++ still declares these copies, although
/// it has deprecated them; in Rust, a type that implements Drop isn't Copy.
/// Returns the class with the destructor, or null.
static const CXXRecordDecl *
findOwnerCopiedImplicitly(const CXXRecordDecl *RD, bool IsAssignment,
                          llvm::SmallPtrSetImpl<const CXXRecordDecl *> &Seen) {
  RD = RD ? RD->getDefinition() : nullptr;
  if (!RD || RD->hasTrivialDestructor() || !Seen.insert(RD).second)
    return nullptr;
  bool Declared = IsAssignment ? RD->hasUserDeclaredCopyAssignment() ||
                                     RD->hasUserDeclaredMoveAssignment()
                               : RD->hasUserDeclaredCopyConstructor() ||
                                     RD->hasUserDeclaredMoveConstructor();
  if (Declared) {
    // One written by hand is checked as the function it is.
    for (const CXXMethodDecl *MD : RD->methods()) {
      const auto *Ctor = dyn_cast<CXXConstructorDecl>(MD);
      bool IsKind = IsAssignment ? MD->isCopyAssignmentOperator() ||
                                       MD->isMoveAssignmentOperator()
                                 : Ctor && Ctor->isCopyOrMoveConstructor();
      if (IsKind && MD->isUserProvided())
        return nullptr;
    }
  } else if (const CXXDestructorDecl *Dtor = RD->getDestructor();
             Dtor && Dtor->isUserProvided()) {
    return RD;
  }
  auto Find = [&](QualType T) {
    return findOwnerCopiedImplicitly(
        T->getBaseElementTypeUnsafe()->getAsCXXRecordDecl(), IsAssignment,
        Seen);
  };
  for (const CXXBaseSpecifier &Base : RD->bases())
    if (const CXXRecordDecl *Owner = Find(Base.getType()))
      return Owner;
  for (const FieldDecl *Field : RD->fields())
    if (const CXXRecordDecl *Owner = Find(Field->getType()))
      return Owner;
  return nullptr;
}

/// If \p FD is a copy or move constructor or assignment operator that the
/// language defines, and it duplicates an object that has a destructor written
/// by hand, returns the class of that object.
static const CXXRecordDecl *getOwnerCopiedBy(const FunctionDecl *FD) {
  const auto *MD = dyn_cast<CXXMethodDecl>(FD);
  if (!MD || MD->isUserProvided())
    return nullptr;
  const auto *Ctor = dyn_cast<CXXConstructorDecl>(MD);
  bool IsAssignment =
      MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator();
  if (!IsAssignment && !(Ctor && Ctor->isCopyOrMoveConstructor()))
    return nullptr;
  llvm::SmallPtrSet<const CXXRecordDecl *, 8> Seen;
  return findOwnerCopiedImplicitly(MD->getParent(), IsAssignment, Seen);
}

/// Returns whether calling \p FD is allowed in a safe context: its type is
/// safe, it is a builtin or standard library function on the allowlist, or it
/// is a special member that is
/// trivial or defaulted with a definition that performs only safe operations.
/// A destructor whose type is safe must also only destroy elements safely.
static bool isSafeToCall(Sema &S, const FunctionDecl *FD) {
  if (!FD)
    return false;
  if (getOwnerCopiedBy(FD))
    return false;
  if (FD->isTrivial())
    return true;
  if (isSafeFunctionType(FD->getType()->getAs<FunctionProtoType>())) {
    const auto *Dtor = dyn_cast<CXXDestructorDecl>(FD);
    return !Dtor || !destroysUnsafeElement(S, Dtor);
  }
  if (unsigned ID = FD->getBuiltinID(); ID && isSafeBuiltin(ID))
    return true;
  if (isSafeStdFunction(S, FD))
    return true;
  return isSafeDefaultedSpecialMember(S, FD);
}

/// Returns whether \p VD has static or thread storage duration and can be
/// modified. Naming such a variable is not allowed in a safe context because
/// other threads may access it.
static bool isMutableGlobal(const VarDecl *VD) {
  return VD->hasGlobalStorage() && !VD->getType().isConstQualified() &&
         !VD->isConstexpr();
}

/// Returns the destructor that destroys an object of type \p T, or null if
/// destroying it calls no destructor or only a trivial one.
static const CXXDestructorDecl *getNonTrivialDestructor(const ASTContext &Ctx,
                                                        QualType T) {
  const auto *RD = Ctx.getBaseElementType(T)->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition() || RD->hasTrivialDestructor())
    return nullptr;
  return RD->getDestructor();
}

/// Whether \p T is qualified with the Safe C++ 'unsafe' type qualifier.
static bool isUnsafeQualified(QualType T) {
  return !T.isNull() && T.getQualifiers().hasUnsafe();
}

/// Whether \p E is an operand of 'unsafe'-qualified type. The operand may be
/// read, converted, or copied implicitly, which drops the qualifier from the
/// resulting prvalue, so the implicit steps are looked through.
static bool isUnsafeQualifiedOperand(const Expr *E) {
  while (E) {
    if (isUnsafeQualified(E->getType()))
      return true;
    E = E->IgnoreParens();
    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(E))
      E = ICE->getSubExpr();
    else if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(E))
      E = MTE->getSubExpr();
    else if (const auto *BTE = dyn_cast<CXXBindTemporaryExpr>(E))
      E = BTE->getSubExpr();
    else if (const auto *CE = dyn_cast<CXXConstructExpr>(E);
             CE && !isa<CXXTemporaryObjectExpr>(CE) && CE->getNumArgs() == 1)
      E = CE->getArg(0);
    // Offsetting an unsafe-qualified pointer gives an unsafe pointer, as in
    // Circle: '__rel_write(p + n, x)' is exempt when 'p' is.
    else if (const auto *BO = dyn_cast<BinaryOperator>(E);
             BO && (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub) &&
             BO->getType()->isPointerType())
      E = BO->getLHS()->getType()->isPointerType() ? BO->getLHS()
                                                   : BO->getRHS();
    // So does borrowing an unsafe-qualified object: 'ilist^.advance(n)', and
    // incrementing or decrementing an unsafe-qualified pointer: '*p_++'.
    else if (const auto *UO = dyn_cast<UnaryOperator>(E);
             UO && (UO->getOpcode() == UO_Borrow ||
                    UO->getOpcode() == UO_BorrowConst ||
                    (UO->isIncrementDecrementOp() &&
                     UO->getType()->isPointerType())))
      E = UO->getSubExpr();
    else
      return false;
  }
  return false;
}

static bool isSafeCxxChoicePayloadField(const FieldDecl *FD);

/// Why safe code can't name a const variable with static or thread storage
/// duration. The order after None matches err_safe_context_static_variable.
enum class StaticVariableHazard {
  None,
  RuntimeInitializer,
  NoInitializer,
  NotSync,
  DestroyedAtExit,
  DestroyedWithThread,
};

bool Sema::isSafeCxxNeverDestroyed(const VarDecl *VD) const {
  if (!VD->hasGlobalStorage() || VD->getTLSKind() != VarDecl::TLS_None ||
      VD->hasAttr<AlwaysDestroyAttr>() || VD->getType()->isReferenceType() ||
      !Context.getBaseElementType(VD->getType()).isConstQualified())
    return false;
  return llvm::any_of(VD->redecls(), [&](const VarDecl *D) {
    return isSafeCxxSafetyOn(D->getLocation());
  });
}

/// Whether several threads can use a const object of type \p T through what
/// safe code can do with it. That is so for a sync type. It is also so for a
/// type that isn't sync only because of the pointers safe code can see in it,
/// which it can copy but not follow, and, except for its public members, for
/// a class from ordinary C++, whose functions safe code can't call.
static bool isShareable(Sema &S, SourceLocation Loc, QualType T,
                        llvm::SmallPtrSetImpl<const CXXRecordDecl *> &Visited) {
  T = S.Context.getCanonicalType(T);
  if (T->isPointerType() || T->isMemberPointerType() ||
      T->isReferenceType() || T->isBlockPointerType())
    return true;
  if (const auto *BT = T->getAs<BorrowType>())
    return isShareable(S, Loc, BT->getPointeeType(), Visited);
  if (const ArrayType *AT = S.Context.getAsArrayType(T))
    return isShareable(S, Loc, AT->getElementType(), Visited);
  if (const auto *Slice = T->getAs<SafeCxxSliceType>())
    return isShareable(S, Loc, Slice->getElementType(), Visited);
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD || S.isSafeCxxSendOrSync(Loc, T, /*Sync=*/true))
    return true;
  RD = RD->getDefinition();
  if (!RD || RD->hasAttr<SafeCxxSyncAttr>())
    return false;
  if (!Visited.insert(RD).second)
    return true;
  bool Legacy = !S.isSafeCxxSafetyOn(RD->getLocation());
  bool Choice = RD->isChoice();
  if (!Legacy && !Choice && !RD->isAggregate())
    return false;
  return llvm::all_of(RD->bases(),
                      [&](const CXXBaseSpecifier &B) {
                        return B.getAccessSpecifier() != AS_public ||
                               isShareable(S, Loc, B.getType(), Visited);
                      }) &&
         llvm::all_of(RD->fields(), [&](const FieldDecl *F) {
           // The payloads of a choice are public, though not by name.
           return (!Choice && F->getAccess() != AS_public) ||
                  isShareable(S, Loc, F->getType(), Visited);
         });
}

/// Why naming \p VD in a safe context is unsafe, if it is a const variable
/// with static or thread storage duration.
static StaticVariableHazard
getStaticVariableHazard(Sema &S, SourceLocation Loc, const VarDecl *VD) {
  if (!VD->hasGlobalStorage() || VD->isInvalidDecl() ||
      VD->getType()->isDependentType() || VD->getType()->isUndeducedType() ||
      VD->getDeclContext()->isDependentContext())
    return StaticVariableHazard::None;
  bool ThreadLocal = VD->getTLSKind() != VarDecl::TLS_None;

  llvm::SmallPtrSet<const CXXRecordDecl *, 4> Visited;
  if (!ThreadLocal && !isShareable(S, Loc, VD->getType(), Visited))
    return StaticVariableHazard::NotSync;

  // A variable template or a static data member of a class template is
  // instantiated here, so that its initializer is known.
  const VarDecl *Def = VD->getInitializingDeclaration();
  if (!Def && VD->getTemplateInstantiationPattern()) {
    S.InstantiateVariableDefinition(Loc, const_cast<VarDecl *>(VD));
    Def = VD->getInitializingDeclaration();
  }
  if (!Def)
    Def = VD->getDefinition();

  const VarDecl *Known = Def ? Def : VD->getMostRecentDecl();
  if (Known->needsDestruction(S.Context) != QualType::DK_none &&
      !S.isSafeCxxNeverDestroyed(Known)) {
    if (!ThreadLocal)
      return StaticVariableHazard::DestroyedAtExit;
    const CXXRecordDecl *RD =
        S.Context.getBaseElementType(VD->getType())->getAsCXXRecordDecl();
    if (!RD || !RD->hasDefinition() ||
        !RD->getDefinition()->hasAttr<SafeCxxUsableAfterDestructionAttr>())
      return StaticVariableHazard::DestroyedWithThread;
  }

  // An object without members has nothing to initialize.
  if (const CXXRecordDecl *RD = VD->getType()->getAsCXXRecordDecl();
      RD && RD->hasDefinition() && RD->isEmpty())
    return StaticVariableHazard::None;

  // A static variable of a function is initialized when control first reaches
  // it, by one thread.
  if (VD->isStaticLocal() &&
      (ThreadLocal || S.getLangOpts().ThreadsafeStatics))
    return StaticVariableHazard::None;
  if (llvm::any_of(VD->redecls(), [](const VarDecl *D) {
        return D->isConstexpr() || D->hasAttr<ConstInitAttr>();
      }))
    return StaticVariableHazard::None;
  if (!Def || !Def->hasInit())
    return StaticVariableHazard::NoInitializer;
  if (Def->getInit()->isValueDependent() || Def->hasConstantInitialization())
    return StaticVariableHazard::None;
  return StaticVariableHazard::RuntimeInitializer;
}

static void diagnoseStaticVariable(Sema &S, SourceLocation Loc,
                                   const VarDecl *VD,
                                   StaticVariableHazard Hazard) {
  unsigned Select = static_cast<unsigned>(Hazard) - 1;
  S.Diag(Loc, diag::err_safe_context_static_variable)
      << VD << Select << VD->getType().getUnqualifiedType();
  const CXXRecordDecl *RD =
      S.Context.getBaseElementType(VD->getType())->getAsCXXRecordDecl();
  bool CanDeclareSync = RD && !RD->hasAttr<SafeCxxSyncAttr>() &&
                        S.isSafeCxxSafetyOn(RD->getLocation());
  // A thread_local variable that is initialized at run time has the same
  // replacement as one that is destroyed.
  if (Hazard == StaticVariableHazard::RuntimeInitializer &&
      VD->getTLSKind() != VarDecl::TLS_None)
    Select = static_cast<unsigned>(StaticVariableHazard::DestroyedWithThread) - 1;
  S.Diag(VD->getLocation(), diag::note_safe_context_static_fix)
      << Select << CanDeclareSync;
}

namespace {

/// The operations that are not allowed in a safe context. The order of the
/// kinds up to IndirectCall matches err_safe_context_unsafe_operation, and the
/// order from Call on matches err_safe_context_unsafe_call.
enum class UnsafeOpKind {
  PointerDeref,
  LegacyReference,
  PointerArith,
  PointerDiff,
  PointerCompare,
  UnionMember,
  MutableGlobal,
  MutableMember,
  InlineAsm,
  Delete,
  Throw,
  Try,
  ChoicePayload,
  Unmodelled,
  LiteralOperatorByName,
  ExplicitDestructorCall,
  ReplacePolymorphic,
  ClassLifetimePointer,
  ResumeHandle,
  CapturedThis,
  UncheckedCast,
  ConstCast,
  AtomicOperation,
  VariadicArgument,
  UnboundedArray,
  VariableLengthArray,
  Assumption,
  MustTail,
  PackedBorrow,
  InitializerThis,
  IndirectCall,
  Call,
  Construct,
  Destroy,
  Allocate,
  DestroyingCall,
  StaticVariable,
};

struct UnsafeOp {
  const Stmt *S;
  SourceLocation Loc;
  UnsafeOpKind Kind;
  const FunctionDecl *Callee;
  /// For a DestroyingCall, the destructor that is not safe.
  const CXXDestructorDecl *Destroys = nullptr;
  /// For a StaticVariable, the variable named and why it is unsafe to.
  const VarDecl *Variable = nullptr;
  StaticVariableHazard Hazard = StaticVariableHazard::None;
};

/// Whether \p FD is, or is defined inside, an instantiation of a template.
/// An unsafe region there may be needed by other instantiations.
static bool isInTemplateInstantiation(const FunctionDecl *FD) {
  for (const DeclContext *DC = FD; DC; DC = DC->getParent()) {
    if (const auto *F = dyn_cast<FunctionDecl>(DC);
        F && F->getTemplateInstantiationPattern())
      return true;
    if (const auto *RD = dyn_cast<CXXRecordDecl>(DC);
        RD && (isa<ClassTemplateSpecializationDecl>(RD) ||
               RD->getInstantiatedFromMemberClass()))
      return true;
  }
  return false;
}

/// Finds the operations in a statement or expression that are not allowed in
/// a safe context. The draft lists: dereferencing pointers and legacy
/// references, pointer offset, subscript, difference and relational
/// comparison, union member access, naming mutable static and thread_local
/// variables, naming mutable members of const objects, inline assembly, and
/// calling functions that are not safe, including implicit calls to
/// constructors and destructors. Calling any destructor explicitly is one too:
/// the object is destroyed again when its owner destroys it.
///
/// Unsafe blocks and conditions marked 'unsafe' are not searched, nor are
/// unevaluated operands or the bodies of lambdas.
///
/// Operations on operands of 'unsafe'-qualified type are exempt: pointer
/// operations on an unsafe-qualified pointer, and calls with an
/// unsafe-qualified argument or object. The constructor, conversion and
/// destructor calls that initialize and destroy an unsafe-qualified object,
/// including a parameter declared with an unsafe-qualified type, are exempt,
/// as are the parameter initializations of an exempt call.
class UnsafeOperationFinder
    : public ConstEvaluatedExprVisitor<UnsafeOperationFinder> {
  using Inherited = ConstEvaluatedExprVisitor<UnsafeOperationFinder>;

  Sema &SemaRef;
  ASTContext &Ctx;
  bool StopAtFirst;

public:
  SmallVector<UnsafeOp, 4> Found;

  /// A function whose reference parameters may be used. The defaulted copy
  /// and move special members read their source through one; the caller
  /// supplies a live object.
  const FunctionDecl *TrustedParamsOf = nullptr;

  /// Whether the search is of the body of a lambda, where 'this' is a pointer
  /// that the closure holds. No lifetime says how long its object lives, so
  /// using it is unsafe.
  bool InLambda = false;

  UnsafeOperationFinder(Sema &S, bool StopAtFirst)
      : Inherited(S.Context), SemaRef(S), Ctx(S.Context),
        StopAtFirst(StopAtFirst) {}

  void found(const Stmt *S, SourceLocation Loc, UnsafeOpKind Kind,
             const FunctionDecl *Callee = nullptr) {
    if ((StopAtFirst && !Found.empty()) || (S && CoroutineCalls.count(S)))
      return;
    if (UseLoc.isValid())
      Loc = UseLoc;
    Found.push_back({S, Loc, Kind, Callee});
  }

  void found(const Expr *E, UnsafeOpKind Kind,
             const FunctionDecl *Callee = nullptr) {
    found(E, E->getExprLoc(), Kind, Callee);
  }

  void visitIfPresent(const Stmt *S) {
    if (S)
      Visit(S);
  }

  /// An unsafe-block, unsafe condition, unsafe mem-initializer or unsafe body
  /// of a match arm that the search passed over, with the location to report
  /// it at. The kinds match warn_unused_unsafe.
  struct UnsafeRegion {
    enum KindTy { Block, Condition, MemInit, MatchArm };
    const Stmt *S;
    SourceLocation Loc;
    KindTy Kind;
  };
  SmallVector<UnsafeRegion, 2> UnsafeRegions;

  /// Whether unsafe-blocks and unsafe conditions are searched as ordinary
  /// code, to learn whether an unsafe region has any use.
  bool SearchUnsafeRegions = false;

  /// Whether to look into the templates that are called for objects they
  /// destroy. A template is written without knowing whether destroying a T is
  /// safe, so its caller answers for the T it chose.
  bool CheckDestroyingCalls = false;

  /// If set, collects the functions called.
  SmallVectorImpl<const FunctionDecl *> *Callees = nullptr;

  /// Whether the search also counts what an unsafe-block allows the borrow
  /// checker: a mutable borrow there initializes the object it borrows. The
  /// borrow checker runs later, so a use of a local variable declared
  /// without an initializer, or of a member in a constructor, counts.
  const FunctionDecl *CountInitializingBorrowsIn = nullptr;

  void VisitUnsafeStmt(const UnsafeStmt *S) {
    if (!SearchUnsafeRegions) {
      UnsafeRegions.push_back({S, S->getUnsafeLoc(), UnsafeRegion::Block});
      return;
    }
    for (const Stmt *Sub : S->body())
      visitIfPresent(Sub);
  }

  /// Marks a statement that is an expression, whose value is discarded.
  void markIfExpr(const Stmt *S) {
    if (const auto *E = dyn_cast_or_null<Expr>(S))
      markReferenceUnused(E);
  }

  void VisitIfStmt(const IfStmt *S) {
    visitIfPresent(S->getInit());
    visitCondition(S->getConditionVariableDeclStmt(),
                   S->getConditionVariable(), S->getCond());
    // Only the branch that is not discarded by 'if constexpr' is checked.
    if (std::optional<const Stmt *> Taken = S->getNondiscardedCase(Context)) {
      visitIfPresent(*Taken);
      return;
    }
    markIfExpr(S->getThen());
    markIfExpr(S->getElse());
    visitIfPresent(S->getThen());
    visitIfPresent(S->getElse());
  }

  void VisitWhileStmt(const WhileStmt *S) {
    visitCondition(S->getConditionVariableDeclStmt(),
                   S->getConditionVariable(), S->getCond());
    visitIfPresent(S->getBody());
  }

  void VisitForStmt(const ForStmt *S) {
    visitIfPresent(S->getInit());
    visitCondition(S->getConditionVariableDeclStmt(),
                   S->getConditionVariable(), S->getCond());
    markIfExpr(S->getInc());
    markIfExpr(S->getBody());
    visitIfPresent(S->getInc());
    visitIfPresent(S->getBody());
  }

  void VisitSwitchStmt(const SwitchStmt *S) {
    visitIfPresent(S->getInit());
    visitCondition(S->getConditionVariableDeclStmt(),
                   S->getConditionVariable(), S->getCond());
    visitIfPresent(S->getBody());
  }

  void VisitCXXForRangeStmt(const CXXForRangeStmt *S) {
    if (Sema::isSafeCxxIteratorForRange(S)) {
      // The test of the iterator's result and the loop variable's
      // initialization reach the payload through the choice's union.
      visitIfPresent(S->getInit());
      visitIfPresent(S->getRangeStmt());
      visitIfPresent(S->getBeginStmt());
      visitIfPresent(S->getEndStmt());
      visitIfPresent(S->getInc());
      visitIfPresent(S->getBody());
      return;
    }
    const VarDecl *Range = S->getRangeStmt()
                               ? cast<VarDecl>(S->getRangeStmt()->getSingleDecl())
                               : nullptr;
    if (!Range || !Range->getType().getNonReferenceType()->isArrayType()) {
      Inherited::VisitStmt(S);
      return;
    }
    // Iterating over a built-in array stays within its bounds, so the
    // pointer operations the loop is built from are not checked. The
    // initialization of the loop variable from the element is: it may copy
    // the element with a constructor that is not safe.
    visitIfPresent(S->getInit());
    visitIfPresent(S->getRangeStmt());
    const VarDecl *Begin =
        S->getBeginStmt() && S->getBeginStmt()->isSingleDecl()
            ? dyn_cast<VarDecl>(S->getBeginStmt()->getSingleDecl())
            : nullptr;
    llvm::SaveAndRestore InArrayLoop(ArrayLoopBegin, Begin);
    visitIfPresent(S->getLoopVarStmt());
    ArrayLoopBegin = nullptr;
    visitIfPresent(S->getBody());
  }

  /// The '__begin' variable of the range-based for loop over a built-in
  /// array whose loop variable is being visited.
  const VarDecl *ArrayLoopBegin = nullptr;

  /// Whether \p E is '*__begin' in such a loop: the element the loop is at,
  /// which is within the array.
  bool isArrayLoopElement(const UnaryOperator *E) const {
    if (!ArrayLoopBegin)
      return false;
    const auto *DRE =
        dyn_cast<DeclRefExpr>(E->getSubExpr()->IgnoreParenImpCasts());
    return DRE && DRE->getDecl() == ArrayLoopBegin;
  }

  void VisitSafeCxxMatchExpr(const SafeCxxMatchExpr *E) {
    // The arms' tests and bindings reach the active payload through the
    // choice's union; they are checked as part of the match, not as union
    // member accesses.
    Visit(E->getOperand());
    for (unsigned I = 0, N = E->getNumArms(); I != N; ++I) {
      SafeCxxMatchExpr::Arm Arm = E->getArm(I);
      visitIfPresent(Arm.Guard);
      if (Arm.UnsafeLoc.isValid() && !SearchUnsafeRegions)
        UnsafeRegions.push_back(
            {Arm.Body, Arm.UnsafeLoc, UnsafeRegion::MatchArm});
      else
        visitIfPresent(Arm.Body);
    }
  }

  /// Reports \p S if the lowering the borrow checker works on does not
  /// follow it: what it does with borrows would go unchecked.
  void checkModelled(const Stmt *S) {
    if (!safecxx::mir::isModelled(Ctx, S))
      found(S, S->getBeginLoc(), UnsafeOpKind::Unmodelled);
  }

  // Every kind of statement and expression without a visitor of its own.
  void VisitStmt(const Stmt *S) {
    // What is left of an expression that failed has been diagnosed; its
    // parts are not expressions in their own right.
    if (isa<RecoveryExpr>(S))
      return;
    checkModelled(S);
    Inherited::VisitStmt(S);
  }

  /// The calls the compiler makes for a coroutine that are exempt: those that
  /// make the handle passed to 'await_suspend', which is the coroutine's own
  /// and so valid, and the call of the promise's 'get_return_object', whose
  /// precondition is that the promise is a coroutine's.
  llvm::SmallPtrSet<const Stmt *, 4> CoroutineCalls;

  void VisitCoroutineBodyStmt(const CoroutineBodyStmt *S) {
    for (const Stmt *Move : S->getParamMoves())
      visitIfPresent(Move);
    visitIfPresent(S->getPromiseDeclStmt());
    if (const Expr *Made = S->getReturnValueInit()) {
      Made = Made->IgnoreImplicit();
      if (const auto *CE = dyn_cast<CallExpr>(Made))
        CoroutineCalls.insert(CE);
    }
    visitIfPresent(S->getResultDecl());
    visitIfPresent(S->getReturnValue() ? S->getReturnValue()
                                       : S->getReturnValueInit());
    visitIfPresent(S->getInitSuspendStmt());
    visitIfPresent(S->getBody());
    visitIfPresent(S->getFallthroughHandler());
    visitIfPresent(S->getExceptionHandler());
    visitIfPresent(S->getFinalSuspendStmt());
    // As for a new-expression, the global allocation functions are safe. The
    // promise type can replace them. The deallocation function gets what the
    // allocation function gave, which is all it can ask for.
    if (const Expr *E = S->getAllocate()) {
      const auto *CE = dyn_cast<CallExpr>(E->IgnoreImplicit());
      const FunctionDecl *FD = CE ? CE->getDirectCallee() : nullptr;
      if (FD && isa<CXXMethodDecl>(FD) && !isSafeToCall(SemaRef, FD))
        found(E, S->getPromiseDecl()->getLocation(), UnsafeOpKind::Allocate,
              FD);
    }
    // What the caller gets if there is no memory for the frame isn't tied to
    // the coroutine.
    if (const Stmt *Failure = S->getReturnStmtOnAllocFailure())
      found(Failure, S->getPromiseDecl()->getLocation(),
            UnsafeOpKind::Unmodelled);
  }

  void VisitCoreturnStmt(const CoreturnStmt *S) {
    // The operand is an argument of the call, unless it is void.
    if (const Expr *E = S->getOperand();
        E && E->getType()->isVoidType() && !isa<InitListExpr>(E))
      Visit(E);
    visitIfPresent(S->getPromiseCall());
  }

  void VisitCoroutineSuspendExpr(const CoroutineSuspendExpr *E) {
    checkModelled(E);
    // The operand as written is part of the common expression.
    visitIfPresent(E->getCommonExpr());
    visitIfPresent(E->getReadyExpr());
    if (const Expr *Suspend = E->getSuspendExpr()) {
      collectHandleCalls(Suspend);
      Visit(Suspend);
      if (Suspend->getType()->isVoidPointerType())
        found(E, E->getKeywordLoc(), UnsafeOpKind::ResumeHandle);
    }
    visitIfPresent(E->getResumeExpr());
  }

  /// Finds the handle in \p S, a call of 'await_suspend': the frame of the
  /// coroutine and the calls it is passed to. Returns whether \p S has it.
  bool collectHandleCalls(const Stmt *S) {
    const auto *CE = dyn_cast<CallExpr>(S);
    const FunctionDecl *FD = CE ? CE->getDirectCallee() : nullptr;
    bool Has = FD && FD->getBuiltinID() == Builtin::BI__builtin_coro_frame;
    for (const Stmt *Child : S->children())
      if (Child)
        Has |= collectHandleCalls(Child);
    const auto *MD = dyn_cast_or_null<CXXMethodDecl>(FD);
    if (Has && ((FD && FD->getBuiltinID()) ||
                (MD && isStdClass(MD->getParent(), "coroutine_handle"))))
      CoroutineCalls.insert(S);
    return Has;
  }

  void VisitDeclStmt(const DeclStmt *S) {
    checkModelled(S);
    for (const Decl *D : S->decls()) {
      const auto *VD = dyn_cast<VarDecl>(D);
      if (!VD || !VD->hasLocalStorage())
        continue;
      if (isUnsafeQualified(VD->getType()))
        continue;
      if (VD->getType()->isReferenceType() && VD->getInit())
        markReferenceUnused(VD->getInit());
      if (VD->getType()->isVariablyModifiedType())
        found(S, VD->getLocation(), UnsafeOpKind::VariableLengthArray);
      // The function runs when the variable goes out of scope, whatever
      // became of its value.
      if (VD->hasAttr<CleanupAttr>())
        found(S, VD->getLocation(), UnsafeOpKind::Unmodelled);
      if (const CXXDestructorDecl *Dtor =
              getNonTrivialDestructor(Context, VD->getType());
          Dtor && !isSafeToCall(SemaRef, Dtor))
        found(S, VD->getLocation(), UnsafeOpKind::Destroy, Dtor);
    }
    Inherited::VisitStmt(S);
  }

  void VisitCallExpr(const CallExpr *CE) {
    const FunctionDecl *FD = CE->getDirectCallee();
    // The literal syntax passes a literal operator the literal's own array
    // (and its length), so a safe one may read through that pointer. Called
    // by name, it could be given any pointer.
    if (FD && FD->getLiteralIdentifier() && FD->getNumParams() >= 1 &&
        FD->getParamDecl(0)->getType()->isPointerType() &&
        !isa<UserDefinedLiteral>(CE) && !CE->containsErrors() &&
        isSafeCallee(CE))
      found(CE, UnsafeOpKind::LiteralOperatorByName);
    exemptUnsafeParamInits(FD, CE->arguments(),
                           isa<CXXOperatorCallExpr>(CE) &&
                               isa_and_nonnull<CXXMethodDecl>(FD));
    // A defaulted assignment copies an array of trivially copyable elements
    // with a memory builtin; the copy is the compiler's and stays within
    // the two members.
    if (unsigned ID = FD ? FD->getBuiltinID() : 0;
        TrustedParamsOf && TrustedParamsOf->isDefaulted() &&
        (ID == Builtin::BI__builtin_memcpy ||
         ID == Builtin::BI__builtin_memmove ||
         ID == Builtin::BI__builtin_objc_memmove_collectable))
      return;
    // A call recovered from an error has already been diagnosed.
    if (isExplicitDestructorCall(CE)) {
      if (!CE->containsErrors() && !isExemptCall(CE))
        found(CE, UnsafeOpKind::ExplicitDestructorCall);
    } else if (!CE->containsErrors() && !isSafeCallee(CE)) {
      if (ExemptInits.count(CE) || isExemptCall(CE))
        exemptParamInits(CE->arguments());
      else if (FD)
        found(CE, UnsafeOpKind::Call, FD);
      else
        found(CE, UnsafeOpKind::IndirectCall);
    } else if (CheckDestroyingCalls && FD && !CE->containsErrors() &&
               !isExemptCall(CE)) {
      if (const CXXDestructorDecl *Dtor =
              findDestructionInCall(SemaRef, FD, CE->getExprLoc())) {
        found(CE, UnsafeOpKind::DestroyingCall, FD);
        Found.back().Destroys = Dtor;
      }
    }
    if (Callees && FD)
      Callees->push_back(FD);
    markReferenceArguments(returnsArgument(CE) ? nullptr : FD, CE->arguments(),
                           isa<CXXOperatorCallExpr>(CE) &&
                               isa_and_nonnull<CXXMethodDecl>(FD) &&
                               !cast<CXXMethodDecl>(FD)->isStatic());
    // What a returned reference refers to may be gone.
    if (CE->isGLValue() && !CE->containsErrors() &&
        !UnusedReferences.count(CE) && !returnsArgument(CE) &&
        !isDefaultedAssignment(FD) && !isExemptCall(CE) &&
        CE->getCallReturnType(Ctx)->isReferenceType())
      found(CE, UnsafeOpKind::LegacyReference);
    if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE)) {
      if (const Expr *Object = MCE->getImplicitObjectArgument();
          Object && !isExemptCall(CE))
        checkBorrowedAlignment(CE, Object);
    } else if (isa<CXXOperatorCallExpr>(CE) && CE->getNumArgs() &&
               isa_and_nonnull<CXXMethodDecl>(FD) && !isExemptCall(CE)) {
      checkBorrowedAlignment(CE, CE->getArg(0));
    }
    const Expr *Name = CE->getCallee()->IgnoreParenImpCasts();
    if (const auto *UO = dyn_cast<UnaryOperator>(Name);
        UO && UO->getOpcode() == UO_AddrOf)
      Name = UO->getSubExpr()->IgnoreParenImpCasts();
    CalledNames.insert(Name);
    Inherited::VisitCallExpr(CE);
  }

  void VisitCXXConstructExpr(const CXXConstructExpr *E) {
    const CXXConstructorDecl *Ctor = E->getConstructor();
    exemptUnsafeParamInits(Ctor, E->arguments(), /*SkipObject=*/false);
    markReferenceArguments(Ctor, E->arguments(), /*SkipObject=*/false);
    if (!isSafeToCall(SemaRef, Ctor)) {
      if (ExemptInits.count(E) || isUnsafeQualified(E->getType()) ||
          llvm::any_of(E->arguments(), isUnsafeQualifiedOperand))
        exemptParamInits(E->arguments());
      else
        found(E, UnsafeOpKind::Construct, Ctor);
    }
    Inherited::VisitStmt(E);
  }

  void VisitCXXBindTemporaryExpr(const CXXBindTemporaryExpr *E) {
    const CXXDestructorDecl *Dtor = E->getTemporary()->getDestructor();
    if (!isSafeToCall(SemaRef, Dtor) && !ExemptInits.count(E) &&
        !isUnsafeQualified(E->getType()))
      found(E, UnsafeOpKind::Destroy, Dtor);
    Inherited::VisitStmt(E);
  }

  void VisitCXXNewExpr(const CXXNewExpr *E) {
    // Allocating storage is safe: the replaceable global allocation
    // functions only obtain memory. Other allocation functions, such as the
    // placement form that constructs at an arbitrary address, are checked
    // like any call. (Circle 226 accepts every allocation function.)
    const FunctionDecl *OperatorNew = E->getOperatorNew();
    if (OperatorNew && !OperatorNew->isReplaceableGlobalAllocationFunction() &&
        !isSafeToCall(SemaRef, OperatorNew) &&
        !llvm::any_of(E->placement_arguments(), isUnsafeQualifiedOperand))
      found(E, UnsafeOpKind::Allocate, OperatorNew);
    // An alignment that isn't a power of two is undefined behavior.
    else if (OperatorNew &&
             OperatorNew->isReplaceableGlobalAllocationFunction() &&
             llvm::any_of(E->placement_arguments(), [](const Expr *Arg) {
               return Arg->getType()->isAlignValT();
             }))
      found(E, UnsafeOpKind::Allocate, OperatorNew);
    Inherited::VisitStmt(E);
  }

  // Safe code cannot throw, and has no handlers: the borrow checker follows
  // no path from the middle of a try block to its handlers, so what a
  // handler could see of the block's objects is not checked. An exception
  // that reaches a safe function from the code it calls ends the program.
  void VisitCXXThrowExpr(const CXXThrowExpr *E) {
    found(E, E->getThrowLoc(), UnsafeOpKind::Throw);
    Inherited::VisitStmt(E);
  }

  void VisitCXXTryStmt(const CXXTryStmt *S) {
    found(S, S->getTryLoc(), UnsafeOpKind::Try);
    Inherited::VisitStmt(S);
  }

  void VisitCXXDeleteExpr(const CXXDeleteExpr *E) {
    // Deleting through a pointer dereferences it.
    if (!isUnsafeQualifiedOperand(E->getArgument()))
      found(E, UnsafeOpKind::Delete);
    Inherited::VisitStmt(E);
  }

  void VisitUnaryOperator(const UnaryOperator *E) {
    checkModelled(E);
    QualType T = E->getSubExpr()->getType();
    bool Exempt = isUnsafeQualifiedOperand(E->getSubExpr());
    switch (E->getOpcode()) {
    case UO_Deref:
      // 'this' is not treated as a pointer dereference.
      if (T->isPointerType() && !Exempt && !isArrayLoopElement(E) &&
          !isa<CXXThisExpr>(E->getSubExpr()->IgnoreParenImpCasts()))
        found(E, UnsafeOpKind::PointerDeref);
      break;
    case UO_PreInc:
    case UO_PreDec:
    case UO_PostInc:
    case UO_PostDec:
      if (T->isPointerType() && !Exempt)
        found(E, UnsafeOpKind::PointerArith);
      break;
    case UO_Borrow:
    case UO_BorrowConst:
      checkBorrowedAlignment(E, E->getSubExpr());
      break;
    default:
      break;
    }
    Inherited::VisitStmt(E);
  }

  /// Whether \p E, an lvalue of class type, may denote a base class subobject
  /// of a larger object: it is not a variable, member or array element, which
  /// are complete objects of their own type.
  static bool mayDenoteBase(const Expr *E) {
    E = E->IgnoreParens();
    // A binding without a variable of its own, and the operand of a match,
    // name what they are bound to.
    if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
      if (const auto *BD = dyn_cast<BindingDecl>(DRE->getDecl());
          BD && BD->getBinding())
        return mayDenoteBase(BD->getBinding());
      if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl());
          VD && VD->isImplicit() && VD->getType()->isReferenceType() &&
          VD->getInit())
        return mayDenoteBase(VD->getInit());
    }
    if (isa<MaterializeTemporaryExpr>(E))
      return false;
    if (const auto *Cast = dyn_cast<ImplicitCastExpr>(E);
        Cast && Cast->getCastKind() == CK_NoOp)
      return mayDenoteBase(Cast->getSubExpr());
    const ValueDecl *D = nullptr;
    if (const auto *DRE = dyn_cast<DeclRefExpr>(E))
      D = DRE->getDecl();
    else if (const auto *ME = dyn_cast<MemberExpr>(E))
      D = ME->getMemberDecl();
    if (D)
      return !D->getType()->isRecordType();
    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      QualType Base = ASE->getBase()->IgnoreParenImpCasts()->getType();
      return !Base->isArrayType() && !Base->isSafeCxxSliceType();
    }
    return true;
  }

  void VisitBinaryOperator(const BinaryOperator *E) {
    checkModelled(E);
    // Assignment of a class that relocates puts the new object's bytes, with
    // its vtable pointers, in place of the old. In a base class subobject
    // they would be the wrong ones for the derived object.
    if (E->getOpcode() == BO_Assign && !isUnsafeQualifiedOperand(E->getLHS()))
      if (const auto *RD = E->getLHS()->getType()->getAsCXXRecordDecl();
          RD && RD->hasDefinition() && RD->isPolymorphic() &&
          !RD->isEffectivelyFinal() && mayDenoteBase(E->getLHS()))
        found(E, UnsafeOpKind::ReplacePolymorphic);
    // It destroys the old object. If the new one is a temporary, that has the
    // same destructor and has been reported.
    if (E->getOpcode() == BO_Assign &&
        !isUnsafeQualifiedOperand(E->getLHS()) &&
        !isUnsafeQualifiedOperand(E->getRHS()))
      if (const CXXDestructorDecl *Dtor =
              getNonTrivialDestructor(Ctx, E->getLHS()->getType());
          Dtor && !isSafeToCall(SemaRef, Dtor)) {
        size_t Before = Found.size();
        Inherited::VisitStmt(E);
        if (llvm::none_of(llvm::drop_begin(Found, Before),
                          [&](const UnsafeOp &Op) {
                            return Op.Kind == UnsafeOpKind::Destroy &&
                                   Op.Callee == Dtor;
                          }))
          found(E, UnsafeOpKind::Destroy, Dtor);
        return;
      }
    if (isUnsafeQualifiedOperand(E->getLHS()) ||
        isUnsafeQualifiedOperand(E->getRHS())) {
      Inherited::VisitStmt(E);
      return;
    }
    bool LHSPtr = E->getLHS()->getType()->isPointerType();
    bool RHSPtr = E->getRHS()->getType()->isPointerType();
    switch (E->getOpcode()) {
    case BO_Sub:
      if (LHSPtr && RHSPtr)
        found(E, UnsafeOpKind::PointerDiff);
      else if (LHSPtr)
        found(E, UnsafeOpKind::PointerArith);
      break;
    case BO_Add:
    case BO_AddAssign:
    case BO_SubAssign:
      if (LHSPtr || RHSPtr)
        found(E, UnsafeOpKind::PointerArith);
      break;
    case BO_LT:
    case BO_GT:
    case BO_LE:
    case BO_GE:
      if (LHSPtr || RHSPtr)
        found(E, UnsafeOpKind::PointerCompare);
      break;
    default:
      break;
    }
    Inherited::VisitStmt(E);
  }

  void VisitArraySubscriptExpr(const ArraySubscriptExpr *E) {
    // Subscripting a built-in array or a slice is allowed; it is
    // bounds-checked. Subscripting a pointer is not.
    const Expr *Base = E->getBase()->IgnoreParenImpCasts();
    QualType BaseTy = Base->getType();
    if (!BaseTy->isArrayType() && !BaseTy->isSafeCxxSliceType() &&
        !isUnsafeQualifiedOperand(E->getBase()))
      found(E, UnsafeOpKind::PointerArith);
    else if (BaseTy->isArrayType() && !BaseTy->isConstantArrayType() &&
             !BaseTy->isDependentType() && !isUnsafeQualifiedOperand(Base))
      found(E, UnsafeOpKind::UnboundedArray);
    Inherited::VisitStmt(E);
  }

  void VisitMemberExpr(const MemberExpr *E) {
    const Expr *Base = E->getBase();
    bool BaseIsThis = isa<CXXThisExpr>(Base->IgnoreParenImpCasts());
    if (BaseIsThis && isa_and_nonnull<CXXConstructorDecl>(CountInitializingBorrowsIn))
      found(E, UnsafeOpKind::Unmodelled);
    if (E->getMemberDecl()->getType()->isReferenceType() &&
        !UnusedReferences.count(E) && !TrustedParamsOf)
      found(E, UnsafeOpKind::LegacyReference);
    if (const auto *FD = dyn_cast<FieldDecl>(E->getMemberDecl())) {
      QualType ObjectType = E->isArrow()
                                ? Base->getType()->getPointeeType()
                                : Base->getType();
      if (isSafeCxxChoicePayloadField(FD))
        found(E, UnsafeOpKind::ChoicePayload);
      else if (FD->getParent()->isUnion())
        found(E, UnsafeOpKind::UnionMember);
      else if (FD->isMutable() && !ObjectType.isNull() &&
               ObjectType.isConstQualified())
        found(E, UnsafeOpKind::MutableMember);
    } else if (const auto *VD = dyn_cast<VarDecl>(E->getMemberDecl());
               VD && isMutableGlobal(VD)) {
      found(E, UnsafeOpKind::MutableGlobal);
    } else if (VD) {
      checkStaticVariable(E, VD);
    }
    checkMemberFunctionName(E, E->getMemberDecl());
    // 'this' is not treated as a pointer dereference, and neither is a borrow.
    // A borrow base may be implicitly converted to the 'this' pointer of a
    // member call, so look through implicit casts.
    if (E->isArrow() && !BaseIsThis &&
        !Base->IgnoreParenImpCasts()->getType()->isBorrowType() &&
        !isUnsafeQualifiedOperand(Base))
      found(E, UnsafeOpKind::PointerDeref);
    Inherited::VisitMemberExpr(E);
  }

  /// A signature that names the lifetimes of its class relies on more than a
  /// function pointer's type says: that they are the lifetimes of the explicit
  /// object, or that they meet the class's where-clause in a static member
  /// function. A direct call checks both and a call through a pointer can't.
  void checkMemberFunctionName(const Expr *E, const ValueDecl *D) {
    const auto *MD = dyn_cast<CXXMethodDecl>(D);
    if (!MD || MD->isImplicitObjectMemberFunction() || CalledNames.count(E) ||
        !isSafeToCall(SemaRef, MD))
      return;
    const auto *FPT = MD->getType()->getAs<FunctionProtoType>();
    const FunctionLifetimeInfo *Info = FPT ? FPT->getLifetimeInfo() : nullptr;
    if (!Info || llvm::none_of(Info->getArgs(), [](const LifetimeArg &A) {
          return A.getKind() == LifetimeArg::ClassParam;
        }))
      return;
    if (MD->isExplicitObjectMemberFunction() ||
        !SemaRef.Context.getClassLifetimeOutlives(MD->getParent()).empty())
      found(E, UnsafeOpKind::ClassLifetimePointer);
  }

  /// Whether every pattern of bits is a value of type \p T that code can rely
  /// on nothing more about than its type says: not for a bool, a borrow, a
  /// function pointer, a choice, or a class that has a constructor or members
  /// of its own to protect.
  bool isPlainData(QualType T) const {
    T = Ctx.getBaseElementType(T).getCanonicalType();
    if (isUnsafeQualified(T))
      return true;
    if (const auto *VT = T->getAs<VectorType>())
      return isPlainData(VT->getElementType());
    if (const auto *CT = T->getAs<ComplexType>())
      return isPlainData(CT->getElementType());
    if (const auto *ED = T->getAsEnumDecl())
      return ED->isFixed() && !ED->getIntegerType()->isBooleanType();
    if (T->isBooleanType() || T->isBorrowType() || T->isSafeCxxFatPointerType())
      return false;
    if (const auto *PT = T->getAs<PointerType>())
      return !PT->getPointeeType()->isFunctionType();
    if (T->isIntegerType() || T->isRealFloatingType() || T->isNullPtrType())
      return true;
    const auto *RD = T->getAsCXXRecordDecl();
    if (!RD || !RD->hasDefinition() || RD->isChoice() ||
        !RD->isTriviallyCopyable() || !RD->isAggregate())
      return false;
    return llvm::all_of(RD->bases(),
                        [&](const CXXBaseSpecifier &B) {
                          return isPlainData(B.getType());
                        }) &&
           llvm::all_of(RD->fields(), [&](const FieldDecl *F) {
             return isPlainData(F->getType());
           });
  }

  /// Whether an object of type \p T may have bytes without a value.
  bool mayHavePadding(QualType T) const {
    T = Ctx.getBaseElementType(T).getCanonicalType();
    if (const auto *RD = T->getAsCXXRecordDecl()) {
      if (!RD->hasDefinition() || RD->isUnion() || RD->isChoice() ||
          RD->getNumBases())
        return true;
      uint64_t Bits = 0;
      for (const FieldDecl *F : RD->fields()) {
        if (F->isBitField() || mayHavePadding(F->getType()))
          return true;
        Bits += Ctx.getTypeSize(F->getType());
      }
      return Bits != Ctx.getTypeSize(T);
    }
    if (const auto *CT = T->getAs<ComplexType>())
      T = CT->getElementType();
    return T->isSpecificBuiltinType(BuiltinType::LongDouble) ||
           T->isBitIntType();
  }

  /// Whether what \p From borrows or points to is const, at some level, and
  /// what \p To does is not.
  static bool removesConst(QualType From, QualType To) {
    auto Pointee = [](QualType T) {
      const auto *Borrow = T->getAs<BorrowType>();
      return Borrow ? Borrow->getPointeeType() : T->getPointeeType();
    };
    for (From = Pointee(From), To = Pointee(To); !From.isNull() && !To.isNull();
         From = Pointee(From), To = Pointee(To))
      if (From.isConstQualified() && !To.isConstQualified())
        return true;
    return false;
  }

  /// The casts whose operand's type doesn't show that the result is valid.
  void VisitCastExpr(const CastExpr *E) {
    checkModelled(E);
    const Expr *Sub = E->getSubExpr();
    QualType To = E->getType();
    if (E->getCastKind() == CK_ToVoid)
      markReferenceUnused(Sub);
    if (UncheckedThisOf && E->getCastKind() == CK_LValueToRValue &&
        isEarlierMember(Sub))
      return;
    if (isUnsafeQualifiedOperand(Sub) || isUnsafeQualified(To)) {
      Inherited::VisitStmt(E);
      return;
    }
    bool SafeFunction = false;
    if (const auto *PT = To->getAs<PointerType>())
      SafeFunction =
          isSafeFunctionType(PT->getPointeeType()->getAs<FunctionProtoType>());
    switch (E->getCastKind()) {
    case CK_LValueToRValueBitCast:
      if (!isPlainData(To) || mayHavePadding(Sub->getType()))
        found(E, UnsafeOpKind::UncheckedCast);
      break;
    case CK_LValueBitCast:
    case CK_BaseToDerived:
      if (E->isGLValue() || To->isBorrowType())
        found(E, UnsafeOpKind::UncheckedCast);
      break;
    case CK_BitCast:
    case CK_IntegralToPointer:
      if (SafeFunction || To->isBorrowType())
        found(E, UnsafeOpKind::UncheckedCast);
      break;
    case CK_ReinterpretMemberPointer:
    case CK_DerivedToBaseMemberPointer:
      found(E, UnsafeOpKind::UncheckedCast);
      break;
    default:
      if (E->isGLValue() ? Sub->isGLValue() &&
                               Sub->getType().isConstQualified() &&
                               !To.isConstQualified()
                         : To->isBorrowType() && removesConst(Sub->getType(), To))
        found(E, UnsafeOpKind::ConstCast);
      break;
    }
    Inherited::VisitStmt(E);
  }

  void VisitAtomicExpr(const AtomicExpr *E) {
    if (!isUnsafeQualifiedOperand(E->getPtr()))
      found(E, UnsafeOpKind::AtomicOperation);
    Inherited::VisitStmt(E);
  }

  void VisitVAArgExpr(const VAArgExpr *E) {
    found(E, UnsafeOpKind::VariadicArgument);
    Inherited::VisitStmt(E);
  }

  void VisitAttributedStmt(const AttributedStmt *S) {
    for (const Attr *A : S->getAttrs()) {
      const auto *Hint = dyn_cast<LoopHintAttr>(A);
      if (isa<CXXAssumeAttr>(A) ||
          (Hint && Hint->getState() == LoopHintAttr::AssumeSafety))
        found(S, A->getLocation(), UnsafeOpKind::Assumption);
      else if (isa<MustTailAttr>(A))
        found(S, A->getLocation(), UnsafeOpKind::MustTail);
    }
    if (const auto *E = dyn_cast<Expr>(S->getSubStmt()))
      markReferenceUnused(E);
    Inherited::VisitStmt(S);
  }

  void VisitCompoundStmt(const CompoundStmt *S) {
    for (const Stmt *Child : S->body())
      if (const auto *E = dyn_cast<Expr>(Child))
        markReferenceUnused(E);
    Inherited::VisitStmt(S);
  }

  void VisitReturnStmt(const ReturnStmt *S) {
    if (const Expr *E = S->getRetValue(); E && E->isGLValue())
      markReferenceUnused(E);
    Inherited::VisitStmt(S);
  }

  /// The object that the glvalue \p E names is at an address that is a
  /// multiple of the result.
  CharUnits knownAlignment(const Expr *E) const {
    E = E->IgnoreParens();
    CharUnits Natural = Ctx.getTypeAlignInChars(E->getType());
    if (const auto *ME = dyn_cast<MemberExpr>(E)) {
      const auto *FD = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (!FD || FD->getType()->isReferenceType() || FD->isBitField() ||
          FD->getParent()->isInvalidDecl())
        return Natural;
      CharUnits Base = ME->isArrow()
                           ? Ctx.getTypeAlignInChars(
                                 Ctx.getCanonicalTagType(FD->getParent()))
                           : knownAlignment(ME->getBase());
      return Base.alignmentAtOffset(
          Ctx.toCharUnitsFromBits(Ctx.getFieldOffset(FD)));
    }
    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      const Expr *Array = ASE->getBase()->IgnoreParenImpCasts();
      return Array->getType()->isArrayType()
                 ? std::min(knownAlignment(Array), Natural)
                 : Natural;
    }
    if (const auto *CE = dyn_cast<CastExpr>(E)) {
      if (CE->getCastKind() == CK_NoOp && CE->getSubExpr()->isGLValue())
        return knownAlignment(CE->getSubExpr());
      if (CE->getCastKind() == CK_DerivedToBase ||
          CE->getCastKind() == CK_UncheckedDerivedToBase)
        return CE->isGLValue()
                   ? std::min(knownAlignment(CE->getSubExpr()), Natural)
                   : Natural;
    }
    return Natural;
  }

  /// Reports \p Borrowed, a glvalue that \p E borrows, if it is a member that
  /// may not be aligned for its type, as whoever uses the borrow expects.
  void checkBorrowedAlignment(const Expr *E, const Expr *Borrowed) {
    QualType T = Borrowed->getType();
    if (!Borrowed->isGLValue() || T->isDependentType() ||
        T->isIncompleteType() || T->isFunctionType() ||
        T->isSafeCxxUnsizedType() || isUnsafeQualified(T))
      return;
    if (knownAlignment(Borrowed) < Ctx.getTypeAlignInChars(T))
      found(E, UnsafeOpKind::PackedBorrow);
  }

  /// The expressions whose value, a reference, nothing is read or written
  /// through: those of a statement of their own and those that initialize
  /// another reference. Naming that one is unsafe.
  llvm::SmallPtrSet<const Expr *, 4> UnusedReferences;

  void markReferenceUnused(const Expr *E) {
    while (E) {
      E = E->IgnoreParens();
      UnusedReferences.insert(E);
      if (const auto *Full = dyn_cast<FullExpr>(E))
        E = Full->getSubExpr();
      else if (const auto *CE = dyn_cast<CastExpr>(E);
               CE && (CE->getCastKind() == CK_NoOp ||
                      CE->getCastKind() == CK_ToVoid ||
                      CE->getCastKind() == CK_DerivedToBase ||
                      CE->getCastKind() == CK_UncheckedDerivedToBase))
        E = CE->getSubExpr();
      else if (const auto *Call = dyn_cast<CallExpr>(E);
               Call && returnsArgument(Call) && Call->getNumArgs())
        E = Call->getArg(0);
      else if (const auto *BO = dyn_cast<BinaryOperator>(E);
               BO && BO->getOpcode() == BO_Comma)
        E = BO->getRHS();
      else
        return;
    }
  }

  /// Marks the arguments of a call that initialize reference parameters.
  template <typename ArgRange>
  void markReferenceArguments(const FunctionDecl *FD, ArgRange Args,
                              bool SkipObject) {
    if (!FD)
      return;
    unsigned I = 0;
    for (const Expr *Arg : Args) {
      if (std::exchange(SkipObject, false))
        continue;
      if (I >= FD->getNumParams())
        break;
      if (FD->getParamDecl(I++)->getType()->isReferenceType())
        markReferenceUnused(Arg);
    }
  }

  /// Whether \p CE calls a builtin that returns its argument.
  static bool returnsArgument(const CallExpr *CE) {
    const FunctionDecl *FD = CE->getDirectCallee();
    switch (FD ? FD->getBuiltinID() : 0) {
    case Builtin::BImove:
    case Builtin::BIforward:
    case Builtin::BIas_const:
    case Builtin::BImove_if_noexcept:
    case Builtin::BIforward_like:
      return true;
    default:
      return false;
    }
  }

  /// A defaulted assignment operator returns the object it is called on.
  static bool isDefaultedAssignment(const FunctionDecl *FD) {
    const auto *MD = dyn_cast_or_null<CXXMethodDecl>(FD);
    return MD && MD->isDefaulted() &&
           (MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator());
  }

  /// When the default member initializer of a member is part of an aggregate
  /// initialization or a defaulted constructor, that member. No body is checked
  /// that would tell which members have a value when it is evaluated, or that
  /// what it borrows from the object isn't kept.
  const FieldDecl *UncheckedThisOf = nullptr;

  /// Whether \p E is a member of scalar type of the object being initialized
  /// that was initialized before UncheckedThisOf.
  bool isEarlierMember(const Expr *E) const {
    const auto *ME = dyn_cast<MemberExpr>(E->IgnoreParens());
    const auto *FD = ME ? dyn_cast<FieldDecl>(ME->getMemberDecl()) : nullptr;
    return FD && isa<CXXThisExpr>(ME->getBase()->IgnoreParenImpCasts()) &&
           FD->getType()->isScalarType() &&
           FD->getParent()->getCanonicalDecl() ==
               UncheckedThisOf->getParent()->getCanonicalDecl() &&
           !FD->getParent()->isUnion() &&
           FD->getFieldIndex() < UncheckedThisOf->getFieldIndex();
  }

  /// Whether the default member initializers being visited are those of a
  /// constructor whose body the borrow checker checks.
  bool InCheckedConstructor = false;

  void VisitInitListExpr(const InitListExpr *E) {
    llvm::SaveAndRestore Aggregate(InCheckedConstructor, false);
    checkModelled(E);
    for (const Expr *Init : E->inits())
      if (Init && Init->isGLValue())
        markReferenceUnused(Init);
    Inherited::VisitStmt(E);
  }

  void VisitCXXParenListInitExpr(const CXXParenListInitExpr *E) {
    llvm::SaveAndRestore Aggregate(InCheckedConstructor, false);
    checkModelled(E);
    Inherited::VisitStmt(E);
  }

  void VisitCXXThisExpr(const CXXThisExpr *E) {
    if (InLambda)
      found(E, UnsafeOpKind::CapturedThis);
    else if (UncheckedThisOf)
      found(E, UnsafeOpKind::InitializerThis);
  }

  void VisitLambdaExpr(const LambdaExpr *E) {
    // Capturing 'this' only makes a pointer.
    for (const Expr *Init : E->capture_inits())
      if (Init && !isa<CXXThisExpr>(Init->IgnoreParenImpCasts()))
        Visit(Init);
  }

  void VisitDeclRefExpr(const DeclRefExpr *E) {
    // A structured binding into a reference names part of what the
    // reference refers to, which the borrow checker does not follow.
    if (const auto *BD = dyn_cast<BindingDecl>(E->getDecl())) {
      const auto *DD = dyn_cast_or_null<VarDecl>(BD->getDecomposedDecl());
      if (!DD)
        return;
      if (isMutableGlobal(DD))
        found(E, UnsafeOpKind::MutableGlobal);
      else if (DD->getType()->isReferenceType() && !DD->isImplicit())
        found(E, UnsafeOpKind::LegacyReference);
      else
        checkStaticVariable(E, DD);
      for (const Expr *Part = BD->getBinding(); Part;) {
        const auto *ME = dyn_cast<MemberExpr>(Part->IgnoreParenImpCasts());
        const auto *FD = ME ? dyn_cast<FieldDecl>(ME->getMemberDecl()) : nullptr;
        if (!FD)
          break;
        QualType Object = ME->isArrow()
                              ? ME->getBase()->getType()->getPointeeType()
                              : ME->getBase()->getType();
        if (FD->isMutable() && !Object.isNull() && Object.isConstQualified()) {
          found(E, UnsafeOpKind::MutableMember);
          break;
        }
        Part = ME->getBase();
      }
      return;
    }
    checkMemberFunctionName(E, E->getDecl());
    const auto *VD = dyn_cast<VarDecl>(E->getDecl());
    if (!VD)
      return;
    if (CountInitializingBorrowsIn && VD->isLocalVarDecl() && !VD->hasInit())
      found(E, UnsafeOpKind::Unmodelled);
    if (isMutableGlobal(VD))
      found(E, UnsafeOpKind::MutableGlobal);
    // Implicit references, such as the range of a range-based for loop, are
    // part of a construct that is checked as a whole.
    else if (VD->getType()->isReferenceType() && !VD->isImplicit() &&
             !(TrustedParamsOf && isa<ParmVarDecl>(VD) &&
               VD->getDeclContext() == TrustedParamsOf))
      found(E, UnsafeOpKind::LegacyReference);
    else
      checkStaticVariable(E, VD);
  }

  void checkStaticVariable(const Expr *E, const VarDecl *VD) {
    StaticVariableHazard Hazard =
        getStaticVariableHazard(SemaRef, E->getExprLoc(), VD);
    if (Hazard == StaticVariableHazard::None)
      return;
    size_t Before = Found.size();
    found(E, UnsafeOpKind::StaticVariable);
    if (Found.size() != Before) {
      Found.back().Variable = VD;
      Found.back().Hazard = Hazard;
    }
  }

  // Operations in a default argument or default member initializer are
  // reported where it is used, since that is where they are performed.
  void VisitCXXDefaultArgExpr(const CXXDefaultArgExpr *E) {
    SmallVector<const Expr *, 4> Added;
    if (ExemptDefaultArgs.count(E))
      exemptInit(E->getExpr(), /*InDefaultArg=*/true, &Added);
    visitAtUseLocation(E->getExpr(), E->getUsedLocation());
    for (const Expr *Exempted : Added)
      ExemptInits.erase(Exempted);
  }

  void VisitCXXDefaultInitExpr(const CXXDefaultInitExpr *E) {
    llvm::SaveAndRestore This(UncheckedThisOf,
                              InCheckedConstructor ? nullptr : E->getField());
    visitAtUseLocation(E->getExpr(), E->getUsedLocation());
  }

  void VisitAsmStmt(const AsmStmt *S) {
    found(S, S->getAsmLoc(), UnsafeOpKind::InlineAsm);
  }

private:
  /// When valid, the location every operation found is reported at.
  SourceLocation UseLoc;

  /// The constructor, conversion and temporary-binding expressions that
  /// initialize the parameters of an exempt call or the parameters declared
  /// with an unsafe-qualified type.
  llvm::SmallPtrSet<const Expr *, 4> ExemptInits;

  /// The expressions that name the function of a call.
  llvm::SmallPtrSet<const Expr *, 4> CalledNames;

  /// Exempts the outermost initialization of the parameter that \p Arg
  /// initializes: its converting constructor or conversion function call and
  /// the destruction of the temporary it creates.
  void exemptParamInit(const Expr *Arg) {
    exemptInit(Arg, /*InDefaultArg=*/false, nullptr);
  }

  /// The default arguments used by the initialization of an exempt
  /// parameter. Their initializations are exempt while each is visited.
  llvm::SmallPtrSet<const CXXDefaultArgExpr *, 4> ExemptDefaultArgs;

  /// Exempts the initialization \p Arg. A default argument's expression is
  /// shared by all its uses, so the use is recorded instead, and when it is
  /// visited, its initialization is exempted (with \p InDefaultArg set) for
  /// the duration of that visit only, recording the additions in \p Added.
  /// A default argument is not written at the call, so an explicit
  /// temporary in it ('const A& a = A()') is part of the initialization.
  void exemptInit(const Expr *Arg, bool InDefaultArg,
                  SmallVectorImpl<const Expr *> *Added) {
    auto Exempt = [&](const Expr *E) {
      if (ExemptInits.insert(E).second && Added)
        Added->push_back(E);
    };
    while (Arg) {
      Arg = Arg->IgnoreParens();
      if (const auto *DAE = dyn_cast<CXXDefaultArgExpr>(Arg)) {
        ExemptDefaultArgs.insert(DAE);
        return;
      } else if (const auto *BTE = dyn_cast<CXXBindTemporaryExpr>(Arg)) {
        Exempt(BTE);
        Arg = BTE->getSubExpr();
      } else if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(Arg)) {
        Arg = MTE->getSubExpr();
      } else if (const auto *ICE = dyn_cast<ImplicitCastExpr>(Arg)) {
        Arg = ICE->getSubExpr();
      } else if (const auto *CE = dyn_cast<CXXConstructExpr>(Arg)) {
        if (InDefaultArg || !isa<CXXTemporaryObjectExpr>(CE))
          Exempt(CE);
        return;
      } else if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(Arg)) {
        if (isa_and_nonnull<CXXConversionDecl>(MCE->getMethodDecl()))
          Exempt(MCE);
        return;
      } else {
        return;
      }
    }
  }

  template <typename ArgRange> void exemptParamInits(ArgRange Args) {
    for (const Expr *Arg : Args)
      exemptParamInit(Arg);
  }

  /// Exempts the initializations of the parameters of \p FD that are
  /// declared with an unsafe-qualified type. The qualifier is not part of
  /// the function type, so it is read from the parameter declarations. When
  /// \p SkipObject is set, the first argument is the object of a member
  /// operator call.
  template <typename ArgRange>
  void exemptUnsafeParamInits(const FunctionDecl *FD, ArgRange Args,
                              bool SkipObject) {
    if (!FD)
      return;
    unsigned I = 0, NumParams = FD->getNumParams();
    for (const Expr *Arg : Args) {
      if (SkipObject) {
        SkipObject = false;
        continue;
      }
      if (I >= NumParams)
        break;
      if (isUnsafeQualified(FD->getParamDecl(I++)->getType()))
        exemptParamInit(Arg);
    }
  }

  /// Whether a call to a function that is not safe is exempt because an
  /// argument or the object is of unsafe-qualified type.
  bool isExemptCall(const CallExpr *CE) {
    if (const auto *PDE = dyn_cast<CXXPseudoDestructorExpr>(
            CE->getCallee()->IgnoreParens()))
      return isUnsafeQualifiedOperand(PDE->getBase());
    if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE))
      if (isUnsafeQualifiedOperand(MCE->getImplicitObjectArgument()))
        return true;
    // 'x[i; unsafe]' of a class calls 'operator[](..., no_runtime_check)'
    // with a tag argument built at the ']', which nothing written spans.
    if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(CE);
        OCE && OCE->getOperator() == OO_Subscript && OCE->getNumArgs() > 2) {
      const Expr *Tag = OCE->getArg(OCE->getNumArgs() - 1)->IgnoreImplicit();
      if (Tag->getBeginLoc() == OCE->getEndLoc() &&
          Tag->getEndLoc() == OCE->getEndLoc())
        return true;
    }
    return llvm::any_of(CE->arguments(), isUnsafeQualifiedOperand);
  }

  /// Visits \p E, reporting its operations at \p Loc. The outermost use
  /// location wins, so a default argument used inside a default member
  /// initializer is reported where the initializer is used.
  void visitAtUseLocation(const Expr *E, SourceLocation Loc) {
    if (UseLoc.isValid() || Loc.isInvalid()) {
      Visit(E);
      return;
    }
    UseLoc = Loc;
    Visit(E);
    UseLoc = SourceLocation();
  }

  /// Visits a condition unless it was marked 'unsafe'. A condition that
  /// declares a variable is represented by the declaration and an expression
  /// naming the variable; neither is checked when the initializer is marked.
  void visitCondition(const DeclStmt *CondDeclStmt, const VarDecl *CondVar,
                      const Expr *Cond) {
    if (!SearchUnsafeRegions &&
        ((CondVar && Context.isSafeCxxUnsafeOperand(CondVar->getInit())) ||
         Context.isSafeCxxUnsafeOperand(Cond))) {
      const Stmt *Region = CondDeclStmt ? static_cast<const Stmt *>(CondDeclStmt)
                                        : Cond;
      if (Region)
        UnsafeRegions.push_back(
            {Region, Region->getBeginLoc(), UnsafeRegion::Condition});
      return;
    }
    visitIfPresent(CondDeclStmt);
    if (!CondVar)
      visitIfPresent(Cond);
  }

  /// Whether \p CE is a virtual call that may run an override of \p FD that is
  /// not safe. Only a function whose type is safe requires safe overrides; a
  /// defaulted one that is safe because its definition is does not.
  bool mayCallUnsafeOverride(const CallExpr *CE, const FunctionDecl *FD) {
    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    if (!MD || !MD->isVirtual() ||
        isSafeFunctionType(MD->getType()->getAs<FunctionProtoType>()))
      return false;
    if (const auto *ME =
            dyn_cast<MemberExpr>(CE->getCallee()->IgnoreParenImpCasts());
        ME && !ME->performsVirtualDispatch(Ctx.getLangOpts()))
      return false;
    const Expr *Object = nullptr;
    if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(CE))
      Object = MCE->getImplicitObjectArgument();
    else if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(CE);
             OCE && OCE->getNumArgs())
      Object = OCE->getArg(0);
    if (!Object)
      return true;
    const CXXMethodDecl *Known =
        MD->getDevirtualizedMethod(Object, /*IsAppleKext=*/false);
    return !Known || !isSafeToCall(SemaRef, Known);
  }

  /// Whether \p CE is written as a destructor call, 'x.~T()' or 'p->~T()',
  /// of a class or of any other type.
  static bool isExplicitDestructorCall(const CallExpr *CE) {
    return isa_and_nonnull<CXXDestructorDecl>(CE->getDirectCallee()) ||
           isa<CXXPseudoDestructorExpr>(CE->getCallee()->IgnoreParens());
  }

  bool isSafeCallee(const CallExpr *CE) {
    if (const FunctionDecl *FD = CE->getDirectCallee())
      return (isSafeToCall(SemaRef, FD) && !mayCallUnsafeOverride(CE, FD)) ||
             isFailedAssert(SemaRef, CE, FD);

    const Expr *Callee = CE->getCallee()->IgnoreParens();
    QualType T = Callee->getType();
    if (T->isSpecificPlaceholderType(BuiltinType::BoundMember))
      T = Expr::findBoundMemberType(Callee);
    else if (const auto *PT = T->getAs<PointerType>())
      T = PT->getPointeeType();
    else if (const auto *BPT = T->getAs<BlockPointerType>())
      T = BPT->getPointeeType();
    else if (const auto *RT = T->getAs<ReferenceType>())
      T = RT->getPointeeType();
    if (T.isNull())
      return false;
    return isSafeFunctionType(T->getAs<FunctionProtoType>());
  }
};

} // namespace

/// Calls \p Fn with the type of each member and base that \p Dtor destroys.
/// Destroying an unsafe-qualified one is exempt, so those are left out.
static void
forEachDestroyedSubobject(const CXXDestructorDecl *Dtor,
                          llvm::function_ref<void(QualType)> Fn) {
  auto Visit = [&](QualType T) {
    if (!isUnsafeQualified(T))
      Fn(T);
  };
  const CXXRecordDecl *RD = Dtor->getParent();
  if (RD->isChoice()) {
    // A choice destroys its active payload, never its storage union.
    for (const Decl *D : RD->decls())
      if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
        if (const FieldDecl *Payload = Alt->getStorageField())
          Visit(Payload->getType());
  } else if (!RD->isUnion()) {
    for (const FieldDecl *Field : RD->fields())
      if (!Field->isSafeCxxPhantomData())
        Visit(Field->getType());
  }
  for (const CXXBaseSpecifier &Base : RD->bases())
    Visit(Base.getType());
}

/// Calls \p Fn with each type whose objects \p Dtor says it destroys without
/// their being members or bases: the types of '__phantom_data' members and,
/// for a '[[unsafe::drop_only]]' destructor, the type arguments of its class.
/// Unsafe-qualified ones are exempt.
static void forEachOwnedElement(const CXXDestructorDecl *Dtor,
                                llvm::function_ref<void(QualType)> Fn) {
  auto Visit = [&](QualType T) {
    if (!T->isDependentType() && !isUnsafeQualified(T))
      Fn(T);
  };
  const CXXRecordDecl *RD = Dtor->getParent();
  for (const FieldDecl *Field : RD->fields())
    if (Field->isSafeCxxPhantomData())
      Visit(Field->getType());
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!Spec || !Dtor->hasAttr<SafeCxxDropOnlyAttr>())
    return;
  auto VisitArg = [&](const TemplateArgument &Arg, auto &Self) -> void {
    if (Arg.getKind() == TemplateArgument::Type)
      Visit(Arg.getAsType());
    else if (Arg.getKind() == TemplateArgument::Pack)
      for (const TemplateArgument &Elem : Arg.pack_elements())
        Self(Elem, Self);
  };
  for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray())
    VisitArg(Arg, VisitArg);
}

/// The destructor that destroying an object of type \p T runs, or null if it
/// does nothing or \p T is incomplete. The class may be named only behind a
/// pointer so far, so it is completed and its defaulted destructor defined,
/// as the definition of a container's destructor will do.
static const CXXDestructorDecl *completeDestructor(Sema &S, QualType T,
                                                   SourceLocation Loc) {
  T = S.Context.getBaseElementType(T);
  if (!T->getAsCXXRecordDecl() || !S.isCompleteType(Loc, T))
    return nullptr;
  CXXRecordDecl *RD = T->getAsCXXRecordDecl()->getDefinition();
  if (!RD || RD->isInvalidDecl() || RD->isDependentContext() ||
      RD->hasTrivialDestructor())
    return nullptr;
  CXXDestructorDecl *Dtor = S.LookupDestructor(RD);
  if (Dtor && Dtor->isDefaulted() && !Dtor->isDeleted() &&
      !Dtor->isDefined() && !Dtor->willHaveBody())
    S.DefineImplicitDestructor(Loc, Dtor->getFirstDecl() == Dtor
                                        ? Dtor
                                        : cast<CXXDestructorDecl>(
                                              Dtor->getFirstDecl()));
  return Dtor;
}

static const CXXMethodDecl *
getOverriddenSafeDestructor(const CXXMethodDecl *Dtor);

/// Whether \p Dtor is virtual and an override of it need not be safe, because
/// neither it nor a destructor it overrides is declared safe.
static bool mayRunUnsafeOverride(const CXXDestructorDecl *Dtor) {
  return Dtor->isVirtual() && !Dtor->getParent()->isEffectivelyFinal() &&
         !isSafeFunctionType(Dtor->getType()->getAs<FunctionProtoType>()) &&
         !getOverriddenSafeDestructor(Dtor);
}

/// Whether \p Dtor, the destructor of a container, destroys elements whose
/// destructor is not safe. The elements are reached through a pointer, so
/// they may be of a class derived from the element type.
static bool destroysUnsafeElement(Sema &S, const CXXDestructorDecl *Dtor) {
  bool Unsafe = false;
  forEachOwnedElement(Dtor, [&](QualType T) {
    if (Unsafe)
      return;
    const CXXDestructorDecl *Elem =
        completeDestructor(S, T, Dtor->getLocation());
    Unsafe = Elem && (mayRunUnsafeOverride(Elem) || !isSafeToCall(S, Elem));
  });
  return Unsafe;
}

namespace {
/// Why destroying an object is unsafe.
struct UnsafeDestruction {
  /// The destructor that is not safe.
  const CXXDestructorDecl *Dtor;
  /// The destructor is safe to call itself, but an override may not be.
  bool ByOverride = false;
  /// A container destroys the object as an element.
  bool IsElement = false;
};
} // namespace

/// Finds the destructor that makes \p Dtor, which isSafeToCall rejects,
/// unsafe to call: \p Dtor itself, or one that it runs for a member, base or
/// element. Returns nothing for a destructor in \p Visited, whose cause is
/// being looked for already.
static std::optional<UnsafeDestruction>
findUnsafeDestruction(Sema &S, const CXXDestructorDecl *Dtor,
                      llvm::SmallPtrSetImpl<const Decl *> &Visited) {
  std::optional<UnsafeDestruction> Result;
  if (!Visited.insert(Dtor->getCanonicalDecl()).second)
    return std::nullopt;
  forEachOwnedElement(Dtor, [&](QualType T) {
    if (Result)
      return;
    const CXXDestructorDecl *Elem =
        completeDestructor(S, T, Dtor->getLocation());
    if (!Elem)
      return;
    if (!isSafeToCall(S, Elem)) {
      Result = findUnsafeDestruction(S, Elem, Visited);
      if (Result)
        Result->IsElement |= Result->Dtor == Elem;
    } else if (mayRunUnsafeOverride(Elem)) {
      Result = {Elem, /*ByOverride=*/true, /*IsElement=*/true};
    }
  });
  if (!Result && Dtor->isDefaulted())
    forEachDestroyedSubobject(Dtor, [&](QualType T) {
      if (Result)
        return;
      if (const CXXDestructorDecl *Sub = getNonTrivialDestructor(S.Context, T);
          Sub && !isSafeToCall(S, Sub))
        Result = findUnsafeDestruction(S, Sub, Visited);
    });
  // A defaulted destructor or a container's that has no other cause was
  // reached again from one of its own subobjects or elements.
  if (!Result && (Dtor->isDefaulted() || destroysUnsafeElement(S, Dtor)) &&
      Visited.size() > 1)
    return std::nullopt;
  return Result ? *Result : UnsafeDestruction{Dtor};
}

/// Whether the type of \p P, a parameter of \p FD, comes from a template
/// argument. Such a parameter is not checked for a destructor that is not
/// safe: safe code can't get an object to pass without an error where the
/// object is created or declared, and code that is not safe may use a
/// template of safe functions with the type.
static bool isParamTypeInstantiated(const FunctionDecl *FD,
                                    const ParmVarDecl *P) {
  const FunctionDecl *Pattern = FD->getTemplateInstantiationPattern();
  if (!Pattern)
    return false;
  // An expanded parameter pack shifts the positions after it.
  if (Pattern->getNumParams() != FD->getNumParams())
    return true;
  const ParmVarDecl *Written =
      Pattern->getParamDecl(P->getFunctionScopeIndex());
  return Written->isParameterPack() || Written->getType()->isDependentType();
}

/// Finds the unsafe operations in the definition of \p FD: the constructor
/// initializers of a constructor (written or implicit, except those marked
/// 'unsafe'), \p Body, the destruction of by-value parameters, and the
/// destruction of members and bases by a destructor. The destructor calls of
/// the last two are not in the AST.
static void findUnsafeOperationsInDefinition(UnsafeOperationFinder &Finder,
                                             Sema &S,
                                             const FunctionDecl *FD,
                                             const Stmt *Body) {
  Finder.InLambda = isLambdaCallOperator(FD);
  if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD)) {
    for (const CXXCtorInitializer *Init : Ctor->inits()) {
      const Expr *E = Init->getInit();
      if (!E)
        continue;
      if (E->isGLValue())
        Finder.markReferenceUnused(E);
      llvm::SaveAndRestore Checked(Finder.InCheckedConstructor,
                                   !FD->isDefaulted());
      if (!S.Context.isSafeCxxUnsafeOperand(E))
        Finder.Visit(E);
      else if (Init->isWritten())
        Finder.UnsafeRegions.push_back(
            {E, Init->getSourceLocation(),
             UnsafeOperationFinder::UnsafeRegion::MemInit});
    }
  }

  if (Body)
    Finder.Visit(Body);

  // The function destroys its by-value parameters. The compiler's own
  // definitions take none of class type.
  if (!FD->isDefaulted())
    for (const ParmVarDecl *P : FD->parameters())
      if (!isUnsafeQualified(P->getType()) && !isParamTypeInstantiated(FD, P))
        if (const CXXDestructorDecl *Dtor =
                completeDestructor(S, P->getType(), P->getLocation());
            Dtor && !isSafeToCall(S, Dtor))
          Finder.found(nullptr, P->getLocation(), UnsafeOpKind::Destroy, Dtor);

  if (const auto *Dtor = dyn_cast<CXXDestructorDecl>(FD))
    forEachDestroyedSubobject(Dtor, [&](QualType T) {
      if (const CXXDestructorDecl *Sub = getNonTrivialDestructor(S.Context, T);
          Sub && !isSafeToCall(S, Sub))
        Finder.found(Body, Dtor->getLocation(), UnsafeOpKind::Destroy, Sub);
    });
}

/// Returns whether \p FD is a defaulted special member (implicitly declared,
/// or declared '= default') whose definition performs only safe operations.
/// Such a member is safe to call even though its type is not marked safe.
/// The result needs the definition, which exists once the member has been
/// used in an evaluated context; until then the member is not safe.
static bool isSafeDefaultedSpecialMember(Sema &S, const FunctionDecl *FD) {
  if (!FD->isDefaulted() || FD->isDeleted())
    return false;
  // A defaulted comparison compares the bases and members in turn, and can be
  // a friend.
  if (!FD->getDefaultedFunctionKind().isComparison()) {
    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    if (!MD || (!isa<CXXConstructorDecl, CXXDestructorDecl>(MD) &&
                !MD->isCopyAssignmentOperator() &&
                !MD->isMoveAssignmentOperator()))
      return false;
  }

  const FunctionDecl *Def = nullptr;
  if (!FD->isDefined(Def) || !Def)
    return false;

  auto &Known = S.Context.SafeCxxDefaultedSafety;
  if (auto It = Known.find(Def); It != Known.end())
    return It->second;

  // A class may own objects of its own type, as a tree node holding a vector
  // of nodes does. Its destructor is safe if everything else it does is, so
  // one that is being checked counts as safe.
  auto &Checking = S.SafeCxxDefaultedChecking;
  if (auto *It = llvm::find(Checking.Stack, Def); It != Checking.Stack.end()) {
    unsigned Depth = It - Checking.Stack.begin();
    Checking.LowestAssumed = std::min(Checking.LowestAssumed, Depth);
    return true;
  }
  unsigned Depth = Checking.Stack.size();
  unsigned Outer = std::exchange(Checking.LowestAssumed, ~0U);
  Checking.Stack.push_back(Def);

  UnsafeOperationFinder Finder(S, /*StopAtFirst=*/true);
  Finder.TrustedParamsOf = Def;
  findUnsafeOperationsInDefinition(Finder, S, Def, Def->getBody());
  bool IsSafe = Finder.Found.empty();

  // An unsafe operation settles the answer. A safe one that relied on a
  // member still being checked is not recorded, since that member may turn
  // out to be unsafe.
  Checking.Stack.pop_back();
  bool Relied = IsSafe && Checking.LowestAssumed < Depth;
  if (!Relied)
    Known[Def] = IsSafe;
  Checking.LowestAssumed =
      Relied ? std::min(Outer, Checking.LowestAssumed) : Outer;
  return IsSafe;
}

/// The destructor that destroying an object of type \p T runs, if it is not
/// safe to call.
static const CXXDestructorDecl *getUnsafeDestructor(Sema &S, QualType T,
                                                    SourceLocation Loc) {
  if (T.isNull() || T->isDependentType() || isUnsafeQualified(T))
    return nullptr;
  const CXXDestructorDecl *Dtor = completeDestructor(S, T, Loc);
  return Dtor && !isSafeToCall(S, Dtor) ? Dtor : nullptr;
}

/// If \p FD can destroy an object that a parameter, a member of one, or its
/// object borrows or points to, or a part of one, and doing so is not safe,
/// returns the destructor.
static const CXXDestructorDecl *
getUnsafeDestructorOfParams(Sema &S, const FunctionDecl *FD,
                            SourceLocation Loc) {
  llvm::SmallPtrSet<const CXXRecordDecl *, 8> Visited;
  std::function<const CXXDestructorDecl *(QualType)> Check =
      [&](QualType T) -> const CXXDestructorDecl * {
    QualType Pointee;
    if (const auto *Borrow = T->getAs<BorrowType>())
      Pointee = Borrow->getPointeeType();
    else
      Pointee = T->getPointeeType();
    QualType Object = T;
    if (!Pointee.isNull()) {
      if (Pointee.isConstQualified())
        return nullptr;
      if (Pointee->isSafeCxxSliceType())
        Pointee = S.Context.getSafeCxxSliceElementType(Pointee);
      if (const CXXDestructorDecl *Dtor = getUnsafeDestructor(S, Pointee, Loc))
        return Dtor;
      Object = Pointee;
    }
    // What the members of a class borrow or point to, as those of an
    // iterator do, is reached through it.
    if (isUnsafeQualified(Object))
      return nullptr;
    const auto *RD =
        S.Context.getBaseElementType(Object)->getAsCXXRecordDecl();
    if (!RD || !RD->hasDefinition() || RD->isDependentType() ||
        !Visited.insert(RD->getCanonicalDecl()).second)
      return nullptr;
    RD = RD->getDefinition();
    for (const CXXBaseSpecifier &B : RD->bases())
      if (const CXXDestructorDecl *Dtor = Check(B.getType()))
        return Dtor;
    for (const FieldDecl *F : RD->fields())
      if (const CXXDestructorDecl *Dtor = Check(F->getType()))
        return Dtor;
    return nullptr;
  };
  for (const ParmVarDecl *P : FD->parameters())
    if (const CXXDestructorDecl *Dtor = Check(P->getType()))
      return Dtor;
  if (const auto *MD = dyn_cast<CXXMethodDecl>(FD);
      MD && MD->isImplicitObjectMemberFunction() && !MD->isConst())
    return getUnsafeDestructor(
        S, QualType(S.Context.getCanonicalTagType(MD->getParent())), Loc);
  return nullptr;
}

/// Looks for an object that \p FD, an instantiation of a template, destroys
/// although its destructor is not safe. Unsafe regions are searched too:
/// their author answers for everything but the choice of template arguments.
/// Returns the destructor, or null.
static const CXXDestructorDecl *
findDestructionInBody(Sema &S, const FunctionDecl *FD, SourceLocation Loc,
                      llvm::SmallPtrSetImpl<const Decl *> &Visited) {
  if (!FD->getTemplateInstantiationPattern() ||
      !Visited.insert(FD->getCanonicalDecl()).second)
    return nullptr;
  const CXXDestructorDecl *OfParams = getUnsafeDestructorOfParams(S, FD, Loc);
  if (!OfParams)
    return nullptr;
  if (!FD->isDefined())
    S.InstantiateFunctionDefinition(Loc, const_cast<FunctionDecl *>(FD));
  const FunctionDecl *Def = nullptr;
  if (!FD->isDefined(Def) || !Def->getBody())
    return OfParams;

  UnsafeOperationFinder Finder(S, /*StopAtFirst=*/false);
  Finder.SearchUnsafeRegions = true;
  SmallVector<const FunctionDecl *, 8> Callees;
  Finder.Callees = &Callees;
  findUnsafeOperationsInDefinition(Finder, S, Def, Def->getBody());
  for (const UnsafeOp &Op : Finder.Found) {
    if (Op.Kind == UnsafeOpKind::Destroy)
      return cast<CXXDestructorDecl>(Op.Callee);
    QualType T;
    if (Op.Kind == UnsafeOpKind::Delete)
      T = cast<CXXDeleteExpr>(Op.S)->getDestroyedType();
    else if (Op.Kind == UnsafeOpKind::ExplicitDestructorCall)
      if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(Op.S))
        T = MCE->getObjectType();
    if (const CXXDestructorDecl *Dtor = getUnsafeDestructor(S, T, Loc))
      return Dtor;
  }
  for (const FunctionDecl *Callee : Callees)
    if (const CXXDestructorDecl *Dtor =
            findDestructionInBody(S, Callee, Loc, Visited))
      return Dtor;
  return nullptr;
}

static const CXXDestructorDecl *findDestructionInCall(Sema &S,
                                                      const FunctionDecl *FD,
                                                      SourceLocation Loc) {
  llvm::SmallPtrSet<const Decl *, 8> Visited;
  return findDestructionInBody(S, FD, Loc, Visited);
}

const Stmt *Sema::findUnsafeOperation(const Expr *E) {
  assert(!E->isInstantiationDependent() &&
         "safeness of a dependent expression is not known");
  UnsafeOperationFinder Finder(*this, /*StopAtFirst=*/true);
  Finder.Visit(E);
  return Finder.Found.empty() ? nullptr : Finder.Found.front().S;
}

/// Fix-its wrapping the statement that holds \p S in an unsafe-block, as
/// 'unsafe { x = *p; }'. An unsafe-block doesn't open a scope, so a wrapped
/// declaration stays visible after it. Only an expression, declaration or
/// return statement directly in a block is wrapped; a larger statement (a
/// loop, an 'if') would widen the unsafe region past the operation. In the
/// expression of a match arm, 'unsafe' goes before that expression, and the
/// second fix-it is empty.
static std::optional<std::pair<FixItHint, FixItHint>>
getUnsafeBlockFixIt(Sema &S, const ParentMap &Parents, const Stmt *Op,
                    const Stmt *&Wrapped) {
  const Stmt *Cur = Op;
  const Stmt *Parent = Parents.getParent(Cur);
  while (Parent && !isa<CompoundStmt>(Parent)) {
    if (const auto *M = dyn_cast<SafeCxxMatchExpr>(Parent))
      for (unsigned I = 0, N = M->getNumArms(); I != N; ++I)
        if (M->getArmBody(I) == Cur) {
          SourceLocation Begin = Cur->getBeginLoc();
          if (Begin.isInvalid() || Begin.isMacroID())
            return std::nullopt;
          Wrapped = Cur;
          return std::make_pair(FixItHint::CreateInsertion(Begin, "unsafe "),
                                FixItHint());
        }
    Cur = Parent;
    Parent = Parents.getParent(Cur);
  }
  if (!Parent || !(isa<Expr, DeclStmt, ReturnStmt>(Cur)))
    return std::nullopt;
  SourceLocation Begin = Cur->getBeginLoc();
  SourceLocation End = Cur->getEndLoc();
  if (Begin.isInvalid() || End.isInvalid() || Begin.isMacroID() ||
      End.isMacroID())
    return std::nullopt;
  SourceLocation After;
  if (isa<DeclStmt>(Cur))
    After = S.getLocForEndOfToken(End);
  else
    After = Lexer::findLocationAfterToken(End, tok::semi, S.getSourceManager(),
                                          S.getLangOpts(),
                                          /*SkipTrailingWhitespaceAndNewLine=*/
                                          false);
  if (After.isInvalid())
    return std::nullopt;
  Wrapped = Cur;
  return std::make_pair(FixItHint::CreateInsertion(Begin, "unsafe { "),
                        FixItHint::CreateInsertion(After, " }"));
}

/// Warns about each unsafe region \p Finder passed over in the definition of
/// \p FD that holds no unsafe operation, as Rust's 'unused_unsafe'. A region
/// nested in another is searched as part of it and not reported on its own.
static void diagnoseUnusedUnsafeRegions(Sema &S, const FunctionDecl *FD,
                                        const UnsafeOperationFinder &Finder) {
  // Code that failed to compile is not in the AST, so a region holding it
  // may look empty.
  if (Finder.UnsafeRegions.empty() || isInTemplateInstantiation(FD) ||
      S.Diags.hasUncompilableErrorOccurred())
    return;
  const SourceManager &SM = S.getSourceManager();
  for (const UnsafeOperationFinder::UnsafeRegion &R : Finder.UnsafeRegions) {
    const Stmt *Region = R.S;
    SourceLocation Loc = R.Loc;
    if (Loc.isInvalid() || Loc.isMacroID() ||
        S.Diags.isIgnored(diag::warn_unused_unsafe, Loc))
      continue;
    UnsafeOperationFinder Search(S, /*StopAtFirst=*/true);
    Search.SearchUnsafeRegions = true;
    Search.CountInitializingBorrowsIn = FD;
    Search.InLambda = isLambdaCallOperator(FD);
    Search.Visit(Region);
    if (!Search.Found.empty())
      continue;
    const auto *Block = dyn_cast<UnsafeStmt>(Region);
    auto D = S.Diag(Loc, diag::warn_unused_unsafe)
             << static_cast<unsigned>(R.Kind);
    // Without 'unsafe' the braces open a scope, so a block that declares
    // something keeps its keyword.
    if (Block && !Block->getLBraceLoc().isMacroID() &&
        SM.isWrittenInSameFile(Block->getUnsafeLoc(), Block->getLBraceLoc()) &&
        llvm::none_of(Block->body(),
                      [](const Stmt *Sub) { return isa<DeclStmt>(Sub); }))
      D << FixItHint::CreateRemoval(CharSourceRange::getCharRange(
               Block->getUnsafeLoc(), Block->getLBraceLoc()));
    if (R.Kind == UnsafeOperationFinder::UnsafeRegion::MatchArm)
      if (SourceLocation Body = Region->getBeginLoc();
          Body.isFileID() && SM.isWrittenInSameFile(Loc, Body))
        D << FixItHint::CreateRemoval(
            CharSourceRange::getCharRange(Loc, Body));
  }
}

/// The location to insert ' safe' at in the declaration of \p FD: after the
/// exception specification, or else after the parameter list and any cv-
/// and ref-qualifiers. Invalid when the declarator can't be followed.
static SourceLocation getSafeSpecifierInsertLoc(Sema &S,
                                                const FunctionDecl *FD) {
  const SourceManager &SM = S.getSourceManager();
  const LangOptions &LO = S.getLangOpts();
  SourceRange ExceptionSpec = FD->getExceptionSpecSourceRange();
  if (ExceptionSpec.isValid()) {
    if (ExceptionSpec.getEnd().isMacroID())
      return SourceLocation();
    return S.getLocForEndOfToken(ExceptionSpec.getEnd());
  }
  FunctionTypeLoc FTL = FD->getFunctionTypeLoc();
  if (!FTL || FTL.getRParenLoc().isInvalid() || FTL.getRParenLoc().isMacroID())
    return SourceLocation();
  SourceLocation Last = FTL.getRParenLoc();
  // The qualifiers are few; the bound only guards against malformed source.
  for (unsigned Steps = 0; Steps != 8; ++Steps) {
    std::optional<Token> Next = Lexer::findNextToken(Last, SM, LO);
    if (!Next || Next->getLocation().isMacroID())
      return SourceLocation();
    bool Qualifier =
        Next->isOneOf(tok::amp, tok::ampamp) ||
        (Next->is(tok::raw_identifier) &&
         (Next->getRawIdentifier() == "const" ||
          Next->getRawIdentifier() == "volatile"));
    if (!Qualifier)
      break;
    Last = Next->getLocation();
  }
  return S.getLocForEndOfToken(Last);
}

/// Notes where \p Callee, which a safe function calls although it is not
/// safe, is first declared. When that declaration is the callee's only one, is
/// its definition, and the definition performs only safe operations, the
/// note offers to declare it 'safe'.
static void noteUnsafeCallee(Sema &S, const FunctionDecl *Callee) {
  Callee = Callee->getFirstDecl();
  SourceLocation Loc = Callee->getLocation();
  if (Callee->isImplicit() || Loc.isInvalid() ||
      S.getSourceManager().isInSystemHeader(Loc))
    return;
  const FunctionDecl *Def = nullptr;
  bool IsLambda = isLambdaCallOperator(Callee);
  bool CanBeSafe =
      !Loc.isMacroID() && Callee->getFirstDecl() == Callee->getMostRecentDecl() &&
      Callee->isDefined(Def) && Def == Callee && Def->getBody() &&
      !Def->isDefaulted() && !Def->isDeleted() && !Def->isMain() &&
      !Def->isTemplated() && !Def->isTemplateInstantiation() &&
      !Def->getTemplateInstantiationPattern() && !IsLambda &&
      !(isa<CXXMethodDecl>(Def) && cast<CXXMethodDecl>(Def)->isVirtual()) &&
      !Def->isInvalidDecl() &&
      S.PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc);
  SourceLocation Insert;
  if (CanBeSafe) {
    UnsafeOperationFinder Finder(S, /*StopAtFirst=*/true);
    findUnsafeOperationsInDefinition(Finder, S, Def, Def->getBody());
    if (Finder.Found.empty())
      Insert = getSafeSpecifierInsertLoc(S, Def);
  }
  if (Insert.isValid())
    S.Diag(Loc, diag::note_unsafe_callee_declared) << Callee << 1
        << FixItHint::CreateInsertion(Insert, " safe");
  else if (IsLambda)
    S.Diag(Loc, diag::note_unsafe_lambda_declared);
  else
    S.Diag(Loc, diag::note_unsafe_callee_declared) << Callee << 0;
}

void Sema::CheckSafeCxxOverride(CXXMethodDecl *New, const CXXMethodDecl *Old) {
  if (!isSafeFunctionType(Old->getType()->getAs<FunctionProtoType>()) ||
      isSafeFunctionType(New->getType()->getAs<FunctionProtoType>()))
    return;
  Diag(New->getLocation(), diag::err_safecxx_override_not_safe) << New;
  SourceLocation Insert = getSafeSpecifierInsertLoc(*this, New);
  if (Insert.isValid())
    Diag(New->getLocation(), diag::note_safecxx_declare_override_safe)
        << FixItHint::CreateInsertion(Insert, " safe");
  Diag(Old->getLocation(), diag::note_overridden_virtual_function);
}

void Sema::CheckSafeCxxOverrideLifetimes(const CXXMethodDecl *New) {
  if (New->isInvalidDecl() || New->isDependentContext() ||
      !isSafeFunctionType(New->getType()->getAs<FunctionProtoType>()))
    return;
  for (const CXXMethodDecl *Old : New->overridden_methods()) {
    if (!isSafeFunctionType(Old->getType()->getAs<FunctionProtoType>()))
      continue;
    std::optional<safecxx::mir::UnpromisedOutlives> Needed =
        safecxx::mir::findUnpromisedOutlives(Context, New, Old);
    if (!Needed)
      continue;
    Diag(New->getLocation(), diag::err_safecxx_override_lifetimes)
        << New << Needed->Longer << Needed->ShorterIsStatic << Needed->Shorter;
    Diag(Old->getLocation(), diag::note_overridden_virtual_function);
  }
}

/// The safe destructor that \p Dtor overrides, directly or through defaulted
/// destructors that are not declared safe, or null.
static const CXXMethodDecl *
getOverriddenSafeDestructor(const CXXMethodDecl *Dtor) {
  for (const CXXMethodDecl *Old : Dtor->overridden_methods()) {
    if (isSafeFunctionType(Old->getType()->getAs<FunctionProtoType>()))
      return Old;
    // A user-provided one is diagnosed itself.
    if (!Old->isUserProvided())
      if (const CXXMethodDecl *Safe = getOverriddenSafeDestructor(Old))
        return Safe;
  }
  return nullptr;
}

void Sema::CheckSafeCxxDestructorOverride(CXXDestructorDecl *Dtor) {
  if (!Dtor->isUserProvided() || Dtor->isInvalidDecl())
    return;
  if (const CXXMethodDecl *Old = getOverriddenSafeDestructor(Dtor))
    CheckSafeCxxOverride(Dtor, Old);
}

void Sema::CheckSafeCxxDefaultedDestructorOverride(CXXDestructorDecl *Dtor) {
  // One declared safe is checked as every safe function is, and one defaulted
  // outside its class has been diagnosed.
  if (Dtor->isInvalidDecl() || Dtor->isUserProvided() ||
      isSafeFunctionType(Dtor->getType()->getAs<FunctionProtoType>()))
    return;
  const CXXMethodDecl *Old = getOverriddenSafeDestructor(Dtor);
  if (!Old)
    return;
  UnsafeOperationFinder Finder(*this, /*StopAtFirst=*/false);
  findUnsafeOperationsInDefinition(Finder, *this, Dtor, Dtor->getBody());
  for (const UnsafeOp &Op : Finder.Found) {
    // The body is empty, so destroying subobjects is all it does.
    if (!Op.Callee)
      continue;
    Diag(Dtor->getLocation(), diag::err_safecxx_override_destructor_unsafe)
        << Dtor->getParent() << Op.Callee;
    noteUnsafeCallee(*this, Op.Callee);
    Diag(Old->getLocation(), diag::note_overridden_virtual_function);
  }
}

/// Whether \p S holds an assembly statement.
static bool hasAsmStmt(const Stmt *S) {
  return isa<AsmStmt>(S) || llvm::any_of(S->children(), [](const Stmt *C) {
           return C && hasAsmStmt(C);
         });
}

void Sema::CheckSafeFunctionBody(FunctionDecl *FD, Stmt *Body) {
  // The body of a naked function is the whole of its machine code, so one
  // without assembly would run into whatever follows it.
  if (FD->hasAttr<NakedAttr>() && !(Body && hasAsmStmt(Body)))
    FD->dropAttr<NakedAttr>();

  UnsafeOperationFinder Finder(*this, /*StopAtFirst=*/false);
  // The definition of a defaulted function is the compiler's: its reference
  // parameters name the objects it copies, moves or compares, and it has no
  // statement that could be wrapped in an unsafe-block.
  bool Defaulted = FD->isDefaulted();
  if (Defaulted)
    Finder.TrustedParamsOf = FD;
  // An instantiation's own caller looks through it.
  Finder.CheckDestroyingCalls = !isInTemplateInstantiation(FD);
  findUnsafeOperationsInDefinition(Finder, *this, FD, Body);

  // Each statement is offered an unsafe-block once, however many unsafe
  // operations it has.
  std::unique_ptr<ParentMap> Parents;
  llvm::SmallPtrSet<const Stmt *, 8> Wrapped;
  auto SuggestUnsafeBlock = [&](const UnsafeOp &Op) {
    if (!Op.S || !Body || Defaulted)
      return;
    if (!Parents)
      Parents = std::make_unique<ParentMap>(Body);
    const Stmt *Statement = nullptr;
    std::optional<std::pair<FixItHint, FixItHint>> Fix =
        getUnsafeBlockFixIt(*this, *Parents, Op.S, Statement);
    if (!Fix || !Wrapped.insert(Statement).second)
      return;
    Diag(Op.Loc, diag::note_safe_context_unsafe_block)
        << /*MatchArm=*/Fix->second.isNull() << Fix->first << Fix->second;
  };

  for (const UnsafeOp &Op : Finder.Found) {
    if (Op.Kind == UnsafeOpKind::Destroy) {
      const auto *Dtor = cast<CXXDestructorDecl>(Op.Callee);
      llvm::SmallPtrSet<const Decl *, 8> Visited;
      UnsafeDestruction Cause =
          findUnsafeDestruction(*this, Dtor, Visited)
              .value_or(UnsafeDestruction{Dtor});
      if (Cause.Dtor != Dtor || Cause.ByOverride) {
        Diag(Op.Loc, diag::err_safe_context_unsafe_destroy)
            << Context.getCanonicalTagType(Dtor->getParent())
            << Cause.ByOverride << Cause.Dtor;
        SuggestUnsafeBlock(Op);
        noteUnsafeCallee(*this, Cause.Dtor);
        if (Cause.IsElement)
          Diag(Op.Loc, diag::note_safe_context_unsafe_element)
              << Context.getCanonicalTagType(Cause.Dtor->getParent());
        continue;
      }
    }
    if (Op.Kind == UnsafeOpKind::DestroyingCall) {
      llvm::SmallPtrSet<const Decl *, 8> Visited;
      UnsafeDestruction Cause =
          findUnsafeDestruction(*this, Op.Destroys, Visited)
              .value_or(UnsafeDestruction{Op.Destroys});
      Diag(Op.Loc, diag::err_safe_context_destroying_call)
          << Op.Callee << Cause.ByOverride << Cause.Dtor;
      SuggestUnsafeBlock(Op);
      noteUnsafeCallee(*this, Cause.Dtor);
      continue;
    }
    if (Op.Kind == UnsafeOpKind::StaticVariable) {
      diagnoseStaticVariable(*this, Op.Loc, Op.Variable, Op.Hazard);
      SuggestUnsafeBlock(Op);
      continue;
    }
    if (Op.Kind >= UnsafeOpKind::Call && Op.Callee)
      if (const CXXRecordDecl *Owner = getOwnerCopiedBy(Op.Callee)) {
        const auto *MD = cast<CXXMethodDecl>(Op.Callee);
        bool IsAssignment = !isa<CXXConstructorDecl>(MD);
        CanQualType OwnerTy = Context.getCanonicalTagType(Owner);
        Diag(Op.Loc, diag::err_safe_context_copies_owner)
            << IsAssignment << Context.getCanonicalTagType(MD->getParent())
            << OwnerTy;
        Diag(Owner->getLocation(), diag::note_safe_context_copies_owner)
            << IsAssignment << OwnerTy;
        continue;
      }
    if (Op.Kind >= UnsafeOpKind::Call && Op.Callee) {
      Diag(Op.Loc, diag::err_safe_context_unsafe_call)
          << (static_cast<unsigned>(Op.Kind) -
              static_cast<unsigned>(UnsafeOpKind::Call))
          << Op.Callee;
      SuggestUnsafeBlock(Op);
      noteUnsafeCallee(*this, Op.Callee);
      continue;
    }
    UnsafeOpKind Kind =
        Op.Kind >= UnsafeOpKind::Call ? UnsafeOpKind::IndirectCall : Op.Kind;
    Diag(Op.Loc, diag::err_safe_context_unsafe_operation)
        << static_cast<unsigned>(Kind);
    SuggestUnsafeBlock(Op);
  }

  if (!Defaulted)
    diagnoseUnusedUnsafeRegions(*this, FD, Finder);
}

/// A fix-it adding the outlives-constraint \p Constraint to the lifetime
/// parameter list of \p FD, which follows its name: '/(a, b)' becomes
/// '/(a, b where b : a)', and an existing where-clause gets one more.
static std::optional<FixItHint>
getOutlivesConstraintFixIt(Sema &S, const FunctionDecl *FD,
                           StringRef Constraint) {
  const SourceManager &SM = S.getSourceManager();
  const LangOptions &LO = S.getLangOpts();
  SourceLocation Loc = FD->getLocation();
  if (Loc.isInvalid() || Loc.isMacroID())
    return std::nullopt;
  auto Next = [&](SourceLocation After) {
    return Lexer::findNextToken(After, SM, LO);
  };
  std::optional<Token> Slash = Next(Loc);
  if (!Slash || !Slash->is(tok::slash))
    return std::nullopt;
  std::optional<Token> Open = Next(Slash->getLocation());
  if (!Open || !Open->is(tok::l_paren))
    return std::nullopt;
  bool HasWhere = false;
  std::optional<Token> Tok = Next(Open->getLocation());
  // A lifetime-parameter-list holds identifiers, commas and colons; the
  // bound on the tokens read only guards against malformed source.
  for (unsigned Steps = 0; Tok && Steps != 256; ++Steps) {
    if (Tok->is(tok::r_paren))
      return FixItHint::CreateInsertion(
          Tok->getLocation(),
          ((HasWhere ? ", " : " where ") + Constraint).str());
    if (Tok->is(tok::raw_identifier) && Tok->getRawIdentifier() == "where")
      HasWhere = true;
    if (Tok->is(tok::eof) || Tok->is(tok::l_paren))
      return std::nullopt;
    Tok = Next(Tok->getLocation());
  }
  return std::nullopt;
}

static const NamedDecl *
memberLeftUninitialized(const ASTContext &Ctx, const CXXRecordDecl *RD,
                        llvm::SmallPtrSetImpl<const CXXRecordDecl *> &Seen,
                        const CXXRecordDecl *Skip = nullptr);

/// Whether default-initializing an object of type \p T leaves some part of
/// it without a value.
static bool
leavesUninitialized(const ASTContext &Ctx, QualType T,
                    llvm::SmallPtrSetImpl<const CXXRecordDecl *> &Seen) {
  T = Ctx.getBaseElementType(T);
  if (T->isReferenceType())
    return false;
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD)
    return true;
  RD = RD->getDefinition();
  // Unions hold no value until a member is written, as Rust's MaybeUninit;
  // a user-provided default constructor is checked where it is defined.
  if (!RD || RD->isUnion() || RD->isEmpty() ||
      RD->hasUserProvidedDefaultConstructor())
    return false;
  return memberLeftUninitialized(Ctx, RD, Seen) != nullptr;
}

/// The first base class or member that \p RD's defaulted default
/// constructor leaves without a value, or null. The base class \p Skip gets
/// one some other way.
static const NamedDecl *
memberLeftUninitialized(const ASTContext &Ctx, const CXXRecordDecl *RD,
                        llvm::SmallPtrSetImpl<const CXXRecordDecl *> &Seen,
                        const CXXRecordDecl *Skip) {
  if (!Seen.insert(RD).second)
    return nullptr;
  for (const CXXBaseSpecifier &BS : RD->bases())
    if (!declaresSameEntity(BS.getType()->getAsCXXRecordDecl(), Skip) &&
        leavesUninitialized(Ctx, BS.getType(), Seen))
      return BS.getType()->getAsCXXRecordDecl();
  for (const FieldDecl *F : RD->fields()) {
    if (F->hasInClassInitializer() || F->isUnnamedBitField() ||
        F->isSafeCxxPhantomData())
      continue;
    if (leavesUninitialized(Ctx, F->getType(), Seen))
      return F;
  }
  return nullptr;
}

void Sema::CheckSafeCxxDefaultInitialization(SourceLocation Loc,
                                             CXXConstructorDecl *Ctor) {
  // An inherited constructor default-initializes everything but the base class
  // that it is inherited from.
  const CXXConstructorDecl *Inherited =
      Ctor->getInheritedConstructor().getConstructor();
  if ((!Inherited &&
       (!Ctor->isDefaultConstructor() || Ctor->isUserProvided())) ||
      Ctor->isTrivial() || Ctor->isDeleted() || Loc.isInvalid() ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc))
    return;
  // Inside the definition of a defaulted constructor, whether the object was
  // zero-initialized first is known only where that constructor is called,
  // which checks its members, these included.
  if (const auto *Cur = dyn_cast_or_null<CXXConstructorDecl>(
          getCurFunctionDecl(/*AllowLambda=*/false));
      Cur && !Cur->isUserProvided())
    return;
  const CXXRecordDecl *RD = Ctor->getParent();
  llvm::SmallPtrSet<const CXXRecordDecl *, 4> Seen;
  const NamedDecl *M = memberLeftUninitialized(
      Context, RD, Seen, Inherited ? Inherited->getParent() : nullptr);
  if (!M)
    return;
  Diag(Loc, diag::err_safecxx_default_init_uninitialized)
      << RD << isa<CXXRecordDecl>(M) << M << (Inherited != nullptr) << "{}";
  Diag(M->getLocation(), diag::note_safecxx_member_declared)
      << isa<CXXRecordDecl>(M) << M;
}

namespace {
/// Whether \p T is, or is built from, a type an earlier error left invalid.
bool isInvalidType(QualType T) {
  while (!T.isNull()) {
    if (T->containsErrors())
      return true;
    if (const TagDecl *TD = T->getAsTagDecl())
      return TD->isInvalidDecl();
    if (QualType Pointee = T->getPointeeType(); !Pointee.isNull())
      T = Pointee;
    else if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
      T = AT->getElementType();
    else
      return false;
  }
  return false;
}

/// Finds what an error elsewhere left behind in a function: an expression
/// that holds an error, or a declaration or class found invalid. Such an
/// error isn't reported again in the function that uses it.
class InvalidCodeFinder : public RecursiveASTVisitor<InvalidCodeFinder> {
public:
  bool Found = false;

  bool shouldVisitImplicitCode() const { return true; }

  bool VisitExpr(Expr *E) {
    Found |= E->containsErrors() || isInvalidType(E->getType());
    return !Found;
  }
  bool VisitDeclRefExpr(DeclRefExpr *E) {
    Found |= E->getDecl()->isInvalidDecl();
    return !Found;
  }
  bool VisitMemberExpr(MemberExpr *E) {
    Found |= E->getMemberDecl()->isInvalidDecl();
    return !Found;
  }
  bool VisitCXXConstructExpr(CXXConstructExpr *E) {
    Found |= E->getConstructor()->isInvalidDecl();
    return !Found;
  }
  bool VisitCallExpr(CallExpr *E) {
    const FunctionDecl *Callee = E->getDirectCallee();
    Found |= Callee && Callee->isInvalidDecl();
    return !Found;
  }
  bool VisitValueDecl(ValueDecl *D) {
    Found |= D->isInvalidDecl() || isInvalidType(D->getType());
    return !Found;
  }
};
} // namespace

void Sema::CheckSafeCxxNonLocalInitializer(VarDecl *VD) {
  const Expr *Init = VD->getInit();
  if (!Init || Init->containsErrors() || Init->isInstantiationDependent() ||
      VD->isConstexpr() || VD->isTemplated() ||
      VD->getType()->isDependentType() ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  VD->getLocation()))
    return;
  // The initializer runs as if in a function of its own.
  QualType T = Context.getFunctionType(Context.VoidTy, {},
                                       FunctionProtoType::ExtProtoInfo());
  SourceLocation Begin = VD->getBeginLoc(), End = VD->getEndLoc();
  FunctionDecl *FD = FunctionDecl::Create(
      Context, Context.getTranslationUnitDecl(), Begin, VD->getLocation(),
      VD->getDeclName(), T, Context.getTrivialTypeSourceInfo(T, Begin),
      SC_Static);
  FD->setRangeEnd(End);
  Stmt *DS = new (Context) DeclStmt(DeclGroupRef(VD), Begin, End);
  llvm::SaveAndRestore Checking(SafeCxxCheckingInitializer, true);
  CheckSafeCxxFunctionDefinition(
      FD, CompoundStmt::Create(Context, DS, FPOptionsOverride(), Begin, End));
}

void Sema::CheckSafeCxxDefaultArgument(ParmVarDecl *Param, Expr *Arg) {
  QualType T = Param->getType();
  if (T->isDependentType() || Param->isInvalidDecl())
    return;
  SmallVector<LifetimeArg, 4> Lifetimes;
  Context.collectLifetimeArgs(T, Lifetimes);
  if (Lifetimes.empty())
    return;
  auto *VD = VarDecl::Create(Context, Context.getTranslationUnitDecl(),
                             Param->getBeginLoc(), Param->getLocation(),
                             Param->getIdentifier(), T,
                             Param->getTypeSourceInfo(), SC_Static);
  VD->setInit(Arg);
  CheckSafeCxxNonLocalInitializer(VD);
}

void Sema::CheckSafeCxxFunctionDefinition(FunctionDecl *FD, Stmt *Body) {
  // As in rustc, a function with errors of its own isn't checked: its body
  // may hold unresolved expressions, which the CFG builder can't handle.
  // Nor is one that uses a declaration or type that an error elsewhere left
  // invalid, such as a class whose instantiation failed. A function with
  // no errors is checked even when others in the translation unit have
  // some, as rustc checks each function whose types are correct.
  if (FD->isImplicit() || FD->isInvalidDecl() ||
      (getCurFunction() && getCurFunction()->hasUnrecoverableErrorOccurred()))
    return;
  if (hasUncompilableErrorOccurred()) {
    // An error in the declaration, such as a return type whose lifetime
    // can't be inferred, comes before the body's error trap.
    SourceLocation Begin = SourceMgr.getExpansionLoc(FD->getBeginLoc());
    SourceLocation End = SourceMgr.getExpansionLoc(FD->getEndLoc());
    for (SourceLocation L : SafeCxxErrorLocs) {
      if (L.isInvalid())
        continue;
      L = SourceMgr.getExpansionLoc(L);
      if (!SourceMgr.isBeforeInTranslationUnit(L, Begin) &&
          !SourceMgr.isBeforeInTranslationUnit(End, L))
        return;
    }
    // The CFG of a constructor or destructor destroys the members and bases,
    // whose types may be incomplete in an invalid class.
    if ((isa<CXXConstructorDecl>(FD) || isa<CXXDestructorDecl>(FD)) &&
        cast<CXXMethodDecl>(FD)->getParent()->isInvalidDecl())
      return;
    InvalidCodeFinder Finder;
    Finder.Found = isInvalidType(FD->getReturnType());
    for (ParmVarDecl *P : FD->parameters())
      if (!Finder.Found)
        Finder.VisitValueDecl(P);
    if (!Finder.Found)
      Finder.TraverseStmt(Body);
    if (Finder.Found)
      return;
  }
  // A lambda's call operator is finished before its closure class is
  // complete; BuildLambdaExpr calls this again once it is.
  if (const auto *MD = dyn_cast<CXXMethodDecl>(FD);
      MD && MD->getParent()->isLambda() &&
      !MD->getParent()->isCompleteDefinition())
    return;

  std::unique_ptr<safecxx::mir::Body> MIR =
      safecxx::mir::buildMIR(Context, FD, Body);
  if (!MIR)
    return;
  if (getLangOpts().SafeCxxDumpMIR)
    MIR->print(llvm::outs(), Context);
  llvm::SaveAndRestore Checking(SafeCxxChecking, true);

  // The caller of a noreturn function is compiled as if the call never
  // returned, and the caller of a function that returns a value reads one,
  // so a safe function must do as it is declared. '-Winvalid-noreturn' and
  // '-Wreturn-type' don't serve: they can be turned off.
  if (FD->getType()->castAs<FunctionProtoType>()->isSafe() &&
      !FD->hasAttr<NakedAttr>() && !FD->isCPUDispatchMultiVersion()) {
    bool IsLambda = isLambdaCallOperator(FD);
    if (FD->isNoReturn()) {
      if (MIR->CanReturn)
        Diag(Body->getEndLoc(), diag::err_safecxx_noreturn_returns)
            << IsLambda << FD;
    } else if (const auto *Coroutine = dyn_cast<CoroutineBodyStmt>(Body)) {
      if (MIR->FallsOffEnd)
        Diag(Body->getEndLoc(), diag::err_safecxx_coroutine_falls_off)
            << IsLambda << FD << Coroutine->getPromiseDecl()->getType();
      if (const auto *MD = dyn_cast<CXXMethodDecl>(FD);
          MD && MD->isImplicitObjectMemberFunction() &&
          !(IsLambda && !MD->getParent()->capture_size()))
        Diag(FD->getLocation(), diag::err_safecxx_coroutine_object) << IsLambda;
    } else if (MIR->FallsOffEnd && !FD->getReturnType()->isVoidType() &&
               !FD->isMain()) {
      Diag(Body->getEndLoc(), diag::err_safecxx_missing_return)
          << IsLambda << FD;
      if (MIR->FallsOffAtSwitch)
        Diag(MIR->FallsOffAtSwitch->getSwitchLoc(),
             diag::note_safecxx_switch_not_exhaustive);
    }
  }

  // A local variable declared without an initializer can be given one; the
  // fix is offered once per variable.
  llvm::SmallPtrSet<const VarDecl *, 4> InitFixOffered;
  safecxx::mir::checkInitialization(
      *MIR, [&](const safecxx::mir::UninitializedUse &U) {
        auto NoteMoves = [&] {
          for (const auto &M : U.Moves)
            Diag(M.Loc, diag::note_safecxx_moved_here)
                << (!M.Name.empty() ? M.Name
                    : U.Decl          ? U.Decl->getName().str()
                                      : U.Name)
                << M.Dropped;
        };
        if (U.S == safecxx::mir::UninitializedUse::ThisBeforeInit) {
          Diag(U.Loc, diag::err_safecxx_this_before_init);
          for (const auto &M : U.Members)
            Diag(M.D->getLocation(), diag::note_safecxx_member_not_initialized)
                << isa<CXXRecordDecl>(M.D) << M.D
                << static_cast<unsigned>(M.K);
          return;
        }
        if (U.S == safecxx::mir::UninitializedUse::ConstructorEnd) {
          Diag(U.Loc, diag::err_safecxx_ctor_member_uninitialized)
              << static_cast<unsigned>(U.K) << isa<CXXRecordDecl>(U.Decl)
              << U.Decl;
          Diag(U.Decl->getLocation(), diag::note_safecxx_member_declared)
              << isa<CXXRecordDecl>(U.Decl) << U.Decl;
          NoteMoves();
          return;
        }
        if (U.OnlyMoved) {
          bool AnyRel = llvm::any_of(U.Moves, [](const auto &M) {
            return !M.Dropped;
          });
          bool AnyDrp = llvm::any_of(U.Moves, [](const auto &M) {
            return M.Dropped;
          });
          Diag(U.Loc, diag::err_safecxx_use_after_move)
              << U.Name << U.Type << static_cast<unsigned>(U.K)
              << (AnyRel && AnyDrp ? 2u : AnyDrp ? 1u : 0u);
          NoteMoves();
          return;
        }
        Diag(U.Loc, diag::err_safecxx_uninitialized_use)
            << static_cast<unsigned>(U.K) << U.Name << U.Type;
        FixItHint InitFix;
        const auto *VD = dyn_cast_or_null<VarDecl>(U.Decl);
        QualType Element;
        uint64_t Length;
        // '[T; N] x;' calls the array's trivial default constructor.
        bool IsArray =
            VD && Context.getSafeCxxArrayElements(VD->getType(), Element,
                                                  Length);
        if (VD && VD->isLocalVarDecl() &&
            (!VD->hasInit() ||
             (IsArray && VD->getInitStyle() == VarDecl::CallInit &&
              isa<CXXConstructExpr>(VD->getInit()->IgnoreImplicit()))) &&
            !VD->getEndLoc().isMacroID() && InitFixOffered.insert(VD).second) {
          SourceLocation End = getLocForEndOfToken(VD->getEndLoc());
          std::string Init = getFixItZeroInitializerForType(VD->getType(), End);
          if (Init.empty() &&
              (VD->getType()->isConstantArrayType() ||
               (IsArray &&
                !getFixItZeroInitializerForType(Element, End).empty())))
            Init = " = {}";
          if (End.isValid() && !Init.empty())
            InitFix = FixItHint::CreateInsertion(End, Init);
        }
        if (U.Decl)
          Diag(U.Decl->getLocation(),
               diag::note_safecxx_uninitialized_declared)
            << U.Decl->getName() << !InitFix.isNull() << InitFix;
        NoteMoves();
      });

  safecxx::mir::RegionInference Regions(Context, *MIR);
  if (getLangOpts().SafeCxxDumpRegions)
    Regions.print(llvm::outs(), Context);

  // What this checker finds, for comparison with Polonius.
  safecxx::mir::ForkVerdict Verdict;
  SmallVector<ASTContext::ClosureOutlives, 1> ClosureNeeds;
  Regions.checkUniversalRegions(
      [&](const safecxx::mir::FreeRegionError &E) {
        Verdict.SubsetErrors.push_back({E.Longer, E.Shorter});
        if (E.Propagated) {
          ClosureNeeds.push_back(*E.Propagated);
          return;
        }
        auto Universals = Regions.getUniversalRegions();
        const auto &Longer = Universals[E.Longer];
        const auto &Shorter = Universals[E.Shorter];
        Diag(E.Loc, diag::err_safecxx_lifetime_too_short)
            << Longer.Name << Shorter.Name;
        if (E.CanDeclare && StringRef(Longer.Name).starts_with("/") &&
            StringRef(Shorter.Name).starts_with("/")) {
          std::string Constraint =
              Longer.Name.substr(1) + " : " + Shorter.Name.substr(1);
          auto Note = Diag(FD->getLocation(), diag::note_safecxx_declare_outlives)
                      << Longer.Name.substr(1) << Shorter.Name.substr(1);
          if (std::optional<FixItHint> Fix =
                  getOutlivesConstraintFixIt(*this, FD, Constraint))
            Note << *Fix;
        }
      });
  if (const auto *MD = dyn_cast<CXXMethodDecl>(FD);
      MD && MD->getParent()->isLambda() && !MD->getParent()->isGenericLambda())
    Context.SafeCxxClosureOutlives[MD->getParent()] = std::move(ClosureNeeds);
  Regions.checkCoroutineParameters(
      [&](const ParmVarDecl *P, unsigned Universal) {
        Diag(P->getLocation(), diag::err_safecxx_coroutine_parameter)
            << P << Regions.getUniversalRegions()[Universal].Name
            << FD->getReturnType();
      });

  auto ReportConflict = [&](const safecxx::mir::BorrowConflict &C) {
        if (!C.ThroughSharedBorrow)
          Verdict.LoanErrors.push_back(C.Point);
        if (C.Repeat)
          return;
        std::string Accessed = safecxx::mir::describePlace(*MIR, C.AccessPlace);
        if (C.ThroughSharedBorrow) {
          Diag(C.Loc, diag::err_safecxx_change_through_shared_borrow)
              << static_cast<unsigned>(C.Access) << Accessed.empty()
              << Accessed;
          const ValueDecl *Root = MIR->Locals[C.AccessPlace.Local].Decl;
          const auto *MD = dyn_cast<CXXMethodDecl>(FD);
          if (Root && MD && MD->getParent()->isLambda())
            for (const LambdaCapture &LC : MD->getParent()->captures())
              if (LC.capturesVariable() && LC.getCapturedVar() == Root &&
                  LC.getCaptureKind() == LCK_ByRef)
                Diag(LC.getLocation(), diag::note_safecxx_reference_capture)
                    << Root << Root->getName();
          return;
        }
        const safecxx::mir::Loan &L = Regions.getLoans()[C.Loan];
        std::string Borrowed = safecxx::mir::describePlace(*MIR, L.P);
        if (C.Access == safecxx::mir::BorrowConflict::StorageDead &&
            safecxx::mir::isThreadLocal(MIR->Locals[C.AccessPlace.Local])) {
          Diag(L.Loc, diag::err_safecxx_thread_local_borrow)
              << Accessed.empty() << Accessed << SafeCxxCheckingInitializer;
          Diag(L.Loc, diag::note_safecxx_thread_local_borrow)
              << Accessed.empty() << Accessed;
          return;
        }
        if (C.Access == safecxx::mir::BorrowConflict::StorageDead)
          Diag(C.Loc, diag::err_safecxx_borrow_out_of_scope)
              << Accessed.empty() << Accessed;
        else
          Diag(C.Loc, diag::err_safecxx_borrow_conflict)
              << static_cast<unsigned>(C.Access) << Accessed.empty()
              << Accessed << !L.Mutable;
        Diag(L.Loc, diag::note_safecxx_loan_created)
            << !L.Mutable << Borrowed.empty() << Borrowed;
        if (C.UseLocal && C.UseLoc.isValid()) {
          const safecxx::mir::Local &U = MIR->Locals[*C.UseLocal];
          unsigned Kind = 0;
          std::string Name;
          if (U.K == safecxx::mir::Local::Return) {
            Kind = 2;
          } else if (U.Decl && U.Decl->getDeclName().isIdentifier() &&
                     !U.Decl->getName().empty()) {
            Kind = 1;
            Name = U.Decl->getName().str();
          }
          Diag(C.UseLoc, diag::note_safecxx_loan_used) << Kind << Name;
        }
  };
  // A borrow that outlives a variable at the end of its scope mostly does so
  // at each suspension in the scope too. The end of the scope is reported if
  // it is one of them, and otherwise the first suspension.
  llvm::SmallVector<safecxx::mir::BorrowConflict, 2> AtSuspensions;
  llvm::SmallDenseSet<unsigned, 4> ReportedLoans;
  safecxx::mir::checkBorrows(
      Regions, [&](const safecxx::mir::BorrowConflict &C) {
        if (!C.ThroughSharedBorrow &&
            MIR->Blocks[Regions.location(C.Point).Block].DestroysCoroutine) {
          AtSuspensions.push_back(C);
          return;
        }
        if (!C.ThroughSharedBorrow)
          ReportedLoans.insert(C.Loan);
        ReportConflict(C);
      });
  for (safecxx::mir::BorrowConflict &C : AtSuspensions) {
    if (!ReportedLoans.insert(C.Loan).second)
      C.Repeat = true;
    ReportConflict(C);
    if (!C.Repeat)
      Diag(C.Loc, diag::note_safecxx_destroyed_at_suspension);
  }

  if (const std::string &Root = getLangOpts().SafeCxxPoloniusFacts;
      !Root.empty()) {
    std::string Err =
        safecxx::mir::writePoloniusFacts(Context, Regions, Verdict, Root);
    if (!Err.empty())
      llvm::errs() << "error: Polonius facts: " << Err << "\n";
  }
}

ExprResult Sema::BuildCXXSafeExpr(SourceLocation KeyLoc, Expr *Operand,
                                  SourceLocation RParen) {
  ExprResult R = CheckPlaceholderExpr(Operand);
  if (R.isInvalid())
    return R;

  R = CheckUnevaluatedOperand(R.get());
  if (R.isInvalid())
    return ExprError();

  Operand = R.get();

  if (!inTemplateInstantiation() && !Operand->isInstantiationDependent() &&
      Operand->HasSideEffects(Context, false)) {
    // The operand is unevaluated, so side effects could result in unintended
    // consequences.
    Diag(Operand->getExprLoc(), diag::warn_side_effects_unevaluated_context);
  }

  bool IsSafe = !Operand->isInstantiationDependent() &&
                !findUnsafeOperation(Operand);
  return new (Context)
      CXXSafeExpr(Context.BoolTy, Operand, IsSafe, KeyLoc, RParen);
}

ExprResult Sema::BuildSafeCxxMutExpr(SourceLocation Loc, Expr *E) {
  // An overload set or a bound member function stays unresolved inside the
  // marker, as inside a parenthesis, so that the call that follows resolves
  // it.
  if (const auto *BT = E->getType()->getAsPlaceholderType();
      BT && BT->getKind() != BuiltinType::Overload &&
      BT->getKind() != BuiltinType::BoundMember) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  auto *PE = new (Context) ParenExpr(Loc, E->getEndLoc(), E);
  PE->setSafeCxxMut();
  return PE;
}

ExprResult Sema::BuildSafeCxxAddrOf(SourceLocation OpLoc, Expr *E,
                                    bool IsAddr, bool IsConst) {
  ExprResult R = CreateBuiltinUnaryOp(OpLoc, UO_AddrOf, E);
  if (R.isInvalid())
    return ExprError();
  auto *UO = dyn_cast<UnaryOperator>(R.get());
  if (!UO || UO->getOpcode() != UO_AddrOf)
    return R;
  UO->setSafeCxxAddr(IsAddr);
  UO->setSafeCxxConst(IsConst);
  if (IsConst && !UO->isTypeDependent()) {
    if (const auto *PT = UO->getType()->getAs<PointerType>()) {
      QualType Pointee = PT->getPointeeType();
      Pointee.addConst();
      UO->setType(Context.getPointerType(Pointee));
    }
  }
  return UO;
}

namespace {
/// Why an operand of `rel` or `drp` isn't an owned place. The order matches
/// the %select of note_safecxx_owned_place.
enum class NotOwnedReason {
  Dereference,
  Subscript,
  NonLocal,
  Reference,
  Capture,
  NotLvalue,
  UnionMember,
  Binding,
  Call,
  VirtualBase,
};
} // namespace

/// Whether the record \p RD has a destructor the user wrote, so that its
/// subobjects can't be relocated or dropped one at a time: the destructor
/// expects all of them.
static bool hasUserProvidedDestructor(const CXXRecordDecl *RD) {
  if (!RD || !RD->hasDefinition())
    return false;
  const CXXDestructorDecl *Dtor = RD->getDefinition()->getDestructor();
  return Dtor && Dtor->isUserProvided();
}

/// Whether \p D is the variable a match expression's operand initializes:
/// an implicit decomposition without bindings of its own.
static bool isSafeCxxMatchOperandVar(const ValueDecl *D) {
  const auto *DD = dyn_cast_or_null<DecompositionDecl>(D);
  return DD && DD->isImplicit() && DD->bindings().empty();
}

/// Whether \p FD is the payload of a choice's alternative: a member of the
/// choice's implicit storage union.
static bool isSafeCxxChoicePayloadField(const FieldDecl *FD) {
  const RecordDecl *Union = FD->getParent();
  const auto *Choice = dyn_cast<CXXRecordDecl>(Union->getDeclContext());
  return Union->isUnion() && Union->isImplicit() && Choice &&
         Choice->isChoice();
}

bool Sema::checkSafeCxxOwnedPlace(const Expr *E, SourceLocation OpLoc,
                                  bool IsDrop) {
  auto NotOwned = [&](NotOwnedReason Why, SourceLocation Loc, auto Arg) {
    Diag(OpLoc, diag::err_safecxx_not_owned_place)
        << IsDrop << E->getSourceRange();
    Diag(Loc, diag::note_safecxx_owned_place) << (unsigned)Why << Arg;
    return false;
  };
  const Expr *Cur = E;
  while (true) {
    Cur = Cur->IgnoreParens();
    if (!Cur->isGLValue())
      return NotOwned(NotOwnedReason::NotLvalue, Cur->getExprLoc(), 0);

    if (const auto *ME = dyn_cast<MemberExpr>(Cur)) {
      const Expr *Base = ME->getBase();
      if (ME->isArrow())
        return NotOwned(NotOwnedReason::Dereference, ME->getOperatorLoc(),
                        Base->getType());
      const ValueDecl *Member = ME->getMemberDecl();
      if (isa<VarDecl>(Member))
        return NotOwned(NotOwnedReason::NonLocal, ME->getMemberLoc(), Member);
      const auto *FD = dyn_cast<FieldDecl>(Member);
      if (!FD)
        return NotOwned(NotOwnedReason::NotLvalue, ME->getMemberLoc(), 0);
      if (FD->getType()->isReferenceType())
        return NotOwned(NotOwnedReason::Reference, ME->getMemberLoc(), FD);
      // A payload is a subobject of its choice, which tracks which payload
      // it holds.
      if (FD->getParent()->isUnion() && !isSafeCxxChoicePayloadField(FD))
        return NotOwned(NotOwnedReason::UnionMember, ME->getMemberLoc(),
                        Context.getCanonicalTagType(FD->getParent()));
      if (const auto *RD = dyn_cast<CXXRecordDecl>(FD->getParent());
          hasUserProvidedDestructor(RD)) {
        Diag(OpLoc, diag::err_safecxx_rel_user_destructor)
            << IsDrop << Context.getCanonicalTagType(RD)
            << E->getSourceRange();
        return false;
      }
      Cur = Base;
      continue;
    }

    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(Cur)) {
      CastKind CK = ICE->getCastKind();
      if (CK == CK_DerivedToBase || CK == CK_UncheckedDerivedToBase) {
        for (const CXXBaseSpecifier *Step : ICE->path())
          if (Step->isVirtual())
            return NotOwned(NotOwnedReason::VirtualBase, ICE->getExprLoc(),
                            Step->getType());
        if (hasUserProvidedDestructor(
                ICE->getSubExpr()->getType()->getAsCXXRecordDecl())) {
          Diag(OpLoc, diag::err_safecxx_rel_user_destructor)
              << IsDrop << ICE->getSubExpr()->getType().getUnqualifiedType()
              << E->getSourceRange();
          return false;
        }
        Cur = ICE->getSubExpr();
        continue;
      }
      if (CK == CK_NoOp) {
        Cur = ICE->getSubExpr();
        continue;
      }
    }

    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Cur)) {
      // An element of an array at a constant index within its bounds is a
      // subobject like a member; any other subscript may name any element.
      if (safecxx::mir::constantArrayIndex(Context, ASE)) {
        Cur = cast<ImplicitCastExpr>(ASE->getBase()->IgnoreParens())
                  ->getSubExpr();
        continue;
      }
      return NotOwned(NotOwnedReason::Subscript, ASE->getExprLoc(),
                      ASE->getBase()->IgnoreParenImpCasts()->getType());
    }

    if (const auto *UO = dyn_cast<UnaryOperator>(Cur);
        UO && UO->getOpcode() == UO_Deref)
      return NotOwned(NotOwnedReason::Dereference, UO->getOperatorLoc(),
                      UO->getSubExpr()->getType());

    // A place that a slice pattern names is part of the array or slice.
    if (const auto *CE = dyn_cast<CallExpr>(Cur);
        CE && safecxx::mir::isSlicePatternPlace(CE)) {
      Cur = CE->getArg(0);
      continue;
    }

    if (isa<CallExpr>(Cur))
      return NotOwned(NotOwnedReason::Call, Cur->getExprLoc(),
                      cast<CallExpr>(Cur)->getCallReturnType(Context));

    if (const auto *DRE = dyn_cast<DeclRefExpr>(Cur)) {
      const ValueDecl *D = DRE->getDecl();
      // A match binding names a payload of the match's operand (unless it
      // is an or-pattern's, which names whichever branch's matched), and
      // the operand variable names the place its initializer does.
      if (const auto *BD = dyn_cast<BindingDecl>(D)) {
        const Expr *Binding = BD->getBinding();
        if (!Binding || !isSafeCxxMatchOperandVar(BD->getDecomposedDecl()) ||
            isa<ConditionalOperator>(Binding))
          return NotOwned(NotOwnedReason::Binding, DRE->getLocation(), D);
        Cur = Binding;
        continue;
      }
      const auto *VD = dyn_cast<VarDecl>(D);
      if (!VD)
        return NotOwned(NotOwnedReason::NotLvalue, DRE->getLocation(), 0);
      if (isSafeCxxMatchOperandVar(VD) && VD->getInit()) {
        // A prvalue operand ('match(rel o)', 'match(f())') is materialized
        // in a temporary that the match owns, as in Circle.
        if (isa<MaterializeTemporaryExpr>(VD->getInit()->IgnoreParens()))
          return true;
        Cur = VD->getInit();
        continue;
      }
      if (VD->getType()->isReferenceType())
        return NotOwned(NotOwnedReason::Reference, DRE->getLocation(), VD);
      if (!VD->hasLocalStorage())
        return NotOwned(NotOwnedReason::NonLocal, VD->getLocation(), VD);
      if (DRE->refersToEnclosingVariableOrCapture())
        return NotOwned(NotOwnedReason::Capture, DRE->getLocation(), VD);
      return true;
    }
    return NotOwned(NotOwnedReason::NotLvalue, Cur->getExprLoc(), 0);
  }
}

bool Sema::markSafeCxxCallerDestroyedParamMove(Expr *E, SourceLocation Loc) {
  // A by-value parameter whose caller destroys it (its class was completed
  // without safety) can't be relocated out of: the caller would destroy it
  // again. CodeGen moves from it instead
  // (CodeGenFunction::getSafeCxxCallerDestroyedParamMove), with the class's
  // move constructor, which is used here.
  const auto *DRE = dyn_cast<DeclRefExpr>(E->IgnoreParens());
  const auto *PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
  if (!PVD || PVD->getType()->isReferenceType() ||
      PVD->getType()->isDependentType())
    return false;
  auto *RD = PVD->getType()->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition())
    return false;
  RD = RD->getDefinition();
  if (RD->isParamDestroyedInCallee() || !RD->hasNonTrivialDestructor() ||
      QualType(Context.getCanonicalTagType(RD)).isTriviallyCopyableType(Context))
    return false;
  CXXConstructorDecl *Move = LookupMovingConstructor(RD, 0);
  if (!Move || !Move->isMoveConstructor() || Move->isDeleted() ||
      Move->getNumParams() != 1)
    return false;
  MarkFunctionReferenced(Loc, Move);
  return true;
}

ExprResult Sema::BuildSafeCxxRelocation(SourceLocation OpLoc, Expr *E,
                                        bool IsDrop) {
  UnaryOperatorKind Opc = IsDrop ? UO_Drp : UO_Rel;
  if (E->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  if (E->isTypeDependent())
    return UnaryOperator::Create(Context, E, Opc,
                                 IsDrop ? Context.VoidTy : Context.DependentTy,
                                 VK_PRValue, OK_Ordinary, OpLoc,
                                 /*CanOverflow=*/false,
                                 CurFPFeatureOverrides());
  if (!checkSafeCxxOwnedPlace(E, OpLoc, IsDrop))
    return ExprError();
  bool MovedFrom = markSafeCxxCallerDestroyedParamMove(E, OpLoc);

  QualType T = E->getType();
  if (IsDrop)
    return UnaryOperator::Create(Context, E, Opc, Context.VoidTy, VK_PRValue,
                                 OK_Ordinary, OpLoc, /*CanOverflow=*/false,
                                 CurFPFeatureOverrides());
  if (T->isArrayType())
    return ExprError(Diag(OpLoc, diag::err_safecxx_rel_array)
                     << T << E->getSourceRange());
  const Decl *Pinned = nullptr;
  // A parameter that is moved from with its move constructor is not
  // relocated.
  if (!MovedFrom &&
      getSafeCxxRelocation(T, &Pinned) == SafeCxxRelocation::Deleted) {
    const CXXRecordDecl *Own =
        Context.getBaseElementType(T)->getAsCXXRecordDecl();
    if (Own && Pinned == Own->getDefinition() &&
        isSafeCxxLegacyClassForRelocation(Own->getDefinition())) {
      Diag(OpLoc, diag::err_safecxx_rel_legacy)
          << T.getUnqualifiedType() << E->getSourceRange();
      return ExprError();
    }
    Diag(OpLoc, diag::err_safecxx_rel_pinned)
        << T.getUnqualifiedType() << E->getSourceRange();
    if (const auto *FD = dyn_cast_or_null<FieldDecl>(Pinned)) {
      const CXXRecordDecl *FieldClass =
          Context.getBaseElementType(FD->getType())->getAsCXXRecordDecl();
      bool Legacy = FieldClass && FieldClass->hasDefinition() &&
                    isSafeCxxLegacyClassForRelocation(
                        FieldClass->getDefinition());
      Diag(FD->getLocation(), diag::note_safecxx_pinned)
          << (Legacy ? 3 : 1) << FD << FD->getType();
    }
    else if (const auto *RD = dyn_cast_or_null<CXXRecordDecl>(Pinned)) {
      // Point at the base specifier of the relocated class.
      SourceLocation Loc = RD->getLocation();
      if (const auto *Derived =
              Context.getBaseElementType(T)->getAsCXXRecordDecl())
        for (const CXXBaseSpecifier &B : Derived->bases())
          if (B.getType()->getAsCXXRecordDecl() == RD) {
            Loc = B.getBeginLoc();
            break;
          }
      Diag(Loc, diag::note_safecxx_pinned)
          << 2 << RD << Context.getCanonicalTagType(RD);
    }
    else if (Pinned)
      Diag(Pinned->getLocation(), diag::note_safecxx_pinned) << 0;
    return ExprError();
  }
  Expr *Res = UnaryOperator::Create(Context, E, Opc, T.getUnqualifiedType(),
                                    VK_PRValue, OK_Ordinary, OpLoc,
                                    /*CanOverflow=*/false,
                                    CurFPFeatureOverrides());
  // The relocated object is a temporary, destroyed at the end of the full
  // expression unless something takes it over.
  return MaybeBindToTemporary(Res);
}

/// Whether the lvalue \p E refers to an object through a reference rather
/// than by naming it: a reference variable (or one the implementation
/// declares, like a range-for's iterators), a call or cast that gives an
/// lvalue reference, or the dereference of a mutable borrow. Binding a
/// mutable reference to these needs no `mut`.
static bool isSafeCxxReferenceLvalue(const Expr *E) {
  E = E->IgnoreParens();
  while (const auto *ICE = dyn_cast<ImplicitCastExpr>(E)) {
    if (!ICE->isGLValue())
      break;
    E = ICE->getSubExpr()->IgnoreParens();
  }
  if (const auto *DRE = dyn_cast<DeclRefExpr>(E)) {
    const ValueDecl *D = DRE->getDecl();
    if (const auto *VD = dyn_cast<VarDecl>(D))
      return VD->getType()->isReferenceType() || VD->isImplicit();
    return !isa<BindingDecl>(D);
  }
  // A call or cast giving a reference, or an object the implementation
  // introduces (a coroutine's awaiter).
  if (isa<CallExpr, ExplicitCastExpr, OpaqueValueExpr>(E))
    return true;
  if (const auto *UO = dyn_cast<UnaryOperator>(E);
      UO && UO->getOpcode() == UO_Deref) {
    if (const auto *BT = UO->getSubExpr()->getType()->getAs<BorrowType>())
      return !BT->isShared();
    // '*this' in a non-const member function, which holds mutable access to
    // its object as a 'self^' parameter would.
    if (isa<CXXThisExpr>(UO->getSubExpr()->IgnoreParenImpCasts()))
      return true;
    // The element a range-for's iterator points to.
    if (const auto *DRE =
            dyn_cast<DeclRefExpr>(UO->getSubExpr()->IgnoreParenImpCasts()))
      if (const auto *VD = dyn_cast<VarDecl>(DRE->getDecl()))
        return VD->isImplicit();
  }
  return false;
}

void Sema::SetSafeCxxTrivial(Decl *D, SourceLocation Loc) {
  auto *FD = dyn_cast_or_null<FunctionDecl>(D);
  if (!FD || !(isa<CXXDestructorDecl>(FD) ||
               FD->getOverloadedOperator() == OO_Rel)) {
    Diag(Loc, diag::err_safecxx_trivial_spec);
    return;
  }
  if (!FD->hasAttr<SafeCxxSpecialDefinitionAttr>())
    FD->addAttr(SafeCxxSpecialDefinitionAttr::CreateImplicit(
        Context, SafeCxxSpecialDefinitionAttr::Trivial, Loc));
  // A trivial destructor is never called, so the members aren't destroyed
  // either; the class becomes trivially destructible when the destructor
  // is selected.
  if (isa<CXXDestructorDecl>(FD)) {
    FD->setTrivial(true);
    FD->setTrivialForCall(true);
  }
}

/// Gives \p FD a noexcept specification when it has none (or only a
/// destructor's implicit one), and the 'safe' specifier when \p Safe is set.
/// A written potentially-throwing specification is an error; a dependent
/// or not yet instantiated one is checked on instantiation.
static void makeSafeCxxNoexcept(Sema &S, FunctionDecl *FD, bool IsDestructor,
                                bool Safe) {
  const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
  if (!FPT)
    return;
  // A member of a class template specialization gets its exception
  // specification instantiated on demand; it is needed now.
  if (FPT->getExceptionSpecType() == EST_Uninstantiated) {
    S.ResolveExceptionSpec(FD->getLocation(), FPT);
    FPT = FD->getType()->getAs<FunctionProtoType>();
  }
  FunctionProtoType::ExtProtoInfo EPI = FPT->getExtProtoInfo();
  switch (EPI.ExceptionSpec.Type) {
  case EST_None:
  case EST_Unevaluated:
    EPI.ExceptionSpec = FunctionProtoType::ExceptionSpecInfo(EST_BasicNoexcept);
    break;
  case EST_Dynamic:
  case EST_MSAny:
  case EST_NoexceptFalse:
    S.Diag(FD->getLocation(), diag::err_safecxx_special_noexcept)
        << IsDestructor;
    FD->setInvalidDecl();
    return;
  case EST_DependentNoexcept:
  case EST_Uninstantiated:
  case EST_Unparsed:
  case EST_DynamicNone:
  case EST_NoThrow:
  case EST_BasicNoexcept:
  case EST_NoexceptTrue:
    if (!Safe || EPI.Safe)
      return;
    break;
  }
  if (Safe)
    EPI.Safe = true;
  FD->setType(S.Context.getFunctionType(FPT->getReturnType(),
                                        FPT->getParamTypes(), EPI));
}

void Sema::CheckSafeCxxSpecialMember(CXXMethodDecl *MD) {
  if (MD->isInvalidDecl() || MD->getParent()->isDependentContext())
    return;
  const auto *SD = MD->getAttr<SafeCxxSpecialDefinitionAttr>();
  bool Trivial = SD && SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial;
  if (MD->getOverloadedOperator() == OO_Rel)
    makeSafeCxxNoexcept(*this, MD, /*IsDestructor=*/false, Trivial);
  else if (isa<CXXDestructorDecl>(MD) && Trivial)
    makeSafeCxxNoexcept(*this, MD, /*IsDestructor=*/true, /*Safe=*/true);
}

void Sema::CheckSafeCxxSpecialMembers(CXXRecordDecl *Record) {
  if (Record->isDependentContext() || Record->isInvalidDecl())
    return;
  // Members whose exception specification is still unparsed are left as
  // they are here and checked by actOnDelayedExceptionSpecification.
  for (CXXMethodDecl *MD : Record->methods())
    CheckSafeCxxSpecialMember(MD);
}

ChoiceAlternativeDecl *Sema::BuildSafeCxxChoiceAlternative(
    CXXRecordDecl *Choice, SourceLocation DefaultLoc, SourceLocation NameLoc,
    const IdentifierInfo *Name, TypeSourceInfo *Payload,
    SourceLocation RParenLoc, unsigned Index) {
  auto *Alt = ChoiceAlternativeDecl::Create(
      Context, Choice, DefaultLoc, NameLoc, Name,
      Context.getCanonicalTagType(Choice), Payload, RParenLoc, Index);
  Alt->setAccess(AS_public);

  if (!Payload)
    return Alt;
  QualType T = Payload->getType();
  if (T->isDependentType())
    return Alt;

  // The payload is an object, or a reference to one, of complete type.
  int Bad = T->isVoidType()              ? 0
            : T->isFunctionType()        ? 1
            : T->isVariablyModifiedType() ? 2
                                         : -1;
  if (Bad >= 0) {
    Diag(NameLoc, diag::err_safecxx_choice_payload_type) << Alt << Bad << T;
    Alt->setInvalidDecl();
  } else if (!T->isReferenceType() &&
             (RequireCompleteType(NameLoc, T,
                                  diag::err_safecxx_choice_payload_incomplete,
                                  Alt->getDeclName()) ||
              RequireNonAbstractType(NameLoc, T,
                                     diag::err_safecxx_choice_payload_abstract,
                                     Alt->getDeclName())))
    Alt->setInvalidDecl();
  else if (!T->isReferenceType()) {
    // A payload of a class whose definition is invalid has no layout; its
    // error is already reported.
    NamedDecl *Def = nullptr;
    Context.getBaseElementType(T)->isIncompleteType(&Def);
    if (Def && Def->isInvalidDecl())
      Alt->setInvalidDecl();
  }
  return Alt;
}

void Sema::ActOnSafeCxxChoiceAlternative(Scope *S, Decl *ChoiceDecl,
                                         SourceLocation DefaultLoc,
                                         SourceLocation NameLoc,
                                         IdentifierInfo *Name,
                                         TypeResult Payload,
                                         SourceLocation RParenLoc,
                                         const ParsedAttributesView &Attrs) {
  AdjustDeclIfTemplate(ChoiceDecl);
  auto *Choice = cast<CXXRecordDecl>(ChoiceDecl);

  TypeSourceInfo *PayloadTSI = nullptr;
  if (Payload.isUsable())
    GetTypeFromParser(Payload.get(), &PayloadTSI);

  ChoiceAlternativeDecl *PrevDefault = nullptr;
  unsigned Index = 0;
  for (Decl *D : Choice->decls())
    if (auto *Prev = dyn_cast<ChoiceAlternativeDecl>(D)) {
      ++Index;
      if (Prev->isDefault() && !PrevDefault)
        PrevDefault = Prev;
    }

  ChoiceAlternativeDecl *Alt = BuildSafeCxxChoiceAlternative(
      Choice, DefaultLoc, NameLoc, Name, PayloadTSI, RParenLoc, Index);
  if (Payload.isInvalid())
    Alt->setInvalidDecl();

  if (DefaultLoc.isValid()) {
    if (Payload.isUsable() || Payload.isInvalid()) {
      Diag(DefaultLoc, diag::err_safecxx_choice_default_payload);
      Alt->setInvalidDecl();
    } else if (PrevDefault) {
      Diag(DefaultLoc, diag::err_safecxx_choice_multiple_default) << Choice;
      Diag(PrevDefault->getLocation(), diag::note_safecxx_choice_default)
          << PrevDefault;
      Alt->setInvalidDecl();
    }
  }

  // An alternative is a member: its name can't be the choice's or another
  // member's. An alternative that redeclares a name is kept out of lookup.
  bool Hidden = false;
  if (Name == Choice->getIdentifier()) {
    Diag(NameLoc, diag::err_member_name_of_class) << Name;
    Hidden = true;
  } else {
    LookupResult R(*this, Name, NameLoc, LookupOrdinaryName,
                   forRedeclarationInCurContext());
    LookupQualifiedName(R, Choice);
    if (NamedDecl *Prev = R.getAsSingle<NamedDecl>()) {
      Diag(NameLoc, diag::err_redefinition) << Name;
      Diag(Prev->getLocation(), diag::note_previous_definition);
      Hidden = true;
    } else if (!R.empty()) {
      Diag(NameLoc, diag::err_redefinition) << Name;
      Hidden = true;
    }
  }

  ProcessDeclAttributeList(S, Alt, Attrs);
  if (Hidden) {
    Alt->setInvalidDecl();
    Choice->addHiddenDecl(Alt);
  } else {
    PushOnScopeChains(Alt, S);
  }
}

void Sema::ActOnSafeCxxChoiceAlternativesEnd(Decl *ChoiceDecl) {
  AdjustDeclIfTemplate(ChoiceDecl);
  auto *Choice = cast<CXXRecordDecl>(ChoiceDecl);
  if (!Choice->isDependentContext())
    BuildSafeCxxChoiceStorage(Choice);
}

void Sema::BuildSafeCxxChoiceStorage(CXXRecordDecl *Choice) {
  assert(!Choice->isDependentContext() && "dependent choice has no storage");
  SmallVector<ChoiceAlternativeDecl *, 8> Alts;
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
      Alts.push_back(Alt);

  SourceLocation Loc = Choice->getLocation();
  auto AddField = [&](RecordDecl *Parent, const IdentifierInfo *Name,
                      QualType T, Expr *Init = nullptr,
                      SourceLocation FieldLoc = SourceLocation()) {
    if (FieldLoc.isInvalid())
      FieldLoc = Loc;
    auto *FD = FieldDecl::Create(Context, Parent, FieldLoc, FieldLoc, Name, T,
                                 Context.getTrivialTypeSourceInfo(T, FieldLoc),
                                 /*BW=*/nullptr, /*Mutable=*/false,
                                 Init ? ICIS_CopyInit : ICIS_NoInit);
    if (Init)
      FD->setInClassInitializer(Init);
    FD->setImplicit();
    // The choice's members are private. The union's members are public, so
    // the choice's special members can reach them; the union itself is
    // private to the choice.
    FD->setAccess(Parent == Choice ? AS_private : AS_public);
    Parent->addDecl(FD);
    return FD;
  };

  // The tag holds the index of the active alternative. The names below
  // contain a '.', so they can't be spelled in source. The default
  // constructor selects the 'default' alternative (a choice without one has
  // a deleted default constructor; see ShouldDeleteSpecialMember).
  size_t N = Alts.size();
  QualType TagTy = N <= 0x100     ? Context.UnsignedCharTy
                   : N <= 0x10000 ? Context.UnsignedShortTy
                                  : Context.UnsignedIntTy;
  Expr *TagInit = nullptr;
  for (ChoiceAlternativeDecl *Alt : Alts)
    if (Alt->isDefault() && !Alt->isInvalidDecl()) {
      llvm::APInt Index(Context.getIntWidth(TagTy), Alt->getIndex());
      TagInit = IntegerLiteral::Create(Context, Index, TagTy, Loc);
      break;
    }

  // As in Circle 226, a choice of one alternative without a payload and one
  // whose payload is a [[safety::niche_zero]] class keeps its tag in the
  // payload's first pointer-sized word, zero for the alternative without a
  // payload. The tag is still a member for Sema and the analyses; it has no
  // storage, and CodeGen maps its loads and stores onto that word.
  bool Niche = false;
  if (N == 2 && llvm::none_of(Alts, [](ChoiceAlternativeDecl *Alt) {
        return Alt->isInvalidDecl();
      })) {
    ChoiceAlternativeDecl *Payload = Alts[0]->hasPayload() ? Alts[0] : Alts[1];
    ChoiceAlternativeDecl *Empty = Payload == Alts[0] ? Alts[1] : Alts[0];
    QualType T = Payload->getPayloadType();
    if (!Empty->hasPayload() && Payload->hasPayload() &&
        !T->isReferenceType() && isCompleteType(Loc, T)) {
      const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
      Niche = RD && RD->hasAttr<SafeCxxNicheZeroAttr>() &&
              Context.getTypeSize(T) >= Context.getTypeSize(Context.VoidPtrTy);
    }
  }
  AddField(Choice, &Context.Idents.get(Niche ? "choice.niche" : "choice.tag"),
           TagTy, TagInit);

  if (llvm::none_of(Alts, [](ChoiceAlternativeDecl *Alt) {
        return Alt->hasPayload() && !Alt->isInvalidDecl();
      }))
    return;

  auto *Storage = CXXRecordDecl::Create(Context, TagTypeKind::Union, Choice,
                                        Loc, Loc,
                                        &Context.Idents.get("choice.union"));
  Storage->setImplicit();
  Storage->setAccess(AS_private);
  Storage->startDefinition();
  Choice->addDecl(Storage);
  SmallVector<Decl *, 8> StorageFields;
  for (ChoiceAlternativeDecl *Alt : Alts) {
    if (!Alt->hasPayload() || Alt->isInvalidDecl())
      continue;
    // A union can't have a reference member; a reference payload is stored
    // as a pointer. The payload's cv-qualifiers belong to the alternative,
    // not to the storage, which the choice's own members initialize.
    QualType T = Alt->getPayloadType();
    if (T->isReferenceType()) {
      T = Context.getPointerType(T.getNonReferenceType());
    } else {
      Qualifiers Quals;
      T = Context.getUnqualifiedArrayType(T, Quals);
    }
    FieldDecl *FD = AddField(Storage, Alt->getIdentifier(), T,
                             /*Init=*/nullptr, Alt->getLocation());
    Alt->setStorageField(FD);
    StorageFields.push_back(FD);
  }
  // ActOnFields declares the union's implicit special members, which
  // CheckCompletedCXXClass needs.
  ActOnFields(/*S=*/nullptr, Loc, Storage, StorageFields, Loc, Loc,
              ParsedAttributesView());
  CheckCompletedCXXClass(/*S=*/nullptr, Storage);

  AddField(Choice, &Context.Idents.get("choice.storage"),
           Context.getCanonicalTagType(Storage));
}

ExprResult Sema::BuildSafeCxxChoiceExpr(ChoiceAlternativeDecl *Alt,
                                        IdentifierInfo *Name,
                                        SourceLocation BeginLoc,
                                        SourceLocation NameLoc, bool Implicit,
                                        SourceLocation LParenLoc,
                                        MultiExprArg Args,
                                        SourceLocation RParenLoc) {
  if (Alt->isInvalidDecl())
    return ExprError();
  CXXRecordDecl *Choice = Alt->getParent();
  QualType ChoiceTy = Context.getCanonicalTagType(Choice);

  // In a template the payload is initialized when the template is
  // instantiated.
  if (ChoiceTy->isDependentType() || CurContext->isDependentContext() ||
      Expr::hasAnyTypeDependentArguments(Args))
    return SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc,
                                     NameLoc, Implicit, LParenLoc, Args,
                                     RParenLoc, /*ArgsAsWritten=*/true);

  if (!Alt->hasPayload()) {
    if (!Args.empty()) {
      Diag(Args.front()->getBeginLoc(), diag::err_safecxx_choice_no_payload)
          << Alt;
      return ExprError();
    }
    return SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc,
                                     NameLoc, Implicit, LParenLoc, {},
                                     RParenLoc, /*ArgsAsWritten=*/false);
  }

  // The payload is direct-list-initialized from the arguments, so narrowing
  // is an error and '.a()' value-initializes it. A single '.b(args)'
  // argument is resolved against a choice payload first.
  QualType PayloadTy = Alt->getPayloadType();
  SmallVector<Expr *, 4> Inits(Args.begin(), Args.end());
  if (Inits.size() == 1)
    if (auto *Inner = dyn_cast<SafeCxxChoiceExpr>(Inits[0]->IgnoreParens());
        Inner && !Inner->getAlternative() &&
        Inner->getType()->isPlaceholderType()) {
      ExprResult Resolved =
          ResolveSafeCxxChoiceExpr(Inner, PayloadTy, /*Diagnose=*/true);
      if (Resolved.isInvalid())
        return ExprError();
      Inits[0] = Resolved.get();
    }
  SourceLocation ListBegin = LParenLoc.isValid() ? LParenLoc : NameLoc;
  SourceLocation ListEnd = RParenLoc.isValid() ? RParenLoc : NameLoc;
  Expr *List = new (Context) InitListExpr(Context, ListBegin, Inits, ListEnd,
                                          /*isExplicit=*/true);
  List->setType(Context.VoidTy);
  InitializedEntity Entity = InitializedEntity::InitializeTemporary(
      Context, Context.getTrivialTypeSourceInfo(PayloadTy, NameLoc));
  InitializationKind Kind =
      InitializationKind::CreateDirectList(NameLoc, ListBegin, ListEnd);
  InitializationSequence Seq(*this, Entity, Kind, List);
  ExprResult Payload = Seq.Perform(*this, Entity, Kind, List);
  if (Payload.isInvalid())
    return ExprError();

  Expr *E = SafeCxxChoiceExpr::Create(Context, ChoiceTy, Alt, Name, BeginLoc,
                                      NameLoc, Implicit, LParenLoc,
                                      {Payload.get()}, RParenLoc,
                                      /*ArgsAsWritten=*/false);
  return MaybeBindToTemporary(E);
}

ExprResult Sema::ActOnSafeCxxChoiceDotExpr(SourceLocation DotLoc,
                                           IdentifierInfo *Name,
                                           SourceLocation NameLoc,
                                           SourceLocation LParenLoc,
                                           MultiExprArg Args,
                                           SourceLocation RParenLoc) {
  // In a template the choice type may be dependent, so the expression is
  // resolved when the template is instantiated.
  QualType Ty = CurContext->isDependentContext() ||
                        Expr::hasAnyTypeDependentArguments(Args)
                    ? Context.DependentTy
                    : Context.SafeCxxChoiceAlternativeTy;
  return SafeCxxChoiceExpr::Create(Context, Ty, /*Alt=*/nullptr, Name, DotLoc,
                                   NameLoc, /*Implicit=*/true, LParenLoc, Args,
                                   RParenLoc, /*ArgsAsWritten=*/true);
}

ExprResult Sema::ResolveSafeCxxChoiceExpr(SafeCxxChoiceExpr *E,
                                          QualType Target, bool Diagnose) {
  assert(!E->getAlternative() && "choice expression already resolved");
  QualType T = Target.getNonReferenceType().getUnqualifiedType();
  CXXRecordDecl *Choice = T->getAsCXXRecordDecl();
  if (!Choice || !Choice->isChoice()) {
    if (Diagnose)
      Diag(E->getNameLoc(), diag::err_safecxx_choice_dot_not_choice)
          << E->getName()->getName() << Target;
    return ExprError();
  }
  if (Diagnose ? RequireCompleteType(E->getNameLoc(), T,
                                     diag::err_incomplete_type)
               : !isCompleteType(E->getNameLoc(), T))
    return ExprError();

  Choice = Choice->getDefinition();
  ChoiceAlternativeDecl *Alt = nullptr;
  for (Decl *D : Choice->decls())
    if (auto *A = dyn_cast<ChoiceAlternativeDecl>(D);
        A && A->getIdentifier() == E->getName()) {
      Alt = A;
      break;
    }
  if (!Alt) {
    if (Diagnose)
      Diag(E->getNameLoc(), diag::err_safecxx_choice_not_alternative)
          << E->getName() << T;
    return ExprError();
  }

  SmallVector<Expr *, 4> Args(E->getSubExprs());
  return BuildSafeCxxChoiceExpr(Alt, E->getName(), E->getBeginLoc(),
                                E->getNameLoc(), /*Implicit=*/true,
                                E->getLParenLoc(), Args, E->getRParenLoc());
}

void Sema::diagnoseUnresolvedSafeCxxChoiceAlternative(Expr *E) {
  Expr *Inner = E->IgnoreParens();
  if (auto *DRE = dyn_cast<DeclRefExpr>(Inner))
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(DRE->getDecl())) {
      Diag(DRE->getLocation(), diag::err_safecxx_choice_alternative_uncalled)
          << Alt << Context.getCanonicalTagType(Alt->getParent())
          << FixItHint::CreateInsertion(
                 getLocForEndOfToken(DRE->getEndLoc()), "()");
      return;
    }
  auto *Choice = cast<SafeCxxChoiceExpr>(Inner);
  Diag(Choice->getNameLoc(), diag::err_safecxx_choice_dot_no_type)
      << Choice->getName()->getName();
}

//===----------------------------------------------------------------------===//
// match expressions
//===----------------------------------------------------------------------===//

StmtResult Sema::ActOnSafeCxxMatchOperand(SourceLocation MatchLoc,
                                          Expr *Operand) {
  // The variable's type is dependent until the operand's is known; its
  // initializer is then the operand as written.
  if (Operand->isTypeDependent()) {
    auto *Var = DecompositionDecl::Create(
        Context, CurContext, MatchLoc, MatchLoc, MatchLoc, Context.DependentTy,
        Context.getTrivialTypeSourceInfo(Context.DependentTy, MatchLoc),
        SC_None, {});
    Var->setImplicit();
    Var->setInit(Operand);
    return new (Context) DeclStmt(DeclGroupRef(Var), MatchLoc, MatchLoc);
  }

  ExprResult Checked = CheckPlaceholderExpr(Operand);
  if (Checked.isInvalid())
    return StmtError();
  Operand = Checked.get();
  QualType T = Operand->getType();
  if (T->isVoidType()) {
    Diag(Operand->getExprLoc(), diag::err_reference_to_void)
        << Operand->getSourceRange();
    return StmtError();
  }
  if (T->isPointerType()) {
    Diag(Operand->getExprLoc(), diag::err_safecxx_match_pointer_operand)
        << T << Operand->getSourceRange();
    return StmtError();
  }

  // A bit-field can't be bound to a reference; its value is matched.
  if (Operand->refersToBitField()) {
    Checked = DefaultLvalueConversion(Operand);
    if (Checked.isInvalid())
      return StmtError();
    Operand = Checked.get();
  }

  QualType VarTy;
  if (Operand->isLValue()) {
    // An operand that may be mutated only in the mutable context is bound
    // as if it were in it, and marked at the match: its bindings are then
    // mutable objects that, like variables, are mutated only through
    // 'mut', and its borrow and reference bindings are const
    // (SafeCxxMatchExpr::isOperandImplicitlyConst).
    if (isSafeCxxMutableBindingRestricted(Operand)) {
      ExprResult Marked = BuildSafeCxxMutExpr(MatchLoc, Operand);
      if (Marked.isInvalid())
        return StmtError();
      Operand = Marked.get();
    }
    VarTy = Context.getLValueReferenceType(T);
  } else {
    VarTy = Context.getRValueReferenceType(T);
  }
  auto *Var = DecompositionDecl::Create(
      Context, CurContext, MatchLoc, MatchLoc, MatchLoc, VarTy,
      Context.getTrivialTypeSourceInfo(VarTy, MatchLoc), SC_None, {});
  Var->setImplicit();

  InitializedEntity Entity = InitializedEntity::InitializeVariable(Var);
  InitializationKind Kind =
      InitializationKind::CreateCopy(Operand->getBeginLoc(), SourceLocation());
  InitializationSequence Seq(*this, Entity, Kind, Operand);
  ExprResult Init = Seq.Perform(*this, Entity, Kind, Operand);
  if (Init.isInvalid())
    return StmtError();
  // A temporary operand lives until the end of the full-expression, as in
  // Rust, not as long as the operand variable: binding the reference
  // extended its lifetime, so it is materialized again without that.
  if (auto *MTE = dyn_cast<MaterializeTemporaryExpr>(Init.get());
      MTE && MTE->getExtendingDecl() == Var)
    Init = CreateMaterializeTemporaryExpr(MTE->getType(), MTE->getSubExpr(),
                                          MTE->isBoundToLvalueReference());
  Var->setInit(Init.get());
  return new (Context) DeclStmt(DeclGroupRef(Var), MatchLoc, MatchLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxWildcardPattern(SourceLocation Loc) {
  return SafeCxxPattern::CreateWildcard(Context, Loc);
}

SafeCxxPattern *Sema::ActOnSafeCxxRestPattern(SourceLocation DotDotLoc) {
  return SafeCxxPattern::CreateRest(Context, DotDotLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxBindingPattern(
    SafeCxxPattern::BindingMode Mode, SourceLocation ModeLoc,
    IdentifierInfo *Name, SourceLocation NameLoc, SourceLocation AtLoc,
    SafeCxxPattern *Sub) {
  return SafeCxxPattern::CreateBinding(Context, Mode, ModeLoc, Name, NameLoc,
                                       AtLoc, Sub);
}

SafeCxxPattern *Sema::ActOnSafeCxxAlternativePattern(
    SourceLocation DotLoc, IdentifierInfo *Name, SourceLocation NameLoc,
    SourceLocation LParenLoc, SafeCxxPattern *Sub, SourceLocation RParenLoc) {
  return SafeCxxPattern::CreateAlternative(Context, DotLoc, Name, NameLoc,
                                           LParenLoc, Sub, RParenLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxValuePattern(Expr *Value) {
  return SafeCxxPattern::CreateValue(Context, Value);
}

SafeCxxPattern *
Sema::ActOnSafeCxxOrPattern(ArrayRef<SafeCxxPattern *> Branches) {
  return SafeCxxPattern::CreateOr(Context, Branches);
}

SafeCxxPattern *
Sema::ActOnSafeCxxAggregatePattern(SourceLocation LSquareLoc,
                                   ArrayRef<SafeCxxPattern *> Elements,
                                   SourceLocation RSquareLoc) {
  return SafeCxxPattern::CreateAggregate(Context, LSquareLoc, Elements,
                                         RSquareLoc);
}

SafeCxxPattern *Sema::ActOnSafeCxxRangePattern(Expr *Lower,
                                               SourceLocation DotDotLoc,
                                               bool Inclusive, Expr *Upper) {
  return SafeCxxPattern::CreateRange(Context, Lower, DotDotLoc, Inclusive,
                                     Upper);
}

SafeCxxPattern *Sema::ActOnSafeCxxTypePattern(SourceLocation LBraceLoc,
                                              TypeSourceInfo *TInfo,
                                              SourceLocation RBraceLoc,
                                              SourceLocation LParenLoc,
                                              SafeCxxPattern *Sub,
                                              SourceLocation RParenLoc) {
  return SafeCxxPattern::CreateType(Context, LBraceLoc, TInfo, RBraceLoc,
                                    LParenLoc, Sub, RParenLoc);
}

/// A copy of the pattern \p P as written, unresolved. Value and range
/// expressions are shared with \p P; each copy converts them on its own.
static SafeCxxPattern *cloneSafeCxxPatternAsWritten(ASTContext &Ctx,
                                                    const SafeCxxPattern *P) {
  auto CloneSub = [&]() -> SafeCxxPattern * {
    const SafeCxxPattern *Sub = P->getSubPattern();
    return Sub ? cloneSafeCxxPatternAsWritten(Ctx, Sub) : nullptr;
  };
  auto CloneAll = [&](ArrayRef<SafeCxxPattern *> Ps) {
    SmallVector<SafeCxxPattern *, 4> Out;
    for (const SafeCxxPattern *Q : Ps)
      Out.push_back(cloneSafeCxxPatternAsWritten(Ctx, Q));
    return Out;
  };
  switch (P->getPatternKind()) {
  case SafeCxxPattern::Wildcard:
    return SafeCxxPattern::CreateWildcard(Ctx, P->getBeginLoc());
  case SafeCxxPattern::Rest:
    return SafeCxxPattern::CreateRest(Ctx, P->getBeginLoc());
  case SafeCxxPattern::Binding:
    return SafeCxxPattern::CreateBinding(
        Ctx, P->getBindingMode(),
        P->getBindingMode() == SafeCxxPattern::BindDefault ? SourceLocation()
                                                           : P->getBeginLoc(),
        P->getName(), P->getNameLoc(), P->getAtLoc(), CloneSub());
  case SafeCxxPattern::Alternative:
    return SafeCxxPattern::CreateAlternative(
        Ctx, P->getDotLoc(), P->getName(), P->getNameLoc(), P->getLParenLoc(),
        CloneSub(), P->getRParenLoc());
  case SafeCxxPattern::Value:
    return SafeCxxPattern::CreateValue(Ctx, P->getValue());
  case SafeCxxPattern::Or:
    return SafeCxxPattern::CreateOr(Ctx, CloneAll(P->getBranches()));
  case SafeCxxPattern::Aggregate:
    return SafeCxxPattern::CreateAggregate(Ctx, P->getLParenLoc(),
                                           CloneAll(P->getElements()),
                                           P->getRParenLoc());
  case SafeCxxPattern::Range:
    return SafeCxxPattern::CreateRange(Ctx, P->getLower(), P->getDotDotLoc(),
                                       P->isInclusive(), P->getUpper());
  case SafeCxxPattern::Type:
    return SafeCxxPattern::CreateType(
        Ctx, P->getBeginLoc(), P->getTypeSourceInfo(), P->getNameLoc(),
        P->getLParenLoc(), CloneSub(), P->getRParenLoc());
  }
  llvm_unreachable("unknown pattern kind");
}

namespace {
/// A part of the class that an aggregate pattern matches: a field (a tuple's
/// element is its field).
struct SafeCxxAggregatePart {
  FieldDecl *Field = nullptr;
  /// The part's type, with the object's cv-qualifiers; a reference field's
  /// is the type it refers to.
  QualType Type;
};

enum class SafeCxxAggregateKind {
  Aggregate,
  NotAggregate,
  HasBase,
  HasAnonymousMember
};
} // namespace

/// The type of field \p FD of an object of type \p ObjectTy, as an lvalue.
static QualType getSafeCxxFieldType(ASTContext &Ctx, QualType ObjectTy,
                                    const FieldDecl *FD) {
  QualType T = FD->getType();
  if (T->isReferenceType())
    return T.getNonReferenceType();
  Qualifiers Quals = ObjectTy.getQualifiers();
  if (FD->isMutable())
    Quals.removeConst();
  return Ctx.getQualifiedType(T, Quals);
}

/// The parts an aggregate pattern matches in an object of the complete,
/// non-dependent type \p T, which is not an array: the fields of a tuple or
/// aggregate class.
static SafeCxxAggregateKind
getSafeCxxAggregateParts(ASTContext &Ctx, QualType T,
                         SmallVectorImpl<SafeCxxAggregatePart> &Parts) {
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition() || RD->isChoice() || RD->isUnion() ||
      RD->isLambda() || !RD->isAggregate())
    return SafeCxxAggregateKind::NotAggregate;
  if (RD->getNumBases())
    return SafeCxxAggregateKind::HasBase;
  for (FieldDecl *FD : RD->fields()) {
    if (FD->isUnnamedBitField() || FD->isSafeCxxPhantomData())
      continue;
    if (FD->isAnonymousStructOrUnion())
      return SafeCxxAggregateKind::HasAnonymousMember;
    Parts.push_back({FD, getSafeCxxFieldType(Ctx, T, FD)});
  }
  return SafeCxxAggregateKind::Aggregate;
}

static ChoiceAlternativeDecl *
findSafeCxxChoiceAlternative(const CXXRecordDecl *Choice,
                             const IdentifierInfo *Name) {
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        Alt && Alt->getIdentifier() == Name)
      return Alt;
  return nullptr;
}

/// For an lvalue \p Choice of choice type, an lvalue naming the payload of
/// \p Alt, which has the choice's cv-qualifiers unless it is a reference.
static Expr *buildSafeCxxChoicePayload(ASTContext &Ctx, Expr *Choice,
                                       ChoiceAlternativeDecl *Alt,
                                       SourceLocation Loc) {
  FieldDecl *Payload = Alt->getStorageField();
  FieldDecl *Storage = nullptr;
  for (FieldDecl *FD : Alt->getParent()->fields())
    if (FD->getType()->getAsRecordDecl() == Payload->getParent())
      Storage = FD;
  assert(Storage && "choice payload outside the choice's storage");
  Qualifiers Quals = Choice->getType().getQualifiers();
  Expr *E = MemberExpr::CreateImplicit(
      Ctx, Choice, /*IsArrow=*/false, Storage,
      Ctx.getQualifiedType(Storage->getType(), Quals), VK_LValue, OK_Ordinary);
  QualType FieldTy = Ctx.getQualifiedType(Payload->getType(), Quals);
  E = MemberExpr::CreateImplicit(Ctx, E, /*IsArrow=*/false, Payload, FieldTy,
                                 VK_LValue, OK_Ordinary);
  QualType PayloadTy = Alt->getPayloadType();
  // A reference payload is stored as a pointer.
  if (PayloadTy->isReferenceType()) {
    E = ImplicitCastExpr::Create(Ctx, FieldTy.getUnqualifiedType(),
                                 CK_LValueToRValue, E, nullptr, VK_PRValue,
                                 FPOptionsOverride());
    return UnaryOperator::Create(Ctx, E, UO_Deref,
                                 PayloadTy.getNonReferenceType(), VK_LValue,
                                 OK_Ordinary, Loc, /*CanOverflow=*/false,
                                 FPOptionsOverride());
  }
  return E;
}

/// `Subject Op Value` for an lvalue \p Subject of integral or enumeration
/// type and a comparison \p Op, compared as integers.
static Expr *buildSafeCxxCompare(ASTContext &Ctx, BinaryOperatorKind Op,
                                 Expr *Subject, llvm::APSInt Value,
                                 SourceLocation Loc) {
  QualType T = Subject->getType().getUnqualifiedType();
  QualType IntTy = T;
  if (const auto *ED = T->getAsEnumDecl())
    IntTy = ED->getIntegerType();
  if (Ctx.isPromotableIntegerType(IntTy))
    IntTy = Ctx.getPromotedIntegerType(IntTy);
  Expr *L = ImplicitCastExpr::Create(Ctx, T, CK_LValueToRValue, Subject,
                                     nullptr, VK_PRValue, FPOptionsOverride());
  if (!Ctx.hasSameType(T, IntTy))
    L = ImplicitCastExpr::Create(Ctx, IntTy, CK_IntegralCast, L, nullptr,
                                 VK_PRValue, FPOptionsOverride());
  Value = Value.extOrTrunc(Ctx.getIntWidth(IntTy));
  Expr *R = IntegerLiteral::Create(Ctx, Value, IntTy, Loc);
  return BinaryOperator::Create(Ctx, L, R, Op, Ctx.BoolTy, VK_PRValue,
                                OK_Ordinary, Loc, FPOptionsOverride());
}

/// `Subject == Value`, as buildSafeCxxCompare.
static Expr *buildSafeCxxEquals(ASTContext &Ctx, Expr *Subject,
                                llvm::APSInt Value, SourceLocation Loc) {
  return buildSafeCxxCompare(Ctx, BO_EQ, Subject, std::move(Value), Loc);
}

/// For an lvalue \p Choice of choice type, the test that \p Alt is active.
static Expr *buildSafeCxxChoiceTest(ASTContext &Ctx, Expr *Choice,
                                    ChoiceAlternativeDecl *Alt,
                                    SourceLocation Loc) {
  FieldDecl *Tag = *Alt->getParent()->field_begin();
  Expr *TagRef = MemberExpr::CreateImplicit(
      Ctx, Choice, /*IsArrow=*/false, Tag,
      Ctx.getQualifiedType(Tag->getType(), Choice->getType().getQualifiers()),
      VK_LValue, OK_Ordinary);
  return buildSafeCxxEquals(Ctx, TagRef,
                            llvm::APSInt::getUnsigned(Alt->getIndex()), Loc);
}

Expr *Sema::BuildSafeCxxChoiceTest(Expr *Choice, ChoiceAlternativeDecl *Alt,
                                   SourceLocation Loc) {
  return buildSafeCxxChoiceTest(Context, Choice, Alt, Loc);
}

Expr *Sema::BuildSafeCxxChoicePayload(Expr *Choice, ChoiceAlternativeDecl *Alt,
                                      SourceLocation Loc) {
  return buildSafeCxxChoicePayload(Context, Choice, Alt, Loc);
}

ChoiceAlternativeDecl *
Sema::getSafeCxxUnwrapAlternative(const CXXRecordDecl *Choice) {
  for (Decl *D : Choice->decls())
    if (auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        Alt && Alt->hasAttr<SafeCxxUnwrapAttr>())
      return Alt;
  return nullptr;
}

namespace {

/// Checks the pattern of a match arm against the match's operand variable
/// and builds the expressions the arm needs: the test of the pattern and the
/// expressions its bindings are bound to.
///
/// A subobject of the operand is named by a path of steps from the operand:
/// into the payload of an alternative, a field of a class or an element of
/// an array. Expressions are built afresh for each use, so no part of the
/// AST is shared.
class SafeCxxPatternChecker {
public:
  /// A step into the payload of Alt, the field Field, or the element Index of
  /// an array or slice; or if IsRest is set, to the slice of those without the
  /// first Index and the last Last.
  struct Step {
    ChoiceAlternativeDecl *Alt = nullptr;
    FieldDecl *Field = nullptr;
    uint64_t Index = 0;
    uint64_t Last = 0;
    /// For an element of a slice: whether Index counts from the end, where 1
    /// is the last element, and the least length the pattern tested for.
    bool FromEnd = false;
    uint64_t MinLength = 0;
    bool IsRest = false;
  };
  using Path = SmallVector<Step, 2>;

private:
  Sema &S;
  ASTContext &Ctx;
  DecompositionDecl *Var;
  bool Dependent;
  /// The operand may be mutated only in the mutable context, so borrow and
  /// reference bindings are const.
  bool ImplicitConst;
  /// The step to what each element of a resolved aggregate pattern matches.
  llvm::DenseMap<const SafeCxxPattern *, SmallVector<Step, 4>> ElementSteps;

  /// How to build the expression a binding is bound to: the subobject at
  /// Subject, or, for a binding of an or-pattern, the binding in the first
  /// branch of Or that matches, each branch's being built from Branches.
  struct BindingSource {
    Path Subject;
    SafeCxxPattern *Or = nullptr;
    std::vector<BindingSource> Branches;
  };
  llvm::DenseMap<BindingDecl *, BindingSource> Sources;

  /// The mode of each binding, and where it is written (the binding's
  /// first token).
  struct ModeInfo {
    SafeCxxPattern::BindingMode Mode = SafeCxxPattern::BindDefault;
    SourceLocation Loc;
  };
  llvm::DenseMap<BindingDecl *, ModeInfo> Modes;
  /// The number of or-patterns being checked that enclose the pattern.
  unsigned OrDepth = 0;

  /// The type of a binding of mode \p Mode to an object of type \p T.
  QualType bindingType(SafeCxxPattern::BindingMode Mode, QualType T) {
    switch (Mode) {
    case SafeCxxPattern::BindDefault:
      return T;
    case SafeCxxPattern::BindReference:
      return Ctx.getLValueReferenceType(ImplicitConst ? T.withConst() : T);
    case SafeCxxPattern::BindBorrow:
      return Ctx.getBorrowType(ImplicitConst ? T.withConst() : T);
    case SafeCxxPattern::BindConstBorrow:
      return Ctx.getBorrowType(T.withConst());
    case SafeCxxPattern::BindCopy:
    case SafeCxxPattern::BindRelocate:
      return T.getUnqualifiedType();
    }
    llvm_unreachable("unknown binding mode");
  }

  /// Binds \p BD to the object \p Subject names: directly, or through a
  /// holding variable initialized from it. Returns true on error.
  bool bind(BindingDecl *BD, Expr *Subject) {
    auto [Mode, Loc] = Modes[BD];
    QualType Ty = BD->getType();
    if (!SafeCxxPattern::hasHoldingVar(Mode)) {
      if (Mode == SafeCxxPattern::BindReference && ImplicitConst &&
          !Subject->getType().isConstQualified())
        Subject = ImplicitCastExpr::Create(
            Ctx, Subject->getType().withConst(), CK_NoOp, Subject, nullptr,
            VK_LValue, FPOptionsOverride());
      BD->setBinding(Ty, Subject);
      return false;
    }
    ExprResult Init;
    switch (Mode) {
    case SafeCxxPattern::BindBorrow:
    case SafeCxxPattern::BindConstBorrow:
      Init = S.ActOnBorrowExpr(
          Loc, Mode == SafeCxxPattern::BindConstBorrow || ImplicitConst,
          Subject);
      break;
    case SafeCxxPattern::BindCopy:
      Init = S.BuildSafeCxxCopy(Loc, Subject);
      break;
    case SafeCxxPattern::BindRelocate:
      Init = S.BuildSafeCxxRelocation(Loc, Subject, /*IsDrop=*/false);
      break;
    default:
      llvm_unreachable("binding mode without a holding variable");
    }
    if (Init.isInvalid())
      return true;
    SourceLocation NameLoc = BD->getLocation();
    auto *HV = VarDecl::Create(Ctx, S.CurContext, Loc, NameLoc,
                               BD->getIdentifier(), Ty,
                               Ctx.getTrivialTypeSourceInfo(Ty, NameLoc),
                               SC_None);
    HV->setImplicit();
    S.AddInitializerToDecl(HV, Init.get(), /*DirectInit=*/false);
    if (HV->isInvalidDecl())
      return true;
    BD->setBinding(Ty, S.BuildDeclRefExpr(HV, Ty, VK_LValue, NameLoc));
    return false;
  }

public:
  SafeCxxPatternChecker(Sema &S, DecompositionDecl *Var)
      : S(S), Ctx(S.Context), Var(Var),
        Dependent(Var->getType()->isDependentType()),
        ImplicitConst(SafeCxxMatchExpr::isOperandImplicitlyConst(Var)) {}

  QualType operandType() const {
    return Dependent ? Ctx.DependentTy : Var->getType().getNonReferenceType();
  }

  /// The type of the payload of \p Alt in a choice of type \p ChoiceTy,
  /// whose cv-qualifiers it shares unless it is a reference.
  QualType payloadType(QualType ChoiceTy, const ChoiceAlternativeDecl *Alt) {
    QualType T = Alt->getPayloadType();
    if (T->isReferenceType())
      return T.getNonReferenceType();
    return Ctx.getQualifiedType(T, ChoiceTy.getQualifiers());
  }

  /// The slice type of elements of type \p ElemTy, which may be qualified.
  QualType sliceOf(QualType ElemTy) {
    return Ctx.getQualifiedType(
        Ctx.getSafeCxxSliceType(ElemTy.getUnqualifiedType()),
        ElemTy.getQualifiers());
  }

  Expr *buildSize(uint64_t Value, SourceLocation Loc) {
    QualType SizeTy = Ctx.getSizeType();
    return IntegerLiteral::Create(
        Ctx, llvm::APInt(Ctx.getTypeSize(SizeTy), Value), SizeTy, Loc);
  }

  /// An lvalue of type \p T naming the part of the array or slice \p Object
  /// that the builtin \p ID with the operands \p Operands names.
  Expr *buildPatternPlace(Builtin::ID ID, Expr *Object,
                          ArrayRef<uint64_t> Operands, QualType T,
                          SourceLocation Loc) {
    std::string Name = Ctx.BuiltinInfo.getName(ID);
    LookupResult R(S, &Ctx.Idents.get(Name), Loc, Sema::LookupOrdinaryName);
    S.LookupName(R, S.TUScope, /*AllowBuiltinCreation=*/true);
    auto *FD = R.getAsSingle<FunctionDecl>();
    assert(FD && "failed to find builtin declaration");
    Expr *Callee = S.BuildDeclRefExpr(FD, Ctx.BuiltinFnTy, VK_PRValue, Loc);
    Callee = S.ImpCastExprToType(Callee, Ctx.getPointerType(FD->getType()),
                                 CK_BuiltinFnToFnPtr)
                 .get();
    SmallVector<Expr *, 4> Args = {Object};
    for (uint64_t Operand : Operands)
      Args.push_back(buildSize(Operand, Loc));
    return CallExpr::Create(Ctx, Callee, Args, T, VK_LValue, Loc,
                            FPOptionsOverride());
  }

  /// An lvalue naming the subobject at \p P.
  Expr *buildSubject(ArrayRef<Step> P, SourceLocation Loc) {
    QualType T = operandType();
    Expr *E = S.BuildDeclRefExpr(Var, T, VK_LValue, Loc);
    for (const Step &St : P) {
      if (FieldDecl *FD = St.Field) {
        QualType FieldTy = getSafeCxxFieldType(Ctx, T, FD);
        E = MemberExpr::CreateImplicit(
            Ctx, E, /*IsArrow=*/false, FD, FieldTy, VK_LValue,
            FD->isBitField() ? OK_BitField : OK_Ordinary);
        T = FieldTy;
        continue;
      }
      if (!St.Alt) {
        // An element of '[T; N]' is an element of its field 'T[N]'.
        if (const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
            RD && isSafeCxxArrayRecord(RD)) {
          FieldDecl *Elems = *RD->field_begin();
          QualType ElemsTy = getSafeCxxFieldType(Ctx, T, Elems);
          E = MemberExpr::CreateImplicit(Ctx, E, /*IsArrow=*/false, Elems,
                                         ElemsTy, VK_LValue, OK_Ordinary);
          T = ElemsTy;
        }
        QualType ElemTy = T->isSafeCxxSliceType()
                              ? Ctx.getSafeCxxSliceElementType(T)
                              : Ctx.getAsArrayType(T)->getElementType();
        if (St.IsRest) {
          T = sliceOf(ElemTy);
          E = buildPatternPlace(Builtin::BI__slice_pattern_rest, E,
                                {St.Index, St.Last}, T, Loc);
          continue;
        }
        if (T->isSafeCxxSliceType()) {
          T = ElemTy;
          E = buildPatternPlace(Builtin::BI__slice_pattern_element, E,
                                {St.Index, St.FromEnd, St.MinLength}, T, Loc);
          continue;
        }
        Expr *Base = ImplicitCastExpr::Create(
            Ctx, Ctx.getPointerType(ElemTy), CK_ArrayToPointerDecay, E,
            nullptr, VK_PRValue, FPOptionsOverride());
        Expr *Index = buildSize(St.Index, Loc);
        E = new (Ctx) ArraySubscriptExpr(Base, Index, ElemTy, VK_LValue,
                                         OK_Ordinary, Loc);
        T = ElemTy;
        continue;
      }
      E = buildSafeCxxChoicePayload(Ctx, E, St.Alt, Loc);
      T = E->getType();
    }
    return E;
  }

  Expr *buildEquals(Expr *Subject, llvm::APSInt Value, SourceLocation Loc) {
    return buildSafeCxxEquals(Ctx, Subject, std::move(Value), Loc);
  }

  /// `L && R` or `L || R`, where a null operand is true.
  Expr *buildLogical(BinaryOperatorKind Op, Expr *L, Expr *R,
                     SourceLocation Loc) {
    return BinaryOperator::Create(Ctx, L, R, Op, Ctx.BoolTy, VK_PRValue,
                                  OK_Ordinary, Loc, FPOptionsOverride());
  }

  /// The test that the slice at \p P has as many elements as the aggregate
  /// pattern \p Pat, or with a rest pattern at least as many as the others;
  /// null if every length passes or the object at \p P isn't a slice.
  Expr *buildLengthTest(SafeCxxPattern *Pat, ArrayRef<Step> P) {
    SourceLocation Loc = Pat->getBeginLoc();
    Expr *Subject = buildSubject(P, Loc);
    if (!Subject->getType()->isSafeCxxSliceType())
      return nullptr;
    ArrayRef<SafeCxxPattern *> Elements = Pat->getElements();
    bool HasRest = llvm::any_of(
        Elements, [](SafeCxxPattern *E) { return E->isRestElement(); });
    uint64_t Length = Elements.size() - HasRest;
    if (HasRest && !Length)
      return nullptr;
    Expr *Actual = UnaryOperator::Create(
        Ctx, Subject, UO_Length, Ctx.getSizeType(), VK_PRValue, OK_Ordinary,
        Loc, /*CanOverflow=*/false, FPOptionsOverride());
    return BinaryOperator::Create(Ctx, Actual, buildSize(Length, Loc),
                                  HasRest ? BO_GE : BO_EQ, Ctx.BoolTy,
                                  VK_PRValue, OK_Ordinary, Loc,
                                  FPOptionsOverride());
  }

  /// The test that the subobject at \p P matches \p Pat, or null if any
  /// value does. A value pattern that is value-dependent matches anything
  /// until it is instantiated.
  Expr *buildTest(SafeCxxPattern *Pat, Path &P) {
    switch (Pat->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
    case SafeCxxPattern::Rest:
      return nullptr;
    case SafeCxxPattern::Binding:
      if (SafeCxxPattern *Sub = Pat->getSubPattern())
        return buildTest(Sub, P);
      return nullptr;
    case SafeCxxPattern::Alternative: {
      ChoiceAlternativeDecl *Alt = Pat->getAlternative();
      SourceLocation Loc = Pat->getNameLoc();
      Expr *Test = buildSafeCxxChoiceTest(Ctx, buildSubject(P, Loc), Alt, Loc);
      if (SafeCxxPattern *Sub = Pat->getSubPattern()) {
        P.push_back({Alt});
        Expr *SubTest = buildTest(Sub, P);
        P.pop_back();
        if (SubTest)
          Test = buildLogical(BO_LAnd, Test, SubTest, Loc);
      }
      return Test;
    }
    case SafeCxxPattern::Aggregate: {
      // The test of a slice's length, then the element tests in order, as if
      // by '&&'. While the operand is dependent the pattern has no steps and
      // matches anything.
      auto It = ElementSteps.find(Pat);
      if (It == ElementSteps.end())
        return nullptr;
      Expr *Test = buildLengthTest(Pat, P);
      for (auto [Element, ElementStep] :
           llvm::zip(Pat->getElements(), It->second)) {
        P.push_back(ElementStep);
        Expr *ElementTest = buildTest(Element, P);
        P.pop_back();
        if (ElementTest)
          Test = Test ? buildLogical(BO_LAnd, Test, ElementTest,
                                     Element->getBeginLoc())
                      : ElementTest;
      }
      return Test;
    }
    case SafeCxxPattern::Value: {
      Expr *Value = Pat->getValue();
      if (Value->isValueDependent())
        return nullptr;
      return buildEquals(buildSubject(P, Value->getBeginLoc()),
                         Value->EvaluateKnownConstInt(Ctx),
                         Value->getBeginLoc());
    }
    case SafeCxxPattern::Or: {
      Expr *Test = nullptr;
      for (SafeCxxPattern *Branch : Pat->getBranches()) {
        Expr *BranchTest = buildTest(Branch, P);
        if (!BranchTest)
          return nullptr;
        Test = Test ? buildLogical(BO_LOr, Test, BranchTest,
                                   Branch->getBeginLoc())
                    : BranchTest;
      }
      return Test;
    }
    case SafeCxxPattern::Range: {
      // 'lo <= x && x < hi', or 'x <= hi' when the range is closed.
      Expr *Lower = Pat->getLower(), *Upper = Pat->getUpper();
      if ((Lower && Lower->isValueDependent()) ||
          (Upper && Upper->isValueDependent()))
        return nullptr;
      SourceLocation Loc = Pat->getBeginLoc();
      Expr *Test = nullptr;
      if (Lower)
        Test = buildSafeCxxCompare(Ctx, BO_GE, buildSubject(P, Loc),
                                   Lower->EvaluateKnownConstInt(Ctx), Loc);
      if (Upper) {
        Expr *UpperTest = buildSafeCxxCompare(
            Ctx, Pat->isInclusive() ? BO_LE : BO_LT, buildSubject(P, Loc),
            Upper->EvaluateKnownConstInt(Ctx), Loc);
        Test = Test ? buildLogical(BO_LAnd, Test, UpperTest, Loc) : UpperTest;
      }
      return Test;
    }
    case SafeCxxPattern::Type:
      // Unresolved while its type is dependent.
      if (SafeCxxPattern *Resolved = Pat->getResolvedPattern())
        return buildTest(Resolved, P);
      return nullptr;
    }
    llvm_unreachable("unknown pattern kind");
  }

  Expr *buildBinding(const BindingSource &Source, SourceLocation Loc) {
    if (!Source.Or)
      return buildSubject(Source.Subject, Loc);
    // b0 if branch 0 matches, else b1 if branch 1 matches, ..., else bN.
    ArrayRef<SafeCxxPattern *> Branches = Source.Or->getBranches();
    Path P = Source.Subject;
    Expr *E = nullptr;
    for (size_t I = Branches.size(); I-- > 0;) {
      Expr *Value = buildBinding(Source.Branches[I], Loc);
      Expr *Test = E ? buildTest(Branches[I], P) : nullptr;
      E = Test ? new (Ctx) ConditionalOperator(Test, Loc, Value, Loc, E,
                                               Value->getType(), VK_LValue,
                                               OK_Ordinary)
               : Value;
    }
    return E;
  }

  /// Checks \p Pat against the subobject at \p P, of type \p T, adding the
  /// bindings it declares to \p Bindings. \p IsElement is whether it is an
  /// element of an aggregate pattern, which may be a rest pattern. Returns
  /// true on error.
  bool check(SafeCxxPattern *Pat, Path &P, QualType T,
             SmallVectorImpl<BindingDecl *> &Bindings,
             bool IsElement = false) {
    switch (Pat->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
      return false;

    case SafeCxxPattern::Rest:
      if (IsElement)
        return false;
      S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_rest_misplaced);
      return true;

    case SafeCxxPattern::Binding: {
      SafeCxxPattern::BindingMode Mode = Pat->getBindingMode();
      auto *BD = BindingDecl::Create(Ctx, S.CurContext, Pat->getNameLoc(),
                                     Pat->getName(), bindingType(Mode, T));
      BD->setDecomposedDecl(Var);
      Pat->setBindingDecl(BD);
      Modes[BD] = {Mode, Pat->getBeginLoc()};
      if (Mode == SafeCxxPattern::BindBorrow && ImplicitConst &&
          !T.isConstQualified())
        S.SafeCxxSharedMatchBindings.insert(BD);
      Bindings.push_back(BD);
      bool Invalid = false;
      if (!T->isDependentType()) {
        Sources[BD].Subject = P;
        // A binding in an or-pattern is bound by the or-pattern, once its
        // branches agree; until then it names its subobject, and a holding
        // variable is not made for it.
        Expr *Subject = buildSubject(P, Pat->getNameLoc());
        if (!OrDepth)
          Invalid = bind(BD, Subject);
        else if (!SafeCxxPattern::hasHoldingVar(Mode))
          BD->setBinding(BD->getType(), Subject);
      }
      if (SafeCxxPattern *Sub = Pat->getSubPattern())
        Invalid |= check(Sub, P, T, Bindings, IsElement && Sub->isRest());
      return Invalid;
    }

    case SafeCxxPattern::Alternative: {
      SafeCxxPattern *Sub = Pat->getSubPattern();
      if (T->isDependentType())
        return Sub && check(Sub, P, T, Bindings);
      QualType ChoiceTy = T.getUnqualifiedType();
      auto *Choice = ChoiceTy->getAsCXXRecordDecl();
      if (!Choice || !Choice->isChoice()) {
        S.Diag(Pat->getNameLoc(), diag::err_safecxx_match_not_choice)
            << Pat->getName()->getName() << T;
        return true;
      }
      if (S.RequireCompleteType(Pat->getNameLoc(), ChoiceTy,
                                diag::err_incomplete_type))
        return true;
      ChoiceAlternativeDecl *Alt =
          findSafeCxxChoiceAlternative(Choice->getDefinition(),
                                       Pat->getName());
      if (!Alt) {
        S.Diag(Pat->getNameLoc(), diag::err_safecxx_choice_not_alternative)
            << Pat->getName() << ChoiceTy;
        return true;
      }
      if (Alt->isInvalidDecl())
        return true;
      Pat->setAlternative(Alt);
      if (!Sub)
        return false;
      if (!Alt->hasPayload()) {
        S.Diag(Sub->getBeginLoc(), diag::err_safecxx_match_no_payload) << Alt;
        return true;
      }
      P.push_back({Alt});
      bool Invalid = check(Sub, P, payloadType(T, Alt), Bindings);
      P.pop_back();
      return Invalid;
    }

    case SafeCxxPattern::Aggregate: {
      ArrayRef<SafeCxxPattern *> Elements = Pat->getElements();
      size_t N = Elements.size();
      std::optional<size_t> RestAt;
      for (size_t I = 0; I != N; ++I) {
        if (!Elements[I]->isRestElement())
          continue;
        if (RestAt) {
          S.Diag(Elements[I]->getEndLoc(), diag::err_safecxx_match_rest_twice);
          return true;
        }
        RestAt = I;
      }
      bool Invalid = false;
      if (T->isDependentType()) {
        for (SafeCxxPattern *Element : Elements)
          Invalid |= check(Element, P, T, Bindings, /*IsElement=*/true);
        return Invalid;
      }
      SourceLocation Loc = Pat->getBeginLoc();
      if (T->isRecordType() &&
          S.RequireCompleteType(Loc, T, diag::err_incomplete_type))
        return true;
      SmallVector<SafeCxxAggregatePart, 4> Parts;
      QualType ElemTy;
      uint64_t Size = 0;
      bool IsSlice = T->isSafeCxxSliceType();
      bool IsArray = !IsSlice && Ctx.getSafeCxxArrayElements(T, ElemTy, Size);
      if (IsSlice) {
        ElemTy = Ctx.getSafeCxxSliceElementType(T);
        if (S.RequireCompleteType(Loc, ElemTy, diag::err_incomplete_type))
          return true;
      }
      switch (IsSlice || IsArray ? SafeCxxAggregateKind::Aggregate
                                 : getSafeCxxAggregateParts(Ctx, T, Parts)) {
      case SafeCxxAggregateKind::Aggregate:
        if (!IsSlice && !IsArray)
          Size = Parts.size();
        break;
      case SafeCxxAggregateKind::NotAggregate:
        S.Diag(Loc, diag::err_safecxx_match_not_aggregate)
            << T << Pat->getSourceRange();
        return true;
      case SafeCxxAggregateKind::HasBase:
      case SafeCxxAggregateKind::HasAnonymousMember:
        S.Diag(Loc, diag::err_safecxx_match_aggregate_member)
            << T
            << (getSafeCxxAggregateParts(Ctx, T, Parts) ==
                SafeCxxAggregateKind::HasAnonymousMember)
            << Pat->getSourceRange();
        return true;
      }
      // The number of elements the pattern names.
      uint64_t Named = N - RestAt.has_value();
      if (!IsSlice && (RestAt ? Size < Named : Size != Named)) {
        S.Diag(Loc, RestAt ? diag::err_safecxx_match_rest_count
                           : diag::err_safecxx_match_aggregate_count)
            << unsigned(Named) << T << unsigned(Size) << Pat->getSourceRange();
        return true;
      }
      SmallVector<Step, 4> Steps;
      for (size_t I = 0; I != N; ++I) {
        SafeCxxPattern *Element = Elements[I];
        Step St;
        QualType Ty = ElemTy;
        if (I == RestAt) {
          St.IsRest = true;
          St.Index = I;
          St.Last = N - 1 - I;
          if (Element->isBinding()) {
            SafeCxxPattern::BindingMode Mode = Element->getBindingMode();
            bool IsRel = Mode == SafeCxxPattern::BindRelocate;
            if (!IsSlice && !IsArray) {
              S.Diag(Element->getEndLoc(),
                     diag::err_safecxx_match_rest_binding)
                  << T << Element->getSourceRange();
              Invalid = true;
            } else if (Mode == SafeCxxPattern::BindCopy || IsRel) {
              S.Diag(Element->getBeginLoc(), diag::err_safecxx_match_rest_mode)
                  << IsRel << Element->getSourceRange();
              Invalid = true;
            }
          }
          // The type is not used for an invalid binding; it is only declared.
          Ty = Invalid ? Ctx.DependentTy
                       : (IsSlice || IsArray ? sliceOf(ElemTy) : T);
        } else {
          // An element after the rest pattern counts from the end.
          bool AfterRest = RestAt && I > *RestAt;
          St.Index = I;
          if (AfterRest && IsSlice) {
            St.FromEnd = true;
            St.Index = N - I;
          } else if (AfterRest) {
            St.Index = Size - (N - I);
          }
          St.MinLength = Named;
          if (!IsSlice && !IsArray) {
            const SafeCxxAggregatePart &Part = Parts[St.Index];
            St.Field = Part.Field;
            Ty = Part.Type;
          }
        }
        P.push_back(St);
        Invalid |= check(Element, P, Ty, Bindings, /*IsElement=*/true);
        P.pop_back();
        Steps.push_back(St);
      }
      if (!Invalid)
        ElementSteps[Pat] = std::move(Steps);
      return Invalid;
    }

    case SafeCxxPattern::Value: {
      if (T->isDependentType())
        return false;
      Expr *Value = Pat->getValue();
      QualType ValueTy = T.getUnqualifiedType();
      if (!ValueTy->isIntegralOrEnumerationType()) {
        S.Diag(Value->getBeginLoc(), diag::err_safecxx_match_value_type)
            << T << Value->getSourceRange();
        return true;
      }
      llvm::APSInt Unused;
      ExprResult Converted = S.CheckConvertedConstantExpression(
          Value, ValueTy, Unused, CCEKind::MatchPattern);
      if (Converted.isInvalid())
        return true;
      Pat->setValue(Converted.get());
      return false;
    }

    case SafeCxxPattern::Range: {
      if (T->isDependentType())
        return false;
      QualType ValueTy = T.getUnqualifiedType();
      if (!ValueTy->isIntegerType() || ValueTy->isBooleanType() ||
          ValueTy->isEnumeralType()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_range_type)
            << T << Pat->getSourceRange();
        return true;
      }
      Expr *Bounds[2] = {Pat->getLower(), Pat->getUpper()};
      for (Expr *&Bound : Bounds) {
        if (!Bound)
          continue;
        llvm::APSInt Unused;
        ExprResult Converted = S.CheckConvertedConstantExpression(
            Bound, ValueTy, Unused, CCEKind::MatchPattern);
        if (Converted.isInvalid())
          return true;
        Bound = Converted.get();
      }
      if (Bounds[0])
        Pat->setLower(Bounds[0]);
      if (Bounds[1])
        Pat->setUpper(Bounds[1]);
      // Without a lower bound the range starts at the type's minimum.
      if ((!Bounds[0] || !Bounds[0]->isValueDependent()) && Bounds[1] &&
          !Bounds[1]->isValueDependent()) {
        llvm::APSInt Lo =
            Bounds[0] ? Bounds[0]->EvaluateKnownConstInt(Ctx)
                      : llvm::APSInt::getMinValue(
                            Ctx.getIntWidth(ValueTy),
                            ValueTy->isUnsignedIntegerType());
        llvm::APSInt Hi = Bounds[1]->EvaluateKnownConstInt(Ctx);
        if (Pat->isInclusive() ? Lo > Hi : Lo >= Hi) {
          S.Diag(Pat->getDotDotLoc(), diag::err_safecxx_match_range_empty)
              << toString(Lo, 10) << Pat->isInclusive() << toString(Hi, 10)
              << Pat->getSourceRange();
          return true;
        }
      }
      return false;
    }

    case SafeCxxPattern::Type: {
      QualType PayloadTy = Pat->getTypeSourceInfo()->getType();
      SafeCxxPattern *Sub = Pat->getSubPattern();
      // The alternatives are known once neither type is dependent; until
      // then the sub-pattern as written declares the bindings.
      if (T->isDependentType() || PayloadTy->isDependentType())
        return Sub && check(Sub, P, Ctx.DependentTy, Bindings);
      QualType ChoiceTy = T.getUnqualifiedType();
      auto *Choice = ChoiceTy->getAsCXXRecordDecl();
      if (!Choice || !Choice->isChoice()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_type_not_choice)
            << PayloadTy << T << Pat->getSourceRange();
        return true;
      }
      if (S.RequireCompleteType(Pat->getBeginLoc(), ChoiceTy,
                                diag::err_incomplete_type))
        return true;
      SmallVector<SafeCxxPattern *, 4> Branches;
      for (Decl *D : Choice->getDefinition()->decls()) {
        auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        if (!Alt || Alt->isInvalidDecl() || !Alt->hasPayload() ||
            !Ctx.hasSameUnqualifiedType(Alt->getPayloadType(), PayloadTy))
          continue;
        Branches.push_back(SafeCxxPattern::CreateAlternative(
            Ctx, Pat->getBeginLoc(), Alt->getIdentifier(), Pat->getBeginLoc(),
            Pat->getLParenLoc(),
            Sub ? cloneSafeCxxPatternAsWritten(Ctx, Sub) : nullptr,
            Pat->getRParenLoc()));
      }
      if (Branches.empty()) {
        S.Diag(Pat->getBeginLoc(), diag::err_safecxx_match_type_no_alternative)
            << ChoiceTy << PayloadTy << Pat->getSourceRange();
        return true;
      }
      SafeCxxPattern *Resolved = SafeCxxPattern::CreateOr(Ctx, Branches);
      Pat->setResolvedPattern(Resolved);
      return check(Resolved, P, T, Bindings);
    }

    case SafeCxxPattern::Or: {
      ArrayRef<SafeCxxPattern *> Branches = Pat->getBranches();
      SmallVector<SmallVector<BindingDecl *, 4>, 4> BranchBindings(
          Branches.size());
      bool Invalid = false;
      ++OrDepth;
      for (unsigned I = 0; I != Branches.size(); ++I)
        Invalid |= check(Branches[I], P, T, BranchBindings[I]);
      --OrDepth;
      if (Invalid)
        return true;

      // Every branch binds the same names, to the same types, the same way.
      auto Find = [](ArrayRef<BindingDecl *> Bs, const IdentifierInfo *Name) {
        auto It = llvm::find_if(Bs, [&](BindingDecl *BD) {
          return BD->getIdentifier() == Name;
        });
        return It == Bs.end() ? nullptr : *It;
      };
      ArrayRef<BindingDecl *> First = BranchBindings[0];
      for (unsigned I = 1; I != Branches.size(); ++I) {
        for (BindingDecl *BD : First) {
          BindingDecl *Other = Find(BranchBindings[I], BD->getIdentifier());
          if (!Other) {
            S.Diag(Branches[I]->getBeginLoc(),
                   diag::err_safecxx_match_or_bindings)
                << BD->getDeclName();
            return true;
          }
          if (!BD->getType()->isDependentType() &&
              !Other->getType()->isDependentType() &&
              !Ctx.hasSameType(BD->getType(), Other->getType())) {
            S.Diag(Other->getLocation(),
                   diag::err_safecxx_match_or_binding_type)
                << Other->getDeclName() << Other->getType() << BD->getType();
            return true;
          }
          if (Modes[BD].Mode != Modes[Other].Mode) {
            S.Diag(Modes[Other].Loc, diag::err_safecxx_match_or_binding_mode)
                << Other->getDeclName();
            S.Diag(Modes[BD].Loc, diag::note_previous_definition);
            return true;
          }
        }
        for (BindingDecl *BD : BranchBindings[I])
          if (!Find(First, BD->getIdentifier())) {
            S.Diag(BD->getLocation(), diag::err_safecxx_match_or_bindings)
                << BD->getDeclName();
            return true;
          }
      }

      // The first branch's bindings are the ones in scope; each is bound to
      // the binding of the branch that matches.
      for (BindingDecl *BD : First) {
        Bindings.push_back(BD);
        if (T->isDependentType())
          continue;
        BindingSource Source;
        Source.Subject = P;
        Source.Or = Pat;
        for (ArrayRef<BindingDecl *> Bs : BranchBindings)
          Source.Branches.push_back(Sources[Find(Bs, BD->getIdentifier())]);
        Sources[BD] = std::move(Source);
        if (!OrDepth)
          Invalid |= bind(BD, buildBinding(Sources[BD], BD->getLocation()));
      }
      return Invalid;
    }
    }
    llvm_unreachable("unknown pattern kind");
  }
};

} // namespace

bool Sema::ActOnSafeCxxMatchArmPattern(Scope *Sc, Stmt *Operand,
                                       SafeCxxPattern *Pattern, Expr *&Cond) {
  Cond = nullptr;
  // A pattern's values and holding variables are full-expressions of their
  // own, which reset what is known about the one the match is in: that it
  // has temporaries to destroy, those of the operand for one.
  llvm::scope_exit KeepCleanups(
      [this, Before = Cleanup] { Cleanup.mergeFrom(Before); });
  auto *Var = cast<DecompositionDecl>(cast<DeclStmt>(Operand)->getSingleDecl());
  SafeCxxPatternChecker Checker(*this, Var);
  SafeCxxPatternChecker::Path Path;
  SmallVector<BindingDecl *, 4> Bindings;
  bool Invalid = Checker.check(Pattern, Path, Checker.operandType(), Bindings);

  // The bindings are declared even when the pattern is invalid, so the arm's
  // guard and expression don't report them as undeclared.
  llvm::SmallPtrSet<const IdentifierInfo *, 4> Names;
  for (BindingDecl *BD : Bindings) {
    if (!Names.insert(BD->getIdentifier()).second) {
      Diag(BD->getLocation(), diag::err_safecxx_match_binding_redeclared)
          << BD->getDeclName();
      Invalid = true;
      continue;
    }
    if (Invalid && !BD->getBinding())
      BD->setInvalidDecl();
    if (Sc)
      PushOnScopeChains(BD, Sc, /*AddToContext=*/false);
  }
  if (Invalid)
    return true;
  if (!Var->getType()->isDependentType())
    Cond = Checker.buildTest(Pattern, Path);
  return false;
}

namespace {

/// Checks that the arms of a match cover every value of its operand, and
/// finds arms no value reaches. This is the usefulness algorithm of
/// Maranget, "Warnings for pattern matching" (JFP 2007): a pattern vector is
/// useful with respect to a matrix of earlier rows if some value matches it
/// and no row; the match is exhaustive if '_' is not useful after all its
/// unguarded arms. When it is useful the algorithm also builds a witness, a
/// value pattern no row matches, which the diagnostic shows.
///
/// A choice's alternatives, `true` and `false`, and the enumerators of a
/// scoped enumeration (as in Circle) form complete sets of constructors;
/// other integers and unscoped enumerations can only be covered by '_' or
/// a binding. A tuple, array or aggregate class has a single constructor
/// whose fields are its parts. A slice has one constructor for each length;
/// lengths that no pattern tells apart are one constructor (see Lengths).
///
/// A range of integers matches the constructors (values) inside it. It is
/// not split into the values it covers, so ranges alone never cover a type:
/// a match on an integer whose arms are ranges needs '_' or a binding, and
/// an arm whose range earlier ranges cover is not reported as unreachable.
class SafeCxxExhaustivenessChecker {
public:
  /// A pattern reduced to what matters here: anything, a constructor (an
  /// alternative, by index, or a value) with its fields, a range of values
  /// [Value, Hi], a sequence of elements, or a choice.
  struct Pat {
    enum Kind { Wild, Ctor, Or, Range, Seq } K = Wild;
    llvm::APSInt Value, Hi;
    SmallVector<const Pat *, 2> Subs;
    /// Where the rest pattern of a sequence is among Subs, which leave it out.
    std::optional<size_t> RestAt;
  };
  using Row = SmallVector<const Pat *, 4>;

  /// A pattern no row matches, built by the algorithm.
  struct Witness {
    bool IsWild = true;
    llvm::APSInt Value;
    std::vector<Witness> Fields;
    /// Where Fields, those of a sequence, leave out any number of elements.
    std::optional<size_t> RestAt;
  };

  explicit SafeCxxExhaustivenessChecker(ASTContext &Ctx) : Ctx(Ctx) {}

  const Pat *lower(const SafeCxxPattern *P) {
    switch (P->getPatternKind()) {
    case SafeCxxPattern::Wildcard:
    case SafeCxxPattern::Rest:
      return &WildPat;
    case SafeCxxPattern::Binding:
      if (const SafeCxxPattern *Sub = P->getSubPattern())
        return lower(Sub);
      return &WildPat;
    case SafeCxxPattern::Alternative: {
      Pat &New = make(Pat::Ctor);
      const ChoiceAlternativeDecl *Alt = P->getAlternative();
      New.Value = llvm::APSInt::getUnsigned(Alt->getIndex());
      if (Alt->hasPayload()) {
        const SafeCxxPattern *Sub = P->getSubPattern();
        New.Subs.push_back(Sub ? lower(Sub) : &WildPat);
      }
      return &New;
    }
    case SafeCxxPattern::Value: {
      Pat &New = make(Pat::Ctor);
      New.Value = P->getValue()->EvaluateKnownConstInt(Ctx);
      return &New;
    }
    case SafeCxxPattern::Or: {
      Pat &New = make(Pat::Or);
      for (const SafeCxxPattern *Branch : P->getBranches())
        New.Subs.push_back(lower(Branch));
      return &New;
    }
    case SafeCxxPattern::Aggregate: {
      Pat &New = make(Pat::Seq);
      for (const SafeCxxPattern *Element : P->getElements()) {
        if (Element->isRestElement())
          New.RestAt = New.Subs.size();
        else
          New.Subs.push_back(lower(Element));
      }
      return &New;
    }
    case SafeCxxPattern::Range: {
      // The closed interval [Lo, Hi] of the bounds' (converted) type.
      const Expr *Lower = P->getLower(), *Upper = P->getUpper();
      QualType Ty = (Lower ? Lower : Upper)->getType();
      unsigned Width = Ctx.getIntWidth(Ty);
      bool IsUnsigned = Ty->isUnsignedIntegerOrEnumerationType();
      llvm::APSInt Lo = Lower ? Lower->EvaluateKnownConstInt(Ctx)
                              : llvm::APSInt::getMinValue(Width, IsUnsigned);
      llvm::APSInt Hi = Upper ? Upper->EvaluateKnownConstInt(Ctx)
                              : llvm::APSInt::getMaxValue(Width, IsUnsigned);
      if (Upper && !P->isInclusive())
        --Hi;
      if (Lo == Hi) {
        Pat &New = make(Pat::Ctor);
        New.Value = Lo;
        return &New;
      }
      Pat &New = make(Pat::Range);
      New.Value = Lo;
      New.Hi = Hi;
      return &New;
    }
    case SafeCxxPattern::Type:
      if (const SafeCxxPattern *Resolved = P->getResolvedPattern())
        return lower(Resolved);
      return &WildPat;
    }
    llvm_unreachable("unknown pattern kind");
  }

  const Pat *wild() const { return &WildPat; }

  /// Whether \p Q is useful with respect to \p Rows, whose columns have the
  /// types \p Types; if so, the witness for each column.
  std::optional<SmallVector<Witness, 4>> useful(ArrayRef<Row> Rows,
                                                const Row &Q,
                                                ArrayRef<QualType> Types) {
    if (Q.empty()) {
      if (!Rows.empty())
        return std::nullopt;
      return SmallVector<Witness, 4>();
    }

    SmallVector<Row, 8> Expanded;
    for (const Row &R : Rows)
      expandOr(R, Expanded);

    const Pat *Head = Q.front();
    QualType Ty = Types.front();
    if (Head->K == Pat::Or) {
      for (const Pat *Branch : Head->Subs) {
        Row Q2(Q);
        Q2.front() = Branch;
        if (auto W = useful(Expanded, Q2, Types))
          return W;
      }
      return std::nullopt;
    }
    if (Head->K == Pat::Ctor)
      return usefulCtor(Expanded, Q, Types, Head->Value);

    // A sequence, or '_' where earlier rows have one: each length it matches.
    if (std::optional<Sequence> S = sequenceOf(Ty);
        S && (Head->K == Pat::Seq || llvm::any_of(Expanded, [](const Row &R) {
                return R.front()->K == Pat::Seq;
              }))) {
      Lengths L = lengthsOf(*S, Expanded, Head);
      for (uint64_t N = L.Min; N <= L.Max; ++N)
        if (matchesLength(Head, N))
          if (auto W = usefulLength(Expanded, Q, Types, *S, L, N))
            return W;
      return std::nullopt;
    }

    // '_', or a range: with a complete set of constructors, each (in the
    // range) must be checked; otherwise the rows that match anything here
    // decide.
    bool HeadIsRange = Head->K == Pat::Range;
    SmallVector<llvm::APSInt, 8> Seen;
    SmallVector<const Pat *, 4> Ranges;
    for (const Row &R : Expanded) {
      if (R.front()->K == Pat::Range)
        Ranges.push_back(R.front());
      if (R.front()->K == Pat::Ctor &&
          llvm::none_of(Seen, [&](const llvm::APSInt &V) {
            return llvm::APSInt::isSameValue(V, R.front()->Value);
          }))
        Seen.push_back(R.front()->Value);
    }
    std::optional<SmallVector<llvm::APSInt, 8>> All = allCtors(Ty);
    // An integer type whose every value is listed is complete too.
    bool IsInteger = Ty->isIntegerType() && !Ty->isEnumeralType();
    if (!All && IsInteger && Ctx.getIntWidth(Ty) < 32 &&
        Seen.size() == uint64_t(1) << Ctx.getIntWidth(Ty))
      All = Seen;
    auto IsSeen = [&](const llvm::APSInt &V) {
      return llvm::any_of(Seen, [&](const llvm::APSInt &S) {
        return llvm::APSInt::isSameValue(S, V);
      });
    };
    if (All && llvm::all_of(*All, IsSeen)) {
      for (const llvm::APSInt &C : *All)
        if (!HeadIsRange || inRange(Head, C))
          if (auto W = usefulCtor(Expanded, Q, Types, C))
            return W;
      return std::nullopt;
    }

    // Rows of a range are left out: they may not match the values here.
    SmallVector<Row, 8> Default;
    for (const Row &R : Expanded)
      if (R.front()->K == Pat::Wild)
        Default.push_back(Row(R.begin() + 1, R.end()));
    auto W = useful(Default, Row(Q.begin() + 1, Q.end()), Types.drop_front());
    if (!W)
      return std::nullopt;
    Witness First;
    if (!HeadIsRange && IsInteger && !All && !Ranges.empty()) {
      // Some value no row matches, counting up from 0 and skipping the
      // ranges, or '_' if there is none up to the type's maximum.
      llvm::APSInt V(Ctx.getIntWidth(Ty), Ty->isUnsignedIntegerType());
      llvm::APSInt Max = llvm::APSInt::getMaxValue(V.getBitWidth(),
                                                   V.isUnsigned());
      for (size_t I = 0, E = Seen.size() + Ranges.size(); I <= E; ++I) {
        const Pat *Covering = nullptr;
        for (const Pat *R : Ranges)
          if (inRange(R, V))
            Covering = R;
        if (!Covering && !IsSeen(V)) {
          First.IsWild = false;
          First.Value = V;
          break;
        }
        llvm::APSInt Last = Covering ? Covering->Hi : V;
        if (Last == Max)
          break;
        V = Last + 1;
      }
    } else if (!HeadIsRange && !Seen.empty()) {
      if (All) {
        for (const llvm::APSInt &C : *All)
          if (!IsSeen(C)) {
            First.IsWild = false;
            First.Value = C;
            First.Fields.resize(arity(Ty, C));
            break;
          }
      } else if (IsInteger) {
        // Some value not matched by any row, counting up from 0. Stops on
        // wrapping round, when every value of the type is listed; the
        // witness is then '_'. An unscoped enumeration's witness is always
        // '_', as a number may be outside its range of values.
        llvm::APSInt V(Ctx.getIntWidth(Ty), Ty->isUnsignedIntegerType());
        for (size_t I = 0; I <= Seen.size(); ++I, ++V) {
          if (I && V.isZero())
            break;
          if (!IsSeen(V)) {
            First.IsWild = false;
            First.Value = V;
            break;
          }
        }
      }
    }
    W->insert(W->begin(), std::move(First));
    return W;
  }

  /// Spells \p W, a witness for a value of type \p Ty, as a pattern.
  std::string spell(const Witness &W, QualType Ty) {
    if (W.IsWild)
      return "_";
    Ty = Ty.getNonReferenceType().getUnqualifiedType();
    if (const ChoiceAlternativeDecl *Alt = alternative(Ty, W.Value)) {
      std::string S = "." + Alt->getName().str();
      if (Alt->hasPayload())
        S += "(" + spell(W.Fields.front(), fieldTypes(Ty, W.Value)[0]) + ")";
      return S;
    }
    if (std::optional<Sequence> Seq = sequenceOf(Ty)) {
      SmallVector<std::string, 4> Elements;
      for (size_t I = 0; I != W.Fields.size(); ++I)
        Elements.push_back(spell(W.Fields[I], Seq->elementType(I)));
      if (W.RestAt)
        Elements.insert(Elements.begin() + *W.RestAt, "..");
      return "[" + llvm::join(Elements, ", ") + "]";
    }
    if (Ty->isBooleanType())
      return W.Value.getBoolValue() ? "true" : "false";
    if (const auto *ED = Ty->getAsEnumDecl())
      for (const EnumConstantDecl *ECD : ED->enumerators())
        if (llvm::APSInt::isSameValue(ECD->getInitVal(), W.Value))
          return "(" + ECD->getQualifiedNameAsString() + ")";
    return toString(W.Value, 10);
  }

private:
  ASTContext &Ctx;
  std::deque<Pat> Arena;
  Pat WildPat;

  Pat &make(Pat::Kind K) {
    Arena.emplace_back();
    Arena.back().K = K;
    return Arena.back();
  }

  /// Whether the range \p R includes the value \p V.
  static bool inRange(const Pat *R, const llvm::APSInt &V) {
    return llvm::APSInt::compareValues(R->Value, V) <= 0 &&
           llvm::APSInt::compareValues(V, R->Hi) <= 0;
  }

  /// Replaces a row whose first pattern is an or-pattern by one row per
  /// branch.
  void expandOr(const Row &R, SmallVectorImpl<Row> &Out) {
    if (R.empty() || R.front()->K != Pat::Or) {
      Out.push_back(R);
      return;
    }
    for (const Pat *Branch : R.front()->Subs) {
      Row R2(R);
      R2.front() = Branch;
      expandOr(R2, Out);
    }
  }

  static const CXXRecordDecl *choiceOf(QualType Ty) {
    const auto *RD = Ty->getAsCXXRecordDecl();
    return RD && RD->isChoice() ? RD->getDefinition() : nullptr;
  }

  const ChoiceAlternativeDecl *alternative(QualType Ty,
                                           const llvm::APSInt &Index) {
    if (const CXXRecordDecl *Choice = choiceOf(Ty))
      for (const Decl *D : Choice->decls())
        if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
            Alt && llvm::APSInt::isSameValue(
                       llvm::APSInt::getUnsigned(Alt->getIndex()), Index))
          return Alt;
    return nullptr;
  }

  /// A type matched by aggregate patterns: a slice of elements of type Elem,
  /// an array of Size of them, or a tuple or class with the parts Parts.
  struct Sequence {
    enum Kind { Slice, Array, Record } K = Slice;
    uint64_t Size = 0;
    QualType Elem;
    SmallVector<SafeCxxAggregatePart, 4> Parts;

    QualType elementType(size_t I) const {
      return (K == Record ? Parts[I].Type : Elem).getUnqualifiedType();
    }
  };

  std::optional<Sequence> sequenceOf(QualType Ty) {
    Sequence S;
    if (Ty->isSafeCxxSliceType()) {
      S.Elem = Ctx.getSafeCxxSliceElementType(Ty);
      return S;
    }
    if (Ctx.getSafeCxxArrayElements(Ty, S.Elem, S.Size)) {
      S.K = Sequence::Array;
      return S;
    }
    if ((Ty->isRecordType() && !Ty->getAsCXXRecordDecl()->hasDefinition()) ||
        getSafeCxxAggregateParts(Ctx, Ty, S.Parts) !=
            SafeCxxAggregateKind::Aggregate)
      return std::nullopt;
    S.K = Sequence::Record;
    S.Size = S.Parts.size();
    return S;
  }

  /// The lengths of a sequence to tell apart: Min to Max. If Open is set, Max
  /// stands for itself and every greater length the sequence can have, of
  /// which no pattern looks at the elements between the first Prefix and the
  /// last Max - Prefix.
  struct Lengths {
    uint64_t Min, Max;
    bool Open = false;
    uint64_t Prefix = 0;
  };

  Lengths lengthsOf(const Sequence &S, ArrayRef<Row> Rows, const Pat *Head) {
    if (S.K == Sequence::Record)
      return {S.Size, S.Size};
    // Longer than any pattern without a rest pattern, and long enough for the
    // start and end of those with one not to overlap.
    uint64_t Prefix = 0, Suffix = 0, Fixed = 0;
    auto Add = [&](const Pat *P) {
      if (P->K != Pat::Seq)
        return;
      if (P->RestAt) {
        Prefix = std::max<uint64_t>(Prefix, *P->RestAt);
        Suffix = std::max<uint64_t>(Suffix, P->Subs.size() - *P->RestAt);
      } else {
        Fixed = std::max<uint64_t>(Fixed, P->Subs.size() + 1);
      }
    };
    Add(Head);
    for (const Row &R : Rows)
      Add(R.front());
    uint64_t Max = std::max(Prefix + Suffix, Fixed);
    Prefix = Max - Suffix;
    if (S.K == Sequence::Slice)
      return {0, Max, /*Open=*/true, Prefix};
    if (Max >= S.Size)
      return {S.Size, S.Size};
    return {Max, Max, /*Open=*/true, Prefix};
  }

  /// Whether \p P, a sequence pattern or '_', matches some sequence of length
  /// \p N.
  static bool matchesLength(const Pat *P, uint64_t N) {
    return P->K != Pat::Seq ||
           (P->RestAt ? P->Subs.size() <= N : P->Subs.size() == N);
  }

  unsigned arity(QualType Ty, const llvm::APSInt &C) {
    return fieldTypes(Ty, C).size();
  }

  /// The types of the fields of constructor \p C of \p Ty.
  SmallVector<QualType, 4> fieldTypes(QualType Ty, const llvm::APSInt &C) {
    SmallVector<QualType, 4> Types;
    if (choiceOf(Ty)) {
      const ChoiceAlternativeDecl *Alt = alternative(Ty, C);
      if (Alt && Alt->hasPayload())
        Types.push_back(Alt->getPayloadType()
                            .getNonReferenceType()
                            .getUnqualifiedType());
      return Types;
    }
    return Types;
  }

  /// The constructors of \p Ty if they form a complete set.
  std::optional<SmallVector<llvm::APSInt, 8>> allCtors(QualType Ty) {
    SmallVector<llvm::APSInt, 8> All;
    if (const CXXRecordDecl *Choice = choiceOf(Ty)) {
      for (const Decl *D : Choice->decls())
        if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
          All.push_back(llvm::APSInt::getUnsigned(Alt->getIndex()));
      return All;
    }
    if (Ty->isBooleanType()) {
      All.push_back(llvm::APSInt(llvm::APInt(1, 0), /*isUnsigned=*/true));
      All.push_back(llvm::APSInt(llvm::APInt(1, 1), /*isUnsigned=*/true));
      return All;
    }
    if (const auto *ED = Ty->getAsEnumDecl();
        ED && ED->isScoped() && ED->getDefinition()) {
      for (const EnumConstantDecl *ECD : ED->getDefinition()->enumerators())
        All.push_back(ECD->getInitVal());
      return All;
    }
    return std::nullopt;
  }

  /// Usefulness of \p Q, whose first pattern is the constructor \p C (or
  /// '_' standing for it), among the rows that can match \p C.
  std::optional<SmallVector<Witness, 4>> usefulCtor(ArrayRef<Row> Rows,
                                                    const Row &Q,
                                                    ArrayRef<QualType> Types,
                                                    const llvm::APSInt &C) {
    QualType Ty = Types.front();
    unsigned N = arity(Ty, C);
    auto Specialize = [&](const Row &R, Row &Out) {
      const Pat *Head = R.front();
      if (Head->K == Pat::Ctor) {
        if (!llvm::APSInt::isSameValue(Head->Value, C))
          return false;
        Out.append(Head->Subs.begin(), Head->Subs.end());
      } else if (Head->K == Pat::Range) {
        if (!inRange(Head, C))
          return false;
        Out.append(N, &WildPat);
      } else {
        Out.append(N, &WildPat);
      }
      Out.append(R.begin() + 1, R.end());
      return true;
    };
    Witness Head;
    Head.IsWild = false;
    Head.Value = C;
    return usefulFields(Rows, Q, Types, fieldTypes(Ty, C), Specialize,
                        std::move(Head));
  }

  /// As usefulCtor, for the sequences of the type \p S that have the length
  /// \p N of \p L.
  std::optional<SmallVector<Witness, 4>>
  usefulLength(ArrayRef<Row> Rows, const Row &Q, ArrayRef<QualType> Types,
               const Sequence &S, const Lengths &L, uint64_t N) {
    auto Specialize = [&](const Row &R, Row &Out) {
      const Pat *Head = R.front();
      if (!matchesLength(Head, N))
        return false;
      if (Head->K == Pat::Seq) {
        size_t First = Head->RestAt.value_or(Head->Subs.size());
        Out.append(Head->Subs.begin(), Head->Subs.begin() + First);
        Out.append(N - Head->Subs.size(), &WildPat);
        Out.append(Head->Subs.begin() + First, Head->Subs.end());
      } else {
        Out.append(N, &WildPat);
      }
      Out.append(R.begin() + 1, R.end());
      return true;
    };
    SmallVector<QualType, 4> Fields;
    for (uint64_t I = 0; I != N; ++I)
      Fields.push_back(S.elementType(I));
    Witness Head;
    Head.IsWild = false;
    if (L.Open && N == L.Max)
      Head.RestAt = L.Prefix;
    return usefulFields(Rows, Q, Types, std::move(Fields), Specialize,
                        std::move(Head));
  }

  /// Usefulness of \p Q among \p Rows with the first pattern of each replaced
  /// by the patterns of its fields, of types \p Fields, by \p Specialize, which
  /// returns false for a row to leave out. \p Head is the witness for the first
  /// pattern, without its fields.
  std::optional<SmallVector<Witness, 4>>
  usefulFields(ArrayRef<Row> Rows, const Row &Q, ArrayRef<QualType> Types,
               SmallVector<QualType, 4> Fields,
               llvm::function_ref<bool(const Row &, Row &)> Specialize,
               Witness Head) {
    size_t N = Fields.size();
    SmallVector<Row, 8> Specialized;
    for (const Row &R : Rows) {
      Row Out;
      if (Specialize(R, Out))
        Specialized.push_back(std::move(Out));
    }
    Row Q2;
    Specialize(Q, Q2);
    Fields.append(Types.begin() + 1, Types.end());

    auto W = useful(Specialized, Q2, Fields);
    if (!W)
      return std::nullopt;
    Head.Fields.assign(std::make_move_iterator(W->begin()),
                       std::make_move_iterator(W->begin() + N));
    // An empty erase would move each witness onto itself.
    if (N)
      W->erase(W->begin(), W->begin() + N);
    W->insert(W->begin(), std::move(Head));
    return W;
  }
};

} // namespace

/// Whether \p P contains a value or range pattern whose value is not known
/// yet, or a type pattern not resolved yet.
static bool hasDependentSafeCxxPatternValue(const SafeCxxPattern *P) {
  if (P->hasExprChildren())
    return llvm::any_of(P->children(), [](const Stmt *Child) {
      return cast<Expr>(Child)->isValueDependent();
    });
  if (P->isType()) {
    const SafeCxxPattern *Resolved = P->getResolvedPattern();
    return !Resolved || hasDependentSafeCxxPatternValue(Resolved);
  }
  return llvm::any_of(P->children(), [](const Stmt *Child) {
    return hasDependentSafeCxxPatternValue(cast<SafeCxxPattern>(Child));
  });
}

/// Diagnoses a match that doesn't cover every value of its operand, and
/// warns about arms that no value reaches. Returns true on error.
static bool checkSafeCxxMatchExhaustive(Sema &S, SourceLocation MatchLoc,
                                        DecompositionDecl *Var,
                                        ArrayRef<SafeCxxMatchExpr::Arm> Arms) {
  using Checker = SafeCxxExhaustivenessChecker;
  Checker C(S.Context);
  QualType Ty = Var->getType().getNonReferenceType().getUnqualifiedType();
  SmallVector<Checker::Row, 8> Covering, All;
  for (const SafeCxxMatchExpr::Arm &A : Arms) {
    Checker::Row R = {C.lower(A.Pattern)};
    // Another instantiation of a template may reach the arm.
    if (!S.inTemplateInstantiation() && !C.useful(Covering, R, Ty))
      S.Diag(A.Pattern->getBeginLoc(),
             diag::warn_safecxx_match_unreachable_arm)
          << A.Pattern->getSourceRange();
    All.push_back(R);
    if (!A.Guard)
      Covering.push_back(R);
  }

  Checker::Row AnyValue = {C.wild()};
  auto W = C.useful(Covering, AnyValue, Ty);
  if (!W)
    return false;
  S.Diag(MatchLoc, diag::err_safecxx_match_not_exhaustive)
      << C.spell(W->front(), Ty);
  // Say so if the guarded arms would have covered it.
  if (!C.useful(All, AnyValue, Ty))
    for (const SafeCxxMatchExpr::Arm &A : Arms)
      if (A.Guard) {
        S.Diag(A.Guard->getBeginLoc(), diag::note_safecxx_match_guarded_arms)
            << A.Guard->getSourceRange();
        break;
      }
  return true;
}

ExprResult Sema::ActOnSafeCxxMatchGuard(Expr *Guard) {
  return CheckBooleanCondition(Guard->getBeginLoc(), Guard);
}

ExprResult Sema::BuildSafeCxxMatchExpr(
    SourceLocation MatchLoc, SourceLocation LParenLoc, Stmt *Operand,
    SourceLocation RParenLoc, SourceLocation ArrowLoc,
    TypeSourceInfo *ResultType, SourceLocation LBraceLoc,
    MutableArrayRef<SafeCxxMatchExpr::Arm> Arms, bool Concise,
    SourceLocation RBraceLoc) {
  // The temporaries of a guard and of an arm's expression end with it, as in
  // Rust: whether they exist depends on the arm that was chosen. An arm that
  // doesn't complete has none left to end.
  auto EndTemporaries = [&](Expr *&E) {
    if (E && Cleanup.exprNeedsCleanups() && !E->isTypeDependent() &&
        !isa<ExprWithCleanups>(E) && !SafeCxxMatchExpr::armDiverges(E))
      E = ExprWithCleanups::Create(Context, E,
                                   Cleanup.cleanupsHaveSideEffects(), {});
  };
  auto Create = [&](QualType Ty, ExprValueKind VK) {
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      EndTemporaries(A.Guard);
      EndTemporaries(A.Body);
    }
    return SafeCxxMatchExpr::Create(Context, Ty, VK, MatchLoc, LParenLoc,
                                    Operand, RParenLoc, ArrowLoc, ResultType,
                                    LBraceLoc, Arms, Concise, RBraceLoc);
  };
  if (Concise)
    return Create(Context.BoolTy, VK_PRValue);

  // The arms cover every value of the operand. A dependent operand or value
  // is checked when the template is instantiated.
  auto *Var = cast<DecompositionDecl>(cast<DeclStmt>(Operand)->getSingleDecl());
  if (!Var->getType()->isDependentType() &&
      llvm::none_of(Arms, [](const SafeCxxMatchExpr::Arm &A) {
        return hasDependentSafeCxxPatternValue(A.Pattern);
      }) &&
      checkSafeCxxMatchExhaustive(*this, MatchLoc, Var, Arms))
    return ExprError();

  // An arm that doesn't complete (a throw, a call to a [[noreturn]]
  // function such as std2::panic, a return, break or continue, or a block
  // that ends in one) has no value; it takes no part in the result type, as
  // in Circle.
  auto IsThrow = [](const Expr *Body) {
    return SafeCxxMatchExpr::armDiverges(Body);
  };

  if (ResultType) {
    QualType RT = ResultType->getType();
    ExprValueKind VK = VK_PRValue;
    if (const auto *Ref = RT->getAs<ReferenceType>())
      VK = isa<LValueReferenceType>(Ref) || Ref->getPointeeType()->isFunctionType()
               ? VK_LValue
               : VK_XValue;
    QualType Ty = RT.getNonReferenceType();
    if (RT->isDependentType() || RT->isVoidType())
      return Create(Ty, VK);
    // Each arm initializes the result as a cast to the result type would.
    InitializedEntity Entity =
        InitializedEntity::InitializeTemporary(Context, ResultType);
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      if (A.Body->isTypeDependent() || IsThrow(A.Body))
        continue;
      ExprResult Converted =
          PerformCopyInitialization(Entity, SourceLocation(), A.Body);
      if (Converted.isInvalid())
        return ExprError();
      A.Body = Converted.get();
    }
    if (VK == VK_PRValue && Ty->isSafeCxxUnsizedType() &&
        RequireCompleteType(MatchLoc, Ty, diag::err_incomplete_type))
      return ExprError();
    return Create(Ty, VK);
  }

  if (llvm::any_of(Arms, [](const SafeCxxMatchExpr::Arm &A) {
        return A.Body->isTypeDependent();
      }))
    return Create(Context.DependentTy, VK_PRValue);

  // Without a result type, the arms' expressions have the same type after
  // decay, which is the result type, or are all void.
  std::optional<QualType> Common;
  const Expr *CommonArm = nullptr;
  bool Invalid = false;
  for (SafeCxxMatchExpr::Arm &A : Arms) {
    if (IsThrow(A.Body))
      continue;
    QualType ArmTy = Context.VoidTy;
    if (!A.Body->getType()->isVoidType()) {
      ExprResult Decayed = DefaultFunctionArrayLvalueConversion(A.Body);
      if (Decayed.isInvalid())
        return ExprError();
      A.Body = Decayed.get();
      ArmTy = A.Body->getType().getUnqualifiedType();
    }
    if (!Common) {
      Common = ArmTy;
      CommonArm = A.Body;
      continue;
    }
    if (!Context.hasSameType(ArmTy, *Common)) {
      Diag(A.Body->getBeginLoc(), diag::err_safecxx_match_arm_type)
          << ArmTy << *Common << A.Body->getSourceRange();
      Diag(CommonArm->getBeginLoc(), diag::note_safecxx_match_arm_type)
          << *Common << CommonArm->getSourceRange();
      Invalid = true;
    }
  }
  if (Invalid)
    return ExprError();
  QualType Ty = Common ? *Common : Context.VoidTy;

  // A slice has no size, so it can't be a value.
  if (Ty->isSafeCxxUnsizedType() &&
      RequireCompleteType(CommonArm->getBeginLoc(), Ty,
                          diag::err_incomplete_type))
    return ExprError();

  // A class result is initialized from each arm, copying an lvalue.
  if (Ty->isRecordType()) {
    InitializedEntity Entity = InitializedEntity::InitializeTemporary(Ty);
    for (SafeCxxMatchExpr::Arm &A : Arms) {
      if (IsThrow(A.Body))
        continue;
      ExprResult Converted =
          PerformCopyInitialization(Entity, SourceLocation(), A.Body);
      if (Converted.isInvalid())
        return ExprError();
      A.Body = Converted.get();
    }
  }
  return Create(Ty, VK_PRValue);
}

/// Whether \p FD is one of the members BuildSafeCxxChoiceStorage adds.
static bool isSafeCxxChoiceStorageField(const FieldDecl *FD) {
  return FD->isImplicit() && FD->getIdentifier() &&
         FD->getName().starts_with("choice.");
}

void Sema::CheckSafeCxxChoiceMembers(CXXRecordDecl *Choice) {
  // An instantiation's members were checked in its template.
  if (Choice->getTemplateInstantiationPattern())
    return;
  for (Decl *D : Choice->decls()) {
    if (auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      D = FTD->getTemplatedDecl();
    int Kind = -1;
    if (auto *FD = dyn_cast<FieldDecl>(D)) {
      if (!isSafeCxxChoiceStorageField(FD))
        Kind = 0;
    } else if (auto *Ctor = dyn_cast<CXXConstructorDecl>(D)) {
      if (!Ctor->isImplicit())
        Kind = 1;
    } else if (auto *MD = dyn_cast<CXXMethodDecl>(D)) {
      if (MD->isVirtualAsWritten())
        Kind = 2;
    }
    if (Kind >= 0) {
      Diag(D->getLocation(), diag::err_safecxx_choice_member) << Kind;
      D->setInvalidDecl();
    }
  }
}

bool Sema::CheckSafeCxxRelocationConstructor(FunctionDecl *FD) {
  const auto *MD = dyn_cast<CXXMethodDecl>(FD);
  bool Valid = MD && !MD->isStatic() &&
               !MD->isExplicitObjectMemberFunction() &&
               FD->getNumParams() == 1 && !FD->isVariadic() &&
               FD->getReturnType()->isVoidType();
  if (Valid) {
    QualType Param = FD->getParamDecl(0)->getType();
    Valid = Param->isDependentType() ||
            (!Param->isReferenceType() && !Param.hasQualifiers() &&
             Context.hasSameType(Param,
                                 Context.getCanonicalTagType(MD->getParent())));
  }
  if (!Valid) {
    Diag(FD->getLocation(), diag::err_safecxx_operator_rel_decl);
    FD->setInvalidDecl();
    return true;
  }
  return false;
}

bool Sema::isSafeCxxLegacyClassForRelocation(const CXXRecordDecl *RD) const {
  // Closures, and the tuples and arrays the implementation declares, have
  // no definition of their own to be legacy; their members are looked at.
  if (RD->isImplicit() || RD->isLambda() || RD->getLocation().isInvalid())
    return false;
  if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
      Spec && Spec->getSpecializedTemplate()->isImplicit())
    return false;
  return !isSafeCxxSafetyOn(RD->getLocation()) && !RD->isTriviallyCopyable();
}

Sema::SafeCxxRelocation Sema::getSafeCxxRelocation(QualType T,
                                                  const Decl **Pinned) {
  T = Context.getBaseElementType(T);
  const auto *RD = T->getAsCXXRecordDecl();
  // An 'unsafe'-qualified object is relocated as bytes on its author's word.
  // An invalid class, which may contain itself, already has its error.
  if (!RD || !RD->hasDefinition() || T->isDependentType() ||
      isUnsafeQualified(T) || RD->getDefinition()->isInvalidDecl())
    return SafeCxxRelocation::Trivial;
  RD = RD->getDefinition();
  if (isSafeCxxLegacyClassForRelocation(RD)) {
    if (Pinned)
      *Pinned = RD;
    return SafeCxxRelocation::Deleted;
  }

  // A declared relocation constructor decides, unless it is defaulted.
  DeclarationName Name =
      Context.DeclarationNames.getCXXOperatorName(OO_Rel);
  for (NamedDecl *ND : RD->lookup(Name)) {
    const auto *FD = dyn_cast<FunctionDecl>(ND);
    if (!FD || FD->isInvalidDecl())
      continue;
    if (FD->isDeleted()) {
      if (Pinned)
        *Pinned = FD;
      return SafeCxxRelocation::Deleted;
    }
    const auto *SD = FD->getAttr<SafeCxxSpecialDefinitionAttr>();
    if (!SD)
      return SafeCxxRelocation::UserDefined;
    if (SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial)
      return SafeCxxRelocation::Trivial;
    break;
  }

  // A defaulted or implicit relocation constructor relocates the
  // subobjects, so it is deleted when one of them is pinned.
  for (const CXXBaseSpecifier &BS : RD->bases())
    if (getSafeCxxRelocation(BS.getType()) == SafeCxxRelocation::Deleted) {
      if (Pinned)
        *Pinned = BS.getType()->getAsCXXRecordDecl();
      return SafeCxxRelocation::Deleted;
    }
  for (const FieldDecl *F : RD->fields())
    if (!F->isSafeCxxPhantomData() &&
        getSafeCxxRelocation(F->getType()) == SafeCxxRelocation::Deleted) {
      if (Pinned)
        *Pinned = F;
      return SafeCxxRelocation::Deleted;
    }

  // As in Circle 226, everything else is relocated by copying its bytes,
  // whatever its copy and move constructors: no constructor runs, and the
  // source is not destroyed.
  return SafeCxxRelocation::Trivial;
}

bool Sema::hasSafeCxxUserRelocation(QualType T) {
  T = Context.getBaseElementType(T);
  const auto *RD = T->getAsCXXRecordDecl();
  // An invalid class, which may contain itself, already has its error.
  if (!RD || !RD->hasDefinition() || T->isDependentType() ||
      isUnsafeQualified(T) || RD->getDefinition()->isInvalidDecl())
    return false;
  RD = RD->getDefinition();
  DeclarationName Name =
      Context.DeclarationNames.getCXXOperatorName(OO_Rel);
  for (NamedDecl *ND : RD->lookup(Name)) {
    const auto *FD = dyn_cast<FunctionDecl>(ND);
    if (!FD || FD->isInvalidDecl() || FD->isDeleted())
      continue;
    const auto *SD = FD->getAttr<SafeCxxSpecialDefinitionAttr>();
    if (!SD)
      return true;
    if (SD->getKind() == SafeCxxSpecialDefinitionAttr::Trivial)
      return false;
    break;
  }
  for (const CXXBaseSpecifier &BS : RD->bases())
    if (hasSafeCxxUserRelocation(BS.getType()))
      return true;
  for (const FieldDecl *F : RD->fields())
    if (!F->isSafeCxxStorageless() &&
        hasSafeCxxUserRelocation(F->getType()))
      return true;
  return false;
}

ExprResult Sema::BuildSafeCxxCopy(SourceLocation OpLoc, Expr *E) {
  if (E->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(E);
    if (R.isInvalid())
      return ExprError();
    E = R.get();
  }
  Expr *Copy = E;
  if (!E->isTypeDependent()) {
    llvm::SaveAndRestore Allow(SafeCxxAllowImplicitCopy, true);
    ExprResult R = PerformCopyInitialization(
        InitializedEntity::InitializeTemporary(
            E->getType().getUnqualifiedType()),
        OpLoc, E);
    if (R.isInvalid())
      return ExprError();
    Copy = R.get();
  }
  auto *PE = new (Context) ParenExpr(OpLoc, E->getEndLoc(), Copy);
  PE->setSafeCxxCpy();
  return PE;
}

void Sema::noteSafeCxxAddressForBorrow(const Expr *E, QualType ToType) {
  if (!E || ToType.isNull())
    return;
  const auto *BT = ToType.getNonReferenceType()->getAs<BorrowType>();
  const auto *UO = dyn_cast<UnaryOperator>(E->IgnoreParenImpCasts());
  if (!BT || !UO || UO->getOpcode() != UO_AddrOf ||
      UO->getOperatorLoc().isMacroID())
    return;
  QualType From = UO->getSubExpr()->getType();
  QualType To = BT->getPointeeType();
  if (!Context.hasSameUnqualifiedType(From, To))
    return;
  // A shared borrow is formed from an lvalue implicitly; a mutable one is
  // written '^x' and needs a mutable object.
  bool Mutable = !To.isConstQualified();
  if (Mutable && From.isConstQualified())
    return;
  SourceLocation Op = UO->getOperatorLoc();
  Diag(Op, diag::note_safecxx_address_for_borrow)
      << Mutable
      << (Mutable ? FixItHint::CreateReplacement(Op, "^")
                  : FixItHint::CreateRemoval(Op));
}

void Sema::noteSafeCxxConstOverload(const Expr *E) {
  if (!E || !getLangOpts().CPlusPlus)
    return;
  E = E->IgnoreParenImpCasts();
  // Look through the expressions whose value carries the call's: both arms
  // of a conditional, '&' and '*', and a member of the call's result.
  if (const auto *CO = dyn_cast<AbstractConditionalOperator>(E)) {
    noteSafeCxxConstOverload(CO->getTrueExpr());
    noteSafeCxxConstOverload(CO->getFalseExpr());
    return;
  }
  if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
    if (UO->getOpcode() == UO_AddrOf || UO->getOpcode() == UO_Deref)
      noteSafeCxxConstOverload(UO->getSubExpr());
    return;
  }
  if (const auto *ME = dyn_cast<MemberExpr>(E)) {
    noteSafeCxxConstOverload(ME->getBase());
    return;
  }
  const CXXMethodDecl *MD = nullptr;
  const Expr *Obj = nullptr;
  if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(E)) {
    MD = MCE->getMethodDecl();
    Obj = MCE->getImplicitObjectArgument();
  } else if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(E)) {
    MD = dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee());
    if (OCE->getNumArgs() > 0)
      Obj = OCE->getArg(0);
  }
  if (!MD || !Obj || !MD->isConst() || MD->isExplicitObjectMemberFunction())
    return;
  // 'this' is mutable in a non-const member function without 'mut'.
  if (isa<CXXThisExpr>(Obj->IgnoreParenImpCasts()) ||
      Obj->isInSafeCxxMutContext() ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  E->getExprLoc()))
    return;
  bool HasNonConst = false;
  for (const NamedDecl *ND : MD->getParent()->lookup(MD->getDeclName())) {
    const auto *Other = dyn_cast<CXXMethodDecl>(ND->getUnderlyingDecl());
    if (!Other || Other == MD || Other->isConst() || Other->isStatic() ||
        Other->getNumParams() != MD->getNumParams())
      continue;
    bool SameParams = true;
    for (unsigned I = 0, N = MD->getNumParams(); I != N && SameParams; ++I)
      SameParams = Context.hasSameType(Other->getParamDecl(I)->getType(),
                                       MD->getParamDecl(I)->getType());
    if (SameParams) {
      HasNonConst = true;
      break;
    }
  }
  if (HasNonConst)
    Diag(E->getBeginLoc(), diag::note_safecxx_const_overload)
        << MD << safeCxxPrefixFixIts(E, "mut");
}

SmallVector<FixItHint, 2> Sema::safeCxxPrefixFixIts(const Expr *E,
                                                     StringRef Keyword) {
  SmallVector<FixItHint, 2> Fixes;
  SourceLocation Begin = E->getBeginLoc();
  if (Begin.isInvalid() || !SafeCxxPrefixFixItLocs.insert(Begin).second)
    return Fixes;
  const Expr *Inner = E->IgnoreImplicit()->IgnoreParens();
  bool Infix = isa<BinaryOperator, AbstractConditionalOperator>(Inner);
  if (const auto *Op = dyn_cast<CXXOperatorCallExpr>(Inner))
    Infix = Op->isInfixBinaryOp();
  if (!Infix) {
    Fixes.push_back(FixItHint::CreateInsertion(Begin, (Keyword + " ").str()));
    return Fixes;
  }
  SourceLocation End = Lexer::getLocForEndOfToken(
      E->getEndLoc(), 0, getSourceManager(), getLangOpts());
  if (End.isInvalid())
    return Fixes;
  Fixes.push_back(FixItHint::CreateInsertion(Begin, (Keyword + " (").str()));
  Fixes.push_back(FixItHint::CreateInsertion(End, ")"));
  return Fixes;
}

bool Sema::isSafeCxxImplicitCopyRestricted(const CXXMethodDecl *Fn,
                                           const Expr *Arg,
                                           SourceLocation Loc) {
  if (SafeCxxAllowImplicitCopy || !Fn || !Arg || !Arg->isLValue())
    return false;
  // A copy constructor is 'X(const X&)' or, in Safe C++, 'X(const X^)'.
  auto IsBorrowCopyCtor = [&](const CXXConstructorDecl *C) {
    if (!C->hasOneParamOrDefaultArgs() || C->getPrimaryTemplate() ||
        C->getDescribedFunctionTemplate())
      return false;
    const auto *B = C->getParamDecl(0)->getType()->getAs<BorrowType>();
    return B && Context.hasSameUnqualifiedType(
                    B->getPointeeType(),
                    Context.getCanonicalTagType(C->getParent()));
  };
  const auto *Ctor = dyn_cast<CXXConstructorDecl>(Fn);
  if (Ctor ? !Ctor->isCopyConstructor() && !IsBorrowCopyCtor(Ctor)
           : !Fn->isCopyAssignmentOperator())
    return false;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc))
    return false;
  // Type traits and overload resolution test copyability without copying,
  // and a copy made during constant evaluation (a template argument) has no
  // run-time object to relocate.
  if (isUnevaluatedContext() || isSFINAEContext() ||
      isConstantEvaluatedContext())
    return false;
  // The members copied by an implicit or defaulted copy constructor or
  // assignment operator are copies the user didn't write.
  if (const auto *FD = dyn_cast_or_null<FunctionDecl>(CurContext);
      FD && (FD->isImplicit() || FD->isDefaulted()))
    return false;
  // [[safety::copy]] makes copies of the type implicit.
  const CXXRecordDecl *RD = Fn->getParent();
  if (RD->hasAttr<SafeCxxCopyAttr>())
    return false;
  return !QualType(Context.getCanonicalTagType(RD))
              .isTriviallyCopyableType(Context);
}

bool Sema::isSafeCxxMutableBindingRestricted(const Expr *E) {
  if (SafeCxxAllowMutableBinding)
    return false;
  if (!getLangOpts().CPlusPlus || !E || !E->isLValue() ||
      E->getType().isConstQualified() || E->getType()->isFunctionType())
    return false;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  E->getExprLoc()))
    return false;
  if (E->isInSafeCxxMutContext())
    return false;
  return !isSafeCxxReferenceLvalue(E);
}

bool Sema::isSafeCxxMutableObjectRestricted(const Expr *Base, bool IsArrow,
                                            const Expr *MemberExpr,
                                            SourceLocation Loc) {
  if (!getLangOpts().CPlusPlus ||
      !PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc))
    return false;
  if (MemberExpr && MemberExpr->isInSafeCxxMutContext())
    return false;
  // 'this' holds mutable access to its object in a non-const member
  // function, as a 'self^' parameter would.
  if (!Base || isa<CXXThisExpr>(Base->IgnoreParenImpCasts()))
    return false;
  if (Base->getType()->isBorrowType())
    return false;
  if (IsArrow) {
    if (Base->isInSafeCxxMutContext())
      return false;
    if (const auto *PT = Base->getType()->getAs<PointerType>();
        PT && PT->getPointeeType().isConstQualified())
      return false;
    // An arrow through a mutable borrow already grants mutation.
    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(Base->IgnoreParens());
        ICE && ICE->getSubExpr()->getType()->isBorrowType())
      return false;
    return true;
  }
  return Base->isLValue() && isSafeCxxMutableBindingRestricted(Base);
}

Expr *Sema::getSafeCxxReferenceOperand(Expr *Init, QualType RefTo) {
  if (!getLangOpts().CPlusPlus)
    return nullptr;
  auto *UO = dyn_cast<UnaryOperator>(Init->IgnoreParens());
  if (!UO || UO->getOpcode() != UO_AddrOf || UO->isSafeCxxAddr() ||
      UO->isTypeDependent())
    return nullptr;
  if (UO->isSafeCxxConst() && !RefTo.isConstQualified())
    return nullptr;
  Expr *Operand = UO->getSubExpr();
  if (!Operand->isLValue() || Operand->refersToBitField() ||
      Operand->getType()->isFunctionType())
    return nullptr;
  if (!PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety,
                                  UO->getOperatorLoc()))
    return nullptr;
  ExprResult Marked = BuildSafeCxxMutExpr(UO->getOperatorLoc(), Operand);
  return Marked.isUsable() ? Marked.get() : nullptr;
}

ExprResult Sema::ActOnSafeExpr(SourceLocation KeyLoc, SourceLocation,
                               Expr *Operand, SourceLocation RParen) {
  return BuildCXXSafeExpr(KeyLoc, Operand, RParen);
}

StmtResult Sema::ActOnUnsafeStmt(SourceLocation UnsafeLoc,
                                 SourceLocation LBraceLoc,
                                 ArrayRef<Stmt *> Stmts,
                                 SourceLocation RBraceLoc) {
  return UnsafeStmt::Create(Context, UnsafeLoc, LBraceLoc, Stmts, RBraceLoc);
}

void Sema::markUnsafeCondition(const ConditionResult &Cond) {
  if (Cond.isInvalid())
    return;
  // The condition expression is marked even when it names a condition
  // variable, so that the statement alone records the mark when it is
  // serialized.
  auto [CondVar, CondExpr] = Cond.get();
  if (CondVar)
    Context.setSafeCxxUnsafeOperand(CondVar->getInit());
  Context.setSafeCxxUnsafeOperand(CondExpr);
}

bool Sema::isUnsafeCondition(const VarDecl *CondVar,
                             const Expr *CondExpr) const {
  if (CondVar && Context.isSafeCxxUnsafeOperand(CondVar->getInit()))
    return true;
  return Context.isSafeCxxUnsafeOperand(CondExpr);
}

void Sema::markUnsafeMemInitializer(CXXCtorInitializer *Init) {
  if (Init)
    Context.setSafeCxxUnsafeOperand(Init->getInit());
}

Expr *Sema::ActOnSafeSpecifierCondition(Expr *Cond, bool &IsSafe) {
  IsSafe = false;
  if (Cond->isTypeDependent() || Cond->containsUnexpandedParameterPack())
    return Cond;

  llvm::APSInt Result;
  ExprResult Converted = CheckConvertedConstantExpression(
      Cond, Context.BoolTy, Result, CCEKind::SafeSpecifier);
  if (Converted.isInvalid())
    return nullptr;
  if (Converted.get()->isValueDependent())
    return Converted.get();

  IsSafe = Result.getBoolValue();
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Lifetime parameters and arguments
//===----------------------------------------------------------------------===//

static std::optional<unsigned>
findLifetimeParam(ArrayRef<const IdentifierInfo *> Names,
                  const IdentifierInfo *Name) {
  auto It = llvm::find(Names, Name);
  if (It == Names.end())
    return std::nullopt;
  return It - Names.begin();
}

std::optional<unsigned>
Sema::findSafeCxxClassLifetime(const IdentifierInfo *Name) const {
  const auto *RD = dyn_cast<CXXRecordDecl>(CurContext);
  if (!RD)
    return std::nullopt;
  auto Params = Context.getClassLifetimeParams(RD);
  return Params ? findLifetimeParam(*Params, Name) : std::nullopt;
}

void Sema::SafeCxxLifetimeScopeRAII::recordUnused(
    const ParsedLifetimeParams &Params, SourceLocation FunctionLoc) {
  assert(Active && "no lifetime scope entered");
  if (!Params.EndLoc.isValid())
    return;
  // A lifetime in an outlives-constraint is used, as in Rust.
  llvm::SmallBitVector Used = S.SafeCxxLifetimeScopes.back().Used;
  unsigned N = Params.Names.size();
  auto Mark = [&](unsigned Index) {
    if (Index < N)
      Used.set(Index);
  };
  for (const LifetimeConstraint &C : Params.Constraints) {
    Mark(C.Longer);
    Mark(C.Shorter);
  }
  for (const LifetimeTypeConstraint &C : Params.TypeConstraints) {
    if (!C.LongerType)
      Mark(C.Longer);
    if (!C.ShorterType)
      Mark(C.Shorter);
  }
  unsigned NumUnused = N - Used.count();
  for (unsigned I = 0; I != N; ++I) {
    if (Used.test(I))
      continue;
    // Remove the name with a comma next to it, or the whole list with its
    // only name.
    CharSourceRange Remove;
    if (N == 1 && Params.TypeConstraints.empty())
      Remove = CharSourceRange::getTokenRange(Params.Loc, Params.EndLoc);
    else if (NumUnused == 1 && I != 0)
      Remove = CharSourceRange::getTokenRange(
          S.getLocForEndOfToken(Params.NameLocs[I - 1]), Params.NameLocs[I]);
    else if (NumUnused == 1 && N > 1)
      Remove = CharSourceRange::getCharRange(Params.NameLocs[0],
                                             Params.NameLocs[1]);
    if (Params.Loc.isMacroID())
      Remove = CharSourceRange();
    // A type has no body that could use it, nor a location of its own.
    if (FunctionLoc.isInvalid())
      FunctionLoc = Params.NameLocs[I];
    S.SafeCxxUnusedLifetimes.insert(
        {{FunctionLoc, I}, {Params.Names[I], Params.NameLocs[I], Remove}});
  }
}

void Sema::DiagnoseUnusedSafeCxxLifetimes() {
  for (const auto &[Key, Unused] : SafeCxxUnusedLifetimes) {
    auto D = Diag(Unused.Loc, diag::warn_unused_lifetime_param)
             << Unused.Name->getName();
    if (Unused.Remove.isValid())
      D << FixItHint::CreateRemoval(Unused.Remove);
  }
  SafeCxxUnusedLifetimes.clear();
}

std::optional<LifetimeArg> Sema::ActOnLifetimeArg(const IdentifierInfo *Name,
                                                  SourceLocation Loc) {
  if (Name->isStr("_"))
    return LifetimeArg::getPlaceholder();

  // Lifetime parameter lists of declarators still being parsed. Each one is a
  // function type that binds lifetimes, so each adds a level of depth.
  unsigned Depth = 0;
  for (SafeCxxLifetimeScope &Scope : llvm::reverse(SafeCxxLifetimeScopes)) {
    if (auto Index = findLifetimeParam(Scope.Names, Name)) {
      Scope.Used.set(*Index);
      return LifetimeArg::getFunctionParam(Depth, *Index, Name);
    }
    ++Depth;
  }

  // The lifetime parameters of enclosing functions, then of the innermost
  // enclosing class.
  for (const DeclContext *DC = CurContext; DC; DC = DC->getParent()) {
    if (const auto *FD = dyn_cast<FunctionDecl>(DC)) {
      // A lambda's call operator has no type while its declarator is parsed;
      // its lifetime parameters are in SafeCxxLifetimeScopes then.
      if (FD->getType().isNull())
        continue;
      const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
      const FunctionLifetimeInfo *Info =
          FPT ? FPT->getLifetimeInfo() : nullptr;
      if (Info && Info->getNumParams()) {
        if (auto Index = findLifetimeParam(Info->getParamNames(), Name)) {
          SafeCxxUnusedLifetimes.erase({FD->getLocation(), *Index});
          return LifetimeArg::getFunctionParam(Depth, *Index, Name);
        }
        ++Depth;
      }
      continue;
    }
    if (const auto *RD = dyn_cast<CXXRecordDecl>(DC)) {
      // A closure sees the lifetimes of the function it is in, as a Rust
      // closure does.
      if (RD->isLambda())
        continue;
      if (auto Params = Context.getClassLifetimeParams(RD))
        if (auto Index = findLifetimeParam(*Params, Name))
          return LifetimeArg::getClassParam(*Index, Name);
      break;
    }
    if (!isa<BlockDecl, CapturedDecl>(DC))
      break;
  }

  Diag(Loc, diag::err_lifetime_undeclared) << Name->getName();
  return std::nullopt;
}

void Sema::ActOnClassLifetimeParams(Decl *TagD,
                                    const ParsedLifetimeParams &Params) {
  if (!TagD)
    return;
  if (auto *Template = dyn_cast<ClassTemplateDecl>(TagD))
    TagD = Template->getTemplatedDecl();
  auto *RD = dyn_cast<CXXRecordDecl>(TagD);
  if (!RD)
    return;

  // Every declaration of the class repeats its lifetime parameters.
  if (auto Previous = Context.getClassLifetimeParams(RD)) {
    if (!llvm::equal(*Previous, Params.Names) ||
        Context.getStaticClassLifetimes(RD) != Params.StaticDefaults) {
      Diag(Params.Loc, diag::err_class_lifetime_params_mismatch) << RD;
      if (const CXXRecordDecl *Prev = RD->getPreviousDecl())
        Diag(Prev->getLocation(), diag::note_previous_lifetime_params);
    }
    return;
  }
  Context.setClassLifetimeParams(RD, Params.Names);
  if (Params.StaticDefaults)
    RD->getCanonicalDecl()->addAttr(SafeCxxStaticLifetimesAttr::CreateImplicit(
        Context, Params.StaticDefaults, Params.Loc));
  Context.setClassLifetimeConstraints(RD, Params.Constraints,
                                      Params.TypeConstraints);
}

QualType Sema::BuildLifetimeBoundType(QualType T,
                                      ArrayRef<ParsedLifetimeArg> Args) {
  if (Args.empty() || T.isNull())
    return T;
  SourceLocation Loc = Args.front().SlashLoc;
  SmallVector<LifetimeArg, 2> Resolved;
  for (const ParsedLifetimeArg &Arg : Args)
    Resolved.push_back(Arg.Arg);

  if (!T->isDependentType()) {
    if (T->isBorrowType()) {
      if (Args.size() > 1) {
        Diag(Args[1].SlashLoc, diag::err_lifetime_args_too_many)
            << /*borrow*/ 0 << T << 1;
        return T;
      }
    } else {
      // A class has its named lifetime parameters and, if it is a class
      // template specialization, the ones it invents for its template
      // arguments.
      const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
      bool Declared = RD && Context.getClassLifetimeParams(RD);
      unsigned NumParams = RD ? Context.getNumClassLifetimeParams(RD) : 0;
      if (!Declared && NumParams == 0) {
        Diag(Loc, diag::err_lifetime_args_on_type) << T;
        return T;
      }
      if (Args.size() > NumParams) {
        Diag(Args[NumParams].SlashLoc, diag::err_lifetime_args_too_many)
            << /*class*/ 1 << T << NumParams;
        return T;
      }
    }
  }
  return Context.getLifetimeBoundType(T, Resolved);
}

bool Sema::ActOnSafeCxxNestedNameSpecifierLifetimes(
    CXXScopeSpec &SS, ParsedType Ty, ArrayRef<ParsedLifetimeArg> Args,
    SourceLocation ColonColonLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Ty, &TSI);
  if (T.isNull() || Args.empty())
    return true;
  if (!T->isDependentType() && !T->isRecordType()) {
    Diag(Args.front().SlashLoc, diag::err_expected_class_or_namespace)
        << T << getLangOpts().CPlusPlus;
    return true;
  }
  TypeLocBuilder TLB;
  if (TSI)
    TLB.pushFullCopy(TSI->getTypeLoc());
  else
    TLB.pushTrivial(Context, T, Args.front().SlashLoc);
  QualType Bound = BuildLifetimeBoundType(T, Args);
  if (isa<LifetimeBoundType>(Bound) && Bound != T) {
    auto TL = TLB.push<LifetimeBoundTypeLoc>(Bound);
    TL.setSlashLoc(Args.front().SlashLoc);
    TL.setEndLoc(Args.back().NameLoc);
  }
  SS = CXXScopeSpec();
  SS.Make(Context, TLB.getTypeLocInContext(Context, Bound), ColonColonLoc);
  return false;
}

bool Sema::isSafeCxxDeferredInit(const VarDecl *Var) const {
  QualType T = Var->getType();
  if (!Var->isLocalVarDecl() || !Var->hasLocalStorage() ||
      Var->isExceptionVariable() || Var->isConstexpr() ||
      T.isConstQualified() || T.isVolatileQualified() || !T->isRecordType())
    return false;
  const auto *FD = dyn_cast<FunctionDecl>(Var->getDeclContext());
  return FD && isSafeFunctionType(FD->getType()->getAs<FunctionProtoType>());
}

void Sema::noteSafeCxxSharedMatchBinding(const Expr *E) {
  if (!E)
    return;
  const auto *DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
  const auto *BD = DRE ? dyn_cast<BindingDecl>(DRE->getDecl()) : nullptr;
  if (BD && SafeCxxSharedMatchBindings.contains(BD))
    Diag(BD->getLocation(), diag::note_safecxx_match_shared_binding)
        << BD->getName();
}

const FunctionLifetimeInfo *
Sema::BuildFunctionLifetimeInfo(const ParsedLifetimeParams *Params,
                                QualType ResultType,
                                ArrayRef<QualType> ParamTypes,
                                SourceLocation Loc, bool FirstParamIsSelf,
                                ArrayRef<FixItHint> ElisionFixes) {
  const FunctionLifetimeInfo *Declared = nullptr;
  if (Params)
    Declared = Context.getFunctionLifetimeInfo(
        Params->Names, Params->Names.size(), Params->Constraints, {},
        Params->TypeConstraints);
  bool ReturnElisionFailed;
  const FunctionLifetimeInfo *Info = Context.normalizeFunctionLifetimeInfo(
      Declared, QualType(), {}, ResultType, ParamTypes, ReturnElisionFailed,
      FirstParamIsSelf,
      /*SelfIsImplSubject=*/isSafeCxxImplRecord(dyn_cast<Decl>(CurContext)));
  if (ReturnElisionFailed)
    DiagnoseReturnLifetimeElision(Info, Loc, ElisionFixes);
  return Info;
}

void Sema::addMissingLifetimeFixIts(TypeLoc TL, StringRef Name,
                                    SmallVectorImpl<FixItHint> &Out) {
  std::string Arg = ("/" + Name).str();
  auto InsertAfter = [&](SourceLocation Loc) {
    SourceLocation End = getLocForEndOfToken(Loc);
    if (End.isValid())
      Out.push_back(FixItHint::CreateInsertion(End, Arg));
  };
  // Whether the type being looked at has a lifetime argument.
  bool Annotated = false;
  while (!TL.isNull()) {
    if (auto LB = TL.getAs<LifetimeBoundTypeLoc>()) {
      Annotated = true;
      TL = LB.getInnerLoc();
      continue;
    }
    if (auto Q = TL.getAs<QualifiedTypeLoc>()) {
      TL = Q.getUnqualifiedLoc();
      continue;
    }
    if (auto P = TL.getAs<ParenTypeLoc>()) {
      TL = P.getInnerLoc();
      continue;
    }
    if (auto B = TL.getAs<BorrowTypeLoc>()) {
      if (!Annotated)
        InsertAfter(B.getCaretLoc());
      Annotated = false;
      TL = B.getPointeeLoc();
      continue;
    }
    if (auto P = TL.getAs<PointerTypeLoc>()) {
      Annotated = false;
      TL = P.getPointeeLoc();
      continue;
    }
    break;
  }
  if (TL.isNull() || Annotated || TL.getType()->isDependentType())
    return;
  if (const CXXRecordDecl *RD = TL.getType()->getAsCXXRecordDecl())
    if (RD->hasDefinition() && Context.getNumClassLifetimeParams(RD) == 1)
      InsertAfter(TL.getEndLoc());
}

void Sema::CheckClassLifetimeParamsUsed(const CXXRecordDecl *RD) {
  // Only the declaration that has the lifetime-parameter-list is checked;
  // instantiations repeat the pattern's members.
  if (RD->isInvalidDecl() || RD->getTemplateInstantiationPattern())
    return;
  std::optional<ArrayRef<const IdentifierInfo *>> Names =
      Context.getClassLifetimeParams(RD);
  if (!Names && !isSafeCxxSafetyOn(RD->getLocation()))
    return;
  unsigned NumNames = Names ? Names->size() : 0;

  llvm::BitVector Used(NumNames);
  SmallVector<LifetimeArg, 8> Args;
  auto Mark = [&](ArrayRef<LifetimeArg> Uses) {
    for (LifetimeArg Arg : Uses)
      if (Arg.getKind() == LifetimeArg::ClassParam &&
          Arg.getIndex() < NumNames)
        Used.set(Arg.getIndex());
  };
  // A choice's members are its alternatives' payloads, not its storage union.
  SmallVector<const ValueDecl *, 8> Members;
  if (RD->isChoice()) {
    for (const Decl *D : RD->decls())
      if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
          Alt && Alt->hasPayload())
        Members.push_back(Alt);
  } else {
    for (const FieldDecl *Field : RD->fields())
      Members.push_back(Field);
  }
  // A class with no lifetime parameters is offered Rust's suggestion: a
  // lifetime parameter 'a, named on each member that needs it. The parameter
  // is inserted with the first such member's fix.
  bool CanIntroduce = NumNames == 0 && RD->getIdentifier() &&
                      !isa<ClassTemplateSpecializationDecl>(RD) &&
                      RD->getLocation().isValid() &&
                      !RD->getLocation().isMacroID();
  bool Introduced = false;
  for (const ValueDecl *Member : Members) {
    QualType FieldType = isa<ChoiceAlternativeDecl>(Member)
                             ? cast<ChoiceAlternativeDecl>(Member)
                                   ->getPayloadType()
                             : Member->getType();
    Args.clear();
    Context.collectMemberLifetimeArgs(FieldType, Args, RD);
    // As in Rust ("missing lifetime specifier"), every lifetime a member
    // holds is named: a lifetime parameter of the class, or 'static'. An
    // unnamed one would let a borrow escape into the object unchecked.
    if (llvm::any_of(Args, [](LifetimeArg Arg) {
          return Arg.getKind() == LifetimeArg::Unbound ||
                 Arg.getKind() == LifetimeArg::Placeholder;
        })) {
      Diag(Member->getLocation(), diag::err_class_member_lifetime_missing)
          << isa<ChoiceAlternativeDecl>(Member) << Member << FieldType;
      const auto *Field = dyn_cast<FieldDecl>(Member);
      if (CanIntroduce && Field && Field->getTypeSourceInfo()) {
        SmallVector<FixItHint, 2> Fixes;
        addMissingLifetimeFixIts(Field->getTypeSourceInfo()->getTypeLoc(), "a",
                                 Fixes);
        SourceLocation NameEnd = getLocForEndOfToken(RD->getLocation());
        if (!Fixes.empty() && NameEnd.isValid()) {
          auto Note = Diag(Fixes.front().RemoveRange.getBegin(),
                           diag::note_lifetime_introduce_named)
                      << "a";
          if (!Introduced)
            Note << FixItHint::CreateInsertion(NameEnd, "/(a)");
          Introduced = true;
          for (const FixItHint &Fix : Fixes)
            Note << Fix;
        }
      }
    }
    Mark(Args);
    // A pointer to a function whose signature names the class's lifetimes.
    QualType Pointee = FieldType;
    while (const Type *Ptr = Pointee->getAs<PointerType>())
      Pointee = Ptr->getPointeeType();
    if (const auto *FPT = Pointee->getAs<FunctionProtoType>())
      if (const FunctionLifetimeInfo *Info = FPT->getLifetimeInfo())
        Mark(Info->getArgs());
  }

  for (unsigned I = 0; I != NumNames; ++I)
    if (!Used.test(I))
      Diag(RD->getLocation(), diag::err_class_lifetime_unused)
          << (*Names)[I]->getName() << RD;
}

void Sema::DiagnoseReturnLifetimeElision(const FunctionLifetimeInfo *Info,
                                         SourceLocation Loc,
                                         ArrayRef<FixItHint> Fixes) {
  unsigned NumParams = Info ? Info->getNumParams() : 0;
  Diag(Loc, diag::err_lifetime_return_elision) << (NumParams != 0)
                                               << NumParams;
  if (!Fixes.empty()) {
    auto Note = Diag(Fixes.front().RemoveRange.getBegin(),
                     diag::note_lifetime_introduce_named)
                << "a";
    for (const FixItHint &Fix : Fixes)
      Note << Fix;
  }
}

/// The implicit declarations of the allocation functions are attached to the
/// global module in the same way. Specializations of the shared template are
/// then the same types everywhere.
void Sema::attachSafeCxxImplicitTemplateToGlobalModule(ClassTemplateDecl *TD) {
  Module *Current = getCurrentModule();
  if (!getLangOpts().CPlusPlusModules || !Current ||
      Current->isExplicitGlobalModule())
    return;
  // Inside a linkage-specification the current module is already a fragment of
  // the global module.
  Module *GMF = Current;
  if (!Current->isImplicitGlobalModule()) {
    GMF = PushGlobalModuleFragment(SourceLocation());
    PopGlobalModuleFragment();
  }
  for (Decl *D : {static_cast<Decl *>(TD),
                  static_cast<Decl *>(TD->getTemplatedDecl())}) {
    D->setModuleOwnershipKind(Decl::ModuleOwnershipKind::ReachableWhenImported);
    D->setLocalOwningModule(GMF);
  }
}

//===----------------------------------------------------------------------===//
// Tuples
//===----------------------------------------------------------------------===//

ClassTemplateDecl *Sema::getSafeCxxTupleTemplate() {
  if (SafeCxxTupleTemplate)
    return SafeCxxTupleTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxTupleTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxTupleTemplate(TD))
      return SafeCxxTupleTemplate = TD;

  // template <class... Ts> struct __safecxx_tuple {};
  auto *Param = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("Ts"), /*Typename=*/false, /*ParameterPack=*/true);
  Param->setImplicit();
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), {Param}, SourceLocation(),
      /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  // The pattern has no members: instantiating a specialization gives it the
  // fields its arguments call for (BuildSafeCxxTupleFields).
  Pattern->startDefinition();
  Pattern->completeDefinition();
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxTupleTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxTupleType(SourceLocation LParenLoc,
                                       ArrayRef<ParsedType> Elements,
                                       SourceLocation RParenLoc) {
  TemplateArgumentListInfo Args(LParenLoc, RParenLoc);
  for (ParsedType Element : Elements) {
    TypeSourceInfo *TSI = nullptr;
    QualType T = GetTypeFromParser(Element, &TSI);
    if (T.isNull())
      return true;
    if (!TSI)
      TSI = Context.getTrivialTypeSourceInfo(T, LParenLoc);
    Args.addArgument(TemplateArgumentLoc(TemplateArgument(T), TSI));
  }

  ClassTemplateDecl *TD = getSafeCxxTupleTemplate();
  QualType Tuple = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                       TemplateName(TD), LParenLoc, Args,
                                       /*Scope=*/nullptr,
                                       /*ForNestedNameSpecifier=*/false);
  if (Tuple.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Tuple).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LParenLoc,
      Args);
  return CreateParsedType(Tuple, TLB.getTypeSourceInfo(Context, Tuple));
}

ExprResult Sema::ActOnSafeCxxTupleExpr(SourceLocation LParenLoc,
                                       MultiExprArg Elements,
                                       SourceLocation RParenLoc) {
  // An element's type is the type it would have as a by-value 'auto'
  // variable: references, cv-qualifiers, arrays and functions decay.
  auto Decay = [&](QualType T, SourceLocation Loc) {
    if (T->isDependentType())
      return BuildUnaryTransformType(T, UnaryTransformType::Decay, Loc);
    return BuiltinDecay(T, Loc);
  };

  TemplateArgumentListInfo Args(LParenLoc, RParenLoc);
  for (Expr *&E : Elements) {
    if (E->hasPlaceholderType()) {
      ExprResult R = CheckPlaceholderExpr(E);
      if (R.isInvalid())
        return ExprError();
      E = R.get();
    }
    QualType T;
    if (auto *PE = dyn_cast<PackExpansionExpr>(E)) {
      // A dependent pattern such as 'rel args' may have a type that no longer
      // names the pack; its element type is then 'decltype' of the pattern.
      Expr *Pattern = PE->getPattern();
      QualType PatternTy = Pattern->getType();
      if (!PatternTy->containsUnexpandedParameterPack())
        PatternTy = BuildDecltypeType(Pattern, /*AsUnevaluated=*/false);
      if (PatternTy.isNull())
        return ExprError();
      T = Context.getPackExpansionType(Decay(PatternTy, E->getBeginLoc()),
                                       PE->getNumExpansions());
    } else
      T = Decay(E->getType(), E->getBeginLoc());
    if (T.isNull())
      return ExprError();
    if (T->isVoidType()) {
      Diag(E->getBeginLoc(), diag::err_safecxx_tuple_void_operand)
          << T << E->getSourceRange();
      Diag(LParenLoc, diag::note_safecxx_tuple_comma_operator);
      return ExprError();
    }
    Args.addArgument(TemplateArgumentLoc(
        TemplateArgument(T), Context.getTrivialTypeSourceInfo(T, E->getBeginLoc())));
  }

  QualType Tuple = CheckTemplateIdType(
      ElaboratedTypeKeyword::None, TemplateName(getSafeCxxTupleTemplate()),
      LParenLoc, Args, /*Scope=*/nullptr, /*ForNestedNameSpecifier=*/false);
  if (Tuple.isNull())
    return ExprError();
  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Tuple).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LParenLoc,
      Args);
  TypeSourceInfo *TSI = TLB.getTypeSourceInfo(Context, Tuple);

  // The braces of the init list are the parentheses, which marks this as a
  // tuple expression (getSafeCxxTupleExprElements).
  ExprResult Init = ActOnInitList(LParenLoc, Elements, RParenLoc);
  if (Init.isInvalid())
    return ExprError();
  Expr *InitExpr = Init.get();
  return BuildCXXTypeConstructExpr(TSI, LParenLoc, InitExpr, RParenLoc,
                                   /*ListInitialization=*/true);
}

void Sema::BuildSafeCxxTupleFields(ClassTemplateSpecializationDecl *Tuple,
                                   SourceLocation PointOfInstantiation,
                                   SmallVectorImpl<Decl *> &Fields) {
  const TemplateArgumentList &Args = Tuple->getTemplateArgs();
  assert(Args.size() == 1 && Args[0].getKind() == TemplateArgument::Pack &&
         "a tuple's argument is its pack of element types");
  SourceLocation Loc = PointOfInstantiation;
  unsigned Index = 0;
  for (const TemplateArgument &Arg : Args[0].pack_elements()) {
    QualType T = Arg.getAsType();
    unsigned I = Index++;
    bool Invalid = false;
    if (T->isVoidType() || T->isFunctionType()) {
      Diag(Loc, diag::err_safecxx_tuple_element_type)
          << I << (T->isVoidType() ? 0 : 1) << T;
      Invalid = true;
    } else if (!T->isReferenceType()) {
      Invalid = RequireCompleteType(
                    Loc, T, diag::err_safecxx_tuple_element_incomplete, I) ||
                RequireNonAbstractType(
                    Loc, T, diag::err_safecxx_tuple_element_abstract, I);
    }

    // The type records the template argument it is, as in a class template
    // that is written out, so that the lifetimes of the field are found among
    // those of the tuple. Pack indices count from the last element.
    QualType FieldType = Context.getSubstTemplateTypeParmType(
        T, Tuple, /*Index=*/0, Args[0].pack_size() - 1 - I, /*Final=*/false);
    auto *Field = FieldDecl::Create(
        Context, Tuple, Loc, Loc, &Context.Idents.get(llvm::utostr(I)),
        FieldType, Context.getTrivialTypeSourceInfo(FieldType, Loc),
        /*BW=*/nullptr,
        /*Mutable=*/false, ICIS_NoInit);
    Field->setAccess(AS_public);
    // An empty element takes no space, as with Circle's
    // [[circle::no_unique_address_any]]. Non-empty elements don't reuse each
    // other's tail padding, which matches Circle's layout too, so the
    // attribute is only on empty ones. (Circle also overlaps two empty
    // elements of the same type; the C++ object model doesn't allow it.)
    if (const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
        !Invalid && RD && RD->hasDefinition() && RD->isEmpty())
      Field->addAttr(NoUniqueAddressAttr::CreateImplicit(Context));
    if (Invalid) {
      Field->setInvalidDecl();
      Tuple->setInvalidDecl();
    }
    Tuple->addDecl(Field);
    Fields.push_back(Field);
  }
}

//===----------------------------------------------------------------------===//
// Tuple and array slices
//===----------------------------------------------------------------------===//

namespace {
/// What a slice 'base.[b:e]' selects from: a tuple, whose elements are
/// fields, or an array (builtin or '[T; N]'), whose elements are subscripts.
struct SafeCxxSliceable {
  bool IsArray;
  uint64_t Size;
};
} // namespace

static std::optional<SafeCxxSliceable> getSafeCxxSliceable(ASTContext &Ctx,
                                                           QualType T) {
  T = T.getNonReferenceType();
  if (const ConstantArrayType *CAT = Ctx.getAsConstantArrayType(T))
    return SafeCxxSliceable{true, CAT->getZExtSize()};
  const auto *Spec =
      dyn_cast_if_present<ClassTemplateSpecializationDecl>(
          T->getAsCXXRecordDecl());
  if (!Spec)
    return std::nullopt;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (isSafeCxxTupleRecord(Spec))
    return SafeCxxSliceable{false, Args[0].pack_size()};
  if (isSafeCxxArrayRecord(Spec))
    return SafeCxxSliceable{true, Args[1].getAsIntegral().getZExtValue()};
  return std::nullopt;
}

/// The elements [First, First + Count) that the bounds \p Begin and \p End
/// select from the non-dependent \p Base. Returns true after diagnosing an
/// invalid slice.
static bool getSafeCxxSliceRange(Sema &S, Expr *Base, Expr *Begin, Expr *End,
                                 uint64_t &First, uint64_t &Count) {
  std::optional<SafeCxxSliceable> Sliceable =
      getSafeCxxSliceable(S.Context, Base->getType());
  if (!Sliceable) {
    S.Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_type)
        << Base->getType() << Base->getSourceRange();
    return true;
  }
  int64_t Size = Sliceable->Size;
  // A bound counts from the front, or if negative from one past the end.
  auto Evaluate = [&](Expr *E, int64_t Default, int64_t &Out) {
    if (!E) {
      Out = Default;
      return false;
    }
    llvm::APSInt Value;
    if (S.VerifyIntegerConstantExpression(E, &Value).isInvalid())
      return true;
    std::optional<int64_t> V = Value.trySExtValue();
    if (Value.isUnsigned() && Value.isNegative())
      V = std::nullopt;
    if (V && *V < 0)
      *V += Size + 1;
    if (!V || *V < 0 || *V > Size) {
      S.Diag(E->getExprLoc(), diag::err_safecxx_slice_bound_range)
          << toString(Value, 10) << Sliceable->IsArray << Size
          << E->getSourceRange();
      return true;
    }
    Out = *V;
    return false;
  };
  int64_t B, E;
  if (Evaluate(Begin, 0, B) || Evaluate(End, Size, E))
    return true;
  if (B > E) {
    // An omitted bound can't be out of order: 0 and the size are the limits.
    S.Diag(Begin->getExprLoc(), diag::err_safecxx_slice_bounds_order)
        << B << E << Begin->getSourceRange() << End->getSourceRange();
    return true;
  }
  First = B;
  Count = E - B;
  return false;
}

ExprResult Sema::BuildSafeCxxSlice(Expr *Base, SourceLocation PeriodLoc,
                                   Expr *Begin, Expr *End,
                                   SourceLocation RBracketLoc) {
  if (Base->hasPlaceholderType()) {
    ExprResult R = CheckPlaceholderExpr(Base);
    if (R.isInvalid())
      return ExprError();
    Base = R.get();
  }
  // The slice is the pack; packs inside its base would have to be expanded
  // along with it.
  if (Base->containsUnexpandedParameterPack()) {
    Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_pack)
        << Base->getSourceRange();
    return ExprError();
  }
  for (Expr **Bound : {&Begin, &End}) {
    if (!*Bound || (*Bound)->isValueDependent())
      continue;
    ExprResult R = VerifyIntegerConstantExpression(*Bound, /*Result=*/nullptr);
    if (R.isInvalid())
      return ExprError();
    *Bound = R.get();
  }

  if (!Base->isTypeDependent()) {
    std::optional<SafeCxxSliceable> Sliceable =
        getSafeCxxSliceable(Context, Base->getType());
    if (!Sliceable) {
      Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_type)
          << Base->getType() << Base->getSourceRange();
      return ExprError();
    }
    // Each element names the base again, so it must be an object, not a
    // value to be computed once per element.
    if (Base->isPRValue()) {
      Diag(Base->getExprLoc(), diag::err_safecxx_slice_base_prvalue)
          << Sliceable->IsArray << Base->getSourceRange();
      return ExprError();
    }
    uint64_t First, Count;
    if ((!Begin || !Begin->isValueDependent()) &&
        (!End || !End->isValueDependent()) &&
        getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
      return ExprError();
  }
  return new (Context)
      SafeCxxSliceExpr(Context, Base, PeriodLoc, Begin, End, RBracketLoc);
}

ExprResult Sema::BuildSafeCxxSliceElement(Expr *Base, Expr *Begin, Expr *End,
                                          unsigned Index, SourceLocation Loc) {
  uint64_t First, Count;
  if (getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
    return ExprError();
  assert(Index < Count && "slice element out of range");
  uint64_t Element = First + Index;

  if (getSafeCxxSliceable(Context, Base->getType())->IsArray) {
    Expr *Subscript = IntegerLiteral::Create(
        Context,
        llvm::APInt(Context.getTypeSize(Context.getSizeType()), Element),
        Context.getSizeType(), Loc);
    return ActOnArraySubscriptExpr(/*S=*/nullptr, Base, Loc, Subscript, Loc);
  }

  // A tuple's element is its field named by the index.
  CXXScopeSpec SS;
  DeclarationNameInfo NameInfo(&Context.Idents.get(llvm::utostr(Element)),
                               Loc);
  return BuildMemberReferenceExpr(Base, Base->getType(), Loc, /*IsArrow=*/false,
                                  SS, SourceLocation(),
                                  /*FirstQualifierInScope=*/nullptr, NameInfo,
                                  /*TemplateArgs=*/nullptr, /*S=*/nullptr);
}

bool Sema::getSafeCxxSliceSize(
    const SafeCxxSliceExpr *E,
    const MultiLevelTemplateArgumentList &TemplateArgs, UnsignedOrNone &Size) {
  Size = std::nullopt;
  Expr *Base = E->getBase(), *Begin = E->getBegin(), *End = E->getEnd();
  // The size depends only on the base's type and the bounds, so substitute
  // into those; the elements are built when the pattern is transformed.
  if (TemplateArgs.getNumLevels()) {
    ExprResult R = SubstExpr(Base, TemplateArgs);
    if (R.isInvalid())
      return true;
    Base = R.get();
    EnterExpressionEvaluationContext ConstantEvaluated(
        *this, ExpressionEvaluationContext::ConstantEvaluated);
    for (Expr **Bound : {&Begin, &End}) {
      if (!*Bound)
        continue;
      R = SubstExpr(*Bound, TemplateArgs);
      if (R.isInvalid())
        return true;
      *Bound = R.get();
    }
  }
  if (Base->isTypeDependent() || (Begin && Begin->isValueDependent()) ||
      (End && End->isValueDependent()))
    return false;
  uint64_t First, Count;
  if (getSafeCxxSliceRange(*this, Base, Begin, End, First, Count))
    return true;
  Size = Count;
  return false;
}

bool Sema::hasOnlyKnownSafeCxxSlicePacks(Expr *Pattern) {
  SmallVector<UnexpandedParameterPack, 2> Unexpanded;
  collectUnexpandedParameterPacks(Pattern, Unexpanded);
  return !Unexpanded.empty() &&
         llvm::all_of(Unexpanded, [](UnexpandedParameterPack P) {
           auto *Slice = dyn_cast<const SafeCxxSliceExpr *>(P.first);
           return Slice && !Slice->getBase()->isTypeDependent() &&
                  !(Slice->getBegin() &&
                    Slice->getBegin()->isValueDependent()) &&
                  !(Slice->getEnd() && Slice->getEnd()->isValueDependent());
         });
}

namespace {
/// Expands pack expansions whose packs are slices of known tuples or arrays,
/// rebuilding the dependent expressions around them. It is not a template
/// instantiation: there are no template arguments, and nothing else in the
/// expression is dependent.
class SafeCxxSliceExpander : public TreeTransform<SafeCxxSliceExpander> {
public:
  explicit SafeCxxSliceExpander(Sema &S) : TreeTransform(S) {}

  bool TryExpandParameterPacks(SourceLocation EllipsisLoc,
                               SourceRange PatternRange,
                               ArrayRef<UnexpandedParameterPack> Unexpanded,
                               bool FailOnPackProducingTemplates,
                               bool &ShouldExpand, bool &RetainExpansion,
                               UnsignedOrNone &NumExpansions) {
    return getSema().CheckParameterPacksForExpansion(
        EllipsisLoc, PatternRange, Unexpanded,
        MultiLevelTemplateArgumentList(), FailOnPackProducingTemplates,
        ShouldExpand, RetainExpansion, NumExpansions);
  }
};
} // namespace

bool Sema::ExpandSafeCxxSlicePack(Expr *E, SmallVectorImpl<Expr *> &Out,
                                  bool &Invalid) {
  Invalid = false;
  auto *Expansion = dyn_cast_if_present<PackExpansionExpr>(E);
  if (!Expansion || !hasOnlyKnownSafeCxxSlicePacks(Expansion->getPattern()))
    return false;
  Invalid = SafeCxxSliceExpander(*this).TransformExprs(&E, 1, /*IsCall=*/false,
                                                       Out);
  return true;
}

ExprResult Sema::ExpandSafeCxxSlices(Expr *E) {
  return SafeCxxSliceExpander(*this).TransformExpr(E);
}

//===----------------------------------------------------------------------===//
// Arrays
//===----------------------------------------------------------------------===//

ClassTemplateDecl *Sema::getSafeCxxArrayTemplate() {
  if (SafeCxxArrayTemplate)
    return SafeCxxArrayTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxArrayTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxArrayTemplate(TD))
      return SafeCxxArrayTemplate = TD;

  // template <class T, size_t N> struct __safecxx_array {};
  auto *TParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("T"), /*Typename=*/false, /*ParameterPack=*/false);
  TParam->setImplicit();
  QualType SizeTy = Context.getSizeType();
  auto *NParam = NonTypeTemplateParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/1,
      &Context.Idents.get("N"), SizeTy, /*ParameterPack=*/false,
      Context.getTrivialTypeSourceInfo(SizeTy));
  NParam->setImplicit();
  NamedDecl *ParamDecls[] = {TParam, NParam};
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), ParamDecls,
      SourceLocation(), /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  // As for tuples, a specialization gets its field when it is instantiated
  // (BuildSafeCxxArrayFields).
  Pattern->startDefinition();
  Pattern->completeDefinition();
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxArrayTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxArrayType(SourceLocation LSquareLoc,
                                       ParsedType Element, Expr *Size,
                                       SourceLocation RSquareLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Element, &TSI);
  if (T.isNull() || !Size)
    return true;
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(T, LSquareLoc);

  TemplateArgumentListInfo Args(LSquareLoc, RSquareLoc);
  Args.addArgument(TemplateArgumentLoc(TemplateArgument(T), TSI));
  Args.addArgument(
      TemplateArgumentLoc(TemplateArgument(Size, /*IsCanonical=*/false), Size));

  ClassTemplateDecl *TD = getSafeCxxArrayTemplate();
  QualType Array = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                       TemplateName(TD), LSquareLoc, Args,
                                       /*Scope=*/nullptr,
                                       /*ForNestedNameSpecifier=*/false);
  if (Array.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Array).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), LSquareLoc,
      Args);
  return CreateParsedType(Array, TLB.getTypeSourceInfo(Context, Array));
}

QualType Sema::BuildSafeCxxSliceType(QualType Element, SourceRange Brackets) {
  // The element type rules are those of an array of unknown bound: no
  // references, functions, void, incomplete or abstract types.
  if (BuildArrayType(Element, ArraySizeModifier::Normal, /*ArraySize=*/nullptr,
                     /*Quals=*/0, Brackets, DeclarationName())
          .isNull())
    return QualType();
  // The element type may be incomplete where the slice is named, as in a
  // pointer: a class can declare functions taking or returning slices of a
  // type that is still being defined, such as vector<Json> inside Json
  // (Rust's `enum Json { Array(Vec<Json>) }`). An element access requires it
  // complete (CreateSafeCxxSliceSubscript). Elements must be sized, so a
  // slice of slices is rejected.
  if (Element->isSafeCxxSliceType() || Element->isSizelessType()) {
    Diag(Brackets.getBegin(), diag::err_array_incomplete_or_sizeless_type)
        << Element->isSizelessType() << Element;
    return QualType();
  }
  return Context.getSafeCxxSliceType(Element);
}

TypeResult Sema::ActOnSafeCxxSliceType(SourceLocation LSquareLoc,
                                       ParsedType Element,
                                       SourceLocation RSquareLoc) {
  TypeSourceInfo *ElementTSI = nullptr;
  QualType T = GetTypeFromParser(Element, &ElementTSI);
  if (T.isNull())
    return true;
  if (!ElementTSI)
    ElementTSI = Context.getTrivialTypeSourceInfo(T, LSquareLoc);

  QualType Slice =
      BuildSafeCxxSliceType(T, SourceRange(LSquareLoc, RSquareLoc));
  if (Slice.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.pushFullCopy(ElementTSI->getTypeLoc());
  SafeCxxSliceTypeLoc TL = TLB.push<SafeCxxSliceTypeLoc>(Slice);
  TL.setLSquareLoc(LSquareLoc);
  TL.setRSquareLoc(RSquareLoc);
  return CreateParsedType(Slice, TLB.getTypeSourceInfo(Context, Slice));
}

QualType Sema::getSafeCxxArrayToSliceConversion(QualType FromType,
                                                QualType ToType) {
  // Only like converts to like: a pointer to a pointer, a borrow to a borrow.
  auto GetPointee = [](QualType T, bool &IsBorrow) -> QualType {
    if (const auto *P = T->getAs<PointerType>()) {
      IsBorrow = false;
      return P->getPointeeType();
    }
    if (const auto *B = T->getAs<BorrowType>()) {
      IsBorrow = true;
      return B->getPointeeType();
    }
    return QualType();
  };
  bool ToBorrow = false, FromBorrow = false;
  QualType ToPointee = GetPointee(ToType, ToBorrow);
  if (ToPointee.isNull() || !ToPointee->isSafeCxxSliceType())
    return QualType();
  QualType FromPointee = GetPointee(FromType, FromBorrow);
  if (FromPointee.isNull() || FromBorrow != ToBorrow)
    return QualType();
  QualType Element;
  uint64_t Length = 0;
  if (!Context.getSafeCxxArrayElements(FromPointee, Element, Length) ||
      !Context.hasSameUnqualifiedType(
          Element, Context.getSafeCxxSliceElementType(ToPointee)))
    return QualType();
  QualType Slice = Context.getSafeCxxSliceType(Element);
  return ToBorrow ? Context.getBorrowType(Slice)
                  : Context.getPointerType(Slice);
}

bool Sema::isSafeCxxStringConstantConversion(Expr *From, QualType ToType) {
  const auto *Lit = dyn_cast<StringLiteral>(From->IgnoreParens());
  if (!Lit || !getLangOpts().CPlusPlus)
    return false;
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
      ToType->getAsCXXRecordDecl());
  if (!Spec || !Spec->getIdentifier() ||
      !Spec->getIdentifier()->isStr("string_constant"))
    return false;
  const auto *NS =
      dyn_cast<NamespaceDecl>(Spec->getDeclContext()->getRedeclContext());
  if (!NS || !NS->getIdentifier() || !NS->getIdentifier()->isStr("std2") ||
      !NS->getDeclContext()->getRedeclContext()->isTranslationUnit())
    return false;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (Args.size() != 1 || Args[0].getKind() != TemplateArgument::Type)
    return false;
  QualType Char = Args[0].getAsType();
  const ArrayType *LitArray = Context.getAsArrayType(Lit->getType());
  if (!LitArray ||
      !Context.hasSameUnqualifiedType(LitArray->getElementType(), Char))
    return false;

  // CodeGen stores the borrow into the one data member directly.
  if (!isCompleteType(From->getBeginLoc(), ToType))
    return false;
  const CXXRecordDecl *Def = Spec->getDefinition();
  auto Field = Def->field_begin();
  if (Field == Def->field_end() || std::next(Field) != Def->field_end())
    return false;
  const auto *Text = Field->getType()->getAs<BorrowType>();
  return Text && Text->getPointeeType()->isSafeCxxSliceType() &&
         Context.hasSameUnqualifiedType(
             Context.getSafeCxxSliceElementType(Text->getPointeeType()), Char);
}

bool Sema::checkSafeCxxStringConstantText(const StringLiteral *Lit,
                                          QualType ToType) {
  unsigned Width = Lit->getCharByteWidth();
  unsigned Length = Lit->getLength();
  // The index of the first code unit that doesn't continue well-formed UTF,
  // or Length. Escapes such as "\xff" and u"\xd800" are the only way to get
  // such a unit into a literal.
  unsigned Bad = Length;
  if (Width == 1) {
    StringRef Bytes = Lit->getBytes();
    const auto *P = reinterpret_cast<const llvm::UTF8 *>(Bytes.data());
    const llvm::UTF8 *End = P + Bytes.size();
    for (unsigned I = 0; I < Length;) {
      // isLegalUTF8Sequence rejects stray continuation bytes, overlong
      // forms, surrogates, code points above U+10FFFF and truncation.
      if (!llvm::isLegalUTF8Sequence(P + I, End)) {
        Bad = I;
        break;
      }
      I += llvm::getNumBytesForUTF8(P[I]);
    }
  } else if (Width == 2) {
    for (unsigned I = 0; I < Length; ++I) {
      uint32_t U = Lit->getCodeUnit(I);
      if (U < 0xD800 || U > 0xDFFF)
        continue;
      if (U <= 0xDBFF && I + 1 < Length) {
        uint32_t Next = Lit->getCodeUnit(I + 1);
        if (Next >= 0xDC00 && Next <= 0xDFFF) {
          ++I;
          continue;
        }
      }
      Bad = I;
      break;
    }
  } else {
    for (unsigned I = 0; I < Length; ++I) {
      uint32_t U = Lit->getCodeUnit(I);
      if ((U >= 0xD800 && U <= 0xDFFF) || U > 0x10FFFF) {
        Bad = I;
        break;
      }
    }
  }
  if (Bad == Length)
    return true;

  // Only narrow literals can locate a code unit within the literal.
  SourceLocation Loc = Lit->getBeginLoc();
  if (Width == 1 && (Lit->getKind() == StringLiteralKind::Ordinary ||
                     Lit->getKind() == StringLiteralKind::UTF8))
    Loc = Lit->getLocationOfByte(Bad, getSourceManager(), getLangOpts(),
                                 Context.getTargetInfo());
  Diag(Loc, diag::err_safecxx_string_constant_invalid_utf)
      << ToType.getUnqualifiedType() << (Width == 1 ? 0 : Width == 2 ? 1 : 2)
      << Lit->getSourceRange();
  return false;
}

QualType Sema::CheckSafeCxxSliceProperty(Expr *E, UnaryOperatorKind Opc,
                                         SourceLocation OpLoc) {
  assert((Opc == UO_Length || Opc == UO_AsPointer) && "not a slice property");
  QualType T = E->getType();
  if (T->isDependentType())
    return Context.DependentTy;
  QualType Element;
  uint64_t Length = 0;
  if (T->isSafeCxxSliceType())
    Element = Context.getSafeCxxSliceElementType(T);
  else if (!Context.getSafeCxxArrayElements(T, Element, Length)) {
    Diag(OpLoc, diag::err_safecxx_slice_property)
        << (Opc == UO_AsPointer) << T << E->getSourceRange();
    return QualType();
  }
  if (Opc == UO_Length)
    return Context.getSizeType();
  // The data pointer of a temporary array would dangle.
  if (!E->isGLValue()) {
    Diag(OpLoc, diag::err_typecheck_invalid_lvalue_addrof)
        << T << E->getSourceRange();
    return QualType();
  }
  return Context.getPointerType(Element);
}

ExprResult Sema::CreateSafeCxxSliceSubscript(Expr *Base, SourceLocation LLoc,
                                             Expr *Idx, SourceLocation RLoc) {
  // 'b[i]' for a borrow 'b' of a slice means '(*b)[i]'.
  if (Base->getType()->isBorrowType()) {
    ExprResult Deref =
        CreateBuiltinUnaryOp(Base->getBeginLoc(), UO_Deref, Base);
    if (Deref.isInvalid())
      return ExprError();
    Base = Deref.get();
  }
  assert(Base->getType()->isSafeCxxSliceType() && Base->isGLValue() &&
         "subscript of a non-slice");

  ExprResult Index = DefaultLvalueConversion(Idx);
  if (Index.isInvalid())
    return ExprError();
  Index = UsualUnaryConversions(Index.get());
  if (Index.isInvalid())
    return ExprError();
  Idx = Index.get();
  if (!Idx->isTypeDependent() &&
      !Idx->getType()->isIntegralOrUnscopedEnumerationType())
    return ExprError(Diag(LLoc, diag::err_typecheck_subscript_not_integer)
                     << Idx->getSourceRange());

  QualType Element = Context.getSafeCxxSliceElementType(Base->getType());
  // The element type may be incomplete where the slice type is named; an
  // element access needs its size.
  if (!Element->isDependentType() &&
      RequireCompleteSizedType(LLoc, Element,
                               diag::err_subscript_incomplete_or_sizeless_type,
                               Base->getSourceRange()))
    return ExprError();
  return new (Context) ArraySubscriptExpr(Base, Idx, Element, VK_LValue,
                                          OK_Ordinary, RLoc);
}

bool Sema::CheckSafeCxxSlicePointerConversion(QualType FromType,
                                              QualType ToType,
                                              SourceLocation Loc,
                                              SourceRange Range) {
  bool FromFat = FromType->isSafeCxxFatPointerType();
  bool ToFat = ToType->isSafeCxxFatPointerType();
  // A cast to a reference binds a glvalue, which is a slice exactly when the
  // reference is fat.
  QualType FromPointee =
      ToType->isReferenceType() ? FromType : FromType->getPointeeType();
  if (ToType->isReferenceType())
    FromFat = FromType->isSafeCxxSliceType() || FromType->isSafeCxxDynType();
  // The second word is a length for one and a method table for the other, and
  // each interface has its own tables.
  bool Mixed = FromFat && ToFat &&
               (FromPointee->isSafeCxxDynType() ||
                ToType->getPointeeType()->isSafeCxxDynType()) &&
               !Context.hasSameUnqualifiedType(FromPointee,
                                               ToType->getPointeeType());
  if ((FromFat == ToFat && !Mixed) || ToType->isBooleanType() ||
      ToType->isVoidType())
    return false;
  // A null pointer constant, or a nullptr_t, converts to a slice pointer.
  if (ToFat && FromType->isNullPtrType())
    return false;
  bool IsDyn = (FromFat && FromPointee->isSafeCxxDynType()) ||
               (ToFat && ToType->getPointeeType()->isSafeCxxDynType());
  Diag(Loc, diag::err_safecxx_slice_pointer_cast)
      << (FromFat ? FromType : ToType) << (FromFat ? ToType : FromType)
      << IsDyn << Range;
  return true;
}

bool Sema::isSafeCxxSafetyOn(SourceLocation Loc) const {
  return getLangOpts().CPlusPlus &&
         PP.isSafeCxxFeatureEnabled(Preprocessor::SafeCxxFeature::Safety, Loc);
}

void Sema::markSafeCxxSubscript(ArraySubscriptExpr *E, SourceLocation LLoc,
                                bool Unsafe) {
  E->setSafeCxxUnsafe(Unsafe);
  E->setSafeCxxRuntimeChecks(!Unsafe && isSafeCxxSafetyOn(LLoc));
}

ExprResult Sema::BuildSafeCxxNoRuntimeCheck(SourceLocation Loc, Expr *Base) {
  CXXRecordDecl *Tag = nullptr;
  LookupResult NS(*this, &PP.getIdentifierTable().get("std2"), Loc,
                  LookupNamespaceName);
  LookupQualifiedName(NS, Context.getTranslationUnitDecl());
  if (auto *Std2 = NS.getAsSingle<NamespaceDecl>()) {
    LookupResult R(*this, &PP.getIdentifierTable().get("no_runtime_check"),
                   Loc, LookupTagName);
    LookupQualifiedName(R, Std2);
    Tag = R.getAsSingle<CXXRecordDecl>();
  }
  if (!Tag || !Tag->hasDefinition()) {
    Diag(Loc, diag::err_safecxx_unsafe_subscript_tag)
        << Base->getType() << Base->getSourceRange();
    return ExprError();
  }
  QualType T = Context.getCanonicalTagType(Tag);
  return BuildCXXTypeConstructExpr(Context.getTrivialTypeSourceInfo(T, Loc),
                                   Loc, {}, Loc, /*ListInitialization=*/false);
}

void Sema::BuildSafeCxxArrayFields(ClassTemplateSpecializationDecl *Array,
                                   SourceLocation PointOfInstantiation,
                                   SmallVectorImpl<Decl *> &Fields) {
  const TemplateArgumentList &Args = Array->getTemplateArgs();
  assert(Args.size() == 2 && "an array's arguments are its type and bound");
  SourceLocation Loc = PointOfInstantiation;
  QualType ElemTy = Args[0].getAsType();
  llvm::APSInt Bound = Args[1].getAsIntegral();
  Expr *BoundExpr = IntegerLiteral::Create(
      Context, Bound.extOrTrunc(Context.getTypeSize(Context.getSizeType())),
      Context.getSizeType(), Loc);
  // A class template specialization is instantiated first, so that the
  // array's special members follow from the element's.
  if (!ElemTy->isDependentType())
    (void)isCompleteType(Loc, ElemTy);
  // The checks of a builtin array's element type apply: no references,
  // functions, void, incomplete or abstract types.
  // The element type records the template argument it is; see
  // BuildSafeCxxTupleFields.
  ElemTy = Context.getSubstTemplateTypeParmType(
      ElemTy, Array, /*Index=*/0, /*PackIndex=*/std::nullopt, /*Final=*/false);
  QualType T = BuildArrayType(ElemTy, ArraySizeModifier::Normal, BoundExpr,
                              /*Quals=*/0, SourceRange(Loc), DeclarationName());
  bool Invalid = T.isNull();
  if (Invalid)
    T = Context.getConstantArrayType(Context.IntTy, Bound, nullptr,
                                     ArraySizeModifier::Normal, 0);

  auto *Field = FieldDecl::Create(
      Context, Array, Loc, Loc, &Context.Idents.get(SafeCxxArrayElementsName),
      T, Context.getTrivialTypeSourceInfo(T, Loc), /*BW=*/nullptr,
      /*Mutable=*/false, ICIS_NoInit);
  Field->setAccess(AS_public);
  Field->setImplicit();
  if (Invalid) {
    Field->setInvalidDecl();
    Array->setInvalidDecl();
  }
  Array->addDecl(Field);
  Fields.push_back(Field);
}

Expr *Sema::BuildSafeCxxArrayElements(Expr *E) {
  QualType T = E->getType();
  const auto *RD = T->getAsCXXRecordDecl();
  if (!RD || !isSafeCxxArrayRecord(RD) || RD->isInvalidDecl())
    return nullptr;
  if (RequireCompleteType(E->getExprLoc(), T, diag::err_incomplete_type))
    return nullptr;
  FieldDecl *Field = *RD->getDefinition()->field_begin();
  if (E->isPRValue())
    E = CreateMaterializeTemporaryExpr(T, E, /*BoundToLvalueReference=*/false);
  return MemberExpr::CreateImplicit(
      Context, E, /*IsArrow=*/false, Field,
      getSafeCxxFieldType(Context, T, Field),
      E->isLValue() ? VK_LValue : VK_XValue, OK_Ordinary);
}

//===----------------------------------------------------------------------===//
// Interfaces and impls
//===----------------------------------------------------------------------===//

/// The template template parameter `template <class> class Interface` at
/// position \p Position of an implicit class template.
static TemplateTemplateParmDecl *
createSafeCxxInterfaceParam(ASTContext &Context, unsigned Position) {
  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  auto *InnerParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/1, /*P=*/0,
      /*Id=*/nullptr, /*Typename=*/false, /*ParameterPack=*/false);
  InnerParam->setImplicit();
  NamedDecl *InnerParamDecls[] = {InnerParam};
  auto *InnerParams = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), InnerParamDecls,
      SourceLocation(), /*RequiresClause=*/nullptr);
  auto *InterfaceParam = TemplateTemplateParmDecl::Create(
      Context, TU, SourceLocation(), /*D=*/0, Position,
      /*ParameterPack=*/false, &Context.Idents.get("Interface"),
      TNK_Type_template, /*Typename=*/false, InnerParams);
  InterfaceParam->setImplicit();
  // Its context becomes the pattern record, where a declaration needs an
  // access specifier.
  InterfaceParam->setAccess(AS_public);
  return InterfaceParam;
}

ClassTemplateDecl *Sema::getSafeCxxDynTemplate() {
  if (SafeCxxDynTemplate)
    return SafeCxxDynTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxDynTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxDynTemplate(TD))
      return SafeCxxDynTemplate = TD;

  // template <template <class> class Interface, bool Send, bool Sync>
  // struct __safecxx_dyn/(b = static);
  auto MarkerParam = [&](unsigned Position, StringRef Name) {
    auto *Param = NonTypeTemplateParmDecl::Create(
        Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, Position,
        &Context.Idents.get(Name), Context.BoolTy, /*ParameterPack=*/false,
        Context.getTrivialTypeSourceInfo(Context.BoolTy));
    Param->setImplicit();
    return Param;
  };
  NamedDecl *ParamDecls[] = {createSafeCxxInterfaceParam(Context, 0),
                             MarkerParam(1, "Send"), MarkerParam(2, "Sync")};
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), ParamDecls,
      SourceLocation(), /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  // What the object borrows outlives b.
  Context.setClassLifetimeParams(Pattern, {&Context.Idents.get("b")});
  Pattern->addAttr(SafeCxxStaticLifetimesAttr::CreateImplicit(
      Context, /*Mask=*/1, SourceLocation()));
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxDynTemplate = TD;
}

TypeResult Sema::ActOnSafeCxxDynType(SourceLocation DynLoc,
                                     TemplateName Interface,
                                     SourceLocation InterfaceLoc, bool Send,
                                     bool Sync, SourceLocation EndLoc) {
  // An interface that isn't defined yet is checked where the type is used.
  auto *TD =
      dyn_cast_or_null<ClassTemplateDecl>(Interface.getAsTemplateDecl());
  const CXXRecordDecl *Definition = nullptr;
  for (ClassTemplateDecl *Pattern = TD; Pattern && !Definition;
       Pattern = Pattern->getInstantiatedFromMemberTemplate())
    Definition = Pattern->getTemplatedDecl()->getDefinition();
  if (Definition && !Definition->isBeingDefined() &&
      !checkSafeCxxDynInterface(TD, InterfaceLoc, /*Diagnose=*/true))
    return true;

  TemplateArgumentListInfo Args(DynLoc, EndLoc);
  Args.addArgument(getSafeCxxInterfaceArgument(Interface, InterfaceLoc));
  for (bool Marker : {Send, Sync}) {
    auto *Lit = CXXBoolLiteralExpr::Create(Context, Marker, Context.BoolTy,
                                           EndLoc);
    Args.addArgument(TemplateArgumentLoc(
        TemplateArgument(Lit, /*IsCanonical=*/false), Lit));
  }
  QualType Dyn = CheckTemplateIdType(ElaboratedTypeKeyword::None,
                                     TemplateName(getSafeCxxDynTemplate()),
                                     DynLoc, Args, /*Scope=*/nullptr,
                                     /*ForNestedNameSpecifier=*/false);
  if (Dyn.isNull())
    return true;

  TypeLocBuilder TLB;
  TLB.push<TemplateSpecializationTypeLoc>(Dyn).set(
      SourceLocation(), NestedNameSpecifierLoc(), SourceLocation(), DynLoc,
      Args);
  return CreateParsedType(Dyn, TLB.getTypeSourceInfo(Context, Dyn));
}

ClassTemplateDecl *Sema::getSafeCxxImplTemplate() {
  if (SafeCxxImplTemplate)
    return SafeCxxImplTemplate;

  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  IdentifierInfo *II = &Context.Idents.get(SafeCxxImplTemplateName);
  for (NamedDecl *D : TU->lookup(II))
    if (auto *TD = dyn_cast<ClassTemplateDecl>(D); isSafeCxxImplTemplate(TD))
      return SafeCxxImplTemplate = TD;

  // template <class Self, template <class> class Interface>
  // struct __safecxx_impl;
  auto *SelfParam = TemplateTypeParmDecl::Create(
      Context, TU, SourceLocation(), SourceLocation(), /*D=*/0, /*P=*/0,
      &Context.Idents.get("Self"), /*Typename=*/false,
      /*ParameterPack=*/false);
  SelfParam->setImplicit();
  NamedDecl *ParamDecls[] = {SelfParam,
                             createSafeCxxInterfaceParam(Context, 1)};
  auto *Params = TemplateParameterList::Create(
      Context, SourceLocation(), SourceLocation(), ParamDecls,
      SourceLocation(), /*RequiresClause=*/nullptr);
  auto *Pattern = CXXRecordDecl::Create(Context, TagTypeKind::Struct, TU,
                                        SourceLocation(), SourceLocation(), II);
  Pattern->setImplicit();
  auto *TD = ClassTemplateDecl::Create(Context, TU, SourceLocation(),
                                       DeclarationName(II), Params, Pattern);
  TD->setImplicit();
  Pattern->setDescribedClassTemplate(TD);
  attachSafeCxxImplicitTemplateToGlobalModule(TD);
  TU->addDecl(TD);
  return SafeCxxImplTemplate = TD;
}

TemplateArgumentLoc Sema::getSafeCxxInterfaceArgument(TemplateName Interface,
                                                      SourceLocation Loc) {
  // Only a dependent name has a qualifier; a resolved one is the template.
  NestedNameSpecifierLocBuilder Qualifier;
  if (const DependentTemplateName *DTN =
          Interface.getAsDependentTemplateName())
    Qualifier.MakeTrivial(Context, DTN->getQualifier(), Loc);
  return TemplateArgumentLoc(Context, TemplateArgument(Interface),
                             /*TemplateKWLoc=*/SourceLocation(),
                             Qualifier.getWithLocInContext(Context), Loc);
}

/// The type `impl<Self, Interface>`, or null on error.
static QualType buildSafeCxxImplType(Sema &S, QualType Self,
                                     TemplateName Interface,
                                     SourceLocation Loc) {
  ASTContext &Context = S.Context;
  TemplateArgumentListInfo Args(Loc, Loc);
  Args.addArgument(TemplateArgumentLoc(
      TemplateArgument(Self), Context.getTrivialTypeSourceInfo(Self, Loc)));
  Args.addArgument(S.getSafeCxxInterfaceArgument(Interface, Loc));
  return S.CheckTemplateIdType(ElaboratedTypeKeyword::None,
                               TemplateName(S.getSafeCxxImplTemplate()), Loc,
                               Args, /*Scope=*/nullptr,
                               /*ForNestedNameSpecifier=*/false);
}

QualType Sema::getSafeCxxSelfType(CXXRecordDecl *RD) {
  if (isSafeCxxInterface(RD))
    if (ClassTemplateDecl *TD = RD->getDescribedClassTemplate()) {
      auto *Param =
          cast<TemplateTypeParmDecl>(TD->getTemplateParameters()->getParam(0));
      return Context.getTemplateTypeParmType(Param->getDepth(),
                                             Param->getIndex(),
                                             /*ParameterPack=*/false, Param);
    }
  if (isSafeCxxImplRecord(RD)) {
    if (auto *PS = dyn_cast<ClassTemplatePartialSpecializationDecl>(RD)) {
      if (const ASTTemplateArgumentListInfo *Written =
              PS->getTemplateArgsAsWritten();
          Written && Written->NumTemplateArgs == 2)
        return Written->arguments()[0].getArgument().getAsType();
    } else {
      const TemplateArgumentList &Args =
          cast<ClassTemplateSpecializationDecl>(RD)->getTemplateArgs();
      if (Args.size() == 2 && Args[0].getKind() == TemplateArgument::Type)
        return Args[0].getAsType();
    }
  }
  return Context.getCanonicalTagType(RD);
}

NamedDecl *Sema::ActOnSafeCxxInterfaceSelfParameter(Scope *S,
                                                    SourceLocation Loc,
                                                    unsigned Depth) {
  NamedDecl *Param = ActOnTypeParameter(
      S, /*Typename=*/false, /*EllipsisLoc=*/SourceLocation(), Loc,
      &Context.Idents.get("self_type"), Loc, Depth, /*Position=*/0,
      /*EqualLoc=*/SourceLocation(), /*DefaultArg=*/nullptr,
      /*HasTypeConstraint=*/false);
  // Not marked implicit: an implicit type parameter is an invented one, which
  // prints as 'auto'.
  return Param;
}

Decl *Sema::ActOnSafeCxxAssociatedType(Scope *S, AccessSpecifier AS,
                                       SourceLocation TypenameLoc,
                                       IdentifierInfo *Name,
                                       SourceLocation NameLoc) {
  auto *RD = dyn_cast<CXXRecordDecl>(CurContext);
  ClassTemplateDecl *Interface =
      RD ? RD->getDescribedClassTemplate() : nullptr;
  if (!Interface || !isSafeCxxInterface(RD))
    return nullptr;

  // using Name = typename impl<self_type, I>::Name;
  QualType Impl = buildSafeCxxImplType(*this, getSafeCxxSelfType(RD),
                                       TemplateName(Interface), NameLoc);
  if (Impl.isNull())
    return nullptr;
  QualType T = Context.getDependentNameType(
      ElaboratedTypeKeyword::Typename, NestedNameSpecifier(Impl.getTypePtr()),
      Name);
  auto *Alias = TypeAliasDecl::Create(Context, CurContext, TypenameLoc,
                                      NameLoc, Name,
                                      Context.getTrivialTypeSourceInfo(T,
                                                                       NameLoc));
  Alias->setAccess(AS);
  Alias->addAttr(SafeCxxAssociatedTypeAttr::CreateImplicit(Context, NameLoc));

  LookupResult Previous(*this, Name, NameLoc, LookupOrdinaryName,
                        forRedeclarationInCurContext());
  LookupName(Previous, S);
  FilterLookupForScope(Previous, CurContext, S, /*ConsiderLinkage=*/false,
                       /*AllowInlineNamespace=*/false);
  if (!Previous.empty()) {
    NamedDecl *Old = Previous.getRepresentativeDecl();
    Diag(NameLoc, diag::err_redefinition) << Name;
    Diag(Old->getLocation(), diag::note_previous_definition);
    Alias->setInvalidDecl();
  }
  PushOnScopeChains(Alias, S);
  return Alias;
}

TemplateName Sema::getSafeCxxInterfaceOfType(QualType T, SourceLocation Loc) {
  if (T.isNull())
    return TemplateName();
  const TemplateDecl *Template = nullptr;
  if (const auto *RD = T->getAsCXXRecordDecl()) {
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD))
      Template = Spec->getSpecializedTemplate();
    else
      Template = RD->getDescribedClassTemplate();
  } else if (const auto *TST = dyn_cast<TemplateSpecializationType>(
                 T.getCanonicalType())) {
    Template = TST->getTemplateName().getAsTemplateDecl();
  }
  if (!isSafeCxxInterfaceTemplate(Template))
    return TemplateName();

  DeclContext *DC = computeDeclContext(T);
  if (!DC)
    return Context.getDependentTemplateName(
        {NestedNameSpecifier(T.getTypePtr()),
         &Context.Idents.get(SafeCxxInterfaceMemberName),
         /*HasTemplateKeyword=*/false});
  if (!T->isDependentType() &&
      RequireCompleteType(Loc, T, diag::err_incomplete_type))
    return TemplateName();
  return TemplateName(getSafeCxxMemberInterface(cast<CXXRecordDecl>(DC)));
}

TemplateName Sema::ActOnSafeCxxInterfaceTemplateId(const CXXScopeSpec &SS,
                                                   SourceLocation NameLoc) {
  if (SS.isInvalid())
    return TemplateName();
  NestedNameSpecifier NNS = SS.getScopeRep();
  if (NNS.getKind() != NestedNameSpecifier::Kind::Type)
    return TemplateName();
  QualType T(NNS.getAsType(), 0);
  TemplateName Interface = getSafeCxxInterfaceOfType(T, NameLoc);
  if (Interface.isNull())
    Diag(NameLoc, diag::err_safecxx_impl_not_interface) << T;
  return Interface;
}

TemplateName Sema::ActOnSafeCxxImplInterfaceName(Scope *S, CXXScopeSpec &SS,
                                                 IdentifierInfo *Name,
                                                 SourceLocation NameLoc) {
  // An interface that is a member of a dependent class ('from<T>::conv' in
  // a template impl) is found when the impl is matched against a type.
  if (SS.isSet() && !SS.isInvalid() && isDependentScopeSpecifier(SS))
    return Context.getDependentTemplateName(
        {SS.getScopeRep(), Name, /*HasTemplateKeyword=*/false});

  LookupResult R(*this, Name, NameLoc, LookupOrdinaryName);
  LookupParsedName(R, S, &SS, /*ObjectType=*/QualType());
  if (R.isAmbiguous())
    return TemplateName();
  if (R.empty()) {
    Diag(NameLoc, diag::err_undeclared_var_use) << Name;
    return TemplateName();
  }
  // An alias of `from<int>`, or the name of an interface template in its own
  // body, where it is the interface being defined.
  if (auto *Type = R.getAsSingle<TypeDecl>()) {
    QualType T = Context.getTypeDeclType(Type);
    if (TemplateName Interface = getSafeCxxInterfaceOfType(T, NameLoc);
        !Interface.isNull()) {
      SS.clear();
      SS.Make(Context,
              Context.getTrivialTypeSourceInfo(T, NameLoc)->getTypeLoc(),
              NameLoc);
      return Interface;
    }
  }
  auto *TD = R.getAsSingle<ClassTemplateDecl>();
  if (!TD || !isSafeCxxInterface(TD)) {
    if (isSafeCxxInterfaceTemplate(TD)) {
      diagnoseMissingTemplateArguments(TemplateName(TD), NameLoc);
      return TemplateName();
    }
    Diag(NameLoc, diag::err_safecxx_impl_not_interface) << Name;
    return TemplateName();
  }
  return TemplateName(TD);
}

bool Sema::isSafeCxxContextualKeyword(Scope *S, IdentifierInfo *II,
                                      SourceLocation Loc) {
  if (!isSafeCxxSafetyOn(Loc))
    return false;
  LookupResult R(*this, II, Loc, LookupOrdinaryName);
  R.suppressDiagnostics();
  LookupName(R, S);
  return R.empty();
}

void Sema::CheckSafeCxxInterfaceMembers(CXXRecordDecl *RD) {
  if (RD->getNumBases())
    Diag(RD->bases_begin()->getBeginLoc(), diag::err_safecxx_interface_base);
  for (Decl *D : RD->decls()) {
    if (D->isImplicit() || isa<AccessSpecDecl, StaticAssertDecl>(D))
      continue;
    if (isa<TypedefNameDecl>(D))
      continue;
    if (FunctionDecl *FD = D->getAsFunction();
        FD && isa<CXXMethodDecl>(FD) &&
        !isa<CXXConstructorDecl, CXXDestructorDecl, CXXConversionDecl>(FD))
      continue;
    Diag(D->getLocation(), diag::err_safecxx_interface_member);
    // A nested class is complete by now, and a complete definition can't be
    // marked invalid; the error above is enough.
    if (!isa<TagDecl>(D))
      D->setInvalidDecl();
  }
}

/// The interface I of the impl \p Impl, a specialization `impl<X, I>`, and
/// in \p Self its implementing type X; null if \p Impl is not one.
static ClassTemplateDecl *getSafeCxxImplInterface(const CXXRecordDecl *Impl,
                                                  QualType &Self) {
  const auto *Spec = dyn_cast_or_null<ClassTemplateSpecializationDecl>(Impl);
  if (!Spec || !isSafeCxxImplRecord(Spec))
    return nullptr;
  const TemplateArgumentList &Args = Spec->getTemplateArgs();
  if (Args.size() != 2 || Args[0].getKind() != TemplateArgument::Type ||
      Args[1].getKind() != TemplateArgument::Template)
    return nullptr;
  auto *Interface = dyn_cast_or_null<ClassTemplateDecl>(
      Args[1].getAsTemplate().getAsTemplateDecl());
  if (!Interface || !isSafeCxxInterface(Interface))
    return nullptr;
  Self = Args[0].getAsType();
  return Interface;
}

/// The type `I<Self>`, the interface \p Interface instantiated for the
/// implementing type \p Self, or null on error.
static QualType buildSafeCxxInterfaceType(Sema &S, ClassTemplateDecl *Interface,
                                          QualType Self, SourceLocation Loc) {
  TemplateArgumentListInfo Args(Loc, Loc);
  Args.addArgument(TemplateArgumentLoc(
      TemplateArgument(Self), S.Context.getTrivialTypeSourceInfo(Self, Loc)));
  return S.CheckTemplateIdType(ElaboratedTypeKeyword::None,
                               TemplateName(Interface), Loc, Args,
                               /*Scope=*/nullptr,
                               /*ForNestedNameSpecifier=*/false);
}

/// The declaration in the interface of the member \p IM of an interface
/// instantiated for some type.
static const FunctionDecl *getSafeCxxInterfacePattern(const FunctionDecl *IM) {
  if (const FunctionDecl *Pattern = IM->getTemplateInstantiationPattern())
    return Pattern;
  if (const FunctionTemplateDecl *FTD = IM->getDescribedFunctionTemplate())
    if (const FunctionTemplateDecl *From =
            FTD->getInstantiatedFromMemberTemplate())
      return From->getTemplatedDecl();
  return IM;
}

/// Whether the member \p IM of an interface instantiated for some type is a
/// default method: the interface defines it.
static bool isSafeCxxInterfaceDefault(const FunctionDecl *IM) {
  const FunctionDecl *Pattern = getSafeCxxInterfacePattern(IM);
  return Pattern->isDefined() || Pattern->hasSkippedBody() ||
         Pattern->isLateTemplateParsed() ||
         Pattern->doesThisDeclarationHaveABody();
}

/// Completes the classes in the parameter and return types of \p FD, through
/// borrows, pointers, references, arrays and slices. Whether there were any to
/// complete.
static bool completeSafeCxxSignature(Sema &S, const FunctionDecl *FD,
                                     SourceLocation Loc) {
  bool Completed = false;
  auto Complete = [&](QualType T) {
    T = T.getCanonicalType();
    while (true) {
      if (T->isBorrowType() || T->isPointerType() || T->isReferenceType())
        T = T->getPointeeType();
      else if (const ArrayType *AT = T->getAsArrayTypeUnsafe())
        T = AT->getElementType();
      else if (T->isSafeCxxSliceType())
        T = S.Context.getSafeCxxSliceElementType(T);
      else
        break;
    }
    if (T->isRecordType() && T->isIncompleteType())
      Completed |= S.isCompleteType(Loc, T);
  };
  Complete(FD->getReturnType());
  for (const ParmVarDecl *P : FD->parameters())
    Complete(P->getType());
  return Completed;
}

void Sema::CheckSafeCxxImpl(ClassTemplateSpecializationDecl *Impl) {
  if (Impl->isInvalidDecl())
    return;
  QualType Self;
  ClassTemplateDecl *Interface = getSafeCxxImplInterface(Impl, Self);
  if (!Interface)
    return;
  // An interface declared in a class template is defined in that template;
  // its member template in a specialization of the class has no definition
  // of its own until it is instantiated for a type.
  CXXRecordDecl *Pattern = nullptr;
  for (ClassTemplateDecl *TD = Interface; TD && !Pattern;
       TD = TD->getInstantiatedFromMemberTemplate())
    Pattern = TD->getTemplatedDecl()->getDefinition();
  // An impl instantiated from a template impl is diagnosed at the template,
  // under the instantiation's context notes.
  SourceLocation Loc = Impl->getLocation();
  if (Loc.isInvalid())
    if (auto *Partial = dyn_cast<ClassTemplatePartialSpecializationDecl *>(
            Impl->getSpecializedTemplateOrPartial()))
      Loc = Partial->getLocation();
  if (Loc.isInvalid())
    Loc = Impl->getPointOfInstantiation();
  if (!Pattern) {
    Diag(Loc, diag::err_incomplete_type)
        << Context.getCanonicalTagType(Interface->getTemplatedDecl());
    return;
  }

  // Members are named 'I::name' and 'impl<X, I>::name' in diagnostics.
  auto InterfaceMember = [&](const NamedDecl *M) {
    std::string Name;
    llvm::raw_string_ostream OS(Name);
    OS << *Interface << "::" << M->getName();
    return Name;
  };
  std::string ImplName;
  {
    llvm::raw_string_ostream OS(ImplName);
    Impl->getNameForDiagnostic(OS, getPrintingPolicy(), /*Qualified=*/false);
  }
  auto ImplMember = [&](const NamedDecl *M) {
    return ImplName + "::" + M->getNameAsString();
  };

  // Each associated type must be declared before the interface's member
  // declarations, which name them, can be instantiated for Self.
  bool Missing = false;
  for (Decl *D : Pattern->decls()) {
    auto *Alias = dyn_cast<TypedefNameDecl>(D);
    if (!Alias || !Alias->hasAttr<SafeCxxAssociatedTypeAttr>())
      continue;
    if (llvm::any_of(Impl->lookup(Alias->getDeclName()),
                     [](NamedDecl *ND) { return isa<TypeDecl>(ND); }))
      continue;
    Diag(Loc, diag::err_safecxx_impl_missing_associated_type) << InterfaceMember(Alias) << Impl;
    Diag(Alias->getLocation(), diag::note_safecxx_interface_member_here)
        << InterfaceMember(Alias);
    Missing = true;
  }
  if (Missing)
    return;

  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Self, Loc);
  if (InterfaceType.isNull() ||
      RequireCompleteType(Loc, InterfaceType, diag::err_incomplete_type))
    return;
  auto *InterfaceRD = InterfaceType->getAsCXXRecordDecl();

  llvm::SmallPtrSet<const CXXMethodDecl *, 8> Implementing;
  for (Decl *D : InterfaceRD->decls()) {
    auto *IM = dyn_cast<CXXMethodDecl>(D);
    if (!IM || IM->isImplicit() || isa<CXXConstructorDecl>(IM) ||
        isa<CXXDestructorDecl>(IM))
      continue;
    CXXMethodDecl *Match = nullptr;
    for (NamedDecl *ND : Impl->lookup(IM->getDeclName()))
      if (auto *M = dyn_cast<CXXMethodDecl>(ND);
          M && isSafeCxxSameSignature(Context, M, IM)) {
        Match = M;
        break;
      }
    const FunctionDecl *IMPattern = getSafeCxxInterfacePattern(IM);
    if (Match) {
      Implementing.insert(Match);
      if (!Match->hasAttr<OverrideAttr>()) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_missing_override)
            << ImplMember(Match) << InterfaceMember(IM);
        Diag(IMPattern->getLocation(),
             diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      // A call through the interface is compiled as if it never returned.
      if (IMPattern->isNoReturn() && !Match->isNoReturn()) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_not_noreturn)
            << ImplMember(Match) << InterfaceMember(IM);
        Diag(IMPattern->getLocation(),
             diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      // Code that only knows the interface relies on its declaration: the
      // impl promises at least as much and requires no more.
      if (isSafeFunctionType(IM->getType()->getAs<FunctionProtoType>()) &&
          !isSafeFunctionType(Match->getType()->getAs<FunctionProtoType>())) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_not_safe)
            << ImplMember(Match) << InterfaceMember(IM);
        SourceLocation Insert = getSafeSpecifierInsertLoc(*this, Match);
        if (Insert.isValid())
          Diag(Match->getLocation(), diag::note_safecxx_declare_override_safe)
              << FixItHint::CreateInsertion(Insert, " safe");
        Diag(IMPattern->getLocation(),
             diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      std::optional<safecxx::mir::UnpromisedOutlives> Needed =
          safecxx::mir::findUnpromisedOutlives(Context, Match, IM);
      // The lifetimes of an incomplete class count as invariant, which can
      // only add relations.
      if (Needed && completeSafeCxxSignature(*this, IM, Match->getLocation()))
        Needed = safecxx::mir::findUnpromisedOutlives(Context, Match, IM);
      if (Needed) {
        Diag(Match->getLocation(), diag::err_safecxx_impl_lifetimes)
            << ImplMember(Match) << Needed->Longer << Needed->ShorterIsStatic
            << Needed->Shorter << InterfaceMember(IM);
        Diag(IMPattern->getLocation(),
             diag::note_safecxx_interface_member_here)
            << InterfaceMember(IM);
      }
      continue;
    }
    // A method the interface defines is a default for impls that don't.
    if (isSafeCxxInterfaceDefault(IM))
      continue;
    Diag(Loc, diag::err_safecxx_impl_missing_method)
        << InterfaceMember(IM) << Impl;
    Diag(IMPattern->getLocation(), diag::note_safecxx_interface_member_here)
        << InterfaceMember(IM);
  }

  for (Decl *D : Impl->decls()) {
    auto *M = dyn_cast<CXXMethodDecl>(D);
    if (!M || !M->hasAttr<OverrideAttr>() || Implementing.count(M))
      continue;
    Diag(M->getLocation(), diag::err_safecxx_impl_overrides_nothing)
        << ImplMember(M) << Interface;
    Diag(Interface->getLocation(), diag::note_safecxx_interface_declared_here)
        << Interface;
  }
}

/// Whether \p Interface is std2::send or std2::sync, which every type whose
/// subobjects allow it implements; \p Sync says which.
static bool isSafeCxxSendSyncInterface(const ClassTemplateDecl *Interface,
                                       bool &Sync) {
  const IdentifierInfo *II = Interface->getIdentifier();
  if (!II || !(II->isStr("send") || II->isStr("sync")))
    return false;
  const auto *NS = dyn_cast<NamespaceDecl>(
      Interface->getDeclContext()->getRedeclContext());
  if (!NS || !NS->getIdentifier() || !NS->getIdentifier()->isStr("std2") ||
      !NS->getDeclContext()->getRedeclContext()->isTranslationUnit())
    return false;
  Sync = II->isStr("sync");
  return true;
}

bool Sema::ActOnSafeCxxDynMarker(TemplateName Marker, SourceLocation Loc,
                                 bool &Send, bool &Sync) {
  auto *Interface =
      dyn_cast_or_null<ClassTemplateDecl>(Marker.getAsTemplateDecl());
  bool IsSync = false;
  if (!Interface || !isSafeCxxSendSyncInterface(Interface, IsSync)) {
    Diag(Loc, diag::err_safecxx_dyn_marker) << Marker;
    return false;
  }
  (IsSync ? Sync : Send) = true;
  return true;
}

bool Sema::checkSafeCxxDynInterface(ClassTemplateDecl *Interface,
                                    SourceLocation Loc, bool Diagnose) {
  CXXRecordDecl *Pattern = nullptr;
  for (ClassTemplateDecl *TD = Interface; TD && !Pattern;
       TD = TD->getInstantiatedFromMemberTemplate())
    Pattern = TD->getTemplatedDecl()->getDefinition();
  if (!Pattern || Pattern->isBeingDefined())
    return false;

  // In the order of err_safecxx_dyn_interface's select.
  enum Reason {
    AssociatedType,
    Static,
    Template,
    NoSelfBorrow,
    UsesSelfType,
    DeducedReturn,
    Variadic,
    TypeLifetimes
  };
  auto Reject = [&](const NamedDecl *Member, Reason R) {
    if (Diagnose) {
      std::string Name;
      llvm::raw_string_ostream OS(Name);
      OS << *Interface << "::" << *Member;
      Diag(Loc, diag::err_safecxx_dyn_interface)
          << Interface << R << "'" + Name + "'";
      Diag(Member->getLocation(), diag::note_safecxx_interface_member_here)
          << Name;
    }
    return false;
  };

  // The type of a 'dyn' object has no place for the lifetimes of the
  // interface's own arguments, so a call couldn't tell what they are.
  for (const DeclContext *DC = Interface->getDeclContext(); DC;
       DC = DC->getParent()) {
    const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(DC);
    if (!Spec)
      continue;
    for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray()) {
      if (Arg.getKind() != TemplateArgument::Type ||
          Arg.getAsType()->isDependentType())
        continue;
      SmallVector<LifetimeArg, 4> Lifetimes;
      Context.collectLifetimeArgs(Arg.getAsType(), Lifetimes);
      if (Lifetimes.empty())
        continue;
      if (Diagnose)
        Diag(Loc, diag::err_safecxx_dyn_interface)
            << Interface << TypeLifetimes << Arg.getAsType();
      return false;
    }
  }

  QualType SelfType = getSafeCxxSelfType(Pattern);
  unsigned Depth = SelfType->castAs<TemplateTypeParmType>()->getDepth();
  auto UsesSelf = [&](QualType T) {
    llvm::SmallBitVector Used(1);
    MarkUsedTemplateParameters(TemplateArgument(T.getCanonicalType()),
                               /*OnlyDeduced=*/false, Depth, Used);
    return Used.test(0);
  };
  for (Decl *D : Pattern->decls()) {
    if (auto *Alias = dyn_cast<TypedefNameDecl>(D);
        Alias && Alias->hasAttr<SafeCxxAssociatedTypeAttr>())
      return Reject(Alias, AssociatedType);
    if (auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      return Reject(FTD, Template);
    auto *M = dyn_cast<CXXMethodDecl>(D);
    if (!M || M->isImplicit() || M->isInvalidDecl())
      continue;
    if (M->isStatic())
      return Reject(M, Static);
    const auto *Self =
        M->isExplicitObjectMemberFunction()
            ? M->getParamDecl(0)->getType()->getAs<BorrowType>()
            : nullptr;
    if (!Self ||
        !Context.hasSameUnqualifiedType(Self->getPointeeType(), SelfType))
      return Reject(M, NoSelfBorrow);
    if (M->getReturnType()->getContainedDeducedType())
      return Reject(M, DeducedReturn);
    if (M->isVariadic())
      return Reject(M, Variadic);
    if (UsesSelf(M->getReturnType()))
      return Reject(M, UsesSelfType);
    for (const ParmVarDecl *P : M->parameters().drop_front())
      if (UsesSelf(P->getType()))
        return Reject(M, UsesSelfType);
  }
  return true;
}

bool Sema::defineSafeCxxDynImpl(ClassTemplateSpecializationDecl *Impl,
                                QualType Dyn, ClassTemplateDecl *Interface,
                                SourceLocation Loc) {
  if (Impl->getDefinition())
    return !Impl->isInvalidDecl();
  if (!checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/false))
    return false;
  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Dyn, Loc);
  if (InterfaceType.isNull() || !isCompleteType(Loc, InterfaceType))
    return false;
  SmallVector<CXXMethodDecl *, 8> Methods;
  getSafeCxxInterfaceMethods(
      InterfaceType->getAsCXXRecordDecl()->getDefinition(), Methods);

  Impl->setSpecializationKind(TSK_ImplicitInstantiation);
  Impl->setPointOfInstantiation(Loc);
  Impl->setImplicit();
  Impl->startDefinition();
  for (unsigned Index = 0; Index != Methods.size(); ++Index) {
    CXXMethodDecl *IM = Methods[Index];
    // Located at the interface's declaration, wherever it is first used.
    SourceLocation MethodLoc = IM->getLocation();
    auto *M = CXXMethodDecl::Create(
        Context, Impl, MethodLoc,
        DeclarationNameInfo(IM->getDeclName(), MethodLoc), IM->getType(),
        Context.getTrivialTypeSourceInfo(IM->getType(), MethodLoc), SC_None,
        /*UsesFPIntrin=*/false, /*isInline=*/true,
        ConstexprSpecKind::Unspecified, MethodLoc);
    SmallVector<ParmVarDecl *, 4> Params;
    for (const ParmVarDecl *P : IM->parameters()) {
      auto *NewP = ParmVarDecl::Create(
          Context, M, P->getLocation(), P->getLocation(), P->getIdentifier(),
          P->getType(),
          Context.getTrivialTypeSourceInfo(P->getType(), P->getLocation()),
          SC_None, /*DefArg=*/nullptr);
      NewP->setScopeInfo(/*scopeDepth=*/0, Params.size());
      if (Params.empty())
        NewP->setExplicitObjectParameterLoc(MethodLoc);
      Params.push_back(NewP);
    }
    M->setParams(Params);
    M->setAccess(AS_public);
    M->setImplicit();
    if (IM->hasAttr<CXX11NoReturnAttr>())
      M->addAttr(CXX11NoReturnAttr::CreateImplicit(Context, MethodLoc));
    // CodeGen emits the call through the method table for this empty body.
    M->addAttr(SafeCxxDynMethodAttr::CreateImplicit(Context, Index, MethodLoc));
    M->setBody(CompoundStmt::Create(Context, {}, FPOptionsOverride(), MethodLoc,
                                    MethodLoc));
    Impl->addDecl(M);
  }
  Impl->completeDefinition();
  return true;
}

/// The type that \p T points to or borrows, or null; \p IsBorrow says which.
static QualType getSafeCxxPointerOrBorrowPointee(QualType T, bool &IsBorrow) {
  if (const auto *P = T->getAs<PointerType>()) {
    IsBorrow = false;
    return P->getPointeeType();
  }
  if (const auto *B = T->getAs<BorrowType>()) {
    IsBorrow = true;
    return B->getPointeeType();
  }
  return QualType();
}

/// Whether the type `dyn I` that \p Dyn declares has `+ send`, or `+ sync` if
/// \p Sync is set.
static bool hasSafeCxxDynMarker(const CXXRecordDecl *Dyn, bool Sync) {
  const TemplateArgument &Arg = cast<ClassTemplateSpecializationDecl>(Dyn)
                                    ->getTemplateArgs()[Sync ? 2 : 1];
  return Arg.getKind() == TemplateArgument::Integral &&
         Arg.getAsIntegral().getBoolValue();
}

QualType Sema::getSafeCxxDynConversion(QualType FromType, QualType ToType,
                                       SourceLocation Loc) {
  // Only like converts to like: a pointer to a pointer, a borrow to a borrow.
  bool ToBorrow = false, FromBorrow = false;
  QualType ToPointee = getSafeCxxPointerOrBorrowPointee(ToType, ToBorrow);
  if (ToPointee.isNull() || !ToPointee->isSafeCxxDynType())
    return QualType();
  QualType FromPointee = getSafeCxxPointerOrBorrowPointee(FromType, FromBorrow);
  if (FromPointee.isNull() || FromBorrow != ToBorrow ||
      FromPointee->isDependentType() ||
      Context.hasSameUnqualifiedType(FromPointee, ToPointee))
    return QualType();
  const CXXRecordDecl *Dyn = ToPointee->getAsCXXRecordDecl();
  ClassTemplateDecl *Interface = getSafeCxxDynInterface(Dyn);
  if (!Interface)
    return QualType();

  if (FromPointee->isSafeCxxDynType()) {
    // 'dyn I + send' converts to 'dyn I', with the same table.
    const CXXRecordDecl *FromDyn = FromPointee->getAsCXXRecordDecl();
    const ClassTemplateDecl *FromInterface = getSafeCxxDynInterface(FromDyn);
    if (!FromInterface || FromInterface->getCanonicalDecl() !=
                              Interface->getCanonicalDecl())
      return QualType();
    for (bool Sync : {false, true})
      if (hasSafeCxxDynMarker(Dyn, Sync) && !hasSafeCxxDynMarker(FromDyn, Sync))
        return QualType();
  } else {
    // The table gives a size, so a slice has none to give.
    QualType T = FromPointee.getUnqualifiedType();
    if (T->isSafeCxxSliceType() || T->isArrayType() || !T->isObjectType() ||
        !isCompleteType(Loc, T) ||
        !checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/false) ||
        !isSafeCxxImplemented(T, Interface, Loc))
      return QualType();
    // A borrow may refer to an object of a class derived from T, whose other
    // members T doesn't show: then only the borrow says whether it is send.
    QualType Shown = ToBorrow ? Context.getBorrowType(T) : T;
    for (bool Sync : {false, true})
      if (hasSafeCxxDynMarker(Dyn, Sync) &&
          !isSafeCxxSendOrSync(Loc, Shown, Sync))
        return QualType();
  }

  QualType Pointee = Context.getQualifiedType(ToPointee.getUnqualifiedType(),
                                              FromPointee.getQualifiers());
  return ToBorrow ? Context.getBorrowType(Pointee)
                  : Context.getPointerType(Pointee);
}

void Sema::markSafeCxxDynTableReferenced(SourceLocation Loc, QualType FromType,
                                         QualType ToType) {
  bool IsBorrow = false;
  QualType T = getSafeCxxPointerOrBorrowPointee(FromType, IsBorrow);
  if (T->isSafeCxxDynType())
    return;
  SmallVector<CXXMethodDecl *, 8> Methods;
  getSafeCxxDynTableMethods(
      Context, T,
      getSafeCxxPointerOrBorrowPointee(ToType, IsBorrow)->getAsCXXRecordDecl(),
      Methods);
  for (CXXMethodDecl *M : Methods)
    MarkFunctionReferenced(Loc, M);
  // The table can destroy the object, for the owners of a 'dyn I'.
  if (const auto *RD = T->getAsCXXRecordDecl();
      RD && !RD->hasTrivialDestructor())
    if (CXXDestructorDecl *Dtor = LookupDestructor(RD->getDefinition());
        Dtor && !Dtor->isDeleted())
      MarkFunctionReferenced(Loc, Dtor);
}

namespace {
/// Derives whether a type is send or sync from its structure.
class SafeCxxSendSync {
  Sema &S;
  SourceLocation Loc;
  /// The classes being asked about, and whether for sync; a class reached
  /// again from itself is assumed to have the property. Shared with the
  /// queries that an attribute's condition starts.
  llvm::SmallPtrSet<const void *, 8> &InProgress;

  /// The value of the condition \p Cond of an unsafe::send or unsafe::sync
  /// attribute on \p RD, a class instantiated from a template, where the
  /// condition is still written in terms of the template's parameters.
  bool evaluateDependentCondition(const CXXRecordDecl *RD, const Expr *Cond) {
    auto *Entity = const_cast<CXXRecordDecl *>(RD);
    Sema::InstantiatingTemplate Inst(S, Loc, Entity);
    if (Inst.isInvalid())
      return false;
    MultiLevelTemplateArgumentList Args =
        S.getTemplateInstantiationArgs(Entity);
    ExprResult Result;
    {
      Sema::ContextRAII SwitchContext(S, Entity);
      EnterExpressionEvaluationContext ConstantEvaluated(
          S, Sema::ExpressionEvaluationContext::ConstantEvaluated);
      Result = S.SubstExpr(const_cast<Expr *>(Cond), Args);
      if (Result.isUsable() && !Result.get()->isTypeDependent())
        Result = S.PerformContextuallyConvertToBool(Result.get());
    }
    bool Value = false;
    return Result.isUsable() && !Result.get()->isValueDependent() &&
           Result.get()->EvaluateAsBooleanCondition(Value, S.Context) && Value;
  }

public:
  SafeCxxSendSync(Sema &S, SourceLocation Loc)
      : S(S), Loc(Loc), InProgress(S.SafeCxxSendSyncInProgress) {}

  /// Whether an object seen through a borrow of the class \p T may be of a
  /// derived class that isn't send, or sync if \p Sync, while T doesn't say
  /// that they all are: virtual functions reach the derived class's members.
  bool mayHideDerived(QualType T, bool Sync) {
    const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
    if (!RD || !S.isCompleteType(Loc, T))
      return false;
    RD = RD->getDefinition();
    if (!RD->isPolymorphic() || RD->isEffectivelyFinal())
      return false;
    return !(Sync ? RD->hasAttr<SafeCxxSyncAttr>()
                  : RD->hasAttr<SafeCxxSendAttr>());
  }

  bool get(QualType T, bool Sync) {
    ASTContext &Context = S.Context;
    T = Context.getCanonicalType(T);
    if (T->isDependentType())
      return false;
    // A borrow may be shared if what it borrows may be shared. A shared borrow
    // may be sent if what it borrows may be shared, a mutable borrow if what
    // it borrows may be sent.
    if (const auto *BT = T->getAs<BorrowType>()) {
      QualType Pointee = BT->getPointeeType();
      Sync |= Pointee.isConstQualified();
      return !mayHideDerived(Pointee, Sync) && get(Pointee, Sync);
    }
    if (T->isPointerType() || T->isReferenceType())
      return T->getPointeeType()->isFunctionType();
    if (T->isMemberPointerType() || T->isBlockPointerType())
      return false;
    if (const ArrayType *AT = Context.getAsArrayType(T))
      return get(AT->getElementType(), Sync);
    if (const auto *Slice = T->getAs<SafeCxxSliceType>())
      return get(Slice->getElementType(), Sync);
    if (const auto *AT = T->getAs<AtomicType>())
      return get(AT->getValueType(), Sync);
    if (T->isFunctionType() || T->isBuiltinType() || T->isEnumeralType() ||
        T->isVectorType() || T->isAnyComplexType() || T->isBitIntType())
      return true;
    // A dyn type hides what the object is, so it says so itself.
    if (T->isSafeCxxDynType())
      return hasSafeCxxDynMarker(T->getAsCXXRecordDecl(), Sync);
    if (!T->isRecordType() || !S.isCompleteType(Loc, T))
      return false;

    const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
    if (!RD || !RD->hasDefinition())
      return false;
    RD = RD->getDefinition();
    const Expr *Cond = nullptr;
    bool HasAttr = false;
    if (Sync) {
      if (const auto *A = RD->getAttr<SafeCxxSyncAttr>()) {
        HasAttr = true;
        Cond = A->getCond();
      }
    } else if (const auto *A = RD->getAttr<SafeCxxSendAttr>()) {
      HasAttr = true;
      Cond = A->getCond();
    }
    const void *Key =
        llvm::PointerIntPair<const CXXRecordDecl *, 1, bool>(RD, Sync)
            .getOpaqueValue();
    if (HasAttr) {
      if (!Cond)
        return true;
      if (!Cond->isValueDependent()) {
        bool Value = false;
        return Cond->EvaluateAsBooleanCondition(Value, Context) && Value;
      }
      if (RD->isDependentContext())
        return false;
      if (!InProgress.insert(Key).second)
        return true;
      bool Result = evaluateDependentCondition(RD, Cond);
      InProgress.erase(Key);
      return Result;
    }

    if (!InProgress.insert(Key).second)
      return true;
    bool Result =
        llvm::all_of(RD->bases(),
                     [&](const CXXBaseSpecifier &B) {
                       return get(B.getType(), Sync);
                     }) &&
        llvm::all_of(RD->fields(),
                     [&](const FieldDecl *F) { return get(F->getType(), Sync); });
    InProgress.erase(Key);
    return Result;
  }
};
} // namespace

bool Sema::isSafeCxxConstructorSelf(Scope *S, SourceLocation Loc) {
  if (!isSafeCxxSafetyOn(Loc))
    return false;
  // Inside a lambda in the constructor, 'self' still names the object, as
  // 'this' does.
  const FunctionDecl *FD = getCurFunctionDecl(/*AllowLambda=*/false);
  if (!isa_and_nonnull<CXXConstructorDecl, CXXDestructorDecl>(FD))
    return false;
  LookupResult R(*this, &Context.Idents.get("self"), Loc,
                 LookupOrdinaryName);
  LookupName(R, S);
  return R.empty();
}

ExprResult Sema::BuildSafeCxxConstructorSelf(SourceLocation Loc) {
  ExprResult This = ActOnCXXThis(Loc);
  if (This.isInvalid())
    return ExprError();
  return CreateBuiltinUnaryOp(Loc, UO_Deref, This.get());
}

bool Sema::isSafeCxxSendOrSync(SourceLocation Loc, QualType T, bool Sync) {
  return SafeCxxSendSync(*this, Loc).get(T, Sync);
}

ExprResult Sema::ActOnSafeCxxTypeTraitSuffix(SourceLocation Loc, ParsedType T,
                                             IdentifierInfo *Trait,
                                             SourceLocation EndLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType Ty = GetTypeFromParser(T, &TSI);
  if (Ty.isNull())
    return ExprError();
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(Ty, Loc);

  if (Trait->isStr("string"))
    return BuildSafeCxxTypeName(TSI, SourceRange(Loc, EndLoc));

  // Circle's value traits 'T~is_xxx' mean 'std::is_xxx_v<T>'. They are built
  // on Clang's unary type traits, so no standard header is needed.
  std::optional<TypeTrait> Kind =
      llvm::StringSwitch<std::optional<TypeTrait>>(Trait->getName())
          .Case("is_send", UTT_IsSafeCxxSend)
          .Case("is_sync", UTT_IsSafeCxxSync)
          .Case("is_abstract", UTT_IsAbstract)
          .Case("is_aggregate", UTT_IsAggregate)
          .Case("is_arithmetic", UTT_IsArithmetic)
          .Case("is_array", UTT_IsArray)
          .Case("is_class", UTT_IsClass)
          .Case("is_compound", UTT_IsCompound)
          .Case("is_const", UTT_IsConst)
          .Case("is_empty", UTT_IsEmpty)
          .Case("is_enum", UTT_IsEnum)
          .Case("is_final", UTT_IsFinal)
          .Case("is_floating_point", UTT_IsFloatingPoint)
          .Case("is_function", UTT_IsFunction)
          .Case("is_fundamental", UTT_IsFundamental)
          .Case("is_integral", UTT_IsIntegral)
          .Case("is_lvalue_reference", UTT_IsLvalueReference)
          .Case("is_member_pointer", UTT_IsMemberPointer)
          .Case("is_object", UTT_IsObject)
          .Case("is_pointer", UTT_IsPointer)
          .Case("is_polymorphic", UTT_IsPolymorphic)
          .Case("is_reference", UTT_IsReference)
          .Case("is_rvalue_reference", UTT_IsRvalueReference)
          .Case("is_scalar", UTT_IsScalar)
          .Case("is_signed", UTT_IsSigned)
          .Case("is_standard_layout", UTT_IsStandardLayout)
          .Case("is_trivial", UTT_IsTrivial)
          .Case("is_trivially_copyable", UTT_IsTriviallyCopyable)
          .Case("is_trivially_destructible", UTT_IsTriviallyDestructible)
          .Case("is_union", UTT_IsUnion)
          .Case("is_unsigned", UTT_IsUnsigned)
          .Case("is_void", UTT_IsVoid)
          .Case("is_volatile", UTT_IsVolatile)
          .Default(std::nullopt);
  if (!Kind) {
    Diag(EndLoc, diag::err_safecxx_unknown_type_trait) << Trait;
    return ExprError();
  }
  return BuildTypeTrait(*Kind, Loc, {TSI}, EndLoc);
}

/// An ordinary (or UTF-8, \p UTF8) string literal with the text \p Text,
/// located at \p Loc.
static StringLiteral *buildSafeCxxStringLiteral(ASTContext &Context,
                                                StringRef Text, bool UTF8,
                                                SourceLocation Loc) {
  QualType CharTy =
      UTF8 && Context.getLangOpts().Char8 ? Context.Char8Ty : Context.CharTy;
  QualType Ty = Context.getStringLiteralArrayType(CharTy, Text.size());
  return StringLiteral::Create(
      Context, Text, UTF8 ? StringLiteralKind::UTF8 : StringLiteralKind::Ordinary,
      /*Pascal=*/false, Ty, Loc);
}

ExprResult Sema::BuildSafeCxxTypeName(TypeSourceInfo *T, SourceRange Range) {
  QualType Ty = T->getType();
  if (Ty->isDependentType() || Ty->containsUnexpandedParameterPack())
    return SafeCxxFormatExpr::CreateTypeName(Context, T, Range);
  // Circle prints the canonical type with its scopes and without a tag
  // keyword: 'ns::pair<int, unsigned long>', 'const int *' for an alias.
  PrintingPolicy Policy(Context.getPrintingPolicy());
  Policy.SuppressTagKeyword = true;
  Policy.FullyQualifiedName = true;
  Policy.PrintAsCanonical = true;
  std::string Name = Ty.getCanonicalType().getAsString(Policy);
  return buildSafeCxxStringLiteral(Context, Name, /*UTF8=*/false,
                                   Range.getBegin());
}

ExprResult Sema::BuildSafeCxxFormat(StringLiteral *Format, MultiExprArg Args,
                                    SourceRange Range) {
  for (Expr *Arg : Args)
    if (Arg->isTypeDependent() || Arg->isValueDependent() ||
        Arg->containsUnexpandedParameterPack())
      return SafeCxxFormatExpr::CreateFormat(Context, Format, Args, Range);

  if (!Format->isOrdinary() && !Format->isUTF8()) {
    Diag(Format->getBeginLoc(), diag::err_safecxx_format_string_kind)
        << Format->getSourceRange();
    return ExprError();
  }

  // The text of each argument.
  SmallVector<std::string, 4> Values;
  bool Invalid = false;
  for (Expr *Arg : Args) {
    if (const auto *Lit = dyn_cast<StringLiteral>(Arg->IgnoreParens());
        Lit && (Lit->isOrdinary() || Lit->isUTF8())) {
      Values.push_back(Lit->getString().str());
      continue;
    }
    QualType ArgTy = Arg->getType();
    if (!ArgTy->isIntegralOrUnscopedEnumerationType()) {
      Diag(Arg->getBeginLoc(), diag::err_safecxx_format_arg_type)
          << ArgTy << Arg->getSourceRange();
      Invalid = true;
      Values.emplace_back();
      continue;
    }
    llvm::APSInt Value;
    if (VerifyIntegerConstantExpression(Arg, &Value).isInvalid()) {
      Invalid = true;
      Values.emplace_back();
      continue;
    }
    if (ArgTy->isBooleanType())
      Values.push_back(Value.getBoolValue() ? "true" : "false");
    else
      Values.push_back(toString(Value, 10));
  }
  if (Invalid)
    return ExprError();

  // Replace the fields: '{}' takes the next argument, '{N}' the Nth; '{{'
  // and '}}' are literal braces.
  StringRef Text = Format->getString();
  std::string Result;
  unsigned NextArg = 0;
  SourceLocation Loc = Format->getBeginLoc();
  for (size_t I = 0, E = Text.size(); I != E; ++I) {
    char C = Text[I];
    if (C == '}') {
      if (I + 1 == E || Text[I + 1] != '}') {
        Diag(Loc, diag::err_safecxx_format_unmatched_brace) << "}";
        return ExprError();
      }
      Result += '}';
      ++I;
      continue;
    }
    if (C != '{') {
      Result += C;
      continue;
    }
    if (I + 1 != E && Text[I + 1] == '{') {
      Result += '{';
      ++I;
      continue;
    }
    size_t Close = Text.find('}', I + 1);
    if (Close == StringRef::npos) {
      Diag(Loc, diag::err_safecxx_format_unmatched_brace) << "{";
      return ExprError();
    }
    StringRef Field = Text.slice(I + 1, Close);
    unsigned Index = NextArg;
    if (Field.empty())
      ++NextArg;
    else if (Field.getAsInteger(10, Index)) {
      Diag(Loc, diag::err_safecxx_format_field)
          << Text.slice(I, Close + 1);
      return ExprError();
    }
    if (Index >= Values.size()) {
      Diag(Loc, diag::err_safecxx_format_missing_arg)
          << Index << unsigned(Values.size());
      return ExprError();
    }
    Result += Values[Index];
    I = Close;
  }
  return buildSafeCxxStringLiteral(Context, Result, Format->isUTF8(), Loc);
}

bool Sema::isSafeCxxImplDefined(SourceLocation Loc, QualType T) {
  const auto *RD = T->getAsCXXRecordDecl();
  if (!RD || !isSafeCxxImplRecord(RD))
    return false;
  // Every type whose structure allows it implements std2::send and
  // std2::sync.
  QualType Self;
  bool Sync;
  if (ClassTemplateDecl *Interface = getSafeCxxImplInterface(RD, Self);
      Interface && isSafeCxxSendSyncInterface(Interface, Sync) &&
      isSafeCxxSendOrSync(Loc, Self, Sync))
    return true;
  else if (Interface && Self->isSafeCxxDynType()) {
    // 'dyn I' implements I.
    const ClassTemplateDecl *Own =
        getSafeCxxDynInterface(Self->getAsCXXRecordDecl());
    if (Own && Own->getCanonicalDecl() == Interface->getCanonicalDecl())
      return defineSafeCxxDynImpl(
          cast<ClassTemplateSpecializationDecl>(T->getAsCXXRecordDecl()), Self,
          Interface, Loc);
  }
  // Instantiates a partial specialization that matches, without diagnosing
  // the primary template's missing definition.
  return isCompleteType(Loc, T) && !RD->isInvalidDecl();
}

ExprResult Sema::ActOnSafeCxxImplExpr(SourceLocation Loc, ParsedType Impl,
                                      SourceLocation EndLoc) {
  TypeSourceInfo *TSI = nullptr;
  QualType T = GetTypeFromParser(Impl, &TSI);
  if (T.isNull())
    return ExprError();
  if (!TSI)
    TSI = Context.getTrivialTypeSourceInfo(T, Loc);
  return BuildTypeTrait(UTT_IsSafeCxxImpl, Loc, {TSI}, EndLoc);
}

/// Makes \p SS the nested-name-specifier `ImplType::`.
static void makeSafeCxxImplQualifier(Sema &S, CXXScopeSpec &SS,
                                     QualType ImplType, SourceLocation NameLoc,
                                     SourceLocation CCLoc) {
  SS.Make(S.Context,
          S.Context.getTrivialTypeSourceInfo(ImplType, NameLoc)->getTypeLoc(),
          CCLoc);
}

ClassTemplateDecl *Sema::getSafeCxxStd2Interface(StringRef Name) {
  TranslationUnitDecl *TU = Context.getTranslationUnitDecl();
  for (NamedDecl *D : TU->lookup(&Context.Idents.get("std2"))) {
    auto *NS = dyn_cast<NamespaceDecl>(D);
    if (!NS)
      continue;
    for (NamedDecl *M : NS->lookup(&Context.Idents.get(Name)))
      if (auto *TD = dyn_cast<ClassTemplateDecl>(M); TD && isSafeCxxInterface(TD))
        return TD;
  }
  return nullptr;
}

bool Sema::isSafeCxxImplemented(QualType Self, ClassTemplateDecl *Interface,
                                SourceLocation Loc) {
  QualType ImplType = buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  return !ImplType.isNull() && isSafeCxxImplDefined(Loc, ImplType);
}

ExprResult Sema::BuildSafeCxxImplCall(QualType Self,
                                      ClassTemplateDecl *Interface,
                                      StringRef Name, MultiExprArg Args,
                                      SourceLocation Loc) {
  QualType ImplType = buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  if (ImplType.isNull())
    return ExprError();
  if (!isSafeCxxImplDefined(Loc, ImplType)) {
    Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface;
    return ExprError();
  }
  CXXScopeSpec SS;
  makeSafeCxxImplQualifier(*this, SS, ImplType, Loc, Loc);
  DeclarationNameInfo NameInfo(&Context.Idents.get(Name), Loc);
  ExprResult Fn = BuildQualifiedDeclarationNameExpr(
      SS, NameInfo, /*IsAddressOfOperand=*/false);
  if (Fn.isInvalid())
    return ExprError();
  return BuildCallExpr(/*Scope=*/nullptr, Fn.get(), Loc, Args, Loc);
}

bool Sema::isSafeCxxIteratorForRange(const CXXForRangeStmt *S) {
  const DeclStmt *Begin = S->getBeginStmt();
  const auto *Var =
      Begin && Begin->isSingleDecl() ? dyn_cast<VarDecl>(Begin->getSingleDecl())
                                     : nullptr;
  return Var && Var->getIdentifier() &&
         Var->getName().starts_with("__iter");
}

bool Sema::BuildSafeCxxInterfaceQualifier(Scope *S, IdentifierInfo *Name,
                                          SourceLocation NameLoc,
                                          SourceLocation CCLoc,
                                          QualType ObjectType,
                                          CXXScopeSpec &SS) {
  // The interface is found by ordinary lookup where the member access is
  // written; at instantiation the qualifier is already the impl.
  if (!S || !isSafeCxxSafetyOn(NameLoc))
    return false;
  // '.' on a borrow accesses the borrowed object.
  if (ObjectType->isBorrowType())
    ObjectType = ObjectType->getPointeeType();

  // A qualified name ('x.ns::I::f') is looked up in its namespace.
  // Otherwise a member of the object's class with that name hides the
  // interface.
  DeclContext *QualifierDC = nullptr;
  if (SS.isSet()) {
    QualifierDC = computeDeclContext(SS);
    // With a dependent object, 'ns::' is a dependent name, since it might
    // name a member of the object's class; it names the namespace found
    // where the member access is written.
    NestedNameSpecifier NNS = SS.getScopeRep();
    if (!QualifierDC && NNS.getKind() == NestedNameSpecifier::Kind::Type)
      if (const auto *DNT = dyn_cast<DependentNameType>(NNS.getAsType());
          DNT && !DNT->getQualifier()) {
        LookupResult NS(*this, DNT->getIdentifier(), NameLoc,
                        LookupNamespaceName);
        NS.suppressDiagnostics();
        LookupName(NS, S);
        QualifierDC = NS.getAsSingle<NamespaceDecl>();
      }
    if (!QualifierDC || !QualifierDC->isFileContext())
      return false;
  } else if (auto *RD = ObjectType->getAsCXXRecordDecl();
             RD && RD->hasDefinition() && !RD->isDependentContext()) {
    LookupResult Member(*this, Name, NameLoc, LookupNestedNameSpecifierName);
    Member.suppressDiagnostics();
    LookupQualifiedName(Member, RD);
    if (!Member.empty())
      return false;
  }

  LookupResult R(*this, Name, NameLoc, LookupOrdinaryName);
  R.suppressDiagnostics();
  if (QualifierDC)
    LookupQualifiedName(R, QualifierDC);
  else
    LookupName(R, S);
  auto *Interface = R.getAsSingle<ClassTemplateDecl>();
  if (!Interface || !isSafeCxxInterface(Interface))
    return false;

  QualType ImplType = buildSafeCxxImplType(
      *this, ObjectType.getUnqualifiedType(), TemplateName(Interface),
      NameLoc);
  if (ImplType.isNull())
    return false;
  SS.clear();
  makeSafeCxxImplQualifier(*this, SS, ImplType, NameLoc, CCLoc);
  return true;
}

void Sema::ActOnSafeCxxInterfaceTemplateQualifier(CXXScopeSpec &SS,
                                                  QualType ObjectType,
                                                  SourceLocation NameLoc,
                                                  SourceLocation CCLoc) {
  NestedNameSpecifier NNS = SS.getScopeRep();
  if (SS.isInvalid() || NNS.getKind() != NestedNameSpecifier::Kind::Type)
    return;
  TemplateName Interface =
      getSafeCxxInterfaceOfType(QualType(NNS.getAsType(), 0), NameLoc);
  if (Interface.isNull())
    return;
  // '.' on a borrow accesses the borrowed object.
  if (ObjectType->isBorrowType())
    ObjectType = ObjectType->getPointeeType();
  QualType ImplType = buildSafeCxxImplType(
      *this, ObjectType.getUnqualifiedType(), Interface, NameLoc);
  if (ImplType.isNull())
    return;
  SS.clear();
  makeSafeCxxImplQualifier(*this, SS, ImplType, NameLoc, CCLoc);
}

ExprResult Sema::BuildSafeCxxInterfaceConstraint(TemplateTypeParmDecl *Param,
                                                 TemplateName Interface,
                                                 SourceLocation Loc) {
  if (TemplateDecl *TD = Interface.getAsTemplateDecl();
      TD && !isSafeCxxInterface(TD))
    return ExprError();
  QualType Self = Context.getTemplateTypeParmType(
      Param->getDepth(), Param->getIndex(), Param->isParameterPack(), Param);
  QualType ImplType = buildSafeCxxImplType(*this, Self, Interface, Loc);
  if (ImplType.isNull())
    return ExprError();
  ExprResult Trait =
      BuildTypeTrait(UTT_IsSafeCxxImpl, Loc,
                     {Context.getTrivialTypeSourceInfo(ImplType, Loc)}, Loc);
  // Every type of a pack implements the interface: '(impl<Ts, I> && ...)'.
  if (Trait.isUsable() && Param->isParameterPack())
    return BuildCXXFoldExpr(/*Callee=*/nullptr, Loc, Trait.get(), BO_LAnd,
                            Loc, /*RHS=*/nullptr, Loc,
                            /*NumExpansions=*/std::nullopt);
  return Trait;
}

bool Sema::RequireSafeCxxImplDefined(SourceLocation Loc, const Decl *D,
                                     SourceRange Range) {
  const auto *Impl = dyn_cast_or_null<CXXRecordDecl>(D);
  QualType Self;
  ClassTemplateDecl *Interface =
      Impl ? getSafeCxxImplInterface(Impl, Self) : nullptr;
  if (!Interface || Impl->isDependentContext() ||
      isSafeCxxImplDefined(Loc, Context.getCanonicalTagType(Impl)))
    return false;
  Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface << Range;
  return true;
}

CXXRecordDecl *Sema::getSafeCxxImplQualifier(const CXXScopeSpec &SS) {
  if (!SS.isSet() || SS.isInvalid() || isDependentScopeSpecifier(SS))
    return nullptr;
  auto *RD = dyn_cast_or_null<CXXRecordDecl>(computeDeclContext(SS));
  return RD && isSafeCxxImplRecord(RD) ? RD : nullptr;
}

ExprResult Sema::BuildSafeCxxImplMemberReference(
    Expr *Base, SourceLocation OpLoc, bool IsArrow, CXXScopeSpec &SS,
    SourceLocation TemplateKWLoc, CXXRecordDecl *Impl,
    const DeclarationNameInfo &NameInfo,
    const TemplateArgumentListInfo *TemplateArgs, const Scope *S) {
  QualType BaseType = Base->getType();
  if (IsArrow) {
    if (!BaseType->isPointerType() && !BaseType->isBorrowType()) {
      Diag(OpLoc, diag::err_typecheck_member_reference_arrow)
          << BaseType << Base->getSourceRange();
      return ExprError();
    }
    // The base of an arrow is the pointer's value.
    ExprResult Converted = DefaultFunctionArrayLvalueConversion(Base);
    if (Converted.isInvalid())
      return ExprError();
    Base = Converted.get();
  }

  if (RequireSafeCxxImplDefined(NameInfo.getLoc(), Impl, SS.getRange()))
    return ExprError();

  LookupResult R(*this, NameInfo, LookupMemberName);
  LookupQualifiedName(R, Impl);
  if (R.isAmbiguous())
    return ExprError();
  if (R.empty()) {
    Diag(NameInfo.getLoc(), diag::err_no_member)
        << NameInfo.getName() << Impl << SS.getRange();
    return ExprError();
  }
  return BuildMemberReferenceExpr(Base, BaseType, OpLoc, IsArrow, SS,
                                  TemplateKWLoc,
                                  /*FirstQualifierInScope=*/nullptr, R,
                                  TemplateArgs, S,
                                  /*SuppressQualifierCheck=*/true);
}

ExprResult Sema::BuildSafeCxxSelfInterfaceMemberReference(
    Expr *Base, SourceLocation OpLoc, bool IsArrow,
    SourceLocation TemplateKWLoc, const DeclarationNameInfo &NameInfo,
    const TemplateArgumentListInfo *TemplateArgs, const Scope *S) {
  QualType ObjectType = Base->getType();
  if (IsArrow)
    ObjectType = ObjectType->getPointeeType();
  if (ObjectType.isNull())
    return ExprEmpty();
  // The members of 'dyn I' are I's methods, everywhere.
  bool IsDyn = ObjectType->isSafeCxxDynType();
  QualType Self;
  ClassTemplateDecl *Interface = nullptr;
  if (IsDyn) {
    Self = ObjectType.getUnqualifiedType();
    Interface = getSafeCxxDynInterface(ObjectType->getAsCXXRecordDecl());
    if (!Interface)
      return ExprEmpty();
  } else {
    // Only in a method of an interface instantiated for X, on an object of
    // type X.
    auto *Method = dyn_cast_or_null<CXXMethodDecl>(
        getCurFunctionDecl(/*AllowLambda=*/true));
    auto *Spec = Method ? dyn_cast<ClassTemplateSpecializationDecl>(
                              Method->getParent())
                        : nullptr;
    if (!Spec || !isSafeCxxInterface(Spec->getSpecializedTemplate()))
      return ExprEmpty();
    const TemplateArgumentList &Args = Spec->getTemplateArgs();
    if (Args.size() != 1 || Args[0].getKind() != TemplateArgument::Type)
      return ExprEmpty();
    Self = Args[0].getAsType();
    if (!Context.hasSameUnqualifiedType(ObjectType, Self))
      return ExprEmpty();
    Interface = Spec->getSpecializedTemplate();
  }

  SourceLocation Loc = NameInfo.getLoc();
  // In a template, a destructor call on a type parameter can name one.
  if (IsDyn && NameInfo.getName().getNameKind() ==
                   DeclarationName::CXXDestructorName) {
    RequireCompleteType(Loc, ObjectType, diag::err_incomplete_member_access);
    return ExprError();
  }
  QualType ImplType = buildSafeCxxImplType(*this, Self, TemplateName(Interface), Loc);
  if (ImplType.isNull() || !isSafeCxxImplDefined(Loc, ImplType)) {
    if (!IsDyn)
      return ExprEmpty();
    // The interface was incomplete, or not usable, where the type was named.
    if (checkSafeCxxDynInterface(Interface, Loc, /*Diagnose=*/true))
      Diag(Loc, diag::err_safecxx_not_implemented) << Self << Interface;
    return ExprError();
  }
  auto *Impl = ImplType->getAsCXXRecordDecl();
  LookupResult R(*this, NameInfo, LookupMemberName);
  LookupQualifiedName(R, Impl);
  if (R.isAmbiguous())
    return ExprEmpty();
  if (R.empty()) {
    if (!IsDyn)
      return ExprEmpty();
    Diag(Loc, diag::err_no_member) << NameInfo.getName() << ObjectType;
    return ExprError();
  }
  CXXScopeSpec SS;
  makeSafeCxxImplQualifier(*this, SS, ImplType, Loc, Loc);
  if (IsArrow) {
    ExprResult Converted = DefaultFunctionArrayLvalueConversion(Base);
    if (Converted.isInvalid())
      return ExprError();
    Base = Converted.get();
  }
  return BuildMemberReferenceExpr(Base, Base->getType(), OpLoc, IsArrow, SS,
                                  TemplateKWLoc,
                                  /*FirstQualifierInScope=*/nullptr, R,
                                  TemplateArgs, S,
                                  /*SuppressQualifierCheck=*/true);
}

bool Sema::LookupSafeCxxInterfaceDefault(LookupResult &R,
                                         CXXRecordDecl *Impl) {
  QualType Self;
  ClassTemplateDecl *Interface = getSafeCxxImplInterface(Impl, Self);
  if (!Interface || Impl->isDependentContext() ||
      !Impl->isCompleteDefinition() || Impl->isBeingDefined())
    return false;
  // Only methods have defaults; an associated type the impl lacks is not
  // looked for in the interface, whose alias names the impl's.
  if (R.getLookupKind() != LookupOrdinaryName &&
      R.getLookupKind() != LookupMemberName)
    return false;

  SourceLocation Loc = R.getNameLoc();
  QualType InterfaceType =
      buildSafeCxxInterfaceType(*this, Interface, Self, Loc);
  if (InterfaceType.isNull() || !isCompleteType(Loc, InterfaceType))
    return false;
  auto *InterfaceRD = InterfaceType->getAsCXXRecordDecl();
  for (NamedDecl *ND : InterfaceRD->lookup(R.getLookupName())) {
    if (!ND->isInIdentifierNamespace(R.getIdentifierNamespace()))
      continue;
    if (const FunctionDecl *FD = ND->getAsFunction();
        FD && isa<CXXMethodDecl>(FD) && isSafeCxxInterfaceDefault(FD))
      R.addDecl(ND);
  }
  if (R.empty())
    return false;
  R.resolveKind();
  R.setNamingClass(InterfaceRD);
  return true;
}

//===----------------------------------------------------------------------===//
// Rust portability
//===----------------------------------------------------------------------===//

namespace {
/// The constructs with no Rust equivalent (RUST_MAPPING.md), in the order of
/// warn_safecxx_not_rust_portable's selects.
enum class NonPortable : unsigned {
  BaseClass,
  VirtualFunction,
  Overload,
  DefaultArgument,
  ConvertingConstructor,
  ConversionOperator,
  Throw,
  Try,
  Reference,
  UnconstrainedTemplate,
  Goto,
  Friend,
  MutableMember,
  GlobalVariable,
  StaticLocal,
  Relocation,
  Union,
  VariadicTemplate,
};

/// Whether \p St applies an operation to a value of a template type parameter
/// that only the argument's type can resolve: a member access or an
/// operator, which a Rust generic needs a trait bound for.
bool usesTemplateTypeOperation(const Stmt *St) {
  if (!St)
    return false;
  auto IsParamTyped = [](const Expr *E) {
    if (!E)
      return false;
    QualType T = E->getType().getNonReferenceType();
    if (const auto *BT = T->getAs<BorrowType>())
      T = BT->getPointeeType();
    return T->isTemplateTypeParmType();
  };
  if (isa<CXXDependentScopeMemberExpr>(St))
    return true;
  if (const auto *BO = dyn_cast<BinaryOperator>(St);
      BO && BO->isTypeDependent() &&
      (IsParamTyped(BO->getLHS()) || IsParamTyped(BO->getRHS())))
    return true;
  if (const auto *UO = dyn_cast<UnaryOperator>(St);
      UO && UO->isTypeDependent() && IsParamTyped(UO->getSubExpr()))
    return true;
  if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(St);
      OCE && OCE->isTypeDependent() &&
      llvm::any_of(OCE->arguments(), IsParamTyped))
    return true;
  for (const Stmt *Child : St->children())
    if (usesTemplateTypeOperation(Child))
      return true;
  return false;
}

class RustPortabilityChecker
    : public RecursiveASTVisitor<RustPortabilityChecker> {
  using Base = RecursiveASTVisitor<RustPortabilityChecker>;

public:
  struct Finding {
    NonPortable Kind;
    SourceLocation Loc;
  };

  /// For the port report: the functions and classes in code with the
  /// safety feature, by canonical declaration, and what each has that
  /// doesn't port; mutable globals are listed with their findings.
  llvm::SetVector<const FunctionDecl *> Functions;
  llvm::SetVector<const CXXRecordDecl *> Records;
  llvm::SetVector<const VarDecl *> Globals;
  llvm::DenseMap<const Decl *, SmallVector<Finding, 2>> Findings;

private:
  Sema &S;
  bool Diagnose;
  bool Collect;
  /// The innermost function or class whose declaration is being walked.
  const Decl *Owner = nullptr;

  bool isChecked(SourceLocation Loc) const {
    return Loc.isValid() && !S.getSourceManager().isInSystemHeader(Loc) &&
           S.isSafeCxxSafetyOn(Loc);
  }

  void report(SourceLocation Loc, NonPortable K,
              const Decl *For = nullptr) {
    if (!isChecked(Loc))
      return;
    if (Diagnose)
      S.Diag(Loc, diag::warn_safecxx_not_rust_portable) << unsigned(K);
    if (Collect && (For || Owner))
      Findings[For ? For : Owner].push_back({K, Loc});
  }

  static const Decl *ownerOf(const Decl *D) {
    if (const auto *FTD = dyn_cast<FunctionTemplateDecl>(D))
      D = FTD->getTemplatedDecl();
    else if (const auto *CTD = dyn_cast<ClassTemplateDecl>(D))
      D = CTD->getTemplatedDecl();
    if (isa<FunctionDecl, CXXRecordDecl>(D))
      return D->getCanonicalDecl();
    return nullptr;
  }

  /// Interfaces and impls are the dialect's traits; closures are Rust's.
  static bool isPortableRecord(const DeclContext *DC) {
    const auto *RD = dyn_cast_or_null<CXXRecordDecl>(DC);
    return RD && (RD->isLambda() || isSafeCxxInterface(RD) ||
                  isSafeCxxImplRecord(RD));
  }

  /// Whether the function's name has other functions in its scope.
  static bool isOverloaded(const FunctionDecl *FD) {
    DeclarationName Name = FD->getDeclName();
    if (!Name.isIdentifier())
      return false;
    llvm::SmallPtrSet<const Decl *, 4> Distinct;
    for (const NamedDecl *ND :
         FD->getDeclContext()->getRedeclContext()->lookup(Name)) {
      ND = ND->getUnderlyingDecl();
      if (const auto *FTD = dyn_cast<FunctionTemplateDecl>(ND))
        Distinct.insert(FTD->getCanonicalDecl());
      else if (const auto *Fn = dyn_cast<FunctionDecl>(ND))
        Distinct.insert(Fn->getDescribedFunctionTemplate()
                            ? static_cast<const Decl *>(
                                  Fn->getDescribedFunctionTemplate()
                                      ->getCanonicalDecl())
                            : Fn->getCanonicalDecl());
    }
    return Distinct.size() > 1;
  }

public:
  RustPortabilityChecker(Sema &S, bool Diagnose, bool Collect)
      : S(S), Diagnose(Diagnose), Collect(Collect) {}

  bool shouldVisitImplicitCode() const { return false; }
  bool shouldVisitTemplateInstantiations() const { return false; }

  bool TraverseDecl(Decl *D) {
    if (!D || D->isImplicit())
      return true;
    const Decl *Saved = Owner;
    if (const Decl *O = ownerOf(D))
      Owner = O;
    bool Result = Base::TraverseDecl(D);
    Owner = Saved;
    return Result;
  }

  bool VisitCXXRecordDecl(CXXRecordDecl *RD) {
    if (Collect && RD->isThisDeclarationADefinition() && !RD->isLambda() &&
        !isSafeCxxInterface(RD) && !isSafeCxxImplRecord(RD) &&
        isChecked(RD->getLocation()))
      Records.insert(cast<CXXRecordDecl>(RD->getCanonicalDecl()));
    if (!RD->isThisDeclarationADefinition() || RD->isLambda() ||
        RD->isChoice() || isSafeCxxInterface(RD) || isSafeCxxImplRecord(RD))
      return true;
    if (RD->isUnion() && !cast<Decl>(RD->getDeclContext())->isImplicit() &&
        !(isa<TagDecl>(RD->getDeclContext()) &&
          cast<TagDecl>(RD->getDeclContext())->isChoice()))
      report(RD->getLocation(), NonPortable::Union);
    if (RD->getNumBases())
      report(RD->bases_begin()->getBeginLoc(), NonPortable::BaseClass);
    return true;
  }

  bool VisitFunctionDecl(FunctionDecl *FD) {
    if (isa<CXXDeductionGuideDecl>(FD))
      return true;
    if (Collect && isChecked(FD->getLocation()) &&
        !(isa<CXXMethodDecl>(FD) && cast<CXXMethodDecl>(FD)->getParent()->isLambda()) &&
        !isSafeCxxInterface(dyn_cast<Decl>(FD->getDeclContext())))
      Functions.insert(FD->getCanonicalDecl());
    // A user-defined relocation is reported where its body is.
    if (FD->getOverloadedOperator() == OO_Rel &&
        FD->doesThisDeclarationHaveABody() && !FD->isDefaulted() &&
        !FD->isDeleted() && !FD->hasAttr<SafeCxxSpecialDefinitionAttr>())
      report(FD->getLocation(), NonPortable::Relocation);
    if (!FD->isFirstDecl())
      return true;
    const DeclContext *Parent = FD->getDeclContext();
    bool InLambda = isa<CXXRecordDecl>(Parent) &&
                    cast<CXXRecordDecl>(Parent)->isLambda();
    bool InDialectRecord = isPortableRecord(Parent) && !InLambda;

    for (const ParmVarDecl *P : FD->parameters()) {
      if (P->hasDefaultArg() && !P->hasInheritedDefaultArg())
        report(P->getLocation(), NonPortable::DefaultArgument);
    }

    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    bool CopyOrMove =
        MD && (MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator() ||
               (isa<CXXConstructorDecl>(MD) &&
                cast<CXXConstructorDecl>(MD)->isCopyOrMoveConstructor()));
    if (!CopyOrMove && !InDialectRecord) {
      for (const ParmVarDecl *P : FD->parameters())
        if (P->getType()->isReferenceType())
          report(P->getLocation(), NonPortable::Reference);
      if (FD->getReturnType()->isReferenceType())
        report(FD->getLocation(), NonPortable::Reference);
    }

    if (InLambda || InDialectRecord)
      return true;
    if (MD && MD->isVirtual())
      report(MD->getLocation(), NonPortable::VirtualFunction);
    if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
        Ctor && !Ctor->isExplicit() && !Ctor->isCopyOrMoveConstructor() &&
        Ctor->isConvertingConstructor(/*AllowExplicit=*/false) &&
        Ctor->getMinRequiredArguments() <= 1 && Ctor->getNumParams() >= 1)
      report(Ctor->getLocation(), NonPortable::ConvertingConstructor);
    if (const auto *Conv = dyn_cast<CXXConversionDecl>(FD);
        Conv && !Conv->isExplicit())
      report(Conv->getLocation(), NonPortable::ConversionOperator);
    if (!isa<CXXConstructorDecl>(FD) && isOverloaded(FD))
      report(FD->getLocation(), NonPortable::Overload);
    return true;
  }

  bool VisitFunctionTemplateDecl(FunctionTemplateDecl *FTD) {
    if (!FTD->isFirstDecl() || isPortableRecord(FTD->getDeclContext()))
      return true;
    const TemplateParameterList *TPL = FTD->getTemplateParameters();
    if (TPL->hasParameterPack())
      report(FTD->getLocation(), NonPortable::VariadicTemplate);
    const FunctionDecl *FD = FTD->getTemplatedDecl();
    bool Constrained = TPL->getRequiresClause() ||
                       FD->getTrailingRequiresClause() ||
                       llvm::any_of(*TPL, [](const NamedDecl *P) {
                         const auto *TTP = dyn_cast<TemplateTypeParmDecl>(P);
                         return TTP && TTP->hasTypeConstraint();
                       });
    if (!Constrained && FD->hasBody() &&
        usesTemplateTypeOperation(FD->getBody()))
      report(FTD->getLocation(), NonPortable::UnconstrainedTemplate);
    return true;
  }

  bool VisitClassTemplateDecl(ClassTemplateDecl *CTD) {
    if (CTD->isFirstDecl() && !isSafeCxxInterface(CTD) &&
        CTD->getTemplateParameters()->hasParameterPack())
      report(CTD->getLocation(), NonPortable::VariadicTemplate);
    return true;
  }

  bool VisitFieldDecl(FieldDecl *FD) {
    if (FD->isMutable())
      report(FD->getLocation(), NonPortable::MutableMember);
    return true;
  }

  bool VisitVarDecl(VarDecl *VD) {
    if (isa<ParmVarDecl>(VD) || !VD->isFirstDecl() || VD->isConstexpr() ||
        VD->getType().isConstQualified())
      return true;
    if (VD->isStaticLocal()) {
      report(VD->getLocation(), NonPortable::StaticLocal);
    } else if (VD->hasGlobalStorage()) {
      report(VD->getLocation(), NonPortable::GlobalVariable, VD);
      if (Collect && isChecked(VD->getLocation()))
        Globals.insert(VD);
    }
    return true;
  }

  bool VisitFriendDecl(FriendDecl *FD) {
    report(FD->getLocation(), NonPortable::Friend);
    return true;
  }

  bool VisitCXXThrowExpr(CXXThrowExpr *E) {
    report(E->getThrowLoc(), NonPortable::Throw);
    return true;
  }

  bool VisitCXXTryStmt(CXXTryStmt *St) {
    report(St->getTryLoc(), NonPortable::Try);
    return true;
  }

  bool VisitGotoStmt(GotoStmt *St) {
    report(St->getGotoLoc(), NonPortable::Goto);
    return true;
  }

  bool VisitIndirectGotoStmt(IndirectGotoStmt *St) {
    report(St->getGotoLoc(), NonPortable::Goto);
    return true;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Rust port report (-fsafecxx-port-report)
//===----------------------------------------------------------------------===//

namespace {
/// The report's name for each NonPortable kind, and a description.
const char *const NonPortableIds[] = {
    "base_class",         "virtual_function",
    "overload",           "default_argument",
    "converting_constructor", "conversion_operator",
    "throw",              "try",
    "reference",          "unconstrained_template",
    "goto",               "friend",
    "mutable_member",     "global_variable",
    "static_local",       "relocation",
    "union",              "variadic_template",
};
const char *const NonPortableDescriptions[] = {
    "a base class",
    "a virtual function",
    "an overloaded function",
    "a default argument",
    "an implicit converting constructor",
    "an implicit conversion operator",
    "a throw expression",
    "a try statement",
    "a C++ reference in a function signature",
    "a template whose type parameters have no interface constraints",
    "a goto statement",
    "a friend declaration",
    "a 'mutable' member",
    "a mutable global variable",
    "a mutable static local variable",
    "a user-defined relocation",
    "a union",
    "a variadic template",
};
static_assert(std::size(NonPortableIds) ==
                  unsigned(NonPortable::VariadicTemplate) + 1 &&
              std::size(NonPortableDescriptions) == std::size(NonPortableIds));

/// Writes the report: each function and class in code with the safety
/// feature, whether it can be ported to Rust (RUST_MAPPING.md), and the
/// Rust form of each signature.
class PortReportWriter {
  ASTContext &Ctx;
  const SourceManager &SM;
  const RustPortabilityChecker &Checker;
  llvm::json::OStream &J;

  /// The lifetime parameters of the function or class whose signature is
  /// being written, to name lifetime arguments.
  const FunctionLifetimeInfo *Info = nullptr;
  std::optional<ArrayRef<const IdentifierInfo *>> ClassNames;

  /// The most types one Rust type spelling visits.
  static constexpr unsigned MaxTypeNodes = 256;
  unsigned Depth = 0;
  unsigned Nodes = 0;

public:
  PortReportWriter(Sema &S, const RustPortabilityChecker &Checker,
                   llvm::json::OStream &J)
      : Ctx(S.Context), SM(S.getSourceManager()), Checker(Checker),
        J(J) {}

  std::string location(SourceLocation Loc) const {
    PresumedLoc P = SM.getPresumedLoc(SM.getExpansionLoc(Loc));
    if (P.isInvalid())
      return "";
    return (llvm::Twine(P.getFilename()) + ":" + llvm::Twine(P.getLine()) +
            ":" + llvm::Twine(P.getColumn()))
        .str();
  }

  std::string functionLifetimeName(unsigned Index) const {
    if (Info && Index < Info->getNumParams())
      if (const IdentifierInfo *II = Info->getParamName(Index))
        return "'" + II->getName().str();
    return "'l" + std::to_string(Index);
  }

  std::string lifetimeName(const LifetimeArg &A) const {
    switch (A.getKind()) {
    case LifetimeArg::Static:
      return "'static";
    case LifetimeArg::FunctionParam:
      if (A.getDepth() == 0)
        return functionLifetimeName(A.getIndex());
      break;
    case LifetimeArg::ClassParam:
      if (ClassNames && A.getIndex() < ClassNames->size() &&
          (*ClassNames)[A.getIndex()])
        return "'" + (*ClassNames)[A.getIndex()]->getName().str();
      return "'c" + std::to_string(A.getIndex());
    default:
      break;
    }
    return "'_";
  }

  /// The Rust spelling of \p T, taking the lifetime arguments of its
  /// positions (in ASTContext::collectLifetimeArgs order) from \p Args.
  std::string rustType(QualType T, ArrayRef<LifetimeArg> &Args) {
    auto Next = [&]() -> std::optional<LifetimeArg> {
      if (Args.empty())
        return std::nullopt;
      LifetimeArg A = Args.front();
      Args = Args.drop_front();
      return A;
    };
    auto RefPrefix = [&](std::optional<LifetimeArg> A, bool Const) {
      std::string L = A ? lifetimeName(*A) : "'_";
      std::string Out = "&";
      if (L != "'_")
        Out += L + " ";
      if (!Const)
        Out += "mut ";
      return Out;
    };
    // Each spelling is bounded: types built by repeated template arguments
    // grow exponentially when spelled out.
    if (Depth == 0)
      Nodes = 0;
    if (T.isNull() || ++Nodes > MaxTypeNodes)
      return "?";
    llvm::SaveAndRestore<unsigned> Nest(Depth, Depth + 1);
    if (T->isVoidType())
      return "()";
    if (const auto *TTP = T->getAs<TemplateTypeParmType>())
      if (const IdentifierInfo *II = TTP->getIdentifier())
        return II->getName().str();
    if (const auto *BT = T->getAs<BorrowType>()) {
      std::optional<LifetimeArg> Own = Next();
      QualType P = BT->getPointeeType();
      std::string Prefix = RefPrefix(Own, P.isConstQualified());
      return Prefix + rustType(P.getUnqualifiedType(), Args);
    }
    if (const auto *PT = T->getAs<PointerType>()) {
      QualType P = PT->getPointeeType();
      if (const auto *FPT = P->getAs<FunctionProtoType>()) {
        ArrayRef<LifetimeArg> None;
        std::string Out = "fn(";
        for (unsigned I = 0; I != FPT->getNumParams(); ++I) {
          if (I)
            Out += ", ";
          Out += rustType(FPT->getParamType(I), None);
        }
        Out += ")";
        if (!FPT->getReturnType()->isVoidType())
          Out += " -> " + rustType(FPT->getReturnType(), None);
        return Out;
      }
      return std::string(P.isConstQualified() ? "*const " : "*mut ") +
             rustType(P.getUnqualifiedType(), Args);
    }
    if (const auto *RT = T->getAs<ReferenceType>()) {
      QualType P = RT->getPointeeType();
      return RefPrefix(std::nullopt, P.isConstQualified()) +
             rustType(P.getUnqualifiedType(), Args);
    }
    QualType Elt;
    uint64_t Length;
    if (Ctx.getSafeCxxArrayElements(T, Elt, Length))
      return "[" + rustType(Elt.getUnqualifiedType(), Args) + "; " +
             std::to_string(Length) + "]";
    if (T->isSafeCxxSliceType())
      return "[" +
             rustType(Ctx.getSafeCxxSliceElementType(T).getUnqualifiedType(),
                      Args) +
             "]";
    if (const auto *BT = T->getAs<BuiltinType>()) {
      if (BT->isBooleanType())
        return "bool";
      if (BT->getKind() == BuiltinType::Float)
        return "f32";
      if (BT->isFloatingPoint())
        return "f64";
      if (BT->isNullPtrType())
        return "*const ()";
      if (BT->isInteger())
        return (BT->isSignedInteger() ? "i" : "u") +
               std::to_string(Ctx.getTypeSize(T));
      return "?";
    }
    if (const auto *ET = T->getAs<EnumType>())
      return ET->getDecl()->getQualifiedNameAsString();
    if (const auto *RD = T->getAsCXXRecordDecl())
      return rustRecord(RD, Args);
    return "?";
  }

  std::string rustRecord(const CXXRecordDecl *RD, ArrayRef<LifetimeArg> &Args) {
    unsigned N = Ctx.getNumClassLifetimeParams(RD);
    unsigned NumNamed = 0;
    if (auto Named = Ctx.getClassLifetimeParams(RD))
      NumNamed = Named->size();
    ArrayRef<LifetimeArg> Mine = Args.take_front(N);
    Args = Args.drop_front(std::min<size_t>(N, Args.size()));
    std::vector<std::string> Lifetimes;
    for (unsigned I = 0; I != NumNamed && I < Mine.size(); ++I)
      Lifetimes.push_back(lifetimeName(Mine[I]));
    // The invented lifetimes are those of the type arguments, in order.
    ArrayRef<LifetimeArg> Invented = Mine.drop_front(std::min<size_t>(NumNamed, Mine.size()));
    std::vector<std::string> TypeArgs;
    if (const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD))
      for (const TemplateArgument &A : Spec->getTemplateArgs().asArray()) {
        auto AddType = [&](const TemplateArgument &Arg) {
          if (Arg.getKind() == TemplateArgument::Type)
            TypeArgs.push_back(rustType(Arg.getAsType(), Invented));
        };
        if (A.getKind() == TemplateArgument::Pack)
          for (const TemplateArgument &P : A.pack_elements())
            AddType(P);
        else
          AddType(A);
      }
    auto Generic = [&](StringRef Name) {
      std::vector<std::string> All = Lifetimes;
      All.insert(All.end(), TypeArgs.begin(), TypeArgs.end());
      if (All.empty())
        return Name.str();
      return (Name + "<" + llvm::join(All, ", ") + ">").str();
    };

    const auto *NS = dyn_cast<NamespaceDecl>(RD->getDeclContext());
    if (NS && NS->getName() == "std2") {
      StringRef Name = RD->getName();
      std::string L = Lifetimes.empty() ? "'_" : Lifetimes.front();
      auto Arg = [&](unsigned I) {
        return I < TypeArgs.size() ? TypeArgs[I] : std::string("?");
      };
      if (Name == "tuple")
        return TypeArgs.size() == 1 ? "(" + TypeArgs[0] + ",)"
                                    : "(" + llvm::join(TypeArgs, ", ") + ")";
      if (Name == "basic_string_view")
        return "&" + (L == "'_" ? std::string() : L + " ") + "str";
      if (Name == "string_constant")
        return "&'static str";
      if (Name == "basic_string")
        return "String";
      if (Name == "thread")
        return "std::thread::JoinHandle<()>";
      if (Name == "atomic") {
        std::string Inner = Arg(0);
        if (!Inner.empty())
          Inner[0] = llvm::toUpper(Inner[0]);
        return "std::sync::atomic::Atomic" + Inner;
      }
      if (Name == "slice_iterator")
        return "std::slice::Iter<" + L + ", " + Arg(0) + ">";
      // The default order and hash of a container are its key type's own in
      // Rust. One with an order of its own has no counterpart there.
      static const std::pair<const char *, const char *> Keyed[] = {
          {"map", "std::collections::BTreeMap"},
          {"set", "std::collections::BTreeSet"},
          {"unordered_map", "std::collections::HashMap"},
          {"unordered_set", "std::collections::HashSet"},
      };
      for (auto [Cxx, Rust] : Keyed)
        if (Name == Cxx && (TypeArgs.back() == "std2::less<" + Arg(0) + ">" ||
                            TypeArgs.back() == "std2::hash<" + Arg(0) + ">")) {
          TypeArgs.pop_back();
          return Generic(Rust);
        }
      static const std::pair<const char *, const char *> Simple[] = {
          {"box", "Box"},
          {"vector", "Vec"},
          {"optional", "Option"},
          {"expected", "Result"},
          {"rc", "std::rc::Rc"},
          {"arc", "std::sync::Arc"},
          {"cell", "std::cell::Cell"},
          {"ref_cell", "std::cell::RefCell"},
          {"unsafe_cell", "std::cell::UnsafeCell"},
          {"mutex", "std::sync::Mutex"},
          {"shared_mutex", "std::sync::RwLock"},
          {"manually_drop", "std::mem::ManuallyDrop"},
      };
      for (auto [Cxx, Rust] : Simple)
        if (Name == Cxx)
          return Generic(Rust);
    }
    return Generic(RD->getQualifiedNameAsString());
  }

  void writeFindings(const Decl *D) {
    J.attributeBegin("reasons");
    J.arrayBegin();
    auto It = Checker.Findings.find(D);
    if (It != Checker.Findings.end())
      for (const RustPortabilityChecker::Finding &F : It->second) {
        J.objectBegin();
        J.attribute("kind", NonPortableIds[unsigned(F.Kind)]);
        J.attribute("message", NonPortableDescriptions[unsigned(F.Kind)]);
        J.attribute("location", location(F.Loc));
        J.objectEnd();
      }
    J.arrayEnd();
    J.attributeEnd();
  }

  bool hasFindings(const Decl *D) const {
    auto It = Checker.Findings.find(D);
    return It != Checker.Findings.end() && !It->second.empty();
  }

  void writeFunction(const FunctionDecl *Canon) {
    const FunctionDecl *FD = Canon;
    if (const FunctionDecl *Def = Canon->getDefinition())
      FD = Def;
    const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
    const auto *MD = dyn_cast<CXXMethodDecl>(FD);
    Info = FPT ? FPT->getLifetimeInfo() : nullptr;
    ClassNames = MD ? Ctx.getClassLifetimeParams(MD->getParent())
                    : std::nullopt;

    J.objectBegin();
    J.attribute("name", FD->getQualifiedNameAsString());
    J.attribute("location", location(FD->getLocation()));
    const char *Kind = "function";
    if (isa<CXXConstructorDecl>(FD))
      Kind = "constructor";
    else if (isa<CXXDestructorDecl>(FD))
      Kind = "destructor";
    else if (isa<CXXConversionDecl>(FD))
      Kind = "conversion";
    else if (FD->isOverloadedOperator())
      Kind = "operator";
    else if (MD)
      Kind = MD->isStatic() ? "associated_function" : "method";
    J.attribute("kind", Kind);
    if (MD)
      J.attribute("class", MD->getParent()->getQualifiedNameAsString());
    if (MD && isSafeCxxImplRecord(MD->getParent()))
      J.attribute("impl", true);
    J.attribute("safe", FPT && FPT->isSafe());
    J.attribute("defined", FD->isThisDeclarationADefinition());
    J.attribute("portable", !hasFindings(Canon));
    writeFindings(Canon);

    // Generics and lifetimes.
    J.attributeBegin("generics");
    J.arrayBegin();
    if (const FunctionTemplateDecl *FTD = FD->getDescribedFunctionTemplate())
      for (const NamedDecl *P : *FTD->getTemplateParameters())
        J.value(P->getName());
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("lifetimes");
    J.arrayBegin();
    if (Info)
      for (unsigned I = 0; I != Info->getNumParams(); ++I)
        J.value(functionLifetimeName(I));
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("where");
    J.arrayBegin();
    if (Info)
      for (const LifetimeConstraint &C : Info->getConstraints())
        J.value(functionLifetimeName(C.Longer) + ": " +
                (C.Shorter == LifetimeConstraint::Static
                     ? std::string("'static")
                 : LifetimeConstraint::isClassParam(C.Shorter)
                     ? lifetimeName(LifetimeArg::getClassParam(
                           LifetimeConstraint::classParamIndex(C.Shorter),
                           nullptr))
                     : functionLifetimeName(C.Shorter)));
    J.arrayEnd();
    J.attributeEnd();

    // The signature, with the lifetime arguments of each position.
    ArrayRef<LifetimeArg> Fingerprint;
    if (Info)
      Fingerprint = Info->getArgs();
    SmallVector<ArrayRef<LifetimeArg>, 4> ParamArgs;
    ArrayRef<LifetimeArg> ResultArgs;
    {
      size_t Pos = 0;
      bool Fits = !FD->getReturnType()->isUndeducedType();
      SmallVector<LifetimeArg, 4> Scratch;
      auto Count = [&](QualType T) {
        Scratch.clear();
        if (!T->isDependentType())
          Ctx.collectLifetimeArgs(T, Scratch);
        return Scratch.size();
      };
      for (const ParmVarDecl *P : FD->parameters()) {
        size_t N = Count(P->getType());
        ParamArgs.push_back(Pos + N <= Fingerprint.size()
                                ? Fingerprint.slice(Pos, N)
                                : ArrayRef<LifetimeArg>());
        Pos += N;
      }
      size_t N = Fits ? Count(FD->getReturnType()) : 0;
      if (Fits && Pos + N == Fingerprint.size())
        ResultArgs = Fingerprint.slice(Pos, N);
      else if (Pos + N != Fingerprint.size())
        ParamArgs.assign(ParamArgs.size(), ArrayRef<LifetimeArg>());
    }

    unsigned First = 0;
    std::string Receiver;
    if (MD && MD->isExplicitObjectMemberFunction() && FD->getNumParams()) {
      QualType Self = FD->getParamDecl(0)->getType();
      if (const auto *BT = Self->getAs<BorrowType>()) {
        // The borrow's lifetime is the first of its arguments.
        std::string Lifetime;
        if (!ParamArgs.empty() && !ParamArgs[0].empty())
          Lifetime = lifetimeName(ParamArgs[0].front()) + " ";
        Receiver = "&" + Lifetime +
                   (BT->getPointeeType().isConstQualified() ? "self"
                                                            : "mut self");
      } else
        Receiver = "self";
      First = 1;
    } else if (MD && MD->isInstance() && !isa<CXXConstructorDecl>(MD)) {
      Receiver = MD->isConst() ? "&self" : "&mut self";
    }
    if (Receiver.empty())
      J.attribute("receiver", nullptr);
    else
      J.attribute("receiver", Receiver);

    J.attributeBegin("params");
    J.arrayBegin();
    for (unsigned I = First; I < FD->getNumParams(); ++I) {
      const ParmVarDecl *P = FD->getParamDecl(I);
      ArrayRef<LifetimeArg> Args = ParamArgs[I];
      J.objectBegin();
      J.attribute("name", P->getName());
      J.attribute("type", P->getType().getAsString(Ctx.getPrintingPolicy()));
      J.attribute("rust", rustType(P->getType(), Args));
      J.attribute("passing", passingMode(P->getType()));
      J.objectEnd();
    }
    J.arrayEnd();
    J.attributeEnd();

    J.attributeBegin("result");
    J.objectBegin();
    QualType R = isa<CXXConstructorDecl>(FD)
                     ? QualType()
                     : FD->getReturnType();
    if (R.isNull()) {
      J.attribute("type", nullptr);
      J.attribute("rust", "Self");
    } else {
      ArrayRef<LifetimeArg> Args = ResultArgs;
      J.attribute("type", R.getAsString(Ctx.getPrintingPolicy()));
      J.attribute("rust", rustType(R, Args));
    }
    J.objectEnd();
    J.attributeEnd();

    // What it calls outside the system headers: functions to port first or
    // to bridge.
    J.attributeBegin("calls");
    J.arrayBegin();
    if (const Stmt *Body = FD->getBody()) {
      llvm::SetVector<const FunctionDecl *> Callees;
      collectCallees(Body, Callees);
      for (const FunctionDecl *Callee : Callees) {
        J.objectBegin();
        J.attribute("name", Callee->getQualifiedNameAsString());
        J.attribute("location", location(Callee->getLocation()));
        J.objectEnd();
      }
    }
    J.arrayEnd();
    J.attributeEnd();

    // Integer arithmetic whose C++ meaning a translation must keep by hand.
    J.attributeBegin("arithmetic");
    J.arrayBegin();
    if (const Stmt *Body = FD->getBody()) {
      llvm::SmallPtrSet<const Expr *, 8> LoopCounters;
      collectArithmetic(Body, LoopCounters);
    }
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }

  /// Whether \p S refers to \p VD.
  static bool mentions(const Stmt *S, const ValueDecl *VD) {
    if (!S)
      return false;
    if (const auto *DRE = dyn_cast<DeclRefExpr>(S))
      if (DRE->getDecl() == VD)
        return true;
    for (const Stmt *Child : S->children())
      if (mentions(Child, VD))
        return true;
    return false;
  }

  /// The variable a loop's increment steps, when the loop's condition
  /// tests it: such a counter stays within the bound and doesn't wrap.
  static const Expr *boundedCounterStep(const ForStmt *FS) {
    const Expr *Inc = FS->getInc();
    if (!Inc || !FS->getCond())
      return nullptr;
    Inc = Inc->IgnoreParens();
    const Expr *Target = nullptr;
    if (const auto *UO = dyn_cast<UnaryOperator>(Inc);
        UO && UO->isIncrementDecrementOp())
      Target = UO->getSubExpr();
    else if (const auto *CAO = dyn_cast<CompoundAssignOperator>(Inc);
             CAO && (CAO->getOpcode() == BO_AddAssign ||
                     CAO->getOpcode() == BO_SubAssign))
      Target = CAO->getLHS();
    const auto *DRE =
        Target ? dyn_cast<DeclRefExpr>(Target->IgnoreParenImpCasts()) : nullptr;
    if (DRE && mentions(FS->getCond(), DRE->getDecl()))
      return Inc;
    return nullptr;
  }

  bool isNarrowInteger(QualType T) const {
    return T->isIntegerType() && !T->isBooleanType() && !T->isEnumeralType() &&
           Ctx.getTypeSize(T) < Ctx.getTypeSize(Ctx.IntTy);
  }

  void writeArithmetic(const char *Kind, StringRef Op, QualType T,
                       SourceLocation Loc) {
    ArrayRef<LifetimeArg> None;
    J.objectBegin();
    J.attribute("kind", Kind);
    J.attribute("operator", Op);
    J.attribute("type", T.getUnqualifiedType().getAsString(Ctx.getPrintingPolicy()));
    J.attribute("rust", rustType(T.getUnqualifiedType(), None));
    J.attribute("location", location(Loc));
    J.objectEnd();
  }

  /// Lists, in source order:
  /// - unsigned_wrap: unsigned arithmetic that can wrap, which Rust's
  ///   operators check (wrapping_*, or a proof that it doesn't). At the
  ///   width of size_t only subtraction, decrement, negation and
  ///   multiplication are listed: an index or a length doesn't reach
  ///   SIZE_MAX by addition.
  /// - integer_promotion: arithmetic or shifts whose operands are narrower
  ///   than int, which C++ computes in int; done in the narrow Rust type,
  ///   they can overflow.
  void collectArithmetic(const Stmt *St,
                         llvm::SmallPtrSetImpl<const Expr *> &LoopCounters) {
    if (!St)
      return;
    if (const auto *FS = dyn_cast<ForStmt>(St))
      if (const Expr *Step = boundedCounterStep(FS))
        LoopCounters.insert(Step);
    const auto *E = dyn_cast<Expr>(St);
    if (E && !E->isTypeDependent() && !E->isValueDependent() &&
        !LoopCounters.count(E->IgnoreParens()) &&
        !(E->getType()->isIntegerType() && E->isIntegerConstantExpr(Ctx))) {
      auto Unsigned = [&](QualType T) {
        return T->isUnsignedIntegerType() && !T->isBooleanType() &&
               !T->isEnumeralType();
      };
      auto SizeWide = [&](QualType T) {
        return Ctx.getTypeSize(T) >= Ctx.getTypeSize(Ctx.getSizeType());
      };
      if (const auto *CAO = dyn_cast<CompoundAssignOperator>(E)) {
        BinaryOperatorKind Op = CAO->getOpcode();
        QualType T = CAO->getLHS()->getType();
        bool Listed = Op == BO_SubAssign || Op == BO_MulAssign ||
                      (Op == BO_AddAssign && !SizeWide(T));
        if (Unsigned(T) && Listed)
          writeArithmetic("unsigned_wrap", CAO->getOpcodeStr(), T,
                          CAO->getOperatorLoc());
        else if ((Op == BO_AddAssign || Op == BO_SubAssign ||
                  Op == BO_MulAssign || Op == BO_ShlAssign) &&
                 isNarrowInteger(T))
          writeArithmetic("integer_promotion", CAO->getOpcodeStr(), T,
                          CAO->getOperatorLoc());
      } else if (const auto *BO = dyn_cast<BinaryOperator>(E)) {
        BinaryOperatorKind Op = BO->getOpcode();
        QualType T = BO->getType();
        if (Op == BO_Add || Op == BO_Sub || Op == BO_Mul || Op == BO_Shl) {
          bool Listed = Op == BO_Sub || Op == BO_Mul ||
                        (Op == BO_Add && !SizeWide(T));
          if (Unsigned(T) && Listed) {
            writeArithmetic("unsigned_wrap", BO->getOpcodeStr(), T,
                            BO->getOperatorLoc());
          } else if (T->isSignedIntegerType()) {
            QualType L = BO->getLHS()->IgnoreParenImpCasts()->getType();
            QualType R = BO->getRHS()->IgnoreParenImpCasts()->getType();
            if (isNarrowInteger(L) || (Op != BO_Shl && isNarrowInteger(R)))
              writeArithmetic("integer_promotion", BO->getOpcodeStr(),
                              isNarrowInteger(L) ? L : R, BO->getOperatorLoc());
          }
        }
      } else if (const auto *UO = dyn_cast<UnaryOperator>(E)) {
        QualType T = UO->getSubExpr()->getType();
        bool Listed = UO->isDecrementOp() || UO->getOpcode() == UO_Minus ||
                      (UO->isIncrementOp() && !SizeWide(T));
        if ((UO->isIncrementDecrementOp() || UO->getOpcode() == UO_Minus) &&
            Unsigned(T) && Listed)
          writeArithmetic("unsigned_wrap",
                          UnaryOperator::getOpcodeStr(UO->getOpcode()), T,
                          UO->getOperatorLoc());
      }
    }
    for (const Stmt *Child : St->children())
      collectArithmetic(Child, LoopCounters);
  }

  const char *passingMode(QualType T) const {
    if (const auto *BT = T->getAs<BorrowType>())
      return BT->getPointeeType().isConstQualified() ? "borrow" : "borrow_mut";
    if (T->isReferenceType())
      return "reference";
    if (T->isPointerType())
      return "raw_pointer";
    if (!T->isDependentType() && T.isTriviallyCopyableType(Ctx))
      return "copy";
    return "move";
  }

  void collectCallees(const Stmt *St,
                      llvm::SetVector<const FunctionDecl *> &Out) const {
    if (!St)
      return;
    const FunctionDecl *Callee = nullptr;
    if (const auto *CE = dyn_cast<CallExpr>(St))
      Callee = CE->getDirectCallee();
    else if (const auto *CCE = dyn_cast<CXXConstructExpr>(St))
      Callee = CCE->getConstructor();
    // An instantiation is reported as its template: that is the generic
    // function to port, and its name doesn't spell out the arguments.
    if (Callee)
      if (const FunctionDecl *Pattern =
              Callee->getTemplateInstantiationPattern())
        Callee = Pattern;
    if (Callee && !Callee->isImplicit() &&
        !SM.isInSystemHeader(Callee->getLocation()))
      Out.insert(Callee->getCanonicalDecl());
    for (const Stmt *Child : St->children())
      collectCallees(Child, Out);
  }

  void writeRecord(const CXXRecordDecl *Canon) {
    const CXXRecordDecl *RD = Canon->getDefinition() ? Canon->getDefinition()
                                                     : Canon;
    J.objectBegin();
    J.attribute("name", RD->getQualifiedNameAsString());
    J.attribute("location", location(RD->getLocation()));
    J.attribute("kind", RD->isChoice()  ? "enum"
                        : RD->isUnion() ? "union"
                                        : "struct");
    Info = nullptr;
    ClassNames = Ctx.getClassLifetimeParams(RD);
    J.attributeBegin("lifetimes");
    J.arrayBegin();
    if (ClassNames)
      for (const IdentifierInfo *II : *ClassNames)
        J.value("'" + II->getName().str());
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("generics");
    J.arrayBegin();
    if (const ClassTemplateDecl *CTD = RD->getDescribedClassTemplate())
      for (const NamedDecl *P : *CTD->getTemplateParameters())
        J.value(P->getName());
    J.arrayEnd();
    J.attributeEnd();
    J.attribute("copy", RD->hasDefinition() && !RD->isDependentType() &&
                            RD->isTriviallyCopyable());
    J.attribute("portable", !hasFindings(Canon));
    writeFindings(Canon);

    // A struct's fields, or an enum's variants and their payloads.
    auto Member = [&](StringRef Name, QualType T) {
      J.objectBegin();
      J.attribute("name", Name);
      if (T.isNull()) {
        J.attribute("type", nullptr);
        J.attribute("rust", nullptr);
      } else {
        SmallVector<LifetimeArg, 4> Args;
        if (!T->isDependentType())
          Ctx.collectLifetimeArgs(T, Args);
        ArrayRef<LifetimeArg> Ref = Args;
        J.attribute("type", T.getAsString(Ctx.getPrintingPolicy()));
        J.attribute("rust", rustType(T.getUnqualifiedType(), Ref));
      }
      J.objectEnd();
    };
    J.attributeBegin(RD->isChoice() ? "variants" : "fields");
    J.arrayBegin();
    if (RD->hasDefinition()) {
      if (RD->isChoice()) {
        for (const Decl *D : RD->decls())
          if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
            Member(Alt->getName(),
                   Alt->hasPayload() ? Alt->getPayloadType() : QualType());
      } else {
        for (const FieldDecl *F : RD->fields())
          Member(F->getName(), F->getType());
      }
    }
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }

  void writeGlobal(const VarDecl *VD) {
    J.objectBegin();
    J.attribute("name", VD->getQualifiedNameAsString());
    J.attribute("location", location(VD->getLocation()));
    J.attribute("portable", !hasFindings(VD));
    writeFindings(VD);
    J.objectEnd();
  }

  void write() {
    J.objectBegin();
    J.attribute("version", 1);
    J.attributeBegin("functions");
    J.arrayBegin();
    for (const FunctionDecl *FD : Checker.Functions)
      writeFunction(FD);
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("types");
    J.arrayBegin();
    for (const CXXRecordDecl *RD : Checker.Records)
      writeRecord(RD);
    J.arrayEnd();
    J.attributeEnd();
    J.attributeBegin("globals");
    J.arrayBegin();
    for (const VarDecl *VD : Checker.Globals)
      writeGlobal(VD);
    J.arrayEnd();
    J.attributeEnd();
    J.objectEnd();
  }
};
} // namespace

void Sema::CheckSafeCxxRustPortability() {
  bool Diagnose =
      !Diags.isIgnored(diag::warn_safecxx_not_rust_portable, SourceLocation());
  const std::string &ReportPath = getLangOpts().SafeCxxPortReport;
  if (!Diagnose && ReportPath.empty())
    return;
  // Only this translation unit's own declarations; those loaded from a
  // precompiled header or module were checked when it was built.
  RustPortabilityChecker Checker(*this, Diagnose, !ReportPath.empty());
  for (Decl *D : Context.getTranslationUnitDecl()->noload_decls())
    Checker.TraverseDecl(D);
  if (ReportPath.empty())
    return;

  std::error_code EC;
  llvm::raw_fd_ostream OS(ReportPath, EC, llvm::sys::fs::OF_Text);
  if (EC) {
    Diag(SourceLocation(), diag::err_cannot_open_file)
        << ReportPath << EC.message();
    return;
  }
  llvm::json::OStream J(OS, /*IndentSize=*/2);
  PortReportWriter(*this, Checker, J).write();
  OS << "\n";
}
