//===--- SemaSafeCxx.cpp - Safe contexts ----------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements semantic analysis for the safe contexts of Safe C++
// (P3390): the safe-operator, the safe-specifier and its condition, unsafe
// blocks, and the checks on operations that are not allowed in a safe context.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/EvaluatedExprVisitor.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Lex/Lexer.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/SaveAndRestore.h"
#include <functional>

using namespace clang;
using namespace clang::safecxx;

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
  return MD->getDeclName().isIdentifier() && MD->getName() == "address";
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
    InNumericLimits =
        RD->getDeclName().isIdentifier() && RD->getName() == "numeric_limits";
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

static const CXXDestructorDecl *
findDestructionInCall(Sema &S, const FunctionDecl *FD, SourceLocation Loc);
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
             UO &&
             (UO->getOpcode() == UO_Borrow ||
              UO->getOpcode() == UO_BorrowConst ||
              (UO->isIncrementDecrementOp() && UO->getType()->isPointerType())))
      E = UO->getSubExpr();
    else
      return false;
  }
  return false;
}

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
  if (T->isPointerType() || T->isMemberPointerType() || T->isReferenceType() ||
      T->isBlockPointerType())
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
static StaticVariableHazard getStaticVariableHazard(Sema &S, SourceLocation Loc,
                                                    const VarDecl *VD) {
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
  if (VD->isStaticLocal() && (ThreadLocal || S.getLangOpts().ThreadsafeStatics))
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
    Select =
        static_cast<unsigned>(StaticVariableHazard::DestroyedWithThread) - 1;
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
    visitCondition(S->getConditionVariableDeclStmt(), S->getConditionVariable(),
                   S->getCond());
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
    visitCondition(S->getConditionVariableDeclStmt(), S->getConditionVariable(),
                   S->getCond());
    visitIfPresent(S->getBody());
  }

  void VisitForStmt(const ForStmt *S) {
    visitIfPresent(S->getInit());
    visitCondition(S->getConditionVariableDeclStmt(), S->getConditionVariable(),
                   S->getCond());
    markIfExpr(S->getInc());
    markIfExpr(S->getBody());
    visitIfPresent(S->getInc());
    visitIfPresent(S->getBody());
  }

  void VisitSwitchStmt(const SwitchStmt *S) {
    visitIfPresent(S->getInit());
    visitCondition(S->getConditionVariableDeclStmt(), S->getConditionVariable(),
                   S->getCond());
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
    const VarDecl *Range =
        S->getRangeStmt() ? cast<VarDecl>(S->getRangeStmt()->getSingleDecl())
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
    exemptUnsafeParamInits(FD, CE->arguments(), hasObjectArgument(CE));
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
        size_t NumFound = Found.size();
        found(CE, UnsafeOpKind::DestroyingCall, FD);
        if (Found.size() != NumFound)
          Found.back().Destroys = Dtor;
      }
    }
    if (Callees && FD)
      Callees->push_back(FD);
    markReferenceArguments(returnsArgument(CE) ? nullptr : FD, CE->arguments(),
                           hasObjectArgument(CE));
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
    if (E->getOpcode() == BO_Assign && !isUnsafeQualifiedOperand(E->getLHS()) &&
        !isUnsafeQualifiedOperand(E->getRHS()))
      if (const CXXDestructorDecl *Dtor =
              getNonTrivialDestructor(Ctx, E->getLHS()->getType());
          Dtor && !isSafeToCall(SemaRef, Dtor)) {
        size_t Before = Found.size();
        Inherited::VisitStmt(E);
        if (llvm::none_of(
                llvm::drop_begin(Found, Before), [&](const UnsafeOp &Op) {
                  return Op.Kind == UnsafeOpKind::Destroy && Op.Callee == Dtor;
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
    if (BaseIsThis &&
        isa_and_nonnull<CXXConstructorDecl>(CountInitializingBorrowsIn))
      found(E, UnsafeOpKind::Unmodelled);
    if (E->getMemberDecl()->getType()->isReferenceType() &&
        !UnusedReferences.count(E) && !TrustedParamsOf)
      found(E, UnsafeOpKind::LegacyReference);
    if (const auto *FD = dyn_cast<FieldDecl>(E->getMemberDecl())) {
      QualType ObjectType =
          E->isArrow() ? Base->getType()->getPointeeType() : Base->getType();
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
      if (E->isGLValue()
              ? Sub->isGLValue() && Sub->getType().isConstQualified() &&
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

  /// Whether the first argument of \p CE is the object of a member operator,
  /// for which the function has no parameter. An explicit object parameter is
  /// a parameter; a static operator is given its object all the same.
  static bool hasObjectArgument(const CallExpr *CE) {
    const auto *MD = dyn_cast_or_null<CXXMethodDecl>(CE->getDirectCallee());
    return isa<CXXOperatorCallExpr>(CE) && MD &&
           !MD->isExplicitObjectMemberFunction();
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
        const auto *FD =
            ME ? dyn_cast<FieldDecl>(ME->getMemberDecl()) : nullptr;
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
    if (const auto *PDE =
            dyn_cast<CXXPseudoDestructorExpr>(CE->getCallee()->IgnoreParens()))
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
      const Stmt *Region =
          CondDeclStmt ? static_cast<const Stmt *>(CondDeclStmt) : Cond;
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
static void forEachDestroyedSubobject(const CXXDestructorDecl *Dtor,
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
  if (Dtor && Dtor->isDefaulted() && !Dtor->isDeleted() && !Dtor->isDefined() &&
      !Dtor->willHaveBody())
    S.DefineImplicitDestructor(
        Loc, Dtor->getFirstDecl() == Dtor
                 ? Dtor
                 : cast<CXXDestructorDecl>(Dtor->getFirstDecl()));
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
                                             Sema &S, const FunctionDecl *FD,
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
    if (!MD ||
        (!isa<CXXConstructorDecl, CXXDestructorDecl>(MD) &&
         !MD->isCopyAssignmentOperator() && !MD->isMoveAssignmentOperator()))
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
    const auto *RD = S.Context.getBaseElementType(Object)->getAsCXXRecordDecl();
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

static const CXXDestructorDecl *
findDestructionInCall(Sema &S, const FunctionDecl *FD, SourceLocation Loc) {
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
        D << FixItHint::CreateRemoval(CharSourceRange::getCharRange(Loc, Body));
  }
}

SourceLocation safecxx::getSafeSpecifierInsertLoc(Sema &S,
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
    bool Qualifier = Next->isOneOf(tok::amp, tok::ampamp) ||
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
      !Loc.isMacroID() &&
      Callee->getFirstDecl() == Callee->getMostRecentDecl() &&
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
    S.Diag(Loc, diag::note_unsafe_callee_declared)
        << Callee << 1 << FixItHint::CreateInsertion(Insert, " safe");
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
      UnsafeDestruction Cause = findUnsafeDestruction(*this, Dtor, Visited)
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

  bool IsSafe =
      !Operand->isInstantiationDependent() && !findUnsafeOperation(Operand);
  return new (Context)
      CXXSafeExpr(Context.BoolTy, Operand, IsSafe, KeyLoc, RParen);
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
