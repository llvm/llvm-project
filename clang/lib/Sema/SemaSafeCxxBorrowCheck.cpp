//===--- SemaSafeCxxBorrowCheck.cpp - Borrow checking ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file runs the initialization analysis and the borrow checker of Safe C++
// on functions, initializers and default arguments, and reports what they find.
//
//===----------------------------------------------------------------------===//

#include "SafeCxxSemaUtils.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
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
#include "clang/Sema/ScopeInfo.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/SaveAndRestore.h"

using namespace clang;
using namespace clang::safecxx;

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
                    : U.Decl        ? U.Decl->getName().str()
                                    : U.Name)
                << M.Dropped;
        };
        if (U.S == safecxx::mir::UninitializedUse::ThisBeforeInit) {
          Diag(U.Loc, diag::err_safecxx_this_before_init);
          for (const auto &M : U.Members)
            Diag(M.D->getLocation(), diag::note_safecxx_member_not_initialized)
                << isa<CXXRecordDecl>(M.D) << M.D << static_cast<unsigned>(M.K);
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
          bool AnyRel =
              llvm::any_of(U.Moves, [](const auto &M) { return !M.Dropped; });
          bool AnyDrp =
              llvm::any_of(U.Moves, [](const auto &M) { return M.Dropped; });
          Diag(U.Loc, diag::err_safecxx_use_after_move)
              << U.Name << U.Type << static_cast<unsigned>(U.K)
              << (AnyRel && AnyDrp ? 2u
                  : AnyDrp         ? 1u
                                   : 0u);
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
        bool IsArray = VD && Context.getSafeCxxArrayElements(VD->getType(),
                                                             Element, Length);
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
          Diag(U.Decl->getLocation(), diag::note_safecxx_uninitialized_declared)
              << U.Decl->getName() << !InitFix.isNull() << InitFix;
        NoteMoves();
      });

  safecxx::mir::RegionInference Regions(Context, *MIR);
  if (getLangOpts().SafeCxxDumpRegions)
    Regions.print(llvm::outs(), Context);

  // What this checker finds, for comparison with Polonius.
  safecxx::mir::ForkVerdict Verdict;
  SmallVector<ASTContext::ClosureOutlives, 1> ClosureNeeds;
  Regions.checkUniversalRegions([&](const safecxx::mir::FreeRegionError &E) {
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
          << static_cast<unsigned>(C.Access) << Accessed.empty() << Accessed;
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
          << static_cast<unsigned>(C.Access) << Accessed.empty() << Accessed
          << !L.Mutable;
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
