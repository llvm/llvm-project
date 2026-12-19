//=======- UncountedLocalVarsChecker.cpp -------------------------*- C++ -*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ASTUtils.h"
#include "DiagOutputUtils.h"
#include "PtrTypesSemantics.h"
#include "RawPtrRefSafetyModel.h"
#include "clang/AST/CXXInheritance.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DynamicRecursiveASTVisitor.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/AST/StmtObjC.h"
#include "clang/Analysis/DomainSpecific/CocoaConventions.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/StaticAnalyzer/Checkers/BuiltinCheckerRegistration.h"
#include "clang/StaticAnalyzer/Core/BugReporter/BugReporter.h"
#include "clang/StaticAnalyzer/Core/BugReporter/BugType.h"
#include "clang/StaticAnalyzer/Core/Checker.h"
#include "llvm/Support/SaveAndRestore.h"
#include <optional>

using namespace clang;
using namespace ento;

namespace {

// FIXME: should be defined by anotations in the future
bool isRefcountedStringsHack(const VarDecl *V) {
  assert(V);
  auto safeClass = [](const std::string &className) {
    return className == "String" || className == "AtomString" ||
           className == "UniquedString" || className == "Identifier";
  };
  QualType QT = V->getType();
  auto *T = QT.getTypePtr();
  if (auto *CXXRD = T->getAsCXXRecordDecl()) {
    if (safeClass(safeGetName(CXXRD)))
      return true;
  }
  if (T->isPointerType() || T->isReferenceType()) {
    if (auto *CXXRD = T->getPointeeCXXRecordDecl()) {
      if (safeClass(safeGetName(CXXRD)))
        return true;
    }
  }
  return false;
}

struct GuardianVisitor : DynamicRecursiveASTVisitor {
  const VarDecl *Guardian{nullptr};
  bool GuardianIsRawPtrOrRef{false};

  explicit GuardianVisitor(const VarDecl *Guardian,
                           bool GuardianIsRawPtrOrRef = false)
      : Guardian(Guardian), GuardianIsRawPtrOrRef(GuardianIsRawPtrOrRef) {
    assert(Guardian);
  }

  bool VisitBinaryOperator(BinaryOperator *BO) override {
    if (BO->isAssignmentOp()) {
      if (auto *VarRef = dyn_cast<DeclRefExpr>(BO->getLHS())) {
        if (VarRef->getDecl() == Guardian)
          return false;
      }
    }
    return true;
  }

  bool VisitCXXConstructExpr(CXXConstructExpr *CE) override {
    auto *Ctor = CE->getConstructor();
    if (!Ctor)
      return false;
    unsigned ArgIndex = 0;
    for (auto *Arg : CE->arguments()) {
      QualType ParamType;
      if (ArgIndex < Ctor->getNumParams())
        ParamType = Ctor->getParamDecl(ArgIndex)->getType();
      if (mutatesGuardian(Arg, ParamType))
        return false;
      ArgIndex++;
    }
    return true;
  }

  bool VisitCallExpr(CallExpr *CE) override {
    auto *Callee = CE->getDirectCallee();
    if (!Callee)
      return !indirectCallMutatesGuardian(CE);
    if (isPtrConversion(Callee))
      return true;
    if (auto *Method = dyn_cast<CXXMethodDecl>(Callee)) {
      if (isGetterOfSafePtr(Method).value_or(false))
        return true;
    }
    // For a member operator call, the first argument is the implicit object.
    auto *OperatorMethod = dyn_cast<CXXMethodDecl>(Callee);
    if (!isa<CXXOperatorCallExpr>(CE) || !OperatorMethod ||
        !OperatorMethod->isImplicitObjectMemberFunction())
      OperatorMethod = nullptr;
    unsigned ArgIndex = 0;
    unsigned ArgOffset = OperatorMethod ? 1 : 0;
    for (auto *Arg : CE->arguments()) {
      QualType ParamType;
      if (ArgIndex >= ArgOffset) {
        unsigned ParmIndex = ArgIndex - ArgOffset;
        if (ParmIndex < Callee->getNumParams())
          ParamType = Callee->getParamDecl(ParmIndex)->getType();
      } else if (OperatorMethod->isConst()) {
        ArgIndex++;
        continue;
      }
      if (mutatesGuardian(Arg, ParamType))
        return false;
      ArgIndex++;
    }
    return true;
  }

  bool VisitCXXMemberCallExpr(CXXMemberCallExpr *MCE) override {
    if (GuardianIsRawPtrOrRef)
      return true;
    auto *Method = MCE->getMethodDecl();
    auto ObjType = MCE->getObjectType();
    if (ObjType.isConstQualified())
      return true;
    // A call through a pointer to member function has no method declaration.
    if (!Method) {
      if (auto *Prototype = getCalleePrototype(MCE);
          Prototype && Prototype->getMethodQuals().hasConst())
        return true;
    }
    auto *ThisArg = MCE->getImplicitObjectArgument()->IgnoreParenCasts();
    if (auto *UO = dyn_cast<UnaryOperator>(ThisArg);
        UO && UO->getOpcode() == UO_AddrOf)
      ThisArg = UO->getSubExpr()->IgnoreParenCasts();
    if (auto *VarRef = dyn_cast<DeclRefExpr>(ThisArg)) {
      if (!isa_and_nonnull<CXXConversionDecl>(Method) &&
          VarRef->getDecl() == Guardian)
        return false;
    }
    return true;
  }

private:
  // Returns the prototype of the callee of a call through a function pointer,
  // a block, or a pointer to member function.
  static const FunctionProtoType *getCalleePrototype(const CallExpr *CE) {
    auto *CalleeExpr = CE->getCallee();
    if (!CalleeExpr)
      return nullptr;
    CalleeExpr = CalleeExpr->IgnoreParens();
    QualType CalleeType = CalleeExpr->getType();
    if (auto *BO = dyn_cast<BinaryOperator>(CalleeExpr); BO && BO->isPtrMemOp())
      CalleeType = BO->getRHS()->getType();
    if (QualType PointeeType = CalleeType->getPointeeType();
        !PointeeType.isNull())
      CalleeType = PointeeType;
    return CalleeType->getAs<FunctionProtoType>();
  }

  // A call through a function pointer, a block, or a pointer to member function
  // can only mutate the guardian if the guardian is passed to it, or if the
  // guardian is a __block variable that a block could have captured by
  // reference.
  bool indirectCallMutatesGuardian(const CallExpr *CE) {
    if (Guardian->hasAttr<BlocksAttr>())
      return true;
    auto *Prototype = getCalleePrototype(CE);
    unsigned ArgIndex = 0;
    for (auto *Arg : CE->arguments()) {
      QualType ParamType;
      if (Prototype && ArgIndex < Prototype->getNumParams())
        ParamType = Prototype->getParamType(ArgIndex);
      if (mutatesGuardian(Arg, ParamType))
        return true;
      ArgIndex++;
    }
    return false;
  }

  bool mutatesGuardian(const Expr *Arg, QualType ParamType) {
    Arg = Arg->IgnoreParenCasts();
    auto ArgType = !ParamType.isNull() ? ParamType : Arg->getType();
    bool IsAddressOf = false;
    if (auto *UO = dyn_cast<UnaryOperator>(Arg);
        UO && UO->getOpcode() == UO_AddrOf) {
      Arg = UO->getSubExpr()->IgnoreParenCasts();
      IsAddressOf = true;
    }
    auto *VarRef = dyn_cast<DeclRefExpr>(Arg);
    if (!VarRef || VarRef->getDecl() != Guardian)
      return false;
    if (GuardianIsRawPtrOrRef && !Guardian->getType()->isAnyPointerType())
      return false;
    if (IsAddressOf) {
      if (!ArgType->isPointerType())
        return false;
      return !ArgType->getPointeeType().isConstQualified();
    }
    if (GuardianIsRawPtrOrRef) {
      if (!ArgType->isReferenceType())
        return false;
      return !ArgType.getNonReferenceType().isConstQualified();
    }
    return !ArgType.getNonReferenceType().isConstQualified();
  }
};

bool isGuardedScopeEmbeddedInGuardianScope(const VarDecl *Guarded,
                                           const VarDecl *MaybeGuardian) {
  assert(Guarded);
  assert(MaybeGuardian);

  if (!MaybeGuardian->isLocalVarDecl())
    return false;

  const CompoundStmt *guardiansClosestCompStmtAncestor = nullptr;

  ASTContext &ctx = MaybeGuardian->getASTContext();

  for (DynTypedNodeList guardianAncestors = ctx.getParents(*MaybeGuardian);
       !guardianAncestors.empty();
       guardianAncestors = ctx.getParents(
           *guardianAncestors
                .begin()) // FIXME - should we handle all of the parents?
  ) {
    for (auto &guardianAncestor : guardianAncestors) {
      if (auto *CStmtParentAncestor = guardianAncestor.get<CompoundStmt>()) {
        guardiansClosestCompStmtAncestor = CStmtParentAncestor;
        break;
      }
    }
    if (guardiansClosestCompStmtAncestor)
      break;
  }

  if (!guardiansClosestCompStmtAncestor)
    return false;

  // We need to skip the first CompoundStmt to avoid situation when guardian is
  // defined in the same scope as guarded variable.
  const CompoundStmt *FirstCompondStmt = nullptr;
  for (DynTypedNodeList guardedVarAncestors = ctx.getParents(*Guarded);
       !guardedVarAncestors.empty();
       guardedVarAncestors = ctx.getParents(
           *guardedVarAncestors
                .begin()) // FIXME - should we handle all of the parents?
  ) {
    for (auto &guardedVarAncestor : guardedVarAncestors) {
      if (auto *CStmtAncestor = guardedVarAncestor.get<CompoundStmt>()) {
        if (!FirstCompondStmt) {
          FirstCompondStmt = CStmtAncestor;
          continue;
        }
        if (CStmtAncestor == guardiansClosestCompStmtAncestor) {
          GuardianVisitor guardianVisitor(MaybeGuardian);
          auto *GuardedScope = const_cast<CompoundStmt *>(FirstCompondStmt);
          return guardianVisitor.TraverseCompoundStmt(GuardedScope);
        }
      }
    }
  }

  return false;
}

// Returns the fast enumeration statement whose element is declared as V as in
// "for (T *V in Collection)".
static const ObjCForCollectionStmt *
findObjCForCollectionStmtOfElement(const VarDecl *V) {
  ASTContext &Ctx = V->getASTContext();
  for (auto &VarParent : Ctx.getParents(*V)) {
    auto *DS = VarParent.get<DeclStmt>();
    if (!DS || !DS->isSingleDecl())
      continue;
    for (auto &DeclStmtParent : Ctx.getParents(*DS)) {
      auto *FCS = DeclStmtParent.get<ObjCForCollectionStmt>();
      if (FCS && FCS->getElement() == DS)
        return FCS;
    }
  }
  return nullptr;
}

static const VarDecl *findAssignedVar(const Expr *DestExpr) {
  while (DestExpr) {
    DestExpr = DestExpr->IgnoreParenCasts();
    if (auto *DRE = dyn_cast<DeclRefExpr>(DestExpr))
      return dyn_cast_or_null<VarDecl>(DRE->getDecl());
    if (auto *UO = dyn_cast<UnaryOperator>(DestExpr);
        UO && UO->getOpcode() == UO_Deref) {
      DestExpr = UO->getSubExpr();
      continue;
    }
    if (auto *ASE = dyn_cast<ArraySubscriptExpr>(DestExpr)) {
      DestExpr = ASE->getBase();
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

class RawPtrRefLocalVarsChecker
    : public Checker<check::ASTDecl<TranslationUnitDecl>> {
  BugType Bug;
  EnsureFunctionAnalysis EFA;
  // Set while checking the sources of a local stack-only view, which may also
  // be guarded by a smart pointer local declared earlier in the same scope.
  mutable bool AllowSameScopeGuardian = false;

protected:
  mutable BugReporter *BR;
  const std::unique_ptr<PtrRefSafetyModel> Model;

public:
  RawPtrRefLocalVarsChecker(const char *description,
                            std::unique_ptr<PtrRefSafetyModel> Model)
      : Bug(this, description, "WebKit coding guidelines"),
        Model(std::move(Model)) {}

  std::optional<bool> isUnsafePtr(QualType T) const {
    return isUnsafePtrForStorage(*Model, T);
  }

  void checkASTDecl(const TranslationUnitDecl *TUD, AnalysisManager &MGR,
                    BugReporter &BRArg) const {
    BR = &BRArg;

    // The calls to checkAST* from AnalysisConsumer don't
    // visit template instantiations or lambda classes. We
    // want to visit those, so we make our own RecursiveASTVisitor.
    struct LocalVisitor : DynamicRecursiveASTVisitor {
      const RawPtrRefLocalVarsChecker *Checker;
      Decl *DeclWithIssue{nullptr};

      TrivialFunctionAnalysis TFA;

      explicit LocalVisitor(const RawPtrRefLocalVarsChecker *Checker)
          : Checker(Checker) {
        assert(Checker);
        ShouldVisitTemplateInstantiations = true;
        ShouldVisitImplicitCode = false;
      }

      bool TraverseDecl(Decl *D) override {
        // A template pattern is checked through its instantiations, which are
        // traversed from the TemplateDecl itself. In the pattern the callee of
        // a call may still be an unresolved overload set and the type of an
        // expression may still be dependent, neither of which can be reasoned
        // about, so don't enter it at all.
        if (D && !isa<TemplateDecl>(D) && D->isTemplated())
          return true;
        llvm::SaveAndRestore SavedDecl(DeclWithIssue);
        if (isa_and_nonnull<FunctionDecl, ObjCMethodDecl>(D))
          DeclWithIssue = D;
        return DynamicRecursiveASTVisitor::TraverseDecl(D);
      }

      bool TraverseLambdaExpr(LambdaExpr *L) override {
        auto *FTD = L->getLambdaClass()->getDependentLambdaCallOperator();
        if (!FTD)
          return DynamicRecursiveASTVisitor::TraverseLambdaExpr(L);
        // The body of a generic lambda is the pattern of its call operator,
        // but it is reached from the LambdaExpr as a statement, so TraverseDecl
        // never gets to skip it. Traverse the capture initializers, which are
        // evaluated in the enclosing scope, and then the call operator itself,
        // of which the pattern is skipped like any other and the instantiations
        // are traversed. Going through TraverseDecl also makes an instantiation
        // the decl with the issue, so that a guardian is looked up in it rather
        // than in the pattern. The initializers are traversed as expressions
        // because the variable of an init capture is declared in the pattern.
        for (unsigned I = 0, N = L->capture_size(); I != N; ++I) {
          if (!(L->capture_begin() + I)->isExplicit())
            continue;
          if (auto *Init = L->capture_init_begin()[I];
              Init && !TraverseStmt(Init))
            return false;
        }
        return TraverseDecl(FTD);
      }

      bool VisitTypedefDecl(TypedefDecl *TD) override {
        if (auto *RTC = Checker->Model->retainTypeChecker())
          RTC->visitTypedef(TD);
        return true;
      }

      bool VisitVarDecl(VarDecl *V) override {
        auto *Init = V->getInit();
        if (V->isLocalVarDecl())
          Checker->visitVarDecl(V, V->getType(), Init, DeclWithIssue);
        return true;
      }

      bool VisitBinaryOperator(BinaryOperator *BO) override {
        if (BO->isAssignmentOp()) {
          if (Checker->Model->recognizesIndirectStores()) {
            if (auto *V = findAssignedVar(BO->getLHS()))
              Checker->visitVarDecl(V, BO->getLHS()->getType(), BO->getRHS(),
                                    DeclWithIssue);
          } else if (auto *VarRef = dyn_cast<DeclRefExpr>(BO->getLHS())) {
            if (auto *V = dyn_cast<VarDecl>(VarRef->getDecl()))
              Checker->visitVarDecl(V, V->getType(), BO->getRHS(),
                                    DeclWithIssue);
          }
        }
        return true;
      }

      bool TraverseIfStmt(IfStmt *IS) override {
        if (IS->getConditionVariable()) {
          // This code does not check the condition variable in the "else"
          // statement since getConditionVariable returns nullptr when there
          // is a condition defined after ";" as in "if (auto foo = ~; !foo)".
          // If this semantics change, we should check it in "else" as well.
          if (auto *Then = IS->getThen(); !Then || TFA.isTrivial(Then)) {
            if (auto *Else = IS->getElse(); Else && !TFA.isTrivial(Else))
              return TraverseStmt(Else);
            return true;
          }
        }
        if (!TFA.isTrivial(IS))
          return DynamicRecursiveASTVisitor::TraverseIfStmt(IS);
        return true;
      }

      bool TraverseForStmt(ForStmt *FS) override {
        if (!TFA.isTrivial(FS))
          return DynamicRecursiveASTVisitor::TraverseForStmt(FS);
        return true;
      }

      bool TraverseCXXForRangeStmt(CXXForRangeStmt *FRS) override {
        if (!TFA.isTrivial(FRS))
          return DynamicRecursiveASTVisitor::TraverseCXXForRangeStmt(FRS);
        return true;
      }

      bool TraverseWhileStmt(WhileStmt *WS) override {
        if (!TFA.isTrivial(WS))
          return DynamicRecursiveASTVisitor::TraverseWhileStmt(WS);
        return true;
      }

      bool TraverseCompoundStmt(CompoundStmt *CS) override {
        if (!TFA.isTrivial(CS))
          return DynamicRecursiveASTVisitor::TraverseCompoundStmt(CS);
        return true;
      }

      bool TraverseClassTemplateDecl(ClassTemplateDecl *Decl) override {
        if (isSmartPtrClass(safeGetName(Decl)))
          return true;
        return DynamicRecursiveASTVisitor::TraverseClassTemplateDecl(Decl);
      }
    };

    LocalVisitor visitor(this);
    if (auto *RTC = Model->retainTypeChecker())
      RTC->visitTranslationUnitDecl(TUD);
    visitor.TraverseDecl(const_cast<TranslationUnitDecl *>(TUD));
  }

  void visitVarDecl(const VarDecl *V, QualType SinkType, const Expr *Value,
                    const Decl *DeclWithIssue) const {
    if (shouldSkipVarDecl(V))
      return;

    if (auto *DD = dyn_cast<DecompositionDecl>(V)) {
      const auto *InitList =
          Value ? dyn_cast<InitListExpr>(Value->IgnoreParenCasts()) : nullptr;
      if (InitList && InitList->getNumInits() != DD->bindings().size())
        InitList = nullptr;

      unsigned BindingIndex = 0;
      for (auto *BD : DD->bindings()) {
        const unsigned Index = BindingIndex++;
        auto *Binding = BD->getBinding();
        if (!Binding)
          continue;
        std::optional<bool> IsUncountedPtr = isUnsafePtr(Binding->getType());
        if (!IsUncountedPtr || !*IsUncountedPtr)
          continue;

        const Expr *Origin = nullptr;
        if (Model->checksForInteriorDestruction()) {
          const Expr *Source = InitList ? InitList->getInit(Index) : Value;
          if (isPtrOriginSafe(V, Source, DeclWithIssue, Origin,
                              Binding->getType()))
            continue;
        }
        reportBug(V, V->getType(), nullptr, BD, DeclWithIssue, Origin);
      }
    }

    std::optional<bool> IsUncountedPtr = isUnsafePtr(SinkType);
    if (IsUncountedPtr && *IsUncountedPtr) {
      const Expr *Origin = nullptr;
      // The element of a fast enumeration is kept alive by the collection,
      // which can't be mutated during the enumeration. Treat the collection as
      // the initial value of the element.
      if (!Value) {
        if (auto *FCS = findObjCForCollectionStmtOfElement(V))
          Value = FCS->getCollection();
      }
      if (Value) {
        if (isPtrOriginSafe(V, Value, DeclWithIssue, Origin, SinkType))
          return;
      } else if (Model->checksForInteriorDestruction())
        return;
      reportBug(V, SinkType, Value, nullptr, DeclWithIssue, Origin);
      return;
    }

    visitStackOnlyViewVarDecl(V, SinkType, Value, DeclWithIssue);
  }

  bool isUnsafeRef(QualType T) const { return isUnsafePtr(T).value_or(false); }

  const FieldDecl *unsafeViewReference(const CXXRecordDecl *RD) const {
    return findStackOnlyViewReference(
        RD, [&](QualType T) { return isUnsafeRef(T); });
  }

  QualType sourceType(const VarDecl *V, const Expr *Source) const {
    QualType T = Source->getType();
    if (T->isPointerType() || T->isReferenceType())
      return T;
    return V->getASTContext().getLValueReferenceType(T);
  }

  // A stack-only view variable holds references for its whole scope, so each
  // thing it refers to must be as safe as a raw reference local would be.
  void visitStackOnlyViewVarDecl(const VarDecl *V, QualType SinkType,
                                 const Expr *Value,
                                 const Decl *DeclWithIssue) const {
    // Parameters are checked by the caller, except when assigned here.
    if (!Value || Model->checksForInteriorDestruction())
      return;
    auto *ViewRD = getStackOnlyClass(SinkType);
    if (!ViewRD || !unsafeViewReference(ViewRD))
      return;
    // A view in static storage outlives any scope that could vouch for it.
    if (!V->hasLocalStorage()) {
      reportViewVariable(V, SinkType, Value, ViewRD, DeclWithIssue,
                         "with static storage");
      return;
    }
    SmallVector<const Expr *, 2> Sources;
    if (!findStackOnlyViewSources(Value, Sources,
                                  [&](QualType T) { return isUnsafeRef(T); })) {
      reportViewVariable(V, SinkType, Value, ViewRD, DeclWithIssue,
                         "whose referents cannot be determined");
      return;
    }
    llvm::SaveAndRestore Allow(AllowSameScopeGuardian, true);
    for (auto *Source : Sources) {
      QualType SourceType = sourceType(V, Source);
      if (!isUnsafePtr(SourceType).value_or(false))
        continue;
      const Expr *Origin = nullptr;
      if (isPtrOriginSafe(V, Source, DeclWithIssue, Origin, SourceType))
        continue;
      reportBug(V, SourceType, Source, nullptr, DeclWithIssue, Origin);
    }
  }

  // \returns true if everything the stack-only view \p View refers to is as
  // safe as the initial value of \p V must be.
  bool stackOnlyViewSourcesAreSafe(const VarDecl *V, const Expr *View,
                                   const Decl *DeclWithIssue) const {
    if (isCheckedStackOnlyView(View))
      return true;
    SmallVector<const Expr *, 2> Sources;
    if (!findStackOnlyViewSources(View, Sources,
                                  [&](QualType T) { return isUnsafeRef(T); }))
      return false;
    for (auto *Source : Sources) {
      QualType SourceType = sourceType(V, Source);
      if (!isUnsafePtr(SourceType).value_or(false))
        continue;
      const Expr *Origin = nullptr;
      if (!isPtrOriginSafe(V, Source, DeclWithIssue, Origin, SourceType))
        return false;
    }
    return true;
  }

  // A smart pointer local declared before \p V in the same function, and never
  // reassigned or otherwise mutated there, keeps its pointee alive for the
  // whole scope of \p V.
  bool isGuardedByEarlierLocal(const VarDecl *V, const Expr *Origin,
                               const Decl *DeclWithIssue) const {
    auto *Ref =
        Origin ? dyn_cast<DeclRefExpr>(Origin->IgnoreParenImpCasts()) : nullptr;
    if (!Ref)
      return false;
    auto *Guardian = dyn_cast_or_null<VarDecl>(Ref->getDecl());
    if (!Guardian || !Guardian->hasLocalStorage() || isa<ParmVarDecl>(Guardian))
      return false;
    if (Guardian->getDeclContext() != V->getDeclContext())
      return false;
    auto *Record = Guardian->getType()->getAsCXXRecordDecl();
    if (!Record || !Model->isSafePtr(Record))
      return false;
    if (!BR->getSourceManager().isBeforeInTranslationUnit(
            Guardian->getLocation(), V->getLocation()))
      return false;
    const Stmt *Body = nullptr;
    if (auto *FD = dyn_cast_or_null<FunctionDecl>(DeclWithIssue))
      Body = FD->getBody();
    else if (auto *MD = dyn_cast_or_null<ObjCMethodDecl>(DeclWithIssue))
      Body = MD->getBody();
    if (!Body)
      return false;
    GuardianVisitor Visitor(Guardian);
    return Visitor.TraverseStmt(const_cast<Stmt *>(Body));
  }

  bool isPtrOriginSafe(const VarDecl *V, const Expr *Value,
                       const Decl *DeclWithIssue, const Expr *&Origin,
                       QualType SinkType = QualType()) const {
    return tryToFindPtrOrigin(
        Value, /*StopAtFirstRefCountedObj=*/false,
        Model->checksForInteriorDestruction(),
        [&](const clang::CXXRecordDecl *Record) {
          return Model->isSafePtr(Record);
        },
        [&](const clang::QualType Type) { return Model->isSafePtrType(Type); },
        [&](const clang::Decl *D) {
          return Model->isSafeDecl(D, BR->getSourceManager());
        },
        [&](const clang::Expr *InitArgOrigin, bool IsSafe,
            bool OriginDependsOnFullExpressionTemporary,
            bool PtrIsLifetimeBoundToOrigin) {
          if (!InitArgOrigin)
            return true;

          if (IsSafe) {
            if (!OriginDependsOnFullExpressionTemporary)
              return true;
            if (!Origin)
              Origin = InitArgOrigin;
            return false;
          }

          if (isa<CXXThisExpr>(InitArgOrigin))
            return true;

          if (isNullPtr(InitArgOrigin))
            return true;

          if (isa<IntegerLiteral>(InitArgOrigin))
            return true;

          if (isConstOwnerPtrMemberExpr(InitArgOrigin))
            return true;

          // Reading a reference out of a stack-only view is as safe as what
          // the view refers to.
          if (const Expr *View = nullptr;
              !Model->checksForInteriorDestruction() &&
              isStackOnlyViewRead(InitArgOrigin, View))
            return stackOnlyViewSourcesAreSafe(V, View, DeclWithIssue);

          if (EFA.isACallToEnsureFn(InitArgOrigin))
            return true;

          if (Model->isSafeExpr(InitArgOrigin, PtrIsLifetimeBoundToOrigin,
                                SinkType, /*SinkMayEscape=*/false))
            return true;

          if (!Model->checksForInteriorDestruction() &&
              hasGuardian(V, InitArgOrigin, DeclWithIssue))
            return true;

          if (AllowSameScopeGuardian &&
              isGuardedByEarlierLocal(V, InitArgOrigin, DeclWithIssue))
            return true;

          if (!Origin)
            Origin = InitArgOrigin;
          return false;
        });
  }

  bool hasGuardian(const VarDecl *V, const Expr *InitArgOrigin,
                   const Decl *DeclWithIssue) const {
    auto *Ref = dyn_cast<DeclRefExpr>(InitArgOrigin);
    if (!Ref)
      return false;

    auto *MaybeGuardian = dyn_cast_or_null<VarDecl>(Ref->getFoundDecl());
    if (!MaybeGuardian)
      return false;

    QualType GuardianType = MaybeGuardian->getType();
    // The collection of a fast enumeration is evaluated before the loop body is
    // entered and keeps its elements alive. A raw pointer local variable or
    // parameter holding the collection is checked on its own, so it only needs
    // to be left untouched by the loop body.
    if (auto *FCS = findObjCForCollectionStmtOfElement(V);
        FCS && !GuardianType.isNull() && GuardianType->isAnyPointerType() &&
        (MaybeGuardian->isLocalVarDecl() || isa<ParmVarDecl>(MaybeGuardian))) {
      GuardianVisitor Visitor(MaybeGuardian, /*GuardianIsRawPtrOrRef=*/true);
      return Visitor.TraverseStmt(const_cast<Stmt *>(FCS->getBody()));
    }

    if (!GuardianType.isNull()) {
      if (auto *Record = GuardianType->getAsCXXRecordDecl()) {
        if (MaybeGuardian->isLocalVarDecl() &&
            (Model->isSafePtr(Record) ||
             isRefcountedStringsHack(MaybeGuardian))) {
          // The collection of a fast enumeration is evaluated before the loop
          // body is entered so the guardian only needs to outlive the body.
          if (auto *FCS = findObjCForCollectionStmtOfElement(V)) {
            GuardianVisitor Visitor(MaybeGuardian);
            return Visitor.TraverseStmt(const_cast<Stmt *>(FCS->getBody()));
          }
          if (isGuardedScopeEmbeddedInGuardianScope(V, MaybeGuardian))
            return true;
        }
      }
    }

    if (isa<ParmVarDecl>(MaybeGuardian)) {
      bool IsRawPtrOrRef = isUnsafePtr(GuardianType).value_or(false);
      GuardianVisitor Visitor{MaybeGuardian, IsRawPtrOrRef};
      if (auto *FD = dyn_cast<FunctionDecl>(DeclWithIssue))
        return Visitor.TraverseStmt(FD->getBody());
      if (auto *MD = dyn_cast<ObjCMethodDecl>(DeclWithIssue))
        return Visitor.TraverseStmt(MD->getBody());
    }

    return false;
  }

  bool shouldSkipVarDecl(const VarDecl *V) const {
    assert(V);
    if (isa<ImplicitParamDecl>(V))
      return true;
    if (V->isInitCapture())
      return true;
    return BR->getSourceManager().isInSystemHeader(V->getLocation());
  }

  void reportViewVariable(const VarDecl *V, QualType SinkType,
                          const Expr *Value, const CXXRecordDecl *ViewRD,
                          const Decl *DeclWithIssue, StringRef Problem) const {
    SmallString<100> Buf;
    llvm::raw_svector_ostream Os(Buf);
    if (isa<ParmVarDecl>(V))
      Os << "Parameter ";
    else if (V->hasLocalStorage())
      Os << "Local variable ";
    else if (V->isStaticLocal())
      Os << "Static local variable ";
    else
      Os << "Variable ";
    printQuotedQualifiedName(Os, V);
    Os << (SinkType.getNonReferenceType()->isPointerType()
               ? " is a pointer to stack-only view "
               : " is a stack-only view ");
    printQuotedQualifiedName(Os, ViewRD);
    Os << " " << Problem;
    // A parameter is only checked where it is assigned.
    bool AtValue = isa<ParmVarDecl>(V) && Value;
    PathDiagnosticLocation BSLoc(AtValue ? Value->getExprLoc()
                                         : V->getLocation(),
                                 BR->getSourceManager());
    auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
    Report->addRange(AtValue ? Value->getSourceRange() : V->getSourceRange());
    Report->setDeclWithIssue(DeclWithIssue);
    BR->emitReport(std::move(Report));
  }

  void reportBug(const VarDecl *V, QualType SinkType, const Expr *Value,
                 const Decl *BindingDecl, const Decl *DeclWithIssue,
                 const Expr *Origin) const {
    assert(V);
    SmallString<100> Buf;
    llvm::raw_svector_ostream Os(Buf);

    if (isa<ParmVarDecl>(V)) {
      Os << "Parameter ";
      printQuotedQualifiedName(Os, V);
      Os << " is a ";
      Model->describeHazard(Os, Origin, SinkType);

      SourceLocation ExprLoc = (Value) ? Value->getExprLoc() : V->getLocation();
      PathDiagnosticLocation BSLoc(ExprLoc, BR->getSourceManager());
      auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
      if (Value)
        Report->addRange(Value->getSourceRange());
      Report->setDeclWithIssue(DeclWithIssue);
      BR->emitReport(std::move(Report));
    } else {
      if (V->hasLocalStorage())
        Os << "Local variable ";
      else if (V->isStaticLocal())
        Os << "Static local variable ";
      else if (V->hasGlobalStorage())
        Os << "Global variable ";
      else
        Os << "Variable ";
      if (BindingDecl)
        Os << "'" << safeGetName(BindingDecl) << "'";
      else
        printQuotedQualifiedName(Os, V);
      Os << " is a ";
      Model->describeHazard(Os, Origin, SinkType);

      PathDiagnosticLocation BSLoc(V->getLocation(), BR->getSourceManager());
      auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
      Report->addRange(V->getSourceRange());
      Report->setDeclWithIssue(DeclWithIssue);
      BR->emitReport(std::move(Report));
    }
  }
};

class UncountedLocalVarsChecker final : public RawPtrRefLocalVarsChecker {
public:
  UncountedLocalVarsChecker()
      : RawPtrRefLocalVarsChecker("Uncounted raw pointer or reference not "
                                  "provably backed by ref-counted variable",
                                  makeRefPtrSafetyModel()) {}
};

class UncheckedLocalVarsChecker final : public RawPtrRefLocalVarsChecker {
public:
  UncheckedLocalVarsChecker()
      : RawPtrRefLocalVarsChecker("Unchecked raw pointer or reference not "
                                  "provably backed by checked variable",
                                  makeCheckedPtrSafetyModel()) {}
};

class UnretainedLocalVarsChecker final : public RawPtrRefLocalVarsChecker {
public:
  UnretainedLocalVarsChecker()
      : RawPtrRefLocalVarsChecker("Unretained raw pointer or reference not "
                                  "provably backed by a RetainPtr",
                                  makeRetainPtrSafetyModel()) {}
};

class UnborrowedLocalVarsChecker final : public RawPtrRefLocalVarsChecker {
public:
  UnborrowedLocalVarsChecker()
      : RawPtrRefLocalVarsChecker("Unborrowed raw pointer or reference not "
                                  "provably backed by a Borrow",
                                  makeBorrowSafetyModel()) {}
};

} // namespace

void ento::registerUncountedLocalVarsChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<UncountedLocalVarsChecker>();
}

bool ento::shouldRegisterUncountedLocalVarsChecker(const CheckerManager &) {
  return true;
}

void ento::registerUncheckedLocalVarsChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<UncheckedLocalVarsChecker>();
}

bool ento::shouldRegisterUncheckedLocalVarsChecker(const CheckerManager &) {
  return true;
}

void ento::registerUnretainedLocalVarsChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<UnretainedLocalVarsChecker>();
}

bool ento::shouldRegisterUnretainedLocalVarsChecker(const CheckerManager &) {
  return true;
}

void ento::registerUnborrowedLocalVarsChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<UnborrowedLocalVarsChecker>();
}

bool ento::shouldRegisterUnborrowedLocalVarsChecker(const CheckerManager &) {
  return true;
}
