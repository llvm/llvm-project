//=======- RawPtrRefMemberChecker.cpp ----------------------------*- C++ -*-==//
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
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DynamicRecursiveASTVisitor.h"
#include "clang/Basic/SourceManager.h"
#include "clang/StaticAnalyzer/Checkers/BuiltinCheckerRegistration.h"
#include "clang/StaticAnalyzer/Core/BugReporter/BugReporter.h"
#include "clang/StaticAnalyzer/Core/BugReporter/BugType.h"
#include "clang/StaticAnalyzer/Core/Checker.h"
#include "llvm/Support/Casting.h"
#include <optional>

using namespace clang;
using namespace ento;

namespace {

class RawPtrRefMemberChecker
    : public Checker<check::ASTDecl<TranslationUnitDecl>> {
private:
  BugType Bug;
  mutable BugReporter *BR;
  mutable llvm::DenseSet<const ObjCIvarDecl *> IvarDeclsToIgnore;

protected:
  const std::unique_ptr<PtrRefSafetyModel> Model;

public:
  RawPtrRefMemberChecker(const char *description,
                         std::unique_ptr<PtrRefSafetyModel> Model)
      : Bug(this, description, "WebKit coding guidelines"),
        Model(std::move(Model)) {}

  std::optional<bool> isUnsafePtr(QualType QT, bool IgnoreARC = false) const {
    return isUnsafePtrForStorage(*Model, QT, IgnoreARC);
  }

  void checkASTDecl(const TranslationUnitDecl *TUD, AnalysisManager &MGR,
                    BugReporter &BRArg) const {
    BR = &BRArg;

    // The calls to checkAST* from AnalysisConsumer don't
    // visit template instantiations or lambda classes. We
    // want to visit those, so we make our own RecursiveASTVisitor.
    struct LocalVisitor : ConstDynamicRecursiveASTVisitor {
      const RawPtrRefMemberChecker *Checker;
      explicit LocalVisitor(const RawPtrRefMemberChecker *Checker)
          : Checker(Checker) {
        assert(Checker);
        ShouldVisitTemplateInstantiations = true;
        ShouldVisitImplicitCode = false;
      }

      bool VisitTypedefDecl(const TypedefDecl *TD) override {
        if (auto *RTC = Checker->Model->retainTypeChecker())
          RTC->visitTypedef(TD);
        return true;
      }

      bool VisitRecordDecl(const RecordDecl *RD) override {
        Checker->visitRecordDecl(RD);
        return true;
      }

      bool VisitObjCContainerDecl(const ObjCContainerDecl *CD) override {
        Checker->visitObjCDecl(CD);
        return true;
      }

      bool VisitFunctionDecl(const FunctionDecl *FD) override {
        Checker->visitFunctionDecl(FD);
        return true;
      }
    };

    LocalVisitor visitor(this);
    if (auto *RTC = Model->retainTypeChecker())
      RTC->visitTranslationUnitDecl(TUD);
    visitor.TraverseDecl(TUD);
  }

  bool isUnsafeRef(QualType T) const { return isUnsafePtr(T).value_or(false); }

  // Whoever constructs a stack-only view vouches for its
  // [[clang::lifetimebound]] arguments, so the view's constructors must only
  // make it refer to what those arguments refer to.
  void visitFunctionDecl(const FunctionDecl *FD) const {
    auto *Ctor = dyn_cast<CXXConstructorDecl>(FD);
    if (!Ctor || !Ctor->doesThisDeclarationHaveABody() ||
        Ctor->isDependentContext() || Ctor->isImplicit())
      return;
    if (BR->getSourceManager().isInSystemHeader(Ctor->getLocation()))
      return;
    visitStackOnlyViewConstructor(Ctor);
  }

  void visitStackOnlyViewConstructor(const CXXConstructorDecl *Ctor) const {
    auto *ViewRD = Ctor->getParent();
    // A copy or move refers to what the original does.
    if (!unsafeViewReference(ViewRD) || Ctor->isCopyOrMoveConstructor())
      return;
    auto IsUnsafe = [&](QualType T) { return isUnsafeRef(T); };
    for (auto *Init : Ctor->inits()) {
      const Expr *Value = Init->getInit();
      if (!Value)
        continue;
      if (auto *Field = Init->getMember()) {
        QualType T = Field->getType();
        // Only reference members and embedded views are exempted from the
        // member checks, so only they need to be vouched for.
        if (Field->hasAttr<SuppressAttr>() ||
            (T->isPointerType() && !isViewReferenceField(Field)))
          continue;
        if (isViewReferenceField(Field)) {
          if (IsUnsafe(T.getUnqualifiedType()) &&
              !isRootedInLifetimeBoundParams(Value, Ctor, IsUnsafe))
            reportUnrootedInitializer(Ctor, Init, Field, ViewRD);
          continue;
        }
        while (auto *AT = T->getAsArrayTypeUnsafe())
          T = AT->getElementType();
        if (findStackOnlyViewReference(getStackOnlyClass(T), IsUnsafe) &&
            !stackOnlyViewIsRootedInLifetimeBoundParams(Value, Ctor, IsUnsafe))
          reportUnrootedInitializer(Ctor, Init, Field, ViewRD);
        continue;
      }
      const CXXRecordDecl *BaseRD = nullptr;
      if (Init->isBaseInitializer())
        BaseRD = Init->getBaseClass()->getAsCXXRecordDecl();
      else if (Init->isDelegatingInitializer())
        BaseRD = ViewRD;
      if (findStackOnlyViewReference(BaseRD, IsUnsafe) &&
          !stackOnlyViewIsRootedInLifetimeBoundParams(Value, Ctor, IsUnsafe))
        reportUnrootedInitializer(Ctor, Init, nullptr, ViewRD,
                                  Init->isDelegatingInitializer());
    }
  }

  void visitRecordDecl(const RecordDecl *RD) const {
    if (shouldSkipDecl(RD))
      return;

    auto *CXXRD = dyn_cast<CXXRecordDecl>(RD);
    if (CXXRD && CXXRD->hasDefinition() && !isStackOnlyClass(CXXRD)) {
      // A class that can be heap-allocated must not derive from a stack-only
      // view, or the view could outlive the scope that vouched for it.
      for (auto &Base : CXXRD->bases()) {
        auto *BaseRD = Base.getType()->getAsCXXRecordDecl();
        if (auto *ViewMember = unsafeViewReference(BaseRD))
          reportStackOnlyViewMisuse(CXXRD, BaseRD, ViewMember, RD,
                                    /*IsBase=*/true);
      }
    }

    for (auto *Member : RD->fields())
      visitMember(Member, RD);
  }

  const FieldDecl *unsafeViewReference(const CXXRecordDecl *RD) const {
    return findStackOnlyViewReference(
        RD, [&](QualType T) { return isUnsafePtr(T).value_or(false); });
  }

  void visitMember(const FieldDecl *Member, const RecordDecl *RD) const {
    auto QT = Member->getType();
    const Type *MemberType = QT.getTypePtrOrNull();

    auto *ParentRD = dyn_cast<CXXRecordDecl>(RD);
    bool ParentIsStackOnly = isStackOnlyClass(ParentRD);
    // A reference member of a stack-only class is as safe as a reference
    // parameter: whoever constructs the object proves the referent outlives it.
    if (isViewReferenceField(Member) && ParentIsStackOnly)
      return;

    // Embedding a stack-only view, or an array of them, in a class that can be
    // heap-allocated would let the view outlive the scope that vouched for it.
    if (!ParentIsStackOnly) {
      QualType ElementType = QT;
      while (auto *AT = ElementType->getAsArrayTypeUnsafe())
        ElementType = AT->getElementType();
      auto *FieldRD = ElementType->getAsCXXRecordDecl();
      if (auto *ViewMember = unsafeViewReference(FieldRD)) {
        reportStackOnlyViewMisuse(Member, FieldRD, ViewMember, RD,
                                  /*IsBase=*/false);
        return;
      }
    }

    while (MemberType) {
      auto IsUnsafePtr = isUnsafePtr(QT);
      if (IsUnsafePtr && *IsUnsafePtr)
        break;
      if (!MemberType->isPointerType())
        return;
      QT = MemberType->getPointeeType();
      MemberType = QT.getTypePtrOrNull();
    }

    if (!MemberType)
      return;

    if (auto *MemberCXXRD = MemberType->getPointeeCXXRecordDecl())
      reportBug(Member, MemberType, MemberCXXRD, RD);
    else if (auto *ObjCDecl = getObjCDeclFromObjCPtr(MemberType))
      reportBug(Member, MemberType, ObjCDecl, RD);
  }

  void visitObjCDecl(const ObjCContainerDecl *CD) const {
    if (BR->getSourceManager().isInSystemHeader(CD->getLocation()))
      return;

    if (auto *ID = dyn_cast<ObjCImplementationDecl>(CD)) {
      ObjCContainerDecl::PropertyMap map;
      CD->collectPropertiesToImplement(map);
      for (auto it : map)
        visitObjCPropertyDecl(CD, it.second);

      if (auto *Interface = ID->getClassInterface()) {
        for (auto *Ivar : Interface->ivars())
          visitIvarDecl(CD, Ivar);
      }
      for (auto *PropImpl : ID->property_impls())
        visitPropImpl(CD, PropImpl);
      for (auto *Ivar : ID->ivars())
        visitIvarDecl(CD, Ivar);
      return;
    }
  }

  void visitIvarDecl(const ObjCContainerDecl *CD,
                     const ObjCIvarDecl *Ivar) const {
    if (BR->getSourceManager().isInSystemHeader(Ivar->getLocation()))
      return;

    if (IvarDeclsToIgnore.contains(Ivar))
      return;

    auto QT = Ivar->getType();
    const Type *IvarType = QT.getTypePtrOrNull();
    if (!IvarType)
      return;

    auto IsUnsafePtr = isUnsafePtr(QT);
    if (!IsUnsafePtr || !*IsUnsafePtr)
      return;

    IvarDeclsToIgnore.insert(Ivar);

    if (auto *MemberCXXRD = IvarType->getPointeeCXXRecordDecl())
      reportBug(Ivar, IvarType, MemberCXXRD, CD);
    else if (auto *ObjCDecl = getObjCDeclFromObjCPtr(IvarType))
      reportBug(Ivar, IvarType, ObjCDecl, CD);
  }

  void visitObjCPropertyDecl(const ObjCContainerDecl *CD,
                             const ObjCPropertyDecl *PD) const {
    if (BR->getSourceManager().isInSystemHeader(PD->getLocation()))
      return;

    if (const ObjCInterfaceDecl *ID = dyn_cast<ObjCInterfaceDecl>(CD)) {
      auto *RTC = Model->retainTypeChecker();
      if (!RTC || !RTC->defaultSynthProperties() ||
          ID->isObjCRequiresPropertyDefs())
        return;
    }

    auto [IsUnsafe, PropType] = isPropImplUnsafePtr(PD);
    if (!IsUnsafe)
      return;

    if (auto *MemberCXXRD = PropType->getPointeeCXXRecordDecl())
      reportBug(PD, PropType, MemberCXXRD, CD);
    else if (auto *ObjCDecl = getObjCDeclFromObjCPtr(PropType))
      reportBug(PD, PropType, ObjCDecl, CD);
  }

  void visitPropImpl(const ObjCContainerDecl *CD,
                     const ObjCPropertyImplDecl *PID) const {
    if (BR->getSourceManager().isInSystemHeader(PID->getLocation()))
      return;

    if (PID->getPropertyImplementation() != ObjCPropertyImplDecl::Synthesize)
      return;

    auto *PropDecl = PID->getPropertyDecl();
    if (auto *IvarDecl = PID->getPropertyIvarDecl()) {
      if (IvarDeclsToIgnore.contains(IvarDecl))
        return;
      IvarDeclsToIgnore.insert(IvarDecl);
    }
    auto [IsUnsafe, PropType] = isPropImplUnsafePtr(PropDecl);
    if (!IsUnsafe)
      return;

    if (auto *MemberCXXRD = PropType->getPointeeCXXRecordDecl())
      reportBug(PropDecl, PropType, MemberCXXRD, CD);
    else if (auto *ObjCDecl = getObjCDeclFromObjCPtr(PropType))
      reportBug(PropDecl, PropType, ObjCDecl, CD);
  }

  std::pair<bool, const Type *>
  isPropImplUnsafePtr(const ObjCPropertyDecl *PD) const {
    if (!PD)
      return {false, nullptr};

    auto QT = PD->getType();
    const Type *PropType = QT.getTypePtrOrNull();
    if (!PropType)
      return {false, nullptr};

    // "assign" property doesn't retain even under ARC so treat it as unsafe.
    bool ignoreARC =
        !PD->isReadOnly() && PD->getSetterKind() == ObjCPropertyDecl::Assign;
    bool IsWeak =
        PD->getPropertyAttributes() & ObjCPropertyAttribute::kind_weak;
    bool HasSafeAttr = PD->isRetaining() || IsWeak;
    auto IsUnsafePtr = isUnsafePtr(QT, ignoreARC);
    return {IsUnsafePtr && *IsUnsafePtr && !HasSafeAttr, PropType};
  }

  bool shouldSkipDecl(const RecordDecl *RD) const {
    if (!RD->isThisDeclarationADefinition())
      return true;

    if (RD->isImplicit())
      return true;

    if (RD->isLambda())
      return true;

    // If the construct doesn't have a source file, then it's not something
    // we want to diagnose.
    const auto RDLocation = RD->getLocation();
    if (!RDLocation.isValid())
      return true;

    const auto Kind = RD->getTagKind();
    if (Kind != TagTypeKind::Struct && Kind != TagTypeKind::Class &&
        Kind != TagTypeKind::Union)
      return true;

    // Ignore CXXRecords that come from system headers.
    if (BR->getSourceManager().isInSystemHeader(RDLocation))
      return true;

    // Ref-counted smartpointers actually have raw-pointer to uncounted type as
    // a member but we trust them to handle it correctly.
    auto CXXRD = llvm::dyn_cast_or_null<CXXRecordDecl>(RD);
    if (CXXRD && isSmartPtr(CXXRD))
      return true;

    return false;
  }

  template <typename DeclType, typename PointeeType, typename ParentDeclType>
  void reportBug(const DeclType *Member, const Type *MemberType,
                 const PointeeType *Pointee,
                 const ParentDeclType *ClassCXXRD) const {
    assert(Member);
    assert(MemberType);
    assert(Pointee);

    SmallString<100> Buf;
    llvm::raw_svector_ostream Os(Buf);

    if (isa<ObjCContainerDecl>(ClassCXXRD)) {
      if (isa<ObjCPropertyDecl>(Member))
        Os << "Property ";
      else
        Os << "Instance variable ";
    } else
      Os << "Member variable ";
    printQuotedName(Os, Member);
    Os << " (of ";
    printQuotedQualifiedName(Os, ClassCXXRD);
    Os << ")";
    if (Member->getType().getTypePtrOrNull() == MemberType)
      Os << " is a ";
    else
      Os << " contains a ";
    if (printPointer(Os, MemberType) == PrintDeclKind::Pointer) {
      auto Typedef = MemberType->getAs<TypedefType>();
      assert(Typedef);
      printQuotedQualifiedName(Os, Typedef->getDecl());
    } else
      printQuotedQualifiedName(Os, Pointee);

    PathDiagnosticLocation BSLoc(Member->getSourceRange().getBegin(),
                                 BR->getSourceManager());
    auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
    Report->addRange(Member->getSourceRange());
    if (auto *EnclosingCtx = Member->getDeclContext())
      Report->setDeclWithIssue(Decl::castFromDeclContext(EnclosingCtx));
    BR->emitReport(std::move(Report));
  }

  void reportUnrootedInitializer(const CXXConstructorDecl *Ctor,
                                 const CXXCtorInitializer *Init,
                                 const FieldDecl *Field,
                                 const CXXRecordDecl *ViewRD,
                                 bool IsDelegating = false) const {
    SmallString<100> Buf;
    llvm::raw_svector_ostream Os(Buf);
    if (IsDelegating) {
      Os << "Constructor of stack-only view ";
      printQuotedQualifiedName(Os, ViewRD);
      Os << " delegates with arguments that are not [[clang::lifetimebound]] "
            "parameters";
    } else {
      if (Field) {
        Os << "Member ";
        printQuotedName(Os, Field);
      } else
        Os << "Base";
      Os << " of stack-only view ";
      printQuotedQualifiedName(Os, ViewRD);
      Os << " is not initialized from [[clang::lifetimebound]] parameters";
    }
    SourceLocation Loc = Init->getSourceLocation();
    if (!Loc.isValid())
      Loc = Ctor->getLocation();
    PathDiagnosticLocation BSLoc(Loc, BR->getSourceManager());
    auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
    Report->addRange(Init->getSourceRange());
    Report->setDeclWithIssue(Ctor);
    BR->emitReport(std::move(Report));
  }

  void reportStackOnlyViewMisuse(const NamedDecl *Member,
                                 const CXXRecordDecl *ViewRD,
                                 const FieldDecl *ViewMember,
                                 const RecordDecl *ClassRD, bool IsBase) const {
    SmallString<100> Buf;
    llvm::raw_svector_ostream Os(Buf);
    if (IsBase) {
      Os << "Class ";
      printQuotedQualifiedName(Os, ClassRD);
      Os << " can be heap-allocated but derives from stack-only ";
    } else {
      Os << "Member variable ";
      printQuotedName(Os, Member);
      Os << " (of ";
      printQuotedQualifiedName(Os, ClassRD);
      Os << ") is a stack-only ";
    }
    printQuotedQualifiedName(Os, ViewRD);
    Os << " whose member ";
    printQuotedName(Os, ViewMember);
    Os << " is a reference to " << Model->typeName();
    if (auto *Pointee =
            ViewMember->getType().getNonReferenceType()->getAsCXXRecordDecl()) {
      Os << " ";
      printQuotedQualifiedName(Os, Pointee);
    }

    PathDiagnosticLocation BSLoc(Member->getSourceRange().getBegin(),
                                 BR->getSourceManager());
    auto Report = std::make_unique<BasicBugReport>(Bug, Os.str(), BSLoc);
    Report->addRange(Member->getSourceRange());
    if (IsBase)
      Report->setDeclWithIssue(Member);
    else if (auto *EnclosingCtx = Member->getDeclContext())
      Report->setDeclWithIssue(Decl::castFromDeclContext(EnclosingCtx));
    BR->emitReport(std::move(Report));
  }

  enum class PrintDeclKind { Pointee, Pointer };
  PrintDeclKind printPointer(llvm::raw_svector_ostream &Os,
                             const Type *T) const {
    // Retain/OS types are frequently spelled through a typedef (e.g. CFXXXRef);
    // print the typedef name rather than desugaring to the pointee.
    if (Model->retainTypeChecker() && !isa<ObjCObjectPointerType>(T) &&
        T->getAs<TypedefType>()) {
      Os << Model->typeName() << " ";
      return PrintDeclKind::Pointer;
    }
    T = T->getUnqualifiedDesugaredType();
    bool IsPtr = isa<PointerType, ObjCObjectPointerType>(T);
    Os << (IsPtr ? "raw pointer" : "reference") << " to " << Model->typeName()
       << " ";
    return PrintDeclKind::Pointee;
  }
};

class NoUncountedMemberChecker final : public RawPtrRefMemberChecker {
public:
  NoUncountedMemberChecker()
      : RawPtrRefMemberChecker("Member variable is a raw-pointer/reference to "
                               "reference-countable type",
                               makeRefPtrSafetyModel()) {}
};

class NoUncheckedPtrMemberChecker final : public RawPtrRefMemberChecker {
public:
  NoUncheckedPtrMemberChecker()
      : RawPtrRefMemberChecker("Member variable is a raw-pointer/reference to "
                               "checked-pointer capable type",
                               makeCheckedPtrSafetyModel()) {}
};

class NoUnretainedMemberChecker final : public RawPtrRefMemberChecker {
public:
  NoUnretainedMemberChecker()
      : RawPtrRefMemberChecker("Member variable is a raw-pointer/reference to "
                               "retainable type",
                               makeRetainPtrSafetyModel()) {}
};

} // namespace

void ento::registerNoUncountedMemberChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<NoUncountedMemberChecker>();
}

bool ento::shouldRegisterNoUncountedMemberChecker(const CheckerManager &Mgr) {
  return true;
}

void ento::registerNoUncheckedPtrMemberChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<NoUncheckedPtrMemberChecker>();
}

bool ento::shouldRegisterNoUncheckedPtrMemberChecker(
    const CheckerManager &Mgr) {
  return true;
}

void ento::registerNoUnretainedMemberChecker(CheckerManager &Mgr) {
  Mgr.registerChecker<NoUnretainedMemberChecker>();
}

bool ento::shouldRegisterNoUnretainedMemberChecker(const CheckerManager &Mgr) {
  return true;
}
