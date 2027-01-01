//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This provides C++ code generation targeting the Itanium C++ ABI.  The class
// in this file generates structures that follow the Itanium C++ ABI, which is
// documented at:
//  https://itanium-cxx-abi.github.io/cxx-abi/abi.html
//  https://itanium-cxx-abi.github.io/cxx-abi/abi-eh.html
//
// It also supports the closely-related ARM ABI, documented at:
// https://developer.arm.com/documentation/ihi0041/g/
//
//===----------------------------------------------------------------------===//

#include "CIRGenCXXABI.h"
#include "CIRGenFunction.h"

#include "clang/AST/ExprCXX.h"
#include "clang/AST/GlobalDecl.h"
#include "clang/AST/Mangle.h"
#include "clang/AST/TypeBase.h"
#include "clang/AST/VTableBuilder.h"
#include "clang/CIR/MissingFeatures.h"
#include "clang/CodeGenUtils/ItaniumCXXABIUtils.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace clang;
using namespace clang::CIRGen;

namespace {

class CIRGenItaniumCXXABI : public CIRGenCXXABI {
protected:
  /// All the vtables which have been defined.
  llvm::DenseMap<const CXXRecordDecl *, cir::GlobalOp> vtables;

public:
  CIRGenItaniumCXXABI(CIRGenModule &cgm) : CIRGenCXXABI(cgm) {}

  AddedStructorArgs getImplicitConstructorArgs(CIRGenFunction &cgf,
                                               const CXXConstructorDecl *d,
                                               CXXCtorType type,
                                               bool forVirtualBase,
                                               bool delegating) override;

  bool needsVTTParameter(clang::GlobalDecl gd) override;

  AddedStructorArgCounts
  buildStructorSignature(GlobalDecl gd,
                         llvm::SmallVectorImpl<CanQualType> &argTys) override;

  void emitInstanceFunctionProlog(SourceLocation loc,
                                  CIRGenFunction &cgf) override;

  void addImplicitStructorParams(CIRGenFunction &cgf, QualType &resTy,
                                 FunctionArgList &params) override;
  mlir::Value getCXXDestructorImplicitParam(CIRGenFunction &cgf,
                                            const CXXDestructorDecl *dd,
                                            CXXDtorType type,
                                            bool forVirtualBase,
                                            bool delegating) override;
  void emitCXXConstructors(const clang::CXXConstructorDecl *d) override;
  void emitCXXDestructors(const clang::CXXDestructorDecl *d) override;
  void emitCXXStructor(clang::GlobalDecl gd) override;

  void emitDestructorCall(CIRGenFunction &cgf, const CXXDestructorDecl *dd,
                          CXXDtorType type, bool forVirtualBase,
                          bool delegating, Address thisAddr,
                          QualType thisTy) override;
  void registerGlobalDtor(const VarDecl *vd, cir::FuncOp dtor,
                          mlir::Value addr) override;
  void emitVirtualObjectDelete(CIRGenFunction &cgf, const CXXDeleteExpr *de,
                               Address ptr, QualType elementType,
                               const CXXDestructorDecl *dtor) override;

  void emitRethrow(CIRGenFunction &cgf, bool isNoReturn) override;
  void emitThrow(CIRGenFunction &cgf, const CXXThrowExpr *e) override;

  bool useThunkForDtorVariant(const CXXDestructorDecl *dtor,
                              CXXDtorType dt) const override {
    // Itanium does not emit any destructor variant as an inline thunk.
    // Delegating may occur as an optimization, but all variants are either
    // emitted with external linkage or as linkonce if they are inline and used.
    return false;
  }

  bool isVirtualOffsetNeededForVTableField(CIRGenFunction &cgf,
                                           CIRGenFunction::VPtr vptr) override;

  cir::GlobalOp getAddrOfVTable(const CXXRecordDecl *rd,
                                CharUnits vptrOffset) override;
  CIRGenCallee getVirtualFunctionPointer(CIRGenFunction &cgf,
                                         clang::GlobalDecl gd, Address thisAddr,
                                         mlir::Type ty, SourceLocation loc,
                                         const CallExpr *ce) override;
  mlir::Value emitVirtualDestructorCall(CIRGenFunction &cgf,
                                        const CXXDestructorDecl *dtor,
                                        CXXDtorType dtorType, Address thisAddr,
                                        DeleteOrMemberCallExpr e) override;

  bool canSpeculativelyEmitVTable(const CXXRecordDecl *RD) const override;
  bool canSpeculativelyEmitVTableAsBaseClass(const CXXRecordDecl *RD) const;

  mlir::Value getVTableAddressPoint(BaseSubobject base,
                                    const CXXRecordDecl *vtableClass) override;
  cir::GlobalViewAttr
  getVTableAddressPointAttr(BaseSubobject base,
                            const CXXRecordDecl *vtableClass) override;
  mlir::Value getVTableAddressPointInStructorWithVTT(
      CIRGenFunction &cgf, const CXXRecordDecl *vtableClass, BaseSubobject base,
      const CXXRecordDecl *nearestVBase);

  mlir::Value getVTableAddressPointInStructor(
      CIRGenFunction &cgf, const clang::CXXRecordDecl *vtableClass,
      clang::BaseSubobject base,
      const clang::CXXRecordDecl *nearestVBase) override;
  void emitVTableDefinitions(CIRGenVTables &cgvt,
                             const CXXRecordDecl *rd) override;
  void emitVirtualInheritanceTables(const CXXRecordDecl *rd) override;

  void setThunkLinkage(cir::FuncOp thunk, bool forVTable, GlobalDecl gd,
                       bool returnAdjustment) override {
    if (forVTable && !thunk.hasLocalLinkage())
      thunk.setLinkage(cir::GlobalLinkageKind::AvailableExternallyLinkage);
    const auto *nd = cast<NamedDecl>(gd.getDecl());
    cgm.setGVProperties(thunk, nd);
  }

  bool exportThunk() override { return true; }

  mlir::Value performThisAdjustment(CIRGenFunction &cgf, Address thisAddr,
                                    const CXXRecordDecl *unadjustedClass,
                                    const ThunkInfo &ti) override;

  mlir::Value performReturnAdjustment(CIRGenFunction &cgf, Address ret,
                                      const CXXRecordDecl *unadjustedClass,
                                      const ReturnAdjustment &ra) override;

  bool shouldTypeidBeNullChecked(QualType srcTy) override;
  mlir::Value emitTypeid(CIRGenFunction &cgf, QualType SrcRecordTy,
                         Address thisPtr, mlir::Type StdTypeInfoPtrTy) override;
  void emitBadTypeidCall(CIRGenFunction &cgf, mlir::Location loc) override;

  mlir::Attribute getAddrOfRTTIDescriptor(mlir::Location loc,
                                          QualType ty) override;

  StringRef getPureVirtualCallName() override { return "__cxa_pure_virtual"; }
  StringRef getDeletedVirtualCallName() override {
    return "__cxa_deleted_virtual";
  }

  CatchTypeInfo
  getAddrOfCXXCatchHandlerType(mlir::Location loc, QualType ty,
                               QualType catchHandlerType) override {
    auto rtti = dyn_cast<cir::GlobalViewAttr>(getAddrOfRTTIDescriptor(loc, ty));
    assert(rtti && "expected GlobalViewAttr");
    return CatchTypeInfo{rtti, 0};
  }

  bool doStructorsInitializeVPtrs(const CXXRecordDecl *vtableClass) override {
    return true;
  }

  size_t getSrcArgforCopyCtor(const CXXConstructorDecl *,
                              FunctionArgList &args) const override {
    assert(!args.empty() && "expected the arglist to not be empty!");
    return args.size() - 1;
  }

  void emitBadCastCall(CIRGenFunction &cgf, mlir::Location loc) override;

  mlir::Value
  getVirtualBaseClassOffset(mlir::Location loc, CIRGenFunction &cgf,
                            Address thisAddr, const CXXRecordDecl *classDecl,
                            const CXXRecordDecl *baseClassDecl) override;

  // The traditional clang CodeGen emits calls to `__dynamic_cast` directly into
  // LLVM in the `emitDynamicCastCall` function. In CIR, `dynamic_cast`
  // expressions are lowered to `cir.dyn_cast` ops instead of calls to runtime
  // functions. So during CIRGen we don't need the `emitDynamicCastCall`
  // function that clang CodeGen has.
  mlir::Value emitDynamicCast(CIRGenFunction &cgf, mlir::Location loc,
                              QualType srcRecordTy, QualType destRecordTy,
                              cir::PointerType destCIRTy, bool isRefCast,
                              Address src) override;

  cir::MethodAttr buildVirtualMethodAttr(cir::MethodType methodTy,
                                         const CXXMethodDecl *md) override;

  Address initializeArrayCookie(CIRGenFunction &cgf, Address newPtr,
                                mlir::Value numElements, const CXXNewExpr *e,
                                QualType elementType) override;

  bool isZeroInitializable(const MemberPointerType *MPT) override;

protected:
  CharUnits getArrayCookieSizeImpl(QualType elementType) override;

  /**************************** RTTI Uniqueness ******************************/
  /// Returns true if the ABI requires RTTI type_info objects to be unique
  /// across a program.
  virtual bool shouldRTTIBeUnique() const { return true; }

public:
  /// What sort of unique-RTTI behavior should we use?
  enum RTTIUniquenessKind {
    /// We are guaranteeing, or need to guarantee, that the RTTI string
    /// is unique.
    RUK_Unique,

    /// We are not guaranteeing uniqueness for the RTTI string, so we
    /// can demote to hidden visibility but must use string comparisons.
    RUK_NonUniqueHidden,

    /// We are not guaranteeing uniqueness for the RTTI string, so we
    /// have to use string comparisons, but we also have to emit it with
    /// non-hidden visibility.
    RUK_NonUniqueVisible
  };

  /// Return the required visibility status for the given type and linkage in
  /// the current ABI.
  RTTIUniquenessKind
  classifyRTTIUniqueness(QualType canTy, cir::GlobalLinkageKind linkage) const;

private:
  bool hasAnyUnusedVirtualInlineFunction(const CXXRecordDecl *rd) const;
  bool isVTableHidden(const CXXRecordDecl *rd) const;

  void emitFundamentalRTTIDescriptors(const CXXRecordDecl *rd);
};

/// The Fuchsia ABI is the Itanium ABI, except that constructors and destructors
/// return `this`.
class CIRGenFuchsiaCXXABI final : public CIRGenItaniumCXXABI {
public:
  explicit CIRGenFuchsiaCXXABI(CIRGenModule &cgm) : CIRGenItaniumCXXABI(cgm) {}

private:
  bool constructorsAndDestructorsReturnThis() const override { return true; }
};

class CIRGenWebAssemblyCXXABI final : public CIRGenItaniumCXXABI {
public:
  explicit CIRGenWebAssemblyCXXABI(CIRGenModule &cgm)
      : CIRGenItaniumCXXABI(cgm) {}

private:
  bool constructorsAndDestructorsReturnThis() const override { return true; }
  bool canCallMismatchedFunctionType() const override { return false; }
};

class CIRGenARMCXXABI : public CIRGenItaniumCXXABI {
public:
  explicit CIRGenARMCXXABI(CIRGenModule &cgm) : CIRGenItaniumCXXABI(cgm) {}

  void emitReturnFromThunk(CIRGenFunction &cgf, RValue rv,
                           QualType resultType) override;

  CharUnits getArrayCookieElementAlign(QualType elementType) const override;

  Address initializeArrayCookie(CIRGenFunction &cgf, Address newPtr,
                                mlir::Value numElements, const CXXNewExpr *e,
                                QualType elementType) override;

protected:
  CharUnits getArrayCookieSizeImpl(QualType elementType) override;

private:
  bool constructorsAndDestructorsReturnThis() const override { return true; }
};

class CIRGenAppleARM64CXXABI final : public CIRGenARMCXXABI {
public:
  explicit CIRGenAppleARM64CXXABI(CIRGenModule &cgm) : CIRGenARMCXXABI(cgm) {}

private:
  // ARM64 libraries are prepared for non-unique RTTI.
  bool shouldRTTIBeUnique() const override { return false; }
};

} // namespace

void CIRGenItaniumCXXABI::emitInstanceFunctionProlog(SourceLocation loc,
                                                     CIRGenFunction &cgf) {
  // Naked functions have no prolog.
  if (cgf.curFuncDecl && cgf.curFuncDecl->hasAttr<NakedAttr>())
    return;

  /// Initialize the 'this' slot. In the Itanium C++ ABI, no prologue
  /// adjustments are required, because they are all handled by thunks.
  setCXXABIThisValue(cgf, loadIncomingCXXThis(cgf));

  /// Initialize the 'vtt' slot if needed.
  if (getStructorImplicitParamDecl(cgf)) {
    cir::LoadOp val = cgf.getBuilder().createLoad(
        cgf.getLoc(loc),
        cgf.getAddrOfLocalVar(getStructorImplicitParamDecl(cgf)));
    setStructorImplicitParamValue(cgf, val);
  }

  /// If this is a function that the ABI specifies returns 'this', initialize
  /// the return slot to this' at the start of the function.
  ///
  /// Unlike the setting of return types, this is done within the ABI
  /// implementation instead of by clients of CIRGenCXXBI because:
  /// 1) getThisValue is currently protected
  /// 2) in theory, an ABI could implement 'this' returns some other way;
  ///    HasThisReturn only specifies a contract, not the implementation
  if (hasThisReturn(cgf.curGD))
    cgf.getBuilder().createStore(cgf.getLoc(loc), cgf.cxxabiThisValue,
                                 cgf.returnValue);
}

CIRGenCXXABI::AddedStructorArgCounts
CIRGenItaniumCXXABI::buildStructorSignature(
    GlobalDecl gd, llvm::SmallVectorImpl<CanQualType> &argTys) {
  clang::ASTContext &astContext = cgm.getASTContext();

  // All parameters are already in place except VTT, which goes after 'this'.
  // These are clang types, so we don't need to worry about sret yet.

  // Check if we need to add a VTT parameter (which has type global void **).
  if ((isa<CXXConstructorDecl>(gd.getDecl()) ? gd.getCtorType() == Ctor_Base
                                             : gd.getDtorType() == Dtor_Base) &&
      cast<CXXMethodDecl>(gd.getDecl())->getParent()->getNumVBases() != 0) {
    LangAS as = cgm.getGlobalVarAddressSpace(nullptr);
    QualType q = astContext.getAddrSpaceQualType(astContext.VoidPtrTy, as);
    argTys.insert(argTys.begin() + 1,
                  astContext.getPointerType(CanQualType::CreateUnsafe(q)));
    return AddedStructorArgCounts::withPrefix(1);
  }

  return AddedStructorArgCounts{};
}

// Find out how to cirgen the complete destructor and constructor
namespace {
enum class StructorCIRGen { Emit, RAUW, Alias, COMDAT };
}

static StructorCIRGen getCIRGenToUse(CIRGenModule &cgm,
                                     const CXXMethodDecl *md) {
  if (!cgm.getCodeGenOpts().CXXCtorDtorAliases)
    return StructorCIRGen::Emit;

  // The complete and base structors are not equivalent if there are any virtual
  // bases, so emit separate functions.
  if (md->getParent()->getNumVBases())
    return StructorCIRGen::Emit;

  GlobalDecl aliasDecl;
  if (const auto *dd = dyn_cast<CXXDestructorDecl>(md)) {
    aliasDecl = GlobalDecl(dd, Dtor_Complete);
  } else {
    const auto *cd = cast<CXXConstructorDecl>(md);
    aliasDecl = GlobalDecl(cd, Ctor_Complete);
  }

  cir::GlobalLinkageKind linkage = cgm.getFunctionLinkage(aliasDecl);

  if (cir::isDiscardableIfUnused(linkage))
    return StructorCIRGen::RAUW;

  // FIXME: Should we allow available_externally aliases?
  if (!cir::isValidLinkage(linkage))
    return StructorCIRGen::RAUW;

  if (cir::isWeakForLinker(linkage)) {
    // Only ELF and wasm support COMDATs with arbitrary names (C5/D5).
    if (cgm.getTarget().getTriple().isOSBinFormatELF() ||
        cgm.getTarget().getTriple().isOSBinFormatWasm())
      return StructorCIRGen::COMDAT;
    return StructorCIRGen::Emit;
  }

  return StructorCIRGen::Alias;
}

static void emitConstructorDestructorAlias(CIRGenModule &cgm,
                                           GlobalDecl aliasDecl,
                                           GlobalDecl targetDecl) {
  cir::GlobalLinkageKind linkage = cgm.getFunctionLinkage(aliasDecl);

  // Does this function alias already exists?
  StringRef mangledName = cgm.getMangledName(aliasDecl);
  auto globalValue = dyn_cast_or_null<cir::CIRGlobalValueInterface>(
      cgm.getGlobalValue(mangledName));
  if (globalValue && !globalValue.isDeclaration())
    return;

  auto entry = cast_or_null<cir::FuncOp>(cgm.getGlobalValue(mangledName));

  // Retrieve aliasee info.
  auto aliasee = cast<cir::FuncOp>(cgm.getAddrOfGlobal(targetDecl));

  // Populate actual alias.
  cir::FuncOp alias =
      cgm.emitAliasForGlobal(mangledName, entry, aliasDecl, aliasee, linkage);

  // Alias constructors and destructors are always unnamed_addr.
  alias.setUnnamedAddr(true);
}

void CIRGenItaniumCXXABI::emitCXXStructor(GlobalDecl gd) {
  auto *md = cast<CXXMethodDecl>(gd.getDecl());
  StructorCIRGen cirGenType = getCIRGenToUse(cgm, md);
  const auto *cd = dyn_cast<CXXConstructorDecl>(md);
  const CXXDestructorDecl *dd = cd ? nullptr : cast<CXXDestructorDecl>(md);

  if (cd ? gd.getCtorType() == Ctor_Complete
         : gd.getDtorType() == Dtor_Complete) {
    GlobalDecl baseDecl =
        cd ? gd.getWithCtorType(Ctor_Base) : gd.getWithDtorType(Dtor_Base);
    ;

    if (cirGenType == StructorCIRGen::Alias ||
        cirGenType == StructorCIRGen::COMDAT) {
      emitConstructorDestructorAlias(cgm, gd, baseDecl);
      return;
    }

    if (cirGenType == StructorCIRGen::RAUW) {
      StringRef mangledName = cgm.getMangledName(gd);
      mlir::Operation *aliasee = cgm.getAddrOfGlobal(baseDecl);
      cgm.addReplacement(mangledName, aliasee);
      return;
    }
  }

  auto fn = cgm.codegenCXXStructor(gd);

  if (cirGenType == StructorCIRGen::COMDAT) {
    llvm::SmallString<256> comdatKey;
    llvm::raw_svector_ostream out(comdatKey);
    ItaniumMangleContext &mangler =
        cast<ItaniumMangleContext>(cgm.getCXXABI().getMangleContext());
    if (dd)
      mangler.mangleCXXDtorComdat(dd, out);
    else
      mangler.mangleCXXCtorComdat(cd, out);
    fn.setComdat(llvm::StringRef(comdatKey));
  } else {
    cgm.maybeSetTrivialComdat(*md, fn);
  }
}

void CIRGenItaniumCXXABI::addImplicitStructorParams(CIRGenFunction &cgf,
                                                    QualType &resTy,
                                                    FunctionArgList &params) {
  const auto *md = cast<CXXMethodDecl>(cgf.curGD.getDecl());
  assert(isa<CXXConstructorDecl>(md) || isa<CXXDestructorDecl>(md));

  // Check if we need a VTT parameter as well.
  if (needsVTTParameter(cgf.curGD)) {
    ASTContext &astContext = cgm.getASTContext();

    // FIXME: avoid the fake decl
    LangAS as = cgm.getGlobalVarAddressSpace(nullptr);
    QualType q = astContext.getAddrSpaceQualType(astContext.VoidPtrTy, as);
    QualType t = astContext.getPointerType(q);
    auto *vttDecl = ImplicitParamDecl::Create(
        astContext, /*DC=*/nullptr, md->getLocation(),
        &astContext.Idents.get("vtt"), t, ImplicitParamKind::CXXVTT);
    params.insert(params.begin() + 1, vttDecl);
    getStructorImplicitParamDecl(cgf) = vttDecl;
  }
}

void CIRGenItaniumCXXABI::emitCXXConstructors(const CXXConstructorDecl *d) {
  // Just make sure we're in sync with TargetCXXABI.
  assert(cgm.getTarget().getCXXABI().hasConstructorVariants());

  // The constructor used for constructing this as a base class;
  // ignores virtual bases.
  cgm.emitGlobal(GlobalDecl(d, Ctor_Base));

  // The constructor used for constructing this as a complete class;
  // constructs the virtual bases, then calls the base constructor.
  if (!d->getParent()->isAbstract()) {
    // We don't need to emit the complete ctro if the class is abstract.
    cgm.emitGlobal(GlobalDecl(d, Ctor_Complete));
  }
}

void CIRGenItaniumCXXABI::emitCXXDestructors(const CXXDestructorDecl *d) {
  // The destructor used for destructing this as a base class; ignores
  // virtual bases.
  cgm.emitGlobal(GlobalDecl(d, Dtor_Base));

  // The destructor used for destructing this as a most-derived class;
  // call the base destructor and then destructs any virtual bases.
  cgm.emitGlobal(GlobalDecl(d, Dtor_Complete));

  // The destructor in a virtual table is always a 'deleting'
  // destructor, which calls the complete destructor and then uses the
  // appropriate operator delete.
  if (d->isVirtual())
    cgm.emitGlobal(GlobalDecl(d, Dtor_Deleting));
}

CIRGenCXXABI::AddedStructorArgs CIRGenItaniumCXXABI::getImplicitConstructorArgs(
    CIRGenFunction &cgf, const CXXConstructorDecl *d, CXXCtorType type,
    bool forVirtualBase, bool delegating) {
  if (!needsVTTParameter(GlobalDecl(d, type)))
    return AddedStructorArgs{};

  // Insert the implicit 'vtt' argument as the second argument. Make sure to
  // correctly reflect its address space, which can differ from generic on
  // some targets.
  mlir::Value vtt =
      cgf.getVTTParameter(GlobalDecl(d, type), forVirtualBase, delegating);
  ASTContext &astContext = cgm.getASTContext();
  LangAS as = cgm.getGlobalVarAddressSpace(nullptr);
  QualType q = astContext.getAddrSpaceQualType(astContext.VoidPtrTy, as);
  QualType vttTy = astContext.getPointerType(q);
  return AddedStructorArgs::withPrefix({{vtt, vttTy}});
}

/// Return whether the given global decl needs a VTT (virtual table table)
/// parameter, which it does if it's a base constructor or destructor with
/// virtual bases.
bool CIRGenItaniumCXXABI::needsVTTParameter(GlobalDecl gd) {
  auto *md = cast<CXXMethodDecl>(gd.getDecl());

  // We don't have any virtual bases, just return early.
  if (!md->getParent()->getNumVBases())
    return false;

  // Check if we have a base constructor.
  if (isa<CXXConstructorDecl>(md) && gd.getCtorType() == Ctor_Base)
    return true;

  // Check if we have a base destructor.
  if (isa<CXXDestructorDecl>(md) && gd.getDtorType() == Dtor_Base)
    return true;

  return false;
}

void CIRGenItaniumCXXABI::emitVTableDefinitions(CIRGenVTables &cgvt,
                                                const CXXRecordDecl *rd) {
  cir::GlobalOp vtable = getAddrOfVTable(rd, CharUnits());
  if (vtable.hasInitializer())
    return;

  ItaniumVTableContext &vtContext = cgm.getItaniumVTableContext();
  const VTableLayout &vtLayout = vtContext.getVTableLayout(rd);
  cir::GlobalLinkageKind linkage = cgm.getVTableLinkage(rd);
  mlir::Attribute rtti =
      cgm.getAddrOfRTTIDescriptor(cgm.getLoc(rd->getBeginLoc()),
                                  cgm.getASTContext().getCanonicalTagType(rd));

  // Classic codegen uses ConstantInitBuilder here, which is a very general
  // and feature-rich class to generate initializers for global values.
  // For now, this is using a simpler approach to create the initializer in CIR.
  cgvt.createVTableInitializer(vtable, vtLayout, rtti,
                               cir::isLocalLinkage(linkage));

  // Set the correct linkage. The global was created as a declaration, which
  // MLIR requires to be private, so the visibility has to follow the linkage of
  // the definition.
  vtable.setLinkage(linkage);
  mlir::SymbolTable::setSymbolVisibility(
      vtable, CIRGenModule::getMLIRVisibility(vtable));

  if (cgm.mayVTableBeDuplicated(linkage))
    vtable.setUnnamedAddr(true);

  if (cgm.supportsCOMDAT() && cir::isWeakForLinker(linkage))
    vtable.setSelfComdat();

  // Set the right visibility.
  cgm.setGVProperties(vtable, rd);

  // If this is the magic class __cxxabiv1::__fundamental_type_info,
  // we will emit the typeinfo for the fundamental types. This is the
  // same behaviour as GCC.
  const DeclContext *DC = rd->getDeclContext();
  if (rd->getIdentifier() &&
      rd->getIdentifier()->isStr("__fundamental_type_info") &&
      isa<NamespaceDecl>(DC) && cast<NamespaceDecl>(DC)->getIdentifier() &&
      cast<NamespaceDecl>(DC)->getIdentifier()->isStr("__cxxabiv1") &&
      DC->getParent()->isTranslationUnit()) {
    emitFundamentalRTTIDescriptors(rd);
  }

  [[maybe_unused]] auto vtableAsGlobalValue =
      dyn_cast<cir::CIRGlobalValueInterface>(*vtable);
  assert(vtableAsGlobalValue && "VTable must support CIRGlobalValueInterface");
  // Always emit type metadata on non-available_externally definitions, and on
  // available_externally definitions if we are performing whole program
  // devirtualization. For WPD we need the type metadata on all vtable
  // definitions to ensure we associate derived classes with base classes
  // defined in headers but with a strong definition only in a shared
  // library.
  if (!vtable.isDeclarationForLinker() ||
      cgm.getCodeGenOpts().WholeProgramVTables ||
      cgm.getCodeGenOpts().DevirtualizeSpeculatively) {
    cgm.emitVTableTypeMetadata(rd, vtable, vtLayout);
    // Keep available_externally vtables alive for whole program analysis.
    if (vtable.isDeclarationForLinker()) {
      assert(cgm.getCodeGenOpts().WholeProgramVTables ||
             cgm.getCodeGenOpts().DevirtualizeSpeculatively);
      cgm.addCompilerUsedGlobal(vtable);
    }
  }
  if (cir::usesRelativeVTables(cgm.getModule()))
    cgvt.removeHwasanMetadata(vtable);
}

mlir::Value CIRGenItaniumCXXABI::emitVirtualDestructorCall(
    CIRGenFunction &cgf, const CXXDestructorDecl *dtor, CXXDtorType dtorType,
    Address thisAddr, DeleteOrMemberCallExpr expr) {
  auto *callExpr = dyn_cast<const CXXMemberCallExpr *>(expr);
  auto *delExpr = dyn_cast<const CXXDeleteExpr *>(expr);
  assert((callExpr != nullptr) ^ (delExpr != nullptr));
  assert(callExpr == nullptr || callExpr->arg_begin() == callExpr->arg_end());
  assert(dtorType == Dtor_Deleting || dtorType == Dtor_Complete);

  // The callee has no call expression to take the location from.
  std::optional<CIRGenFunction::SourceLocRAIIObject> loc;
  if (delExpr)
    loc.emplace(cgf, delExpr->getSourceRange());

  GlobalDecl globalDecl(dtor, dtorType);
  const CIRGenFunctionInfo *fnInfo =
      &cgm.getTypes().arrangeCXXStructorDeclaration(globalDecl);
  const cir::FuncType &fnTy = cgm.getTypes().getFunctionType(*fnInfo);
  auto callee = CIRGenCallee::forVirtual(callExpr, globalDecl, thisAddr, fnTy);

  QualType thisTy =
      callExpr ? callExpr->getObjectType() : delExpr->getDestroyedType();

  cgf.emitCXXDestructorCall(globalDecl, callee, thisAddr.emitRawPointer(),
                            thisTy, nullptr, QualType(), nullptr);
  return nullptr;
}

void CIRGenItaniumCXXABI::emitVirtualInheritanceTables(
    const CXXRecordDecl *rd) {
  CIRGenVTables &vtables = cgm.getVTables();
  cir::GlobalOp vtt = vtables.getAddrOfVTT(rd);
  vtables.emitVTTDefinition(vtt, cgm.getVTableLinkage(rd), rd);
}

namespace {
class CIRGenItaniumRTTIBuilder {
  CIRGenModule &cgm;                 // Per-module state.
  const CIRGenItaniumCXXABI &cxxABI; // Per-module state.

  /// The fields of the RTTI descriptor currently being built.
  SmallVector<mlir::Attribute, 16> fields;

  // Returns the mangled type name of the given type.
  cir::GlobalOp getAddrOfTypeName(mlir::Location loc, QualType ty,
                                  cir::GlobalLinkageKind linkage);

  /// descriptor of the given type.
  mlir::Attribute getAddrOfExternalRTTIDescriptor(mlir::Location loc,
                                                  QualType ty);

  /// Build the vtable pointer for the given type.
  void buildVTablePointer(mlir::Location loc, const Type *ty);

  /// Build an abi::__si_class_type_info, used for single inheritance, according
  /// to the Itanium C++ ABI, 2.9.5p6b.
  void buildSIClassTypeInfo(mlir::Location loc, const CXXRecordDecl *rd);

  /// Build an abi::__vmi_class_type_info, used for
  /// classes with bases that do not satisfy the abi::__si_class_type_info
  /// constraints, according ti the Itanium C++ ABI, 2.9.5p5c.
  void buildVMIClassTypeInfo(mlir::Location loc, const CXXRecordDecl *rd);

  /// Build an abi::__pointer_type_info, used for pointer types, according
  /// to the Itanium C++ ABI, 2.9.4p7.
  void buildPointerTypeInfo(mlir::Location loc, QualType ty);

  /// Build an abi::__pointer_to_member_type_info, used for pointer to member
  /// types, according to the Itanium C++ ABI, 2.9.4p9.

  /// Build an abi::__pointer_to_member_type_info
  /// struct, used for member pointer types.
  void buildPointerToMemberTypeInfo(mlir::Location loc,
                                    const MemberPointerType *ty);

public:
  CIRGenItaniumRTTIBuilder(const CIRGenItaniumCXXABI &abi, CIRGenModule &cgm)
      : cgm(cgm), cxxABI(abi) {}

  /// Build the RTTI type info struct for the given type, or
  /// link to an existing RTTI descriptor if one already exists.
  mlir::Attribute buildTypeInfo(mlir::Location loc, QualType ty);

  /// Build the RTTI type info struct for the given type.
  mlir::Attribute buildTypeInfo(mlir::Location loc, QualType ty,
                                cir::GlobalLinkageKind linkage,
                                cir::VisibilityKind globalVisibility);
};

/// ShouldUseExternalRTTIDescriptor - Returns whether the type information for
/// the given type exists somewhere else, and that we should not emit the type
/// information in this translation unit.  Assumes that it is not a
/// standard-library type.
static bool shouldUseExternalRttiDescriptor(CIRGenModule &cgm, QualType ty) {
  ASTContext &context = cgm.getASTContext();

  // If RTTI is disabled, assume it might be disabled in the
  // translation unit that defines any potential key function, too.
  if (!context.getLangOpts().RTTI)
    return false;

  if (const auto *recordTy = dyn_cast<RecordType>(ty)) {
    const auto *rd =
        cast<CXXRecordDecl>(recordTy->getDecl())->getDefinitionOrSelf();
    if (!rd->hasDefinition())
      return false;

    if (!rd->isDynamicClass())
      return false;

    // FIXME: this may need to be reconsidered if the key function
    // changes.
    // N.B. We must always emit the RTTI data ourselves if there exists a key
    // function.
    bool isDLLImport = rd->hasAttr<DLLImportAttr>();

    // Don't import the RTTI but emit it locally.
    if (cgm.getTriple().isOSCygMing())
      return false;

    if (cgm.getVTables().isVTableExternal(rd)) {
      if (cgm.getTarget().hasPS4DLLImportExport())
        return true;

      return !isDLLImport || cgm.getTriple().isWindowsItaniumEnvironment();
    }

    if (isDLLImport)
      return true;
  }

  return false;
}

const char *vTableClassNameForType(const CIRGenModule &cgm, const Type *ty) {
  // abi::__class_type_info.
  static const char *const classTypeInfo =
      "_ZTVN10__cxxabiv117__class_type_infoE";
  // abi::__si_class_type_info.
  static const char *const siClassTypeInfo =
      "_ZTVN10__cxxabiv120__si_class_type_infoE";
  // abi::__vmi_class_type_info.
  static const char *const vmiClassTypeInfo =
      "_ZTVN10__cxxabiv121__vmi_class_type_infoE";

  switch (ty->getTypeClass()) {
#define TYPE(Class, Base)
#define ABSTRACT_TYPE(Class, Base)
#define NON_CANONICAL_UNLESS_DEPENDENT_TYPE(Class, Base) case Type::Class:
#define NON_CANONICAL_TYPE(Class, Base) case Type::Class:
#define DEPENDENT_TYPE(Class, Base) case Type::Class:
#include "clang/AST/TypeNodes.inc"
    llvm_unreachable("Non-canonical and dependent types shouldn't get here");

  case Type::LValueReference:
  case Type::RValueReference:
    llvm_unreachable("References shouldn't get here");

  case Type::Auto:
  case Type::DeducedTemplateSpecialization:
    llvm_unreachable("Undeduced type shouldn't get here");

  case Type::Pipe:
    llvm_unreachable("Pipe types shouldn't get here");

  case Type::ArrayParameter:
    llvm_unreachable("Array Parameter types should not get here.");

  case Type::Builtin:
  case Type::BitInt:
  case Type::OverflowBehavior:
  // GCC treats vector and complex types as fundamental types.
  case Type::Vector:
  case Type::ExtVector:
  case Type::ConstantMatrix:
  case Type::CooperativeMatrix:
  case Type::Complex:
  case Type::Atomic:
  // FIXME: GCC treats block pointers as fundamental types?!
  case Type::BlockPointer:
    return "_ZTVN10__cxxabiv123__fundamental_type_infoE";
  case Type::ConstantArray:
  case Type::IncompleteArray:
  case Type::VariableArray:
    // abi::__array_type_info.
    return "_ZTVN10__cxxabiv117__array_type_infoE";

  case Type::FunctionNoProto:
  case Type::FunctionProto:
    // abi::__function_type_info.
    return "_ZTVN10__cxxabiv120__function_type_infoE";

  case Type::Enum:
    return "_ZTVN10__cxxabiv116__enum_type_infoE";

  case Type::Record: {
    const auto *rd = cast<CXXRecordDecl>(cast<RecordType>(ty)->getDecl())
                         ->getDefinitionOrSelf();

    if (!rd->hasDefinition() || !rd->getNumBases()) {
      return classTypeInfo;
    }

    if (CodeGenUtils::canUseSingleInheritance(rd)) {
      return siClassTypeInfo;
    }

    return vmiClassTypeInfo;
  }

  case Type::ObjCObject:
    cgm.errorNYI("VTableClassNameForType: ObjCObject");
    break;

  case Type::ObjCInterface:
    cgm.errorNYI("VTableClassNameForType: ObjCInterface");
    break;

  case Type::ObjCObjectPointer:
  case Type::Pointer:
    // abi::__pointer_type_info.
    return "_ZTVN10__cxxabiv119__pointer_type_infoE";

  case Type::MemberPointer:
    // abi::__pointer_to_member_type_info.
    return "_ZTVN10__cxxabiv129__pointer_to_member_type_infoE";

  case Type::HLSLAttributedResource:
  case Type::HLSLInlineSpirv:
    llvm_unreachable("HLSL doesn't support virtual functions");
  }

  return nullptr;
}
} // namespace

/// Return the linkage that the type info and type info name constants
/// should have for the given type.
static cir::GlobalLinkageKind getTypeInfoLinkage(CIRGenModule &cgm,
                                                 QualType ty) {
  //   In addition, it and all of the intermediate abi::__pointer_type_info
  //   structs in the chain down to the abi::__class_type_info for the
  //   incomplete class type must be prevented from resolving to the
  //   corresponding type_info structs for the complete class type, possibly
  //   by making them local static objects. Finally, a dummy class RTTI is
  //   generated for the incomplete type that will not resolve to the final
  //   complete class RTTI (because the latter need not exist), possibly by
  //   making it a local static object.
  if (CodeGenUtils::containsIncompleteClassType(ty))
    return cir::GlobalLinkageKind::InternalLinkage;

  switch (ty->getLinkage()) {
  case Linkage::Invalid:
    llvm_unreachable("Linkage hasn't been computed!");

  case Linkage::None:
  case Linkage::Internal:
  case Linkage::UniqueExternal:
    return cir::GlobalLinkageKind::InternalLinkage;

  case Linkage::VisibleNone:
  case Linkage::Module:
  case Linkage::External:
    // RTTI is not enabled, which means that this type info struct is going
    // to be used for exception handling. Give it linkonce_odr linkage.
    if (!cgm.getLangOpts().RTTI)
      return cir::GlobalLinkageKind::LinkOnceODRLinkage;

    if (const RecordType *record = dyn_cast<RecordType>(ty)) {
      const auto *rd =
          cast<CXXRecordDecl>(record->getDecl())->getDefinitionOrSelf();
      if (rd->hasAttr<WeakAttr>())
        return cir::GlobalLinkageKind::WeakODRLinkage;

      if (cgm.getTriple().isWindowsItaniumEnvironment())
        if (rd->hasAttr<DLLImportAttr>() &&
            shouldUseExternalRttiDescriptor(cgm, ty))
          return cir::GlobalLinkageKind::ExternalLinkage;

      // MinGW always uses LinkOnceODRLinkage for type info.
      if (rd->isDynamicClass() && !cgm.getASTContext()
                                       .getTargetInfo()
                                       .getTriple()
                                       .isWindowsGNUEnvironment())
        return cgm.getVTableLinkage(rd);
    }

    return cir::GlobalLinkageKind::LinkOnceODRLinkage;
  }

  llvm_unreachable("Invalid linkage!");
}

cir::GlobalOp
CIRGenItaniumRTTIBuilder::getAddrOfTypeName(mlir::Location loc, QualType ty,
                                            cir::GlobalLinkageKind linkage) {
  CIRGenBuilderTy &builder = cgm.getBuilder();
  SmallString<256> name;
  llvm::raw_svector_ostream out(name);
  cgm.getCXXABI().getMangleContext().mangleCXXRTTIName(ty, out);

  // RTTI type-name symbol has form "_ZTS<mangled-string>". The string stored in
  // type_info object excludes the "_ZTS" prefix. So we skip past the first 4
  // characters. For types that do not have externally visible Clang/C++
  // linkage, '*' is prepended to the type-name string so that within libstdc++
  // RTTI names compare correctly via strcmp across translation units. Linkage
  // of the type name is used, not the LLVM linkage of the typeinfo.
  SmallString<256> typeName;
  if (!isExternallyVisible(ty->getLinkage()))
    typeName += '*';
  typeName += StringRef(name).substr(4);
  mlir::Attribute init = builder.getString(
      typeName, cgm.convertType(cgm.getASTContext().CharTy), std::nullopt);

  CharUnits align =
      cgm.getASTContext().getTypeAlignInChars(cgm.getASTContext().CharTy);

  // builder.getString can return a #cir.zero if the string given to it only
  // contains null bytes. However, type names cannot be full of null bytes.
  // So cast Init to a ConstArrayAttr should be safe.
  auto initStr = cast<cir::ConstArrayAttr>(init);

  cir::GlobalOp gv = cgm.createOrReplaceCXXRuntimeVariable(
      loc, name, initStr.getType(), linkage, align);
  CIRGenModule::setInitializer(gv, init);
  return gv;
}

mlir::Attribute
CIRGenItaniumRTTIBuilder::getAddrOfExternalRTTIDescriptor(mlir::Location loc,
                                                          QualType ty) {
  // Mangle the RTTI name.
  SmallString<256> name;
  llvm::raw_svector_ostream out(name);
  cgm.getCXXABI().getMangleContext().mangleCXXRTTI(ty, out);
  CIRGenBuilderTy &builder = cgm.getBuilder();

  // Look for an existing global.
  cir::GlobalOp gv = dyn_cast_or_null<cir::GlobalOp>(cgm.getGlobalValue(name));

  if (!gv) {
    // Create a new global variable.
    // From LLVM codegen => Note for the future: If we would ever like to do
    // deferred emission of RTTI, check if emitting vtables opportunistically
    // need any adjustment.
    gv = cgm.createGlobalOp(loc, name, builder.getUInt8PtrTy(),
                            /*isConstant=*/true);
    const CXXRecordDecl *rd = ty->getAsCXXRecordDecl();
    cgm.setGVProperties(gv, rd);

    // Import the typeinfo symbol when all non-inline virtual methods are
    // imported.
    if (cgm.getTarget().hasPS4DLLImportExport()) {
      cgm.errorNYI("getAddrOfExternalRTTIDescriptor: hasPS4DLLImportExport");
    }
  }

  return builder.getGlobalViewAttr(builder.getUInt8PtrTy(), gv);
}

void CIRGenItaniumRTTIBuilder::buildVTablePointer(mlir::Location loc,
                                                  const Type *ty) {
  CIRGenBuilderTy &builder = cgm.getBuilder();
  const char *vTableName = vTableClassNameForType(cgm, ty);

  // Classic codegen declares the vtable as an array of pointers, unless it is
  // defined in this TU, which is the case when compiling the runtime library
  // itself, and uses that definition as is.
  auto vTable =
      dyn_cast_if_present<cir::GlobalOp>(cgm.getGlobalValue(vTableName));
  if (!vTable) {
    mlir::Type vtableGlobalTy =
        cir::ArrayType::get(builder.getUInt8PtrTy(), /*size=*/0);
    llvm::Align align = cgm.getDataLayout().getABITypeAlign(vtableGlobalTy);
    vTable = cgm.createOrReplaceCXXRuntimeVariable(
        loc, vTableName, vtableGlobalTy,
        cir::GlobalLinkageKind::ExternalLinkage,
        CharUnits::fromQuantity(align));
    // Note: createOrReplaceCXXRuntimeVariable isn't exactly what
    // classic-codegen does here: it just does a getOrInsertGlobal at the module
    // level. However, the above function does MOST of what we want, except it
    // sets the global as constant, when we don't want that.  So set it here
    // instead. The same goes for the alignment, which classic codegen does not
    // give to a declaration.
    vTable.setConstant(false);
    vTable.removeAlignmentAttr();
  }

  // The vtable address point is 2 entries into it. Whatever the type of the
  // global is, the entries are not what it says in the relative layout, so
  // address it with an offset in bytes.
  int64_t addressPoint =
      2 * cir::getVTableEntrySize(&cgm.getMLIRContext(),
                                  cgm.getDataLayout().layout);
  fields.push_back(cir::GlobalOffsetAttr::get(
      builder.getUInt8PtrTy(),
      mlir::FlatSymbolRefAttr::get(vTable.getSymNameAttr()), addressPoint,
      /*inbounds=*/true));
}

/// Build an abi::__si_class_type_info, used for single inheritance, according
/// to the Itanium C++ ABI, 2.95p6b.
void CIRGenItaniumRTTIBuilder::buildSIClassTypeInfo(mlir::Location loc,
                                                    const CXXRecordDecl *rd) {
  // Itanium C++ ABI 2.9.5p6b:
  // It adds to abi::__class_type_info a single member pointing to the
  // type_info structure for the base type,
  mlir::Attribute baseTypeInfo =
      CIRGenItaniumRTTIBuilder(cxxABI, cgm)
          .buildTypeInfo(loc, rd->bases_begin()->getType());
  fields.push_back(baseTypeInfo);
}

/// Build an abi::__vmi_class_type_info, used for
/// classes with bases that do not satisfy the abi::__si_class_type_info
/// constraints, according to the Itanium C++ ABI, 2.9.5p5c.
void CIRGenItaniumRTTIBuilder::buildVMIClassTypeInfo(mlir::Location loc,
                                                     const CXXRecordDecl *rd) {
  mlir::Type unsignedIntLTy =
      cgm.convertType(cgm.getASTContext().UnsignedIntTy);

  // Itanium C++ ABI 2.9.5p6c:
  //   __flags is a word with flags describing details about the class
  //   structure, which may be referenced by using the __flags_masks
  //   enumeration. These flags refer to both direct and indirect bases.
  unsigned flags = CodeGenUtils::computeVMIClassTypeInfoFlags(rd);
  fields.push_back(cir::IntAttr::get(unsignedIntLTy, flags));

  // Itanium C++ ABI 2.9.5p6c:
  //   __base_count is a word with the number of direct proper base class
  //   descriptions that follow.
  fields.push_back(cir::IntAttr::get(unsignedIntLTy, rd->getNumBases()));

  if (!rd->getNumBases())
    return;

  // Now add the base class descriptions.

  // Itanium C++ ABI 2.9.5p6c:
  //   __base_info[] is an array of base class descriptions -- one for every
  //   direct proper base. Each description is of the type:
  //
  //   struct abi::__base_class_type_info {
  //   public:
  //     const __class_type_info *__base_type;
  //     long __offset_flags;
  //
  //     enum __offset_flags_masks {
  //       __virtual_mask = 0x1,
  //       __public_mask = 0x2,
  //       __offset_shift = 8
  //     };
  //   };

  // If we're in mingw and 'long' isn't wide enough for a pointer, use 'long
  // long' instead of 'long' for __offset_flags. libstdc++abi uses long long on
  // LLP64 platforms.
  // FIXME: Consider updating libc++abi to match, and extend this logic to all
  // LLP64 platforms.
  QualType offsetFlagsTy = cgm.getASTContext().LongTy;
  const TargetInfo &ti = cgm.getASTContext().getTargetInfo();
  if (ti.getTriple().isOSCygMing() &&
      ti.getPointerWidth(LangAS::Default) > ti.getLongWidth())
    offsetFlagsTy = cgm.getASTContext().LongLongTy;
  mlir::Type offsetFlagsLTy = cgm.convertType(offsetFlagsTy);

  for (const CXXBaseSpecifier &base : rd->bases()) {
    // The __base_type member points to the RTTI for the base type.
    fields.push_back(CIRGenItaniumRTTIBuilder(cxxABI, cgm)
                         .buildTypeInfo(loc, base.getType()));

    CXXRecordDecl *baseDecl = base.getType()->castAsCXXRecordDecl();
    int64_t offsetFlags = 0;

    // All but the lower 8 bits of __offset_flags are a signed offset.
    // For a non-virtual base, this is the offset in the object of the base
    // subobject. For a virtual base, this is the offset in the virtual table of
    // the virtual base offset for the virtual base referenced (negative).
    CharUnits offset;
    if (base.isVirtual())
      offset = cgm.getItaniumVTableContext().getVirtualBaseOffsetOffset(
          rd, baseDecl);
    else {
      const ASTRecordLayout &layout =
          cgm.getASTContext().getASTRecordLayout(rd);
      offset = layout.getBaseClassOffset(baseDecl);
    }
    offsetFlags = uint64_t(offset.getQuantity()) << 8;

    // The low-order byte of __offset_flags contains flags, as given by the
    // masks from the enumeration __offset_flags_masks.
    if (base.isVirtual())
      offsetFlags |= CodeGenUtils::BCTI_Virtual;
    if (base.getAccessSpecifier() == AS_public)
      offsetFlags |= CodeGenUtils::BCTI_Public;

    fields.push_back(cir::IntAttr::get(offsetFlagsLTy, offsetFlags));
  }
}

void CIRGenItaniumRTTIBuilder::buildPointerTypeInfo(mlir::Location loc,
                                                    QualType ty) {
  //  Itanium C++ ABI 2.9.4p7:
  //    abi::__pbase_type_info is a base for both pointer types and
  //    pointer-to-member types. It adds two data members:
  //
  //    class __pbase_type_info : public std::type_info {
  //      public:
  //       unsigned int __flags;
  //       const std::type_info *__pointee;
  //
  //       enum __masks {
  //         __const_mask = 0x1,
  //         __volatile_mask = 0x2,
  //         __restrict_mask = 0x4,
  //         __incomplete_mask = 0x8,
  //         __incomplete_class_mask = 0x10,
  //         __transaction_safe_mask = 0x20
  //         __noexcept_mask = 0x40
  //       };
  //   };
  const unsigned int flags =
      CodeGenUtils::extractPBaseFlags(cgm.getASTContext(), ty);

  mlir::Type unsignedIntTy = cgm.convertType(cgm.getASTContext().UnsignedIntTy);
  mlir::Attribute flagsAttr = cir::IntAttr::get(unsignedIntTy, flags);
  fields.push_back(flagsAttr);

  mlir::Attribute pointeeTypeInfo =
      CIRGenItaniumRTTIBuilder(cxxABI, cgm).buildTypeInfo(loc, ty);
  fields.push_back(pointeeTypeInfo);
}

void CIRGenItaniumRTTIBuilder::buildPointerToMemberTypeInfo(
    mlir::Location loc, const MemberPointerType *ty) {

  //  The abi::__pointer_to_member_type_info type adds one field to
  //  abi::__pbase_type_info:
  //
  //    class __pointer_to_member_type_info : public __pbase_type_info {
  //      public:
  //        const abi::__class_type_info *__context;
  //    };
  QualType pointeeTy = ty->getPointeeType();

  unsigned flags =
      CodeGenUtils::extractPBaseFlags(cgm.getASTContext(), pointeeTy);

  const auto *rd = ty->getMostRecentCXXRecordDecl();
  if (!rd->hasDefinition())
    flags |= CodeGenUtils::PTI_ContainingClassIncomplete;

  mlir::Type unsignedIntTy = cgm.convertType(cgm.getASTContext().UnsignedIntTy);
  mlir::Attribute flagsAttr = cir::IntAttr::get(unsignedIntTy, flags);
  fields.push_back(flagsAttr);

  mlir::Attribute pointeeTypeInfo =
      CIRGenItaniumRTTIBuilder(cxxABI, cgm).buildTypeInfo(loc, pointeeTy);
  fields.push_back(pointeeTypeInfo);

  CanQualType contextTy = cgm.getASTContext().getCanonicalTagType(rd);
  mlir::Attribute classTypeInfo =
      CIRGenItaniumRTTIBuilder(cxxABI, cgm).buildTypeInfo(loc, contextTy);
  fields.push_back(classTypeInfo);
}

mlir::Attribute CIRGenItaniumRTTIBuilder::buildTypeInfo(mlir::Location loc,
                                                        QualType ty) {
  // We want to operate on the canonical type.
  ty = ty.getCanonicalType();

  // Check if we've already emitted an RTTI descriptor for this type.
  SmallString<256> name;
  llvm::raw_svector_ostream out(name);
  cgm.getCXXABI().getMangleContext().mangleCXXRTTI(ty, out);

  auto oldGV = dyn_cast_or_null<cir::GlobalOp>(cgm.getGlobalValue(name));

  if (oldGV && !oldGV.isDeclaration()) {
    assert(!oldGV.hasAvailableExternallyLinkage() &&
           "available_externally typeinfos not yet implemented");
    return cgm.getBuilder().getGlobalViewAttr(cgm.getBuilder().getUInt8PtrTy(),
                                              oldGV);
  }

  // Check if there is already an external RTTI descriptor for this type.
  if (CodeGenUtils::isStandardLibraryRTTIDescriptor(ty) ||
      shouldUseExternalRttiDescriptor(cgm, ty))
    return getAddrOfExternalRTTIDescriptor(loc, ty);

  // Emit the standard library with external linkage.
  cir::GlobalLinkageKind linkage = getTypeInfoLinkage(cgm, ty);

  // Give the type_info object and name the formal visibility of the
  // type itself.
  cir::VisibilityKind globalVisibility;
  if (cir::isLocalLinkage(linkage)) {
    // If the linkage is local, only default visibility makes sense.
    globalVisibility = cir::VisibilityKind::Default;
  } else if (cxxABI.classifyRTTIUniqueness(ty, linkage) ==
             CIRGenItaniumCXXABI::RUK_NonUniqueHidden) {
    globalVisibility = cir::VisibilityKind::Hidden;
  } else {
    globalVisibility = CIRGenModule::getCIRVisibilityKind(ty->getVisibility());
  }

  return buildTypeInfo(loc, ty, linkage, globalVisibility);
}

mlir::Attribute
CIRGenItaniumRTTIBuilder::buildTypeInfo(mlir::Location loc, QualType ty,
                                        cir::GlobalLinkageKind linkage,
                                        cir::VisibilityKind globalVisibility) {
  CIRGenBuilderTy &builder = cgm.getBuilder();

  assert(!cir::MissingFeatures::setDLLStorageClass());

  // Add the vtable pointer.
  buildVTablePointer(loc, cast<Type>(ty));

  // And the name.
  cir::GlobalOp typeName = getAddrOfTypeName(loc, ty, linkage);
  mlir::Attribute typeNameField;

  // If we're supposed to demote the visibility, be sure to set a flag
  // to use a string comparison for type_info comparisons.
  CIRGenItaniumCXXABI::RTTIUniquenessKind rttiUniqueness =
      cxxABI.classifyRTTIUniqueness(ty, linkage);
  if (rttiUniqueness != CIRGenItaniumCXXABI::RUK_Unique) {
    // The flag is the sign bit, which on ARM64 is defined to be clear
    // for global pointers. This is very ARM64-specific.
    typeNameField = cir::GlobalOffsetAttr::get(
        builder.getUInt8PtrTy(),
        mlir::FlatSymbolRefAttr::get(typeName.getSymNameAttr()), INT64_MIN);
  } else {
    typeNameField =
        builder.getGlobalViewAttr(builder.getUInt8PtrTy(), typeName);
  }

  fields.push_back(typeNameField);

  switch (ty->getTypeClass()) {
#define TYPE(Class, Base)
#define ABSTRACT_TYPE(Class, Base)
#define NON_CANONICAL_UNLESS_DEPENDENT_TYPE(Class, Base) case Type::Class:
#define NON_CANONICAL_TYPE(Class, Base) case Type::Class:
#define DEPENDENT_TYPE(Class, Base) case Type::Class:
#include "clang/AST/TypeNodes.inc"
    llvm_unreachable("Non-canonical and dependent types shouldn't get here");

  // GCC treats vector types as fundamental types.
  case Type::Builtin:
  case Type::Vector:
  case Type::ExtVector:
  case Type::ConstantMatrix:
  case Type::CooperativeMatrix:
  case Type::Complex:
  case Type::BlockPointer:
    // Itanium C++ ABI 2.9.5p4:
    // abi::__fundamental_type_info adds no data members to std::type_info.
    break;

  case Type::LValueReference:
  case Type::RValueReference:
    llvm_unreachable("References shouldn't get here");

  case Type::Auto:
  case Type::DeducedTemplateSpecialization:
    llvm_unreachable("Undeduced type shouldn't get here");

  case Type::Pipe:
    break;

  case Type::BitInt:
    break;

  case Type::OverflowBehavior:
    break;

  case Type::ConstantArray:
  case Type::IncompleteArray:
  case Type::VariableArray:
  case Type::ArrayParameter:
    // Itanium C++ ABI 2.9.5p5:
    // abi::__array_type_info adds no data members to std::type_info.
    break;

  case Type::FunctionNoProto:
  case Type::FunctionProto:
    // Itanium C++ ABI 2.9.5p5:
    // abi::__function_type_info adds no data members to std::type_info.
    break;

  case Type::Enum:
    // Itanium C++ ABI 2.9.5p5:
    // abi::__enum_type_info adds no data members to std::type_info.
    break;

  case Type::Record: {
    const auto *rd = cast<CXXRecordDecl>(cast<RecordType>(ty)->getDecl())
                         ->getDefinitionOrSelf();
    if (!rd->hasDefinition() || !rd->getNumBases()) {
      // We don't need to emit any fields.
      break;
    }

    if (CodeGenUtils::canUseSingleInheritance(rd)) {
      buildSIClassTypeInfo(loc, rd);
    } else {
      buildVMIClassTypeInfo(loc, rd);
    }

    break;
  }

  case Type::ObjCObject:
  case Type::ObjCInterface:
    cgm.errorNYI("buildTypeInfo: ObjCObject & ObjCInterface");
    break;

  case Type::ObjCObjectPointer:
    cgm.errorNYI("buildTypeInfo: ObjCObjectPointer");
    break;

  case Type::Pointer:
    // We need to get the type info for the pointee type.
    buildPointerTypeInfo(loc, cast<PointerType>(ty)->getPointeeType());
    break;

  case Type::MemberPointer:
    buildPointerToMemberTypeInfo(loc, cast<MemberPointerType>(ty));
    break;

  case Type::Atomic:
    // No fields, at least for the moment.
    break;

  case Type::HLSLAttributedResource:
  case Type::HLSLInlineSpirv:
    llvm_unreachable("HLSL doesn't support RTTI");
  }

  assert(!cir::MissingFeatures::opGlobalDLLImportExport());
  cir::TypeInfoAttr init = builder.getTypeInfo(builder.getArrayAttr(fields));

  SmallString<256> name;
  llvm::raw_svector_ostream out(name);
  cgm.getCXXABI().getMangleContext().mangleCXXRTTI(ty, out);

  // Create new global and search for an existing global.
  auto oldGV = dyn_cast_or_null<cir::GlobalOp>(cgm.getGlobalValue(name));

  cir::GlobalOp gv =
      cgm.createGlobalOp(loc, name, init.getType(), /*isConstant=*/true,
                         /*addrSpace=*/{}, /*insertPoint=*/oldGV);
  gv.setLinkage(linkage);

  // Export the typeinfo in the same circumstances as the vtable is
  // exported.
  if (cgm.getTarget().hasPS4DLLImportExport()) {
    cgm.errorNYI("buildTypeInfo: target hasPS4DLLImportExport");
    return {};
  }

  // If there's already an old global variable, replace it with the new one.
  if (oldGV)
    cgm.replaceGlobal(oldGV, gv);

  if (cgm.supportsCOMDAT() && cir::isWeakForLinker(linkage))
    gv.setSelfComdat();

  CharUnits align = cgm.getASTContext().toCharUnitsFromBits(
      cgm.getTarget().getPointerAlign(LangAS::Default));
  gv.setAlignment(align.getQuantity());

  // The Itanium ABI specifies that type_info objects must be globally
  // unique, with one exception: if the type is an incomplete class
  // type or a (possibly indirect) pointer to one.  That exception
  // affects the general case of comparing type_info objects produced
  // by the typeid operator, which is why the comparison operators on
  // std::type_info generally use the type_info name pointers instead
  // of the object addresses.  However, the language's built-in uses
  // of RTTI generally require class types to be complete, even when
  // manipulating pointers to those class types.  This allows the
  // implementation of dynamic_cast to rely on address equality tests,
  // which is much faster.

  // All of this is to say that it's important that both the type_info
  // object and the type_info name be uniqued when weakly emitted.

  mlir::SymbolTable::setSymbolVisibility(
      typeName, CIRGenModule::getMLIRVisibilityFromCIRLinkage(linkage));
  typeName.setGlobalVisibility(globalVisibility);
  assert(!cir::MissingFeatures::setDLLStorageClass());
  cgm.setPartition(typeName);
  cgm.setDSOLocal(static_cast<mlir::Operation *>(typeName));

  mlir::SymbolTable::setSymbolVisibility(
      gv, CIRGenModule::getMLIRVisibilityFromCIRLinkage(linkage));
  gv.setGlobalVisibility(globalVisibility);
  assert(!cir::MissingFeatures::setDLLStorageClass());
  cgm.setPartition(gv);
  CIRGenModule::setInitializer(gv, init);
  cgm.setDSOLocal(static_cast<mlir::Operation *>(gv));
  return builder.getGlobalViewAttr(builder.getUInt8PtrTy(), gv);
}

bool CIRGenItaniumCXXABI::shouldTypeidBeNullChecked(QualType srcTy) {
  return true;
}

void CIRGenItaniumCXXABI::emitBadTypeidCall(CIRGenFunction &cgf,
                                            mlir::Location loc) {
  // void __cxa_bad_typeid();
  cir::FuncType fnTy =
      cgf.getBuilder().getFuncType({}, cgf.getBuilder().getVoidTy());
  mlir::NamedAttrList attrs;
  cgf.getBuilder().setUnitAttr(attrs, cir::UnitAttrKind::NoReturn);

  // FIXME: Classic codegen only puts the noreturn on the call or invoke, not
  // the declaration. However, when lowering this can become an llvm.invoke,
  // which doesn't have a noreturn attribute yet.
  // For now, we're ALSO adding this to the declaration so that it is available
  // to the invoke.  We should remove it from the declaration once we properly
  // pass noreturn onto the llvm.invoke.
  assert(!cir::MissingFeatures::opCallInvokeAttrs());
  cgf.emitRuntimeCall(
      loc, cgf.cgm.createRuntimeFunction(fnTy, "__cxa_bad_typeid", attrs), {},
      attrs);
  cir::UnreachableOp::create(cgf.getBuilder(), loc);
}

mlir::Value CIRGenItaniumCXXABI::emitTypeid(CIRGenFunction &cgf, QualType srcTy,
                                            Address thisPtr,
                                            mlir::Type typeInfoPtrTy) {
  auto *classDecl = srcTy->castAsCXXRecordDecl();
  mlir::Location loc = cgm.getLoc(classDecl->getSourceRange());
  mlir::Value vptr = cgf.getVTablePtr(loc, thisPtr, classDecl);
  return cir::VTableGetTypeInfoOp::create(cgf.getBuilder(), loc, typeInfoPtrTy,
                                          vptr);
}

mlir::Attribute CIRGenItaniumCXXABI::getAddrOfRTTIDescriptor(mlir::Location loc,
                                                             QualType ty) {
  return CIRGenItaniumRTTIBuilder(*this, cgm).buildTypeInfo(loc, ty);
}

void CIRGenItaniumCXXABI::emitFundamentalRTTIDescriptors(
    const CXXRecordDecl *rd) {
  // Types added here must also be added to typeInfoIsInStandardLibrary in
  // clang/lib/CodeGenUtils/ItaniumCXXABIUtils.cpp.
  ASTContext &astContext = cgm.getASTContext();
  // Types added here must also be added to typeInfoIsInStandardLibrary in
  // clang/lib/CodeGenUtils/ItaniumCXXABIUtils.cpp.
  QualType fundamentalTypes[] = {astContext.VoidTy,
                                 astContext.NullPtrTy,
                                 astContext.BoolTy,
                                 astContext.WCharTy,
                                 astContext.CharTy,
                                 astContext.UnsignedCharTy,
                                 astContext.SignedCharTy,
                                 astContext.ShortTy,
                                 astContext.UnsignedShortTy,
                                 astContext.IntTy,
                                 astContext.UnsignedIntTy,
                                 astContext.LongTy,
                                 astContext.UnsignedLongTy,
                                 astContext.LongLongTy,
                                 astContext.UnsignedLongLongTy,
                                 astContext.Int128Ty,
                                 astContext.UnsignedInt128Ty,
                                 astContext.HalfTy,
                                 astContext.FloatTy,
                                 astContext.DoubleTy,
                                 astContext.LongDoubleTy,
                                 astContext.Float128Ty,
                                 astContext.Char8Ty,
                                 astContext.Char16Ty,
                                 astContext.Char32Ty};

  // Classic codegen determines between DLLExportStorageClass or
  // DefaultStorageClass here based on the DLLExportAttr or
  // 'shouldMapVisibilityToDLLExport'.
  assert(!cir::MissingFeatures::opGlobalDLLImportExport());

  mlir::Location loc = cgm.getLoc(rd->getBeginLoc());
  cir::VisibilityKind visibility =
      CIRGenModule::getCIRVisibilityKind(rd->getVisibility());

  for (const QualType &fundamentalType : fundamentalTypes) {
    QualType pointerType = astContext.getPointerType(fundamentalType);
    QualType pointerTypeConst =
        astContext.getPointerType(fundamentalType.withConst());
    for (QualType type : {fundamentalType, pointerType, pointerTypeConst})
      CIRGenItaniumRTTIBuilder(*this, cgm)
          .buildTypeInfo(loc, type, cir::GlobalLinkageKind::ExternalLinkage,
                         visibility);
  }
}

/// What sort of uniqueness rules should we use for the RTTI for the
/// given type?
CIRGenItaniumCXXABI::RTTIUniquenessKind
CIRGenItaniumCXXABI::classifyRTTIUniqueness(
    QualType canTy, cir::GlobalLinkageKind linkage) const {
  if (shouldRTTIBeUnique())
    return RUK_Unique;

  // It's only necessary for linkonce_odr or weak_odr linkage.
  if (linkage != cir::GlobalLinkageKind::LinkOnceODRLinkage &&
      linkage != cir::GlobalLinkageKind::WeakODRLinkage)
    return RUK_Unique;

  // It's only necessary with default visibility.
  if (canTy->getVisibility() != DefaultVisibility)
    return RUK_Unique;

  // If we're not required to publish this symbol, hide it.
  if (linkage == cir::GlobalLinkageKind::LinkOnceODRLinkage)
    return RUK_NonUniqueHidden;

  // If we're required to publish this symbol, as we might be under an
  // explicit instantiation, leave it with default visibility but
  // enable string-comparisons.
  assert(linkage == cir::GlobalLinkageKind::WeakODRLinkage);
  return RUK_NonUniqueVisible;
}

void CIRGenItaniumCXXABI::emitDestructorCall(
    CIRGenFunction &cgf, const CXXDestructorDecl *dd, CXXDtorType type,
    bool forVirtualBase, bool delegating, Address thisAddr, QualType thisTy) {
  GlobalDecl gd(dd, type);
  mlir::Value vtt =
      getCXXDestructorImplicitParam(cgf, dd, type, forVirtualBase, delegating);
  ASTContext &astContext = cgm.getASTContext();
  QualType vttTy = astContext.getPointerType(astContext.VoidPtrTy);
  assert(!cir::MissingFeatures::appleKext());
  CIRGenCallee callee =
      CIRGenCallee::forDirect(cgm.getAddrOfCXXStructor(gd), gd);

  cgf.emitCXXDestructorCall(gd, callee, thisAddr.getPointer(), thisTy, vtt,
                            vttTy, nullptr);
}

void CIRGenItaniumCXXABI::registerGlobalDtor(const VarDecl *vd,
                                             cir::FuncOp dtor,
                                             mlir::Value addr) {
  if (vd->isNoDestroy(cgm.getASTContext()))
    return;

  // HLSL doesn't support atexit.
  if (cgm.getLangOpts().HLSL) {
    cgm.errorNYI(vd->getSourceRange(), "registerGlobalDtor: HLSL");
    return;
  }

  // The default behavior is to use atexit. This is handled in lowering
  // prepare. Nothing to be done for CIR here.
}

mlir::Value CIRGenItaniumCXXABI::getCXXDestructorImplicitParam(
    CIRGenFunction &cgf, const CXXDestructorDecl *dd, CXXDtorType type,
    bool forVirtualBase, bool delegating) {
  GlobalDecl gd(dd, type);
  return cgf.getVTTParameter(gd, forVirtualBase, delegating);
}

// The idea here is creating a separate block for the throw with an
// `UnreachableOp` as the terminator. So, we branch from the current block
// to the throw block and create a block for the remaining operations.
static void insertThrowAndSplit(mlir::OpBuilder &builder, mlir::Location loc,
                                mlir::Value exceptionPtr = {},
                                mlir::FlatSymbolRefAttr typeInfo = {},
                                mlir::FlatSymbolRefAttr dtor = {}) {
  mlir::Block *currentBlock = builder.getInsertionBlock();
  mlir::Region *region = currentBlock->getParent();

  if (currentBlock->empty()) {
    cir::ThrowOp::create(builder, loc, exceptionPtr, typeInfo, dtor);
    cir::UnreachableOp::create(builder, loc);
  } else {
    mlir::Block *throwBlock = builder.createBlock(region);

    cir::ThrowOp::create(builder, loc, exceptionPtr, typeInfo, dtor);
    cir::UnreachableOp::create(builder, loc);

    builder.setInsertionPointToEnd(currentBlock);
    cir::BrOp::create(builder, loc, throwBlock);
  }

  (void)builder.createBlock(region);
}

void CIRGenItaniumCXXABI::emitRethrow(CIRGenFunction &cgf, bool isNoReturn) {
  // void __cxa_rethrow();
  if (isNoReturn) {
    CIRGenBuilderTy &builder = cgf.getBuilder();
    assert(cgf.currSrcLoc && "expected source location");
    mlir::Location loc = cgf.getLoc(*cgf.currSrcLoc);
    insertThrowAndSplit(builder, loc);
  } else {
    cgm.errorNYI("emitRethrow with isNoReturn false");
  }
}

void CIRGenItaniumCXXABI::emitThrow(CIRGenFunction &cgf,
                                    const CXXThrowExpr *e) {
  // This differs a bit from LLVM codegen, CIR has native operations for some
  // cxa functions, and defers allocation size computation, always pass the dtor
  // symbol, etc. CIRGen also does not use getAllocateExceptionFn / getThrowFn.

  // Now allocate the exception object.
  CIRGenBuilderTy &builder = cgf.getBuilder();
  QualType clangThrowType = e->getSubExpr()->getType();
  cir::PointerType throwTy =
      builder.getPointerTo(cgf.convertType(clangThrowType));
  uint64_t typeSize =
      cgf.getContext().getTypeSizeInChars(clangThrowType).getQuantity();
  mlir::Location subExprLoc = cgf.getLoc(e->getSubExpr()->getSourceRange());

  // Defer computing allocation size to some later lowering pass.
  mlir::TypedValue<cir::PointerType> exceptionPtr =
      cir::AllocExceptionOp::create(builder, subExprLoc, throwTy,
                                    builder.getI64IntegerAttr(typeSize))
          .getAddr();

  // Build expression and store its result into exceptionPtr.
  CharUnits exnAlign = cgf.getContext().getExnObjectAlignment();
  cgf.emitAnyExprToExn(e->getSubExpr(), Address(exceptionPtr, exnAlign));

  // Get the RTTI symbol address.
  auto typeInfo = mlir::cast<cir::GlobalViewAttr>(
      cgm.getAddrOfRTTIDescriptor(subExprLoc, clangThrowType,
                                  /*forEH=*/true));
  assert(!typeInfo.getIndices() && "expected no indirection");

  // The address of the destructor.
  //
  // Note: LLVM codegen already optimizes out the dtor if the
  // type is a record with trivial dtor (by passing down a
  // null dtor). In CIR, we forward this info and allow for
  // Lowering pass to skip passing the trivial function.
  //
  const auto *cxxrd = clangThrowType->getAsCXXRecordDecl();
  mlir::FlatSymbolRefAttr dtor{};
  if (cxxrd && !cxxrd->hasTrivialDestructor()) {
    // __cxa_throw is declared to take its destructor as void (*)(void *). We
    // must match that if function pointers can be authenticated with a
    // discriminator based on their type.
    assert(!cir::MissingFeatures::pointerAuthentication());
    CXXDestructorDecl *dtorD = cxxrd->getDestructor();
    dtor = mlir::FlatSymbolRefAttr::get(
        cgm.getAddrOfCXXStructor(GlobalDecl(dtorD, Dtor_Complete))
            .getSymNameAttr());
  }

  // Now throw the exception.
  mlir::Location loc = cgf.getLoc(e->getSourceRange());
  insertThrowAndSplit(builder, loc, exceptionPtr, typeInfo.getSymbol(), dtor);
}

CIRGenCXXABI *clang::CIRGen::CreateCIRGenItaniumCXXABI(CIRGenModule &cgm) {
  switch (cgm.getASTContext().getCXXABIKind()) {
  case TargetCXXABI::GenericItanium:
  case TargetCXXABI::GenericAArch64:
  case TargetCXXABI::GenericMIPS:
    return new CIRGenItaniumCXXABI(cgm);

  // For IR-generation purposes, there's no significant difference between the
  // ARM and iOS ABIs.
  case TargetCXXABI::GenericARM:
  case TargetCXXABI::iOS:
  case TargetCXXABI::WatchOS:
    return new CIRGenARMCXXABI(cgm);

  case TargetCXXABI::AppleARM64:
    return new CIRGenAppleARM64CXXABI(cgm);

  case TargetCXXABI::WebAssembly:
    if (cgm.getCodeGenOpts().hasWasmExceptions())
      cgm.errorNYI("WebAssembly exception handling");
    return new CIRGenWebAssemblyCXXABI(cgm);

  case TargetCXXABI::Fuchsia:
    return new CIRGenFuchsiaCXXABI(cgm);

  default:
    llvm_unreachable("bad or NYI ABI kind");
  }
}

cir::GlobalOp CIRGenItaniumCXXABI::getAddrOfVTable(const CXXRecordDecl *rd,
                                                   CharUnits vptrOffset) {
  assert(vptrOffset.isZero() && "Itanium ABI only supports zero vptr offsets");
  cir::GlobalOp &vtable = vtables[rd];
  if (vtable)
    return vtable;

  // Queue up this vtable for possible deferred emission.
  cgm.addDeferredVTable(rd);

  SmallString<256> name;
  llvm::raw_svector_ostream out(name);
  getMangleContext().mangleCXXVTable(rd, out);

  const VTableLayout &vtLayout =
      cgm.getItaniumVTableContext().getVTableLayout(rd);
  mlir::Type vtableType = cgm.getVTables().getVTableType(vtLayout);

  // Use the alignment of an entry for the vtable. Otherwise we would align them
  // based on the size of the initializer which doesn't make sense as only
  // single values are read.
  llvm::Align align = cgm.getDataLayout().getABITypeAlign(vtableType);

  vtable = cgm.createOrReplaceCXXRuntimeVariable(
      cgm.getLoc(rd->getSourceRange()), name, vtableType,
      cir::GlobalLinkageKind::ExternalLinkage, CharUnits::fromQuantity(align));
  if (!cgm.shouldEmitRTTI())
    vtable.setUnnamedAddr(true);

  // In MS C++ if you have a class with virtual functions in which you are using
  // selective member import/export, then all virtual functions must be exported
  // unless they are inline, otherwise a link error will result. To match this
  // behavior, for such classes, we dllimport the vtable if it is defined
  // externally and all the non-inline virtual methods are marked dllimport, and
  // we dllexport the vtable if it is defined in this TU and all the non-inline
  // virtual methods are marked dllexport.
  if (cgm.getTarget().hasPS4DLLImportExport())
    cgm.errorNYI(rd->getSourceRange(),
                 "getAddrOfVTable: PS4 DLL import/export");

  cgm.setGVProperties(vtable, rd);
  return vtable;
}

CIRGenCallee CIRGenItaniumCXXABI::getVirtualFunctionPointer(
    CIRGenFunction &cgf, clang::GlobalDecl gd, Address thisAddr, mlir::Type ty,
    SourceLocation srcLoc, const CallExpr *ce) {
  CIRGenBuilderTy &builder = cgm.getBuilder();
  mlir::Location loc = cgf.getLoc(srcLoc);
  cir::PointerType tyPtr = builder.getPointerTo(ty);
  auto *methodDecl = cast<CXXMethodDecl>(gd.getDecl());
  mlir::Value vtable = cgf.getVTablePtr(loc, thisAddr, methodDecl->getParent());

  uint64_t vtableIndex = cgm.getItaniumVTableContext().getMethodVTableIndex(gd);
  mlir::Value vfunc{};
  const CXXRecordDecl *typeTestClass = CodeGenUtils::getVCallTypeTestClass(
      cgm.getASTContext(), methodDecl, ce, cgf.sanOpts, cgm.getCodeGenOpts(),
      cgm.getTriple());
  if (cgf.shouldEmitVTableTypeCheckedLoad(typeTestClass)) {
    cgm.errorNYI(loc, "getVirtualFunctionPointer: emitVTableTypeCheckedLoad");
  } else {
    cgf.emitTypeMetadataCodeForVCall(typeTestClass, vtable, loc);

    auto vfuncOp = cir::VTableGetVirtualFnOp::create(builder, loc, tyPtr,
                                                     vtable, vtableIndex);

    // Set invariant on the virtual function pointer load to indicate that
    // function didn't change inside vtable.
    // It's safe to add it without -fstrict-vtable-pointers, but it would not
    // help in devirtualization because it will only matter if we will have 2
    // the same virtual function loads from the same vtable load, which won't
    // happen without enabled devirtualization with -fstrict-vtable-pointers.
    if (cgm.getCodeGenOpts().OptimizationLevel > 0 &&
        cgm.getCodeGenOpts().StrictVTablePointers)
      vfuncOp.setInvariant(true);

    vfunc = vfuncOp;
  }

  CIRGenCallee callee(gd, vfunc.getDefiningOp());
  return callee;
}

mlir::Value CIRGenItaniumCXXABI::getVTableAddressPointInStructorWithVTT(
    CIRGenFunction &cgf, const CXXRecordDecl *vtableClass, BaseSubobject base,
    const CXXRecordDecl *nearestVBase) {
  assert((base.getBase()->getNumVBases() || nearestVBase != nullptr) &&
         needsVTTParameter(cgf.curGD) && "This class doesn't have VTT");

  // Get the secondary vpointer index.
  uint64_t virtualPointerIndex =
      cgm.getVTables().getSecondaryVirtualPointerIndex(vtableClass, base);

  /// Load the VTT.
  mlir::Value vttPtr = cgf.loadCXXVTT();
  mlir::Location loc = cgf.getLoc(vtableClass->getSourceRange());
  // Calculate the address point from the VTT, and the offset may be zero.
  vttPtr = cgf.getBuilder().createVTTAddrPoint(loc, vttPtr.getType(), vttPtr,
                                               virtualPointerIndex);
  // And load the address point from the VTT.
  auto vptrType = cir::VPtrType::get(cgf.getBuilder().getContext());
  return cgf.getBuilder().createAlignedLoad(loc, vptrType, vttPtr,
                                            cgf.getPointerAlign());
}

mlir::Value
CIRGenItaniumCXXABI::getVTableAddressPoint(BaseSubobject base,
                                           const CXXRecordDecl *vtableClass) {
  cir::GlobalOp vtable = getAddrOfVTable(vtableClass, CharUnits());

  // Find the appropriate vtable within the vtable group, and the address point
  // within that vtable.
  VTableLayout::AddressPointLocation addressPoint =
      cgm.getItaniumVTableContext()
          .getVTableLayout(vtableClass)
          .getAddressPoint(base);

  mlir::OpBuilder &builder = cgm.getBuilder();
  auto vtablePtrTy = cir::VPtrType::get(builder.getContext());

  return cir::VTableAddrPointOp::create(
      builder, cgm.getLoc(vtableClass->getSourceRange()), vtablePtrTy,
      mlir::FlatSymbolRefAttr::get(vtable.getSymNameAttr()),
      cir::AddressPointAttr::get(cgm.getBuilder().getContext(),
                                 addressPoint.VTableIndex,
                                 addressPoint.AddressPointIndex));
}

cir::GlobalViewAttr CIRGenItaniumCXXABI::getVTableAddressPointAttr(
    BaseSubobject base, const CXXRecordDecl *vtableClass) {
  cir::GlobalOp vtable = getAddrOfVTable(vtableClass, CharUnits());

  // Find the appropriate vtable within the vtable group, and the address point
  // within that vtable.
  VTableLayout::AddressPointLocation addressPoint =
      cgm.getItaniumVTableContext()
          .getVTableLayout(vtableClass)
          .getAddressPoint(base);

  CIRGenBuilderTy &builder = cgm.getBuilder();
  mlir::ArrayAttr indices = builder.getArrayAttr(
      {builder.getI32IntegerAttr(addressPoint.VTableIndex),
       builder.getI32IntegerAttr(addressPoint.AddressPointIndex)});
  return cir::GlobalViewAttr::get(
      cir::VPtrType::get(builder.getContext()),
      mlir::FlatSymbolRefAttr::get(vtable.getSymNameAttr()), indices,
      /*addressPoint=*/true);
}

mlir::Value CIRGenItaniumCXXABI::getVTableAddressPointInStructor(
    CIRGenFunction &cgf, const clang::CXXRecordDecl *vtableClass,
    clang::BaseSubobject base, const clang::CXXRecordDecl *nearestVBase) {

  if ((base.getBase()->getNumVBases() || nearestVBase != nullptr) &&
      needsVTTParameter(cgf.curGD)) {
    return getVTableAddressPointInStructorWithVTT(cgf, vtableClass, base,
                                                  nearestVBase);
  }
  return getVTableAddressPoint(base, vtableClass);
}

bool CIRGenItaniumCXXABI::isVirtualOffsetNeededForVTableField(
    CIRGenFunction &cgf, CIRGenFunction::VPtr vptr) {
  if (vptr.nearestVBase == nullptr)
    return false;
  return needsVTTParameter(cgf.curGD);
}

static int64_t getVTableEntryIndex(CIRGenModule &cgm, int64_t byteOffset) {
  int64_t entrySize = cir::getVTableEntrySize(&cgm.getMLIRContext(),
                                              cgm.getDataLayout().layout);
  assert(byteOffset % entrySize == 0 && "unaligned vtable entry offset");
  return byteOffset / entrySize;
}

mlir::Value CIRGenItaniumCXXABI::getVirtualBaseClassOffset(
    mlir::Location loc, CIRGenFunction &cgf, Address thisAddr,
    const CXXRecordDecl *classDecl, const CXXRecordDecl *baseClassDecl) {
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value vtablePtr = cgf.getVTablePtr(loc, thisAddr, classDecl);
  CharUnits vbaseOffsetOffset =
      cgm.getItaniumVTableContext().getVirtualBaseOffsetOffset(classDecl,
                                                               baseClassDecl);
  return cir::VTableGetOffsetOp::create(
      builder, loc, cgm.ptrDiffTy, vtablePtr,
      getVTableEntryIndex(cgm, vbaseOffsetOffset.getQuantity()));
}

static cir::FuncOp getBadCastFn(CIRGenFunction &cgf) {
  // Prototype: void __cxa_bad_cast();

  // TODO(cir): set the calling convention of the runtime function.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  cir::FuncType fnTy =
      cgf.getBuilder().getFuncType({}, cgf.getBuilder().getVoidTy());
  return cgf.cgm.createRuntimeFunction(fnTy, "__cxa_bad_cast");
}

static void emitCallToBadCast(CIRGenFunction &cgf, mlir::Location loc) {
  // TODO(cir): set the calling convention to the runtime function.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  mlir::NamedAttrList attrs;
  cgf.getBuilder().setUnitAttr(attrs, cir::UnitAttrKind::NoReturn);

  cgf.emitRuntimeCall(loc, getBadCastFn(cgf), {}, attrs);
  cir::UnreachableOp::create(cgf.getBuilder(), loc);
  cgf.getBuilder().clearInsertionPoint();
}

void CIRGenItaniumCXXABI::emitBadCastCall(CIRGenFunction &cgf,
                                          mlir::Location loc) {
  emitCallToBadCast(cgf, loc);
}

static cir::FuncOp getItaniumDynamicCastFn(CIRGenFunction &cgf) {
  // Prototype:
  // void *__dynamic_cast(const void *sub,
  //                      global_as const abi::__class_type_info *src,
  //                      global_as const abi::__class_type_info *dst,
  //                      std::ptrdiff_t src2dst_offset);

  mlir::Type voidPtrTy = cgf.getBuilder().getVoidPtrTy();
  mlir::Type rttiPtrTy = cgf.getBuilder().getUInt8PtrTy();
  mlir::Type ptrDiffTy = cgf.convertType(cgf.getContext().getPointerDiffType());

  // TODO(cir): set the calling convention of the runtime function.
  assert(!cir::MissingFeatures::opFuncCallingConv());

  cir::FuncType FTy = cgf.getBuilder().getFuncType(
      {voidPtrTy, rttiPtrTy, rttiPtrTy, ptrDiffTy}, voidPtrTy);
  cir::FuncOp fn = cgf.cgm.createRuntimeFunction(FTy, "__dynamic_cast");

  // Mark the function as nounwind willreturn readonly.
  mlir::MLIRContext *ctx = cgf.getBuilder().getContext();
  cir::setUnitAttr(fn, cir::UnitAttrKind::NoThrow);
  cir::setUnitAttr(fn, cir::UnitAttrKind::WillReturn);
  fn.setMemoryEffectsAttr(cir::MemoryEffectsAttr::readOnly(ctx));
  return fn;
}

static Address emitDynamicCastToVoid(CIRGenFunction &cgf, mlir::Location loc,
                                     QualType srcRecordTy, Address src) {
  mlir::Value ptr = cgf.getBuilder().createDynCastToVoid(loc, src.getPointer());
  cgf.decorateOperationWithTBAA(ptr.getDefiningOp<cir::DynamicCastOp>(),
                                cgf.cgm.getTBAAVTablePtrAccessInfo());
  return Address{ptr, src.getAlignment()};
}

static mlir::Value emitExactDynamicCast(CIRGenItaniumCXXABI &abi,
                                        CIRGenFunction &cgf, mlir::Location loc,
                                        QualType srcRecordTy,
                                        QualType destRecordTy,
                                        cir::PointerType destCIRTy,
                                        bool isRefCast, Address src) {
  // Find all the inheritance paths from SrcRecordTy to DestRecordTy.
  const CXXRecordDecl *srcDecl = srcRecordTy->getAsCXXRecordDecl();
  const CXXRecordDecl *destDecl = destRecordTy->getAsCXXRecordDecl();
  CXXBasePaths paths(/*FindAmbiguities=*/true, /*RecordPaths=*/true,
                     /*DetectVirtual=*/false);
  (void)destDecl->isDerivedFrom(srcDecl, paths);

  // Find an offset within `destDecl` where a `srcDecl` instance and its vptr
  // might appear.
  std::optional<CharUnits> offset;
  bool castToMostDerived = false;
  for (const CXXBasePath &path : paths) {
    // dynamic_cast only finds public inheritance paths.
    if (path.Access != AS_public)
      continue;

    CharUnits pathOffset;
    for (const CXXBasePathElement &pathElement : path) {
      // Find the offset along this inheritance step.
      const CXXRecordDecl *base =
          pathElement.Base->getType()->getAsCXXRecordDecl();
      if (pathElement.Base->isVirtual()) {
        // For a virtual base class, we know that the derived class is exactly
        // destDecl, so we can use the vbase offset from its layout.
        const ASTRecordLayout &layout =
            cgf.getContext().getASTRecordLayout(destDecl);
        pathOffset = layout.getVBaseClassOffset(base);
      } else {
        const ASTRecordLayout &layout =
            cgf.getContext().getASTRecordLayout(pathElement.Class);
        pathOffset += layout.getBaseClassOffset(base);
      }
    }

    if (!offset) {
      offset = pathOffset;
    } else if (offset != pathOffset) {
      // base appears in at least two different places. Find the most-derived
      // object and see if it's a DestDecl. Note that the most-derived object
      // must be at least as aligned as this base class subobject, and must
      // have a vptr at offset 0.
      src = emitDynamicCastToVoid(cgf, loc, srcRecordTy, src);
      srcDecl = destDecl;
      offset = CharUnits::Zero();
      castToMostDerived = true;
      break;
    }
  }

  CIRGenBuilderTy &builder = cgf.getBuilder();

  if (!offset) {
    // If there are no public inheritance paths, the cast always fails.
    mlir::Value nullPtrValue = builder.getNullPtr(destCIRTy, loc);
    if (isRefCast) {
      mlir::Region *currentRegion = builder.getBlock()->getParent();
      emitCallToBadCast(cgf, loc);

      // The call to bad_cast will terminate the block. Create a new block to
      // hold any follow up code.
      builder.createBlock(currentRegion, currentRegion->end());
    }

    return nullPtrValue;
  }

  // Compare the vptr against the expected vptr for the destination type at
  // this offset. Note that we do not know what type src points to in the case
  // where the derived class multiply inherits from the base class so we can't
  // use getVTablePtr, so we load the vptr directly instead.

  mlir::Value expectedVPtr =
      abi.getVTableAddressPoint(BaseSubobject(srcDecl, *offset), destDecl);

  // TODO(cir): handle address space here.
  assert(!cir::MissingFeatures::addressSpace());
  mlir::Type vptrTy = expectedVPtr.getType();
  mlir::Type vptrPtrTy = builder.getPointerTo(vptrTy);
  Address srcVPtrPtr(builder.createBitcast(src.getPointer(), vptrPtrTy),
                     src.getAlignment());
  cir::LoadOp srcVPtr = builder.createLoad(loc, srcVPtrPtr);
  // Classic CodeGen only tags the load when it goes through GetVTablePtr.
  if (!castToMostDerived)
    cgf.decorateOperationWithTBAA(srcVPtr,
                                  cgf.cgm.getTBAAVTablePtrAccessInfo());

  mlir::Value success =
      builder.createCompare(loc, cir::CmpOpKind::eq, srcVPtr, expectedVPtr);

  auto emitCastResult = [&] {
    if (offset->isZero())
      return builder.createBitcast(src.getPointer(), destCIRTy);

    // TODO(cir): handle address space here.
    assert(!cir::MissingFeatures::addressSpace());
    mlir::Type u8PtrTy = builder.getUInt8PtrTy();

    mlir::Value strideToApply =
        builder.getConstInt(loc, builder.getUInt64Ty(), -offset->getQuantity());
    mlir::Value srcU8Ptr = builder.createBitcast(src.getPointer(), u8PtrTy);
    mlir::Value resultU8Ptr = cir::PtrStrideOp::create(
        builder, loc, u8PtrTy, srcU8Ptr, strideToApply, /*in_bounds=*/true);
    return builder.createBitcast(resultU8Ptr, destCIRTy);
  };

  if (isRefCast) {
    mlir::Value failed = builder.createNot(success);
    cir::IfOp::create(builder, loc, failed, /*withElseRegion=*/false,
                      [&](mlir::OpBuilder &, mlir::Location) {
                        emitCallToBadCast(cgf, loc);
                      });
    return emitCastResult();
  }

  return cir::TernaryOp::create(
             builder, loc, success,
             [&](mlir::OpBuilder &, mlir::Location) {
               auto result = emitCastResult();
               builder.createYield(loc, result);
             },
             [&](mlir::OpBuilder &, mlir::Location) {
               mlir::Value nullPtrValue = builder.getNullPtr(destCIRTy, loc);
               builder.createYield(loc, nullPtrValue);
             })
      .getResult();
}

static cir::DynamicCastInfoAttr emitDynamicCastInfo(CIRGenFunction &cgf,
                                                    mlir::Location loc,
                                                    QualType srcRecordTy,
                                                    QualType destRecordTy) {
  auto srcRtti = mlir::cast<cir::GlobalViewAttr>(
      cgf.cgm.getAddrOfRTTIDescriptor(loc, srcRecordTy.getUnqualifiedType()));
  auto destRtti = mlir::cast<cir::GlobalViewAttr>(
      cgf.cgm.getAddrOfRTTIDescriptor(loc, destRecordTy.getUnqualifiedType()));

  cir::FuncOp runtimeFuncOp = getItaniumDynamicCastFn(cgf);
  cir::FuncOp badCastFuncOp = getBadCastFn(cgf);
  auto runtimeFuncRef = mlir::FlatSymbolRefAttr::get(runtimeFuncOp);
  auto badCastFuncRef = mlir::FlatSymbolRefAttr::get(badCastFuncOp);

  const CXXRecordDecl *srcDecl = srcRecordTy->getAsCXXRecordDecl();
  const CXXRecordDecl *destDecl = destRecordTy->getAsCXXRecordDecl();
  CharUnits offsetHint =
      CodeGenUtils::computeOffsetHint(cgf.getContext(), srcDecl, destDecl);

  mlir::Type ptrdiffTy = cgf.convertType(cgf.getContext().getPointerDiffType());
  auto offsetHintAttr = cir::IntAttr::get(ptrdiffTy, offsetHint.getQuantity());

  return cir::DynamicCastInfoAttr::get(srcRtti, destRtti, runtimeFuncRef,
                                       badCastFuncRef, offsetHintAttr);
}

mlir::Value CIRGenItaniumCXXABI::emitDynamicCast(CIRGenFunction &cgf,
                                                 mlir::Location loc,
                                                 QualType srcRecordTy,
                                                 QualType destRecordTy,
                                                 cir::PointerType destCIRTy,
                                                 bool isRefCast, Address src) {
  bool isCastToVoid = destRecordTy.isNull();
  assert((!isCastToVoid || !isRefCast) && "cannot cast to void reference");

  if (isCastToVoid)
    return emitDynamicCastToVoid(cgf, loc, srcRecordTy, src).getPointer();

  // If the destination is effectively final, the cast succeeds if and only
  // if the dynamic type of the pointer is exactly the destination type.
  if (destRecordTy->getAsCXXRecordDecl()->isEffectivelyFinal() &&
      cgf.cgm.getCodeGenOpts().OptimizationLevel > 0) {
    CIRGenBuilderTy &builder = cgf.getBuilder();
    // If this isn't a reference cast, check the pointer to see if it's null.
    if (!isRefCast) {
      mlir::Value srcPtrIsNull = builder.createPtrIsNull(src.getPointer());
      return cir::TernaryOp::create(
                 builder, loc, srcPtrIsNull,
                 [&](mlir::OpBuilder, mlir::Location) {
                   builder.createYield(
                       loc, builder.getNullPtr(destCIRTy, loc).getResult());
                 },
                 [&](mlir::OpBuilder &, mlir::Location) {
                   mlir::Value exactCast = emitExactDynamicCast(
                       *this, cgf, loc, srcRecordTy, destRecordTy, destCIRTy,
                       isRefCast, src);
                   builder.createYield(loc, exactCast);
                 })
          .getResult();
    }

    return emitExactDynamicCast(*this, cgf, loc, srcRecordTy, destRecordTy,
                                destCIRTy, isRefCast, src);
  }

  cir::DynamicCastInfoAttr castInfo =
      emitDynamicCastInfo(cgf, loc, srcRecordTy, destRecordTy);
  return cgf.getBuilder().createDynCast(loc, src.getPointer(), destCIRTy,
                                        isRefCast, castInfo);
}

cir::MethodAttr
CIRGenItaniumCXXABI::buildVirtualMethodAttr(cir::MethodType methodTy,
                                            const CXXMethodDecl *md) {
  assert(md->isVirtual() && "only deal with virtual member functions");

  uint64_t index = cgm.getItaniumVTableContext().getMethodVTableIndex(md);
  return cir::MethodAttr::get(methodTy, index);
}
/// The Itanium ABI always places an offset to the complete object
/// at entry -2 in the vtable.
void CIRGenItaniumCXXABI::emitVirtualObjectDelete(
    CIRGenFunction &cgf, const CXXDeleteExpr *delExpr, Address ptr,
    QualType elementType, const CXXDestructorDecl *dtor) {
  bool useGlobalDelete = delExpr->isGlobalDelete();
  if (useGlobalDelete) {
    // Derive the complete-object pointer, which is what we need to pass to the
    // deallocation function.
    CIRGenBuilderTy &builder = cgf.getBuilder();
    mlir::Location loc = cgf.getLoc(delExpr->getSourceRange());

    // Grab the vtable pointer as an intptr_t*.
    const CXXRecordDecl *classDecl = elementType->castAsCXXRecordDecl();
    mlir::Value vtable = cgf.getVTablePtr(loc, ptr, classDecl);

    // Track back to entry -2 and pull out the offset there.
    mlir::Value offset = cir::VTableGetOffsetOp::create(
        builder, loc, cgm.ptrDiffTy, vtable, /*index=*/-2,
        /*in_bounds=*/true);

    // Apply the offset.
    mlir::Value bytePtr =
        builder.createPtrBitcast(ptr.getPointer(), builder.getUInt8Ty());
    mlir::Value completePtr = builder.createPtrStride(
        loc, bytePtr, offset, cir::PtrOffsetFlags::InBounds);

    // If we're supposed to call the global delete, make sure we do so even if
    // the destructor throws.
    cgf.pushCallObjectDeleteCleanup(delExpr->getOperatorDelete(), completePtr,
                                    elementType);
  }

  CXXDtorType dtorType = useGlobalDelete ? Dtor_Complete : Dtor_Deleting;
  emitVirtualDestructorCall(cgf, dtor, dtorType, ptr, delExpr);

  if (useGlobalDelete)
    cgf.popCleanupBlock();
}

/************************** Array allocation cookies **************************/

CharUnits CIRGenItaniumCXXABI::getArrayCookieSizeImpl(QualType elementType) {
  // The array cookie is a size_t; pad that up to the element alignment.
  // The cookie is actually right-justified in that space.
  return std::max(
      cgm.getSizeSize(),
      cgm.getASTContext().getPreferredTypeAlignInChars(elementType));
}

Address CIRGenItaniumCXXABI::initializeArrayCookie(CIRGenFunction &cgf,
                                                   Address newPtr,
                                                   mlir::Value numElements,
                                                   const CXXNewExpr *e,
                                                   QualType elementType) {
  assert(requiresArrayCookie(e));

  // TODO: When sanitizer support is implemented, we'll need to
  // get the address space from `newPtr`.
  assert(!cir::MissingFeatures::sanitizers());

  ASTContext &ctx = cgm.getASTContext();
  CharUnits sizeSize = cgf.getSizeSize();
  mlir::Location loc = cgf.getLoc(e->getSourceRange());

  // The size of the cookie.
  CharUnits cookieSize =
      std::max(sizeSize, ctx.getPreferredTypeAlignInChars(elementType));
  assert(cookieSize == getArrayCookieSizeImpl(elementType));

  mlir::Type u8Ty = cgf.getBuilder().getUInt8Ty();
  mlir::Value baseBytePtr =
      cgf.getBuilder().createPtrBitcast(newPtr.getPointer(), u8Ty);

  // Compute an offset to the cookie.
  CharUnits cookieOffset = cookieSize - sizeSize;
  mlir::Value cookiePtrValue = baseBytePtr;
  if (!cookieOffset.isZero()) {
    mlir::Value offsetOp = cgf.getBuilder().getSignedInt(
        loc, cookieOffset.getQuantity(), /*width=*/32);
    cookiePtrValue = cgf.getBuilder().createPtrStride(
        loc, cookiePtrValue, offsetOp, cir::PtrOffsetFlags::InBounds);
  }

  CharUnits baseAlignment = newPtr.getAlignment();
  CharUnits cookiePtrAlignment = baseAlignment.alignmentAtOffset(cookieOffset);
  Address cookiePtr(cookiePtrValue, u8Ty, cookiePtrAlignment);

  // Write the number of elements into the appropriate slot.
  Address numElementsPtr =
      cookiePtr.withElementType(cgf.getBuilder(), cgf.sizeTy);
  cgf.getBuilder().createStore(loc, numElements, numElementsPtr);

  // Finally, compute a pointer to the actual data buffer by skipping
  // over the cookie completely.
  mlir::Value dataOffset =
      cgf.getBuilder().getSignedInt(loc, cookieSize.getQuantity(),
                                    /*width=*/32);
  mlir::Value dataPtr = cgf.getBuilder().createPtrStride(
      loc, baseBytePtr, dataOffset, cir::PtrOffsetFlags::InBounds);
  mlir::Value finalPtr =
      cgf.getBuilder().createPtrBitcast(dataPtr, newPtr.getElementType());
  CharUnits finalAlignment = baseAlignment.alignmentAtOffset(cookieSize);
  return Address(finalPtr, newPtr.getElementType(), finalAlignment);
}

void CIRGenARMCXXABI::emitReturnFromThunk(CIRGenFunction &cgf, RValue rv,
                                          QualType resultType) {
  if (!isa<CXXDestructorDecl>(cgf.curGD.getDecl()))
    return CIRGenItaniumCXXABI::emitReturnFromThunk(cgf, rv, resultType);

  // Destructor thunks in the ARM ABI have indeterminate results.
  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Value undef = builder.getConstant(
      rv.getValue().getLoc(), cir::UndefAttr::get(cgf.convertType(resultType)));
  CIRGenItaniumCXXABI::emitReturnFromThunk(cgf, RValue::get(undef), resultType);
}

CharUnits
CIRGenARMCXXABI::getArrayCookieElementAlign(QualType elementType) const {
  return cgm.getASTContext().getTypeAlignInChars(elementType);
}

CharUnits CIRGenARMCXXABI::getArrayCookieSizeImpl(QualType elementType) {
  // ARM says that the cookie is always:
  //   struct array_cookie {
  //     std::size_t element_size; // element_size != 0
  //     std::size_t element_count;
  //   };
  // But the base ABI doesn't give anything an alignment greater than
  // 8, so we can dismiss this as typical ABI-author blindness to
  // actual language complexity and round up to the element alignment.
  return std::max(CharUnits::fromQuantity(2 * cgm.getSizeSize().getQuantity()),
                  getArrayCookieElementAlign(elementType));
}

Address CIRGenARMCXXABI::initializeArrayCookie(CIRGenFunction &cgf,
                                               Address newPtr,
                                               mlir::Value numElements,
                                               const CXXNewExpr *e,
                                               QualType elementType) {
  assert(requiresArrayCookie(e));

  // TODO: When sanitizer support is implemented, we'll need to
  // get the address space from `newPtr`.
  assert(!cir::MissingFeatures::sanitizers());

  CIRGenBuilderTy &builder = cgf.getBuilder();
  CharUnits sizeSize = cgf.getSizeSize();
  mlir::Location loc = cgf.getLoc(e->getSourceRange());

  // The cookie is always at the start of the buffer.
  // The first element is the element size.
  Address elementSizePtr = newPtr.withElementType(builder, cgf.sizeTy);
  mlir::Value elementSize = builder.getConstantInt(
      loc, cgf.sizeTy,
      cgm.getASTContext().getTypeSizeInChars(elementType).getQuantity());
  builder.createStore(loc, elementSize, elementSizePtr);

  // The second element is the element count, one size_t after the first.
  mlir::Value one = builder.getSignedInt(loc, 1, /*width=*/32);
  mlir::Value countPtr = builder.createPtrStride(
      loc, elementSizePtr.getPointer(), one, cir::PtrOffsetFlags::InBounds);
  CharUnits baseAlignment = newPtr.getAlignment();
  Address numElementsPtr(countPtr, cgf.sizeTy,
                         baseAlignment.alignmentAtOffset(sizeSize));
  builder.createStore(loc, numElements, numElementsPtr);

  // Finally, compute a pointer to the actual data buffer by skipping
  // over the cookie completely.
  mlir::Type u8Ty = builder.getUInt8Ty();
  mlir::Value baseBytePtr = builder.createPtrBitcast(newPtr.getPointer(), u8Ty);
  CharUnits cookieSize = getArrayCookieSizeImpl(elementType);
  mlir::Value dataOffset =
      builder.getSignedInt(loc, cookieSize.getQuantity(), /*width=*/32);
  mlir::Value dataPtr = builder.createPtrStride(loc, baseBytePtr, dataOffset,
                                                cir::PtrOffsetFlags::InBounds);
  mlir::Value finalPtr =
      builder.createPtrBitcast(dataPtr, newPtr.getElementType());
  return Address(finalPtr, newPtr.getElementType(),
                 baseAlignment.alignmentAtOffset(cookieSize));
}

bool CIRGenItaniumCXXABI::hasAnyUnusedVirtualInlineFunction(
    const CXXRecordDecl *rd) const {
  const auto &vtableLayout = cgm.getItaniumVTableContext().getVTableLayout(rd);

  for (const auto &vtableComponent : vtableLayout.vtable_components()) {
    // Skip empty slot.
    if (!vtableComponent.isUsedFunctionPointerKind())
      continue;

    const CXXMethodDecl *method = vtableComponent.getFunctionDecl();
    const FunctionDecl *fd = method->getDefinition();
    const bool isInlined =
        method->getCanonicalDecl()->isInlined() || (fd && fd->isInlined());
    if (!isInlined)
      continue;

    StringRef name = cgm.getMangledName(
        vtableComponent.getGlobalDecl(/*HasVectorDeletingDtors=*/false));
    cir::FuncOp entry = cgm.lookupFuncOp(name);
    // This checks if virtual inline function has already been emitted.
    // Note that it is possible that this inline function would be emitted
    // after trying to emit vtable speculatively. Because of this we do
    // an extra pass after emitting all deferred vtables to find and emit
    // these vtables opportunistically.
    if (!entry || entry.isDeclaration())
      return true;
  }
  return false;
}

bool CIRGenItaniumCXXABI::isVTableHidden(const CXXRecordDecl *rd) const {
  const auto &vtableLayout = cgm.getItaniumVTableContext().getVTableLayout(rd);

  for (const auto &vtableComponent : vtableLayout.vtable_components()) {
    if (vtableComponent.isRTTIKind()) {
      const CXXRecordDecl *rttiDecl = vtableComponent.getRTTIDecl();
      if (rttiDecl->getVisibility() == Visibility::HiddenVisibility)
        return true;
    } else if (vtableComponent.isUsedFunctionPointerKind()) {
      const CXXMethodDecl *method = vtableComponent.getFunctionDecl();
      if (method->getVisibility() == Visibility::HiddenVisibility &&
          !method->isDefined())
        return true;
    }
  }
  return false;
}

bool CIRGenItaniumCXXABI::canSpeculativelyEmitVTableAsBaseClass(
    const CXXRecordDecl *rd) const {
  // We don't emit available_externally vtables if we are in -fapple-kext mode
  // because kext mode does not permit devirtualization.
  if (cgm.getLangOpts().AppleKext)
    return false;

  // If the vtable is hidden then it is not safe to emit an available_externally
  // copy of vtable.
  if (isVTableHidden(rd))
    return false;

  if (cgm.getCodeGenOpts().ForceEmitVTables)
    return true;

  // A speculative vtable can only be generated if all virtual inline functions
  // defined by this class are emitted. The vtable in the final program contains
  // for each virtual inline function not used in the current TU a function that
  // is equivalent to the unused function. The function in the actual vtable
  // does not have to be declared under the same symbol (e.g., a virtual
  // destructor that can be substituted with its base class's destructor). Since
  // inline functions are emitted lazily and this emissions does not account for
  // speculative emission of a vtable, we might generate a speculative vtable
  // with references to inline functions that are not emitted under that name.
  // This can lead to problems when devirtualizing a call to such a function,
  // that result in linking errors. Hence, if there are any unused virtual
  // inline function, we cannot emit the speculative vtable.
  // FIXME we can still emit a copy of the vtable if we
  // can emit definition of the inline functions.
  if (hasAnyUnusedVirtualInlineFunction(rd))
    return false;

  // For a class with virtual bases, we must also be able to speculatively
  // emit the VTT, because CodeGen doesn't have separate notions of "can emit
  // the vtable" and "can emit the VTT". For a base subobject, this means we
  // need to be able to emit non-virtual base vtables.
  if (rd->getNumVBases()) {
    for (const auto &b : rd->bases()) {
      auto *brd = b.getType()->getAsCXXRecordDecl();
      assert(brd && "no class for base specifier");
      if (b.isVirtual() || !brd->isDynamicClass())
        continue;
      if (!canSpeculativelyEmitVTableAsBaseClass(brd))
        return false;
    }
  }

  return true;
}

bool CIRGenItaniumCXXABI::canSpeculativelyEmitVTable(
    const CXXRecordDecl *rd) const {
  if (!canSpeculativelyEmitVTableAsBaseClass(rd))
    return false;

  if (rd->shouldEmitInExternalSource())
    return false;

  // For a complete-object vtable (or more specifically, for the VTT), we need
  // to be able to speculatively emit the vtables of all dynamic virtual bases.
  for (const auto &b : rd->vbases()) {
    auto *brd = b.getType()->getAsCXXRecordDecl();
    assert(brd && "no class for base specifier");
    if (!brd->isDynamicClass())
      continue;
    if (!canSpeculativelyEmitVTableAsBaseClass(brd))
      return false;
  }

  return true;
}

static mlir::Value performTypeAdjustment(CIRGenFunction &cgf,
                                         Address initialPtr,
                                         const CXXRecordDecl *unadjustedClass,
                                         int64_t nonVirtualAdjustment,
                                         int64_t virtualAdjustment,
                                         bool isReturnAdjustment) {
  if (!nonVirtualAdjustment && !virtualAdjustment)
    return initialPtr.getPointer();

  CIRGenBuilderTy &builder = cgf.getBuilder();
  mlir::Location loc = builder.getUnknownLoc();
  mlir::Value v =
      builder.createPtrBitcast(initialPtr.getPointer(), builder.getUInt8Ty());
  auto i8PtrTy = mlir::cast<cir::PointerType>(v.getType());
  CharUnits vAlign = initialPtr.getAlignment();

  // In a base-to-derived cast, the non-virtual adjustment is applied first.
  if (nonVirtualAdjustment && !isReturnAdjustment) {
    cir::ConstantOp offsetConst = builder.getSInt64(nonVirtualAdjustment, loc);
    v = cir::PtrStrideOp::create(builder, loc, i8PtrTy, v, offsetConst,
                                 /*in_bounds=*/true);
    vAlign =
        vAlign.alignmentAtOffset(CharUnits::fromQuantity(nonVirtualAdjustment));
  }

  // Perform the virtual adjustment if we have one.
  mlir::Value resultPtr;
  if (virtualAdjustment) {
    mlir::Value vtablePtr =
        cgf.getVTablePtr(loc, Address(v, vAlign), unadjustedClass);

    mlir::Value offset = cir::VTableGetOffsetOp::create(
        builder, loc, cgf.ptrDiffTy, vtablePtr,
        getVTableEntryIndex(cgf.cgm, virtualAdjustment), /*in_bounds=*/true);

    resultPtr = cir::PtrStrideOp::create(builder, loc, i8PtrTy, v, offset,
                                         /*in_bounds=*/true);
  } else {
    resultPtr = v;
  }

  // In a derived-to-base conversion, the non-virtual adjustment is
  // applied second.
  if (nonVirtualAdjustment && isReturnAdjustment) {
    cir::ConstantOp offsetConst = builder.getSInt64(nonVirtualAdjustment, loc);
    resultPtr = cir::PtrStrideOp::create(builder, loc, i8PtrTy, resultPtr,
                                         offsetConst, /*in_bounds=*/true);
  }

  // Cast back to original pointer type.
  return builder.createBitcast(resultPtr, initialPtr.getType());
}

mlir::Value CIRGenItaniumCXXABI::performThisAdjustment(
    CIRGenFunction &cgf, Address thisAddr, const CXXRecordDecl *unadjustedClass,
    const ThunkInfo &ti) {
  return performTypeAdjustment(cgf, thisAddr, unadjustedClass,
                               ti.This.NonVirtual,
                               ti.This.Virtual.Itanium.VCallOffsetOffset,
                               /*isReturnAdjustment=*/false);
}

mlir::Value CIRGenItaniumCXXABI::performReturnAdjustment(
    CIRGenFunction &cgf, Address ret, const CXXRecordDecl *unadjustedClass,
    const ReturnAdjustment &ra) {
  return performTypeAdjustment(cgf, ret, unadjustedClass, ra.NonVirtual,
                               ra.Virtual.Itanium.VBaseOffsetOffset,
                               /*isReturnAdjustment=*/true);
}

bool CIRGenItaniumCXXABI::isZeroInitializable(const MemberPointerType *mpt) {
  return mpt->isMemberFunctionPointer();
}
