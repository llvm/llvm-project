//===- ThreadSafetyCommon.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implementation of the interfaces declared in ThreadSafetyCommon.h
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/ThreadSafetyCommon.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclGroup.h"
#include "clang/AST/DeclObjC.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ExprObjC.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/Type.h"
#include "clang/Analysis/Analyses/ThreadSafetyTIL.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/Specifiers.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include <algorithm>
#include <cassert>
#include <string>
#include <utility>

using namespace clang;
using namespace threadSafety;

// From ThreadSafetyUtil.h
std::string threadSafety::getSourceLiteralString(const Expr *CE) {
  switch (CE->getStmtClass()) {
    case Stmt::IntegerLiteralClass:
      return toString(cast<IntegerLiteral>(CE)->getValue(), 10, true);
    case Stmt::StringLiteralClass: {
      std::string ret("\"");
      ret += cast<StringLiteral>(CE)->getString();
      ret += "\"";
      return ret;
    }
    case Stmt::CharacterLiteralClass:
    case Stmt::CXXNullPtrLiteralExprClass:
    case Stmt::GNUNullExprClass:
    case Stmt::CXXBoolLiteralExprClass:
    case Stmt::FloatingLiteralClass:
    case Stmt::ImaginaryLiteralClass:
    case Stmt::ObjCStringLiteralClass:
    default:
      return "#lit";
  }
}

// Return true if E is a variable that points to an incomplete Phi node.
static bool isIncompletePhi(const til::SExpr *E) {
  if (const auto *Ph = dyn_cast<til::Phi>(E))
    return Ph->status() == til::Phi::PH_Incomplete;
  return false;
}

static constexpr std::pair<StringRef, bool> ClassifyCapabilityFallback{
    /*Kind=*/StringRef("mutex"),
    /*Reentrant=*/false};

// Returns pair (Kind, Reentrant).
static std::pair<StringRef, bool> classifyCapability(const TypeDecl &TD) {
  if (const auto *CA = TD.getAttr<CapabilityAttr>())
    return {CA->getName(), TD.hasAttr<ReentrantCapabilityAttr>()};

  return ClassifyCapabilityFallback;
}

// Returns pair (Kind, Reentrant).
static std::pair<StringRef, bool>
classifyObjCCapability(const ObjCInterfaceDecl *ID) {
  for (const ObjCInterfaceDecl *Cur = ID; Cur; Cur = Cur->getSuperClass()) {
    const ObjCInterfaceDecl *Recent = Cur->getMostRecentDecl();
    if (const auto *CA = Recent->getAttr<CapabilityAttr>())
      return {CA->getName(), Recent->hasAttr<ReentrantCapabilityAttr>()};
  }
  return ClassifyCapabilityFallback;
}

// Returns pair (Kind, Reentrant).
static std::pair<StringRef, bool> classifyCapability(QualType QT) {
  // We need to look at the declaration of the type of the value to determine
  // which it is. The type should either be a record or a typedef, or a pointer
  // or reference thereof.
  if (const auto *RD = QT->getAsRecordDecl())
    return classifyCapability(*RD);
  if (const auto *TT = QT->getAs<TypedefType>()) {
    if (TT->getDecl()->hasAttr<CapabilityAttr>())
      return classifyCapability(*TT->getDecl());
    return classifyCapability(TT->desugar());
  }
  if (const auto *OPT = QT->getAs<ObjCObjectPointerType>()) {
    if (const ObjCInterfaceDecl *ID = OPT->getInterfaceDecl())
      return classifyObjCCapability(ID);
  }
  if (const auto *OT = QT->getAs<ObjCObjectType>()) {
    if (const ObjCInterfaceDecl *ID = OT->getInterface())
      return classifyObjCCapability(ID);
  }
  if (QT->isPointerOrReferenceType())
    return classifyCapability(QT->getPointeeType());

  return ClassifyCapabilityFallback;
}

CapabilityExpr::CapabilityExpr(const til::SExpr *E, QualType QT, bool Neg) {
  const auto &[Kind, Reentrant] = classifyCapability(QT);
  *this = CapabilityExpr(E, Kind, Neg, Reentrant);
}

using CallingContext = SExprBuilder::CallingContext;

til::SExpr *SExprBuilder::lookupStmt(const Stmt *S) { return SMap.lookup(S); }

til::SCFG *SExprBuilder::buildCFG(CFGWalker &Walker) {
  Walker.walk(*this);
  return Scfg;
}

/// If CE calls through a function pointer field or Objective-C ivar D, return
/// the base object through which it was reached; this is the implicit object
/// ('this' / 'self') for attributes on the field or ivar.
static const Expr *getFunPtrFieldBase(const CallExpr *CE, const NamedDecl *D) {
  if (!isa<FieldDecl>(D))
    return nullptr;
  // Look through the operators that CallExpr::getCalleeDecl looks through
  // when it finds D, e.g. in `(*dev->lock)()`.
  const Expr *Callee = CE->getCallee()->IgnoreParenCasts();
  while (const auto *UO = dyn_cast<UnaryOperator>(Callee)) {
    if (UO->getOpcode() != UO_Deref && UO->getOpcode() != UO_AddrOf &&
        UO->getOpcode() != UO_Plus)
      break;
    Callee = UO->getSubExpr()->IgnoreParenCasts();
  }
  if (const auto *ME = dyn_cast<MemberExpr>(Callee))
    return ME->getBase();
  if (const auto *IVRE = dyn_cast<ObjCIvarRefExpr>(Callee))
    return IVRE->getBase();
  return nullptr;
}

/// Translate a clang expression in an attribute to a til::SExpr.
/// Constructs the context from D, DeclExp, and SelfDecl.
///
/// \param AttrExp The expression to translate.
/// \param D       The declaration to which the attribute is attached.
/// \param DeclExp An expression involving the Decl to which the attribute
///                is attached.  E.g. the call to a function.
/// \param Self    S-expression to substitute for a \ref CXXThisExpr in a call,
///                or argument to a cleanup function.
CapabilityExpr SExprBuilder::translateAttrExpr(const Expr *AttrExp,
                                               const NamedDecl *D,
                                               const Expr *DeclExp,
                                               til::SExpr *Self) {
  // If we are processing a raw attribute expression, with no substitutions.
  if (!DeclExp && !Self)
    return translateAttrExpr(AttrExp, nullptr);

  CallingContext Ctx(nullptr, D);

  // Examine DeclExp to find SelfArg and FunArgs, which are used to substitute
  // for formal parameters when we call buildMutexID later.
  if (!DeclExp)
    /* We'll use Self. */;
  else if (const auto *ME = dyn_cast<MemberExpr>(DeclExp)) {
    Ctx.SelfArg = ME->getBase();
  } else if (const auto *IVRE = dyn_cast<ObjCIvarRefExpr>(DeclExp)) {
    Ctx.SelfArg = IVRE->getBase();
  } else if (const auto *CE = dyn_cast<CXXMemberCallExpr>(DeclExp)) {
    Ctx.SelfArg = CE->getImplicitObjectArgument();
    Ctx.NumArgs = CE->getNumArgs();
    Ctx.FunArgs = CE->getArgs();
  } else if (const auto *ME = dyn_cast<ObjCMessageExpr>(DeclExp)) {
    populateObjCMessageCallingContext(ME, Ctx, /*OuterCtx=*/nullptr);
  } else if (const auto *CE = dyn_cast<CallExpr>(DeclExp)) {
    // Calls to operators that are members need to be treated like member calls.
    if (isa<CXXOperatorCallExpr>(CE) && isa<CXXMethodDecl>(D)) {
      Ctx.SelfArg = CE->getArg(0);
      Ctx.NumArgs = CE->getNumArgs() - 1;
      Ctx.FunArgs = CE->getArgs() + 1;
    } else {
      if (const Expr *Base = getFunPtrFieldBase(CE, D))
        Ctx.SelfArg = Base;
      Ctx.NumArgs = CE->getNumArgs();
      Ctx.FunArgs = CE->getArgs();
    }
  } else if (const auto *CE = dyn_cast<CXXConstructExpr>(DeclExp)) {
    Ctx.SelfArg = nullptr;  // Will be set below
    Ctx.NumArgs = CE->getNumArgs();
    Ctx.FunArgs = CE->getArgs();
  }

  // Usually we want to substitute the self-argument for "this", but lambdas
  // are an exception: "this" on or in a lambda call operator doesn't refer
  // to the lambda, but to captured "this" in the context it was created in.
  // This can happen for operator calls and member calls, so fix it up here.
  if (const auto *CMD = dyn_cast<CXXMethodDecl>(D))
    if (CMD->getParent()->isLambda())
      Ctx.SelfArg = nullptr;

  if (Self) {
    assert(!Ctx.SelfArg && "Ambiguous self argument");
    assert((isa<FunctionDecl>(D) || isa<ObjCMethodDecl>(D)) &&
           "Self argument requires function or Objective-C method");
    if (isa<CXXMethodDecl>(D) || isa<ObjCMethodDecl>(D))
      Ctx.SelfArg = Self;
    else
      Ctx.FunArgs = Self;

    // If the attribute has no arguments, then assume the argument is "this".
    if (!AttrExp) {
      QualType SelfTy;
      if (const auto *CMD = dyn_cast<CXXMethodDecl>(D))
        SelfTy = CMD->getFunctionObjectParameterType();
      else if (const auto *OMD = dyn_cast<ObjCMethodDecl>(D))
        if (const ImplicitParamDecl *SelfDecl = OMD->getSelfDecl())
          SelfTy = SelfDecl->getType();
      return CapabilityExpr(Self, SelfTy, false);
    } else // For most attributes.
      return translateAttrExpr(AttrExp, &Ctx);
  }

  // If the attribute has no arguments, then assume the argument is "this".
  // SelfArg may be null for non-method callees (e.g. function pointers).
  if (!AttrExp) {
    if (!Ctx.SelfArg)
      return CapabilityExpr();
    if (const auto *SelfE = dyn_cast<const Expr *>(Ctx.SelfArg))
      return translateAttrExpr(SelfE, nullptr);
    if (const auto *OME = dyn_cast_if_present<ObjCMessageExpr>(DeclExp);
        OME && OME->getReceiverKind() == ObjCMessageExpr::SuperInstance)
      return CapabilityExpr(cast<til::SExpr *>(Ctx.SelfArg),
                            CurrentSelfDecl ? CurrentSelfDecl->getType()
                                            : OME->getSuperType(),
                            /*Neg=*/false);
    return CapabilityExpr();
  }

  // For most attributes.
  return translateAttrExpr(AttrExp, &Ctx);
}

/// Translate a clang expression in an attribute to a til::SExpr.
// This assumes a CallingContext has already been created.
CapabilityExpr SExprBuilder::translateAttrExpr(const Expr *AttrExp,
                                               CallingContext *Ctx) {
  if (!AttrExp)
    return CapabilityExpr();

  if (const auto* SLit = dyn_cast<StringLiteral>(AttrExp)) {
    if (SLit->getString() == "*")
      // The "*" expr is a universal lock, which essentially turns off
      // checks until it is removed from the lockset.
      return CapabilityExpr(new (Arena) til::Wildcard(), StringRef("wildcard"),
                            /*Neg=*/false, /*Reentrant=*/false);
    else
      // Ignore other string literals for now.
      return CapabilityExpr();
  }

  bool Neg = false;
  if (const auto *OE = dyn_cast<CXXOperatorCallExpr>(AttrExp)) {
    if (OE->getOperator() == OO_Exclaim) {
      Neg = true;
      AttrExp = OE->getArg(0);
    }
  }
  else if (const auto *UO = dyn_cast<UnaryOperator>(AttrExp)) {
    if (UO->getOpcode() == UO_LNot) {
      Neg = true;
      AttrExp = UO->getSubExpr()->IgnoreImplicit();
    }
  }

  const til::SExpr *E = translate(AttrExp, Ctx);

  // Trap mutex expressions like nullptr, or 0.
  // Any literal value is nonsense.
  if (!E || isa<til::Literal>(E))
    return CapabilityExpr();

  // Hack to deal with smart pointers -- strip off top-level pointer casts.
  if (const auto *CE = dyn_cast<til::Cast>(E)) {
    if (CE->castOpcode() == til::CAST_objToPtr)
      E = CE->expr();
  }
  return CapabilityExpr(E, AttrExp->getType(), Neg);
}

static bool isAllocatingObjCMessage(const Expr *E) {
  if (!E)
    return false;
  E = E->IgnoreParenCasts();
  if (const auto *EWC = dyn_cast<ExprWithCleanups>(E))
    E = EWC->getSubExpr()->IgnoreParenCasts();
  if (const auto *ME = dyn_cast<ObjCMessageExpr>(E)) {
    switch (ME->getMethodFamily()) {
    case OMF_alloc:
    case OMF_new:
    case OMF_init:
    case OMF_copy:
    case OMF_mutableCopy:
      return true;
    default:
      return false;
    }
  }
  return false;
}

til::SExpr *SExprBuilder::translateVariable(const VarDecl *VD,
                                            CallingContext *Ctx) {
  assert(VD);

  // General recursion guard for x = f(x). If we are already in the process of
  // defining VD, use its pre-assignment value to break the cycle.
  if (VarsBeingTranslated.contains(VD->getCanonicalDecl()))
    return new (Arena) til::LiteralPtr(VD);

  // The closure captures state that is updated to correctly translate chains of
  // aliases. Restore it when we are done with recursive translation.
  llvm::scope_exit Cleanup([&, RestoreClosure = VarsBeingTranslated.empty()
                                                    ? LookupLocalVarExpr
                                                    : nullptr] {
    VarsBeingTranslated.erase(VD->getCanonicalDecl());
    if (VarsBeingTranslated.empty())
      LookupLocalVarExpr = RestoreClosure;
  });
  VarsBeingTranslated.insert(VD->getCanonicalDecl());

  QualType Ty = VD->getType();
  if (!VD->isStaticLocal() && Ty->isAnyPointerType()) {
    // Substitute local variable aliases with a canonical definition.
    if (LookupLocalVarExpr) {
      // Attempt to resolve an alias through the more complex local variable map
      // lookup. This will fail with complex control-flow graphs (where we
      // revert to no alias resolution to retain stable variable names).
      if (const Expr *E = LookupLocalVarExpr(VD);
          E && !isAllocatingObjCMessage(E)) {
        til::SExpr *Result = translate(E, Ctx);
        // Unsupported expression (such as heap allocations) will be undefined;
        // rather than failing here, we simply revert to the pointer being the
        // canonical variable.
        if (Result && !isa<til::Undefined>(Result))
          return Result;
      }
    }
  }

  return new (Arena) til::LiteralPtr(VD);
}

// Translate a clang statement or expression to a TIL expression.
// Also performs substitution of variables; Ctx provides the context.
// Dispatches on the type of S.
til::SExpr *SExprBuilder::translate(const Stmt *S, CallingContext *Ctx) {
  if (!S)
    return nullptr;

  // Check if S has already been translated and cached.
  // This handles the lookup of SSA names for DeclRefExprs here.
  if (til::SExpr *E = lookupStmt(S))
    return E;

  switch (S->getStmtClass()) {
  case Stmt::DeclRefExprClass:
    return translateDeclRefExpr(cast<DeclRefExpr>(S), Ctx);
  case Stmt::CXXThisExprClass:
    return translateCXXThisExpr(cast<CXXThisExpr>(S), Ctx);
  case Stmt::MemberExprClass:
    return translateMemberExpr(cast<MemberExpr>(S), Ctx);
  case Stmt::ObjCIvarRefExprClass:
    return translateObjCIVarRefExpr(cast<ObjCIvarRefExpr>(S), Ctx);
  case Stmt::ObjCMessageExprClass:
    return translateObjCMessageExpr(cast<ObjCMessageExpr>(S), Ctx);
  case Stmt::PseudoObjectExprClass:
    return translate(cast<PseudoObjectExpr>(S)->getResultExpr(), Ctx);
  case Stmt::OpaqueValueExprClass:
    return translate(cast<OpaqueValueExpr>(S)->getSourceExpr(), Ctx);
  case Stmt::CallExprClass:
    return translateCallExpr(cast<CallExpr>(S), Ctx);
  case Stmt::CXXMemberCallExprClass:
    return translateCXXMemberCallExpr(cast<CXXMemberCallExpr>(S), Ctx);
  case Stmt::CXXOperatorCallExprClass:
    return translateCXXOperatorCallExpr(cast<CXXOperatorCallExpr>(S), Ctx);
  case Stmt::UnaryOperatorClass:
    return translateUnaryOperator(cast<UnaryOperator>(S), Ctx);
  case Stmt::BinaryOperatorClass:
  case Stmt::CompoundAssignOperatorClass:
    return translateBinaryOperator(cast<BinaryOperator>(S), Ctx);

  case Stmt::ArraySubscriptExprClass:
    return translateArraySubscriptExpr(cast<ArraySubscriptExpr>(S), Ctx);
  case Stmt::ConditionalOperatorClass:
    return translateAbstractConditionalOperator(
             cast<ConditionalOperator>(S), Ctx);
  case Stmt::BinaryConditionalOperatorClass:
    return translateAbstractConditionalOperator(
             cast<BinaryConditionalOperator>(S), Ctx);

  // We treat these as no-ops
  case Stmt::ConstantExprClass:
    return translate(cast<ConstantExpr>(S)->getSubExpr(), Ctx);
  case Stmt::ParenExprClass:
    return translate(cast<ParenExpr>(S)->getSubExpr(), Ctx);
  case Stmt::ExprWithCleanupsClass:
    return translate(cast<ExprWithCleanups>(S)->getSubExpr(), Ctx);
  case Stmt::CXXBindTemporaryExprClass:
    return translate(cast<CXXBindTemporaryExpr>(S)->getSubExpr(), Ctx);
  case Stmt::MaterializeTemporaryExprClass:
    return translate(cast<MaterializeTemporaryExpr>(S)->getSubExpr(), Ctx);

  // Collect all literals
  case Stmt::CharacterLiteralClass:
    return new (Arena)
        til::LiteralT<char32_t>(cast<CharacterLiteral>(S)->getValue());
  case Stmt::CXXNullPtrLiteralExprClass:
  case Stmt::GNUNullExprClass:
    return new (Arena) til::LiteralT(nullptr);
  case Stmt::CXXBoolLiteralExprClass:
    return new (Arena) til::LiteralT(cast<CXXBoolLiteralExpr>(S)->getValue());
  case Stmt::ObjCBoolLiteralExprClass:
    return new (Arena) til::LiteralT(cast<ObjCBoolLiteralExpr>(S)->getValue());
  case Stmt::IntegerLiteralClass: {
    const auto *IL = cast<IntegerLiteral>(S);
    const auto *BT = cast<BuiltinType>(IL->getType());
    const llvm::APInt &Value = IL->getValue();
    if (BT->isSignedInteger())
      return new (Arena) til::LiteralT(Value.getSExtValue());
    else if (BT->isUnsignedInteger())
      return new (Arena) til::LiteralT(Value.getZExtValue());
    else
      llvm_unreachable("Invalid integer type");
  }
  case Stmt::StringLiteralClass:
    return new (Arena) til::LiteralT(cast<StringLiteral>(S)->getBytes());
  case Stmt::ObjCStringLiteralClass:
    return new (Arena)
        til::LiteralT(cast<ObjCStringLiteral>(S)->getString()->getBytes());

  case Stmt::DeclStmtClass:
    return translateDeclStmt(cast<DeclStmt>(S), Ctx);
  case Stmt::StmtExprClass:
    return translateStmtExpr(cast<StmtExpr>(S), Ctx);
  default:
    break;
  }
  if (const auto *CE = dyn_cast<CastExpr>(S))
    return translateCastExpr(CE, Ctx);

  return new (Arena) til::Undefined(S);
}

/// Helper to extract the canonical parameter declaration from a function or
/// function pointer. This unwraps pointer and reference types to reach the
/// underlying function prototype.
static const ObjCMethodDecl *
getFirstOverriddenObjCMethod(const ObjCMethodDecl *MD) {
  llvm::SmallPtrSet<const ObjCMethodDecl *, 4> Visited;
  while (MD) {
    MD = MD->getCanonicalDecl();
    if (!Visited.insert(MD).second)
      return MD;
    SmallVector<const ObjCMethodDecl *, 4> Overridden;
    MD->getOverriddenMethods(Overridden);
    if (Overridden.empty())
      return MD;
    const ObjCMethodDecl *Next = Overridden.front();
    for (const ObjCMethodDecl *O : Overridden) {
      if (isa<ObjCInterfaceDecl>(O->getDeclContext())) {
        Next = O;
        break;
      }
    }
    MD = Next;
  }
  return nullptr;
}

static bool
protocolInheritsFrom(const ObjCProtocolDecl *P, const ObjCProtocolDecl *Target,
                     llvm::SmallPtrSetImpl<const ObjCProtocolDecl *> &Visited) {
  if (!P)
    return false;
  P = P->getCanonicalDecl();
  if (!Visited.insert(P).second)
    return false;
  if (declaresSameEntity(P, Target))
    return true;
  if (const ObjCProtocolDecl *Def = P->getDefinition())
    for (const ObjCProtocolDecl *Base : Def->protocols())
      if (protocolInheritsFrom(Base, Target, Visited))
        return true;
  return false;
}

static bool classImplementsProtocol(const ObjCInterfaceDecl *ID,
                                    const ObjCProtocolDecl *Target) {
  llvm::SmallPtrSet<const ObjCProtocolDecl *, 8> Visited;
  for (const ObjCInterfaceDecl *Cur = ID; Cur; Cur = Cur->getSuperClass()) {
    if (!Cur->hasDefinition())
      continue;
    for (const ObjCProtocolDecl *P : Cur->all_referenced_protocols())
      if (protocolInheritsFrom(P, Target, Visited))
        return true;
    for (const ObjCCategoryDecl *Cat : Cur->known_categories())
      for (const ObjCProtocolDecl *P : Cat->protocols())
        if (protocolInheritsFrom(P, Target, Visited))
          return true;
  }
  return false;
}

// Check whether ParamMD refers to the same Objective-C method as AttrMD across
// @interface, class extensions, @implementation, superclass overrides, or
// adopted protocols, since ObjCMethodDecl::getCanonicalDecl() does not unify
// class extensions with @interface or overrides with base/protocol decls.
static bool isRelatedObjCMethod(const ObjCMethodDecl *ParamMD,
                                const ObjCMethodDecl *AttrMD) {
  if (ParamMD->getSelector() != AttrMD->getSelector() ||
      ParamMD->isInstanceMethod() != AttrMD->isInstanceMethod())
    return false;
  if (ParamMD->getCanonicalDecl() == AttrMD->getCanonicalDecl())
    return true;
  if (const ObjCInterfaceDecl *AttrID = AttrMD->getClassInterface()) {
    if (const ObjCInterfaceDecl *ParamID = ParamMD->getClassInterface()) {
      for (const ObjCInterfaceDecl *Cur = AttrID; Cur;
           Cur = Cur->getSuperClass())
        if (declaresSameEntity(Cur, ParamID))
          return true;
      return false;
    }
    if (const auto *Proto =
            dyn_cast<ObjCProtocolDecl>(ParamMD->getDeclContext()))
      return classImplementsProtocol(AttrID, Proto);
  }
  return getFirstOverriddenObjCMethod(AttrMD) ==
         getFirstOverriddenObjCMethod(ParamMD);
}

static const ObjCMethodDecl *
getCanonicalObjCMethodForParams(const ObjCMethodDecl *MD) {
  MD = MD->getCanonicalDecl();
  if (const auto *Cat = dyn_cast<ObjCCategoryDecl>(MD->getDeclContext());
      Cat && Cat->IsClassExtension()) {
    if (const ObjCInterfaceDecl *ID = Cat->getClassInterface()) {
      Selector Sel = MD->getSelector();
      bool IsInstance = MD->isInstanceMethod();
      if (const ObjCMethodDecl *IFD = ID->getMethod(Sel, IsInstance))
        return IFD->getCanonicalDecl();
      for (const ObjCCategoryDecl *Ext : ID->known_extensions())
        if (const ObjCMethodDecl *ExtMD = Ext->getMethod(Sel, IsInstance))
          return ExtMD->getCanonicalDecl();
    }
  }
  return MD;
}

static const ParmVarDecl *
getCanonicalParamDecl(const Decl *D, unsigned I,
                      const ImplicitParamDecl *CurrentSelfDecl = nullptr) {
  if (const auto *FD = dyn_cast<FunctionDecl>(D))
    return FD->getCanonicalDecl()->getParamDecl(I);
  if (const auto *MD = dyn_cast<ObjCMethodDecl>(D)) {
    if (CurrentSelfDecl) {
      if (const auto *CurMD =
              dyn_cast<ObjCMethodDecl>(CurrentSelfDecl->getDeclContext());
          CurMD && isRelatedObjCMethod(MD, CurMD) && I < CurMD->param_size()) {
        const ObjCMethodDecl *CanonCur = CurMD->getCanonicalDecl();
        if (I < CanonCur->param_size())
          return CanonCur->getParamDecl(I);
      }
    }
    const ObjCMethodDecl *CanonMD = getCanonicalObjCMethodForParams(MD);
    if (I < CanonMD->param_size())
      return CanonMD->getParamDecl(I);
  }
  return nullptr;
}

static const ValueDecl *getValueDeclFromSExpr(const til::SExpr *E) {
  if (const auto *V = dyn_cast<til::Variable>(E))
    return V->clangDecl();
  if (const auto *Ph = dyn_cast<til::Phi>(E))
    return Ph->clangDecl();
  if (const auto *P = dyn_cast<til::Project>(E))
    return dyn_cast_or_null<ValueDecl>(P->clangDecl());
  if (const auto *L = dyn_cast<til::LiteralPtr>(E))
    return dyn_cast_or_null<ValueDecl>(L->clangDecl());
  return nullptr;
}

// The type of the object, pointer or array that E denotes, where the TIL
// records one; null otherwise.
static QualType getSExprType(const til::SExpr *E) {
  if (auto *VD = getValueDeclFromSExpr(E))
    return VD->getType();
  // A decayed array, or a smart pointer, is its operand.
  if (const auto *C = dyn_cast<til::Cast>(E))
    return getSExprType(C->expr());
  if (const auto *AI = dyn_cast<til::ArrayIndex>(E)) {
    QualType T = getSExprType(AI->array());
    if (T.isNull())
      return T;
    if (const auto *AT = T->getAsArrayTypeUnsafe())
      return AT->getElementType();
    return T->getPointeeType();
  }
  if (const auto *C = dyn_cast<til::Call>(E))
    if (const Expr *CE = C->clangCallExpr())
      return CE->getType();
  return QualType();
}

// Whether E denotes a pointer to an object rather than the object itself, so
// that its member is spelled `p->mu`, not `p.mu`. Since `&` and `*` are no-ops
// in the TIL, this is decided by the translated base, not by the source.
static bool hasAnyPointerType(const til::SExpr *E) {
  if (!E)
    return false;
  if (const auto *C = dyn_cast<til::Cast>(E))
    return C->castOpcode() == til::CAST_objToPtr;
  // A member reached through arithmetic is reached through a pointer; an
  // overloaded operator is a Call.
  if (isa<til::BinaryOp>(E))
    return true;
  QualType T = getSExprType(E);
  return !T.isNull() && T->isAnyPointerType();
}

til::SExpr *SExprBuilder::translateDeclRefExpr(const DeclRefExpr *DRE,
                                               CallingContext *Ctx) {
  const auto *VD = cast<ValueDecl>(DRE->getDecl()->getCanonicalDecl());

  // Objective-C 'self' requires receiver substitution when called from outside,
  // and canonicalization across declarations/implementations inside methods.
  if (const auto *IPD = dyn_cast<ImplicitParamDecl>(VD);
      IPD && IPD->getParameterKind() == ImplicitParamKind::ObjCSelf) {
    if (Ctx && Ctx->SelfArg) {
      if (const auto *SelfArg = dyn_cast<const Expr *>(Ctx->SelfArg))
        return translate(SelfArg, Ctx->Prev);
      return cast<til::SExpr *>(Ctx->SelfArg);
    }
    if (CurrentSelfDecl)
      return new (Arena) til::LiteralPtr(CurrentSelfDecl);
  }

  // Function parameters require substitution and/or renaming.
  if (const auto *PV = dyn_cast<ParmVarDecl>(VD)) {
    unsigned I = PV->getFunctionScopeIndex();
    const DeclContext *D = PV->getDeclContext();
    if (Ctx && Ctx->FunArgs) {
      const Decl *Canonical = Ctx->AttrDecl->getCanonicalDecl();
      bool Match = false;
      if (const auto *FD = dyn_cast<FunctionDecl>(D)) {
        Match = (FD->getCanonicalDecl() == Canonical);
      } else if (const auto *MD = dyn_cast<ObjCMethodDecl>(D)) {
        Match = (MD->getCanonicalDecl() == Canonical);
        if (!Match) {
          if (const auto *AttrMD = dyn_cast<ObjCMethodDecl>(Ctx->AttrDecl))
            Match = isRelatedObjCMethod(MD, AttrMD) && I < Ctx->NumArgs;
        }
      } else if (D->isTranslationUnit()) {
        // Sema temporarily creates every parameter in the translation unit
        // itself and moves it to its function once there is one. Thus, the
        // parameters of a prototype nested in a declarator's type, such as a
        // function pointer's, have no function and stay there. An attribute on
        // the declarator can only name one of those, from its own type or a
        // redeclaration's. When the declarator is itself a parameter, its
        // attribute may also name a sibling parameter, which is no deeper
        // than it is; only one nested deeper is of its own prototype.
        const auto *AttrPV = dyn_cast<ParmVarDecl>(Ctx->AttrDecl);
        Match = !AttrPV ||
                PV->getFunctionScopeDepth() > AttrPV->getFunctionScopeDepth();
      } else {
        llvm_unreachable("ParmVarDecl does not belong to current declaration");
      }

      if (Match) {
        // Substitute call arguments for references to function parameters
        if (const Expr *const *FunArgs =
                dyn_cast<const Expr *const *>(Ctx->FunArgs)) {
          assert(I < Ctx->NumArgs);
          return translate(FunArgs[I], Ctx->Prev);
        }

        assert(I == 0);
        return cast<til::SExpr *>(Ctx->FunArgs);
      }
    }
    // Map the param back to the param of the original function declaration
    // for consistent comparisons.
    if (const auto *PVD =
            getCanonicalParamDecl(cast<Decl>(D), I, CurrentSelfDecl))
      VD = PVD;
  }

  if (const auto *VarD = dyn_cast<VarDecl>(VD))
    return translateVariable(VarD, Ctx);

  // Objective-C ivars inherit from FieldDecl, so handle them before FieldDecl
  // (whose getParent() assumes a RecordDecl).
  if (const auto *IVD = dyn_cast<ObjCIvarDecl>(VD);
      IVD && Ctx && Ctx->SelfArg) {
    bool Found;
    til::SExpr *BE =
        translateObjCIvarOwner(IVD->getContainingInterface(), Ctx, Found);
    til::Project *P = translateProject(BE, IVD->getCanonicalDecl());
    P->setQualified(!Found);
    return P;
  }

  // A member named through anonymous structs/unions is an IndirectFieldDecl;
  // name it by its field.
  const auto *IFD = dyn_cast<IndirectFieldDecl>(VD);
  if (IFD)
    VD = IFD->getAnonField();

  // FIXME: A FieldDecl reached via a DeclRefExpr should ideally be modelled as
  // a MemberExpr with an artificial self in the AST (e.g. ImplicitThisExpr as a
  // C equivalent of CXXThisExpr). Until such AST support is available, project
  // the field on the current SelfArg, so implicit member references in C and in
  // parameter attributes are not lost.
  if (const auto *FD = dyn_cast<FieldDecl>(VD); FD && Ctx && Ctx->SelfArg) {
    // Sema lowers a non-member IndirectFieldDecl, from a namespace- or
    // block-scope anonymous union, to a MemberExpr chain rooted at its VarDecl.
    assert((!IFD || !IFD->getVarDecl()) &&
           "non-member IndirectFieldDecl should be a MemberExpr");
    bool Found;
    const auto *Owner =
        cast<FieldDecl>(IFD ? IFD->chain().front() : FD)->getParent();
    til::SExpr *E = translateFieldOwner(Owner, Ctx, Found);
    // Project each anonymous member of the chain in turn.
    if (IFD)
      for (const NamedDecl *ND : IFD->chain().drop_back())
        E = translateProject(E, cast<FieldDecl>(ND));
    til::Project *P = translateProject(E, FD);
    // Say whose field this is when self does not have it.
    P->setQualified(!Found);
    return P;
  }

  // For non-local variables, treat it as a reference to a named object.
  return new (Arena) til::LiteralPtr(VD);
}

/// Translate the object owning \p Owner's field that an attribute names without
/// a base expression. Normally that is the self argument, the object whose
/// member carries the attribute. But a field of an enclosing record may be
/// named from a nested one, anonymous or named, so walk out of the subobject
/// accesses reaching self (members, array elements, `*`, and `&` back from a
/// pointer to the object it points to) to the nearest object of type \p Owner,
/// or derived from it. A pointer member's pointee is not part of the object, so
/// the walk stops at one. Keep self if there is none, and clear \p Found.
til::SExpr *SExprBuilder::translateFieldOwner(const RecordDecl *Owner,
                                              CallingContext *Ctx,
                                              bool &Found) {
  // An already translated self has no type to check; take it as the owner.
  Found = true;
  const auto *SelfArg = dyn_cast_if_present<const Expr *>(Ctx->SelfArg);
  if (!SelfArg)
    return translateCXXThisExpr(nullptr, Ctx);
  Found = false;
  for (const Expr *E = SelfArg;;) {
    // Up to casts, E is either the object or a pointer to it. An array of
    // objects, left by stripping its decay to a pointer, is its element.
    const Expr *Inner = E->IgnoreParenImpCasts();
    QualType T = Inner->getType();
    bool Pointer = T->isAnyPointerType();
    if (Pointer)
      T = T->getPointeeType();
    else if (const auto *AT = T->getAsArrayTypeUnsafe())
      T = AT->getElementType();
    if (const auto *RD = T->getAsRecordDecl()) {
      if (declaresSameEntity(RD, Owner)) {
        SelfArg = E;
        Found = true;
        break;
      }
      const auto *CRD = dyn_cast<CXXRecordDecl>(RD);
      const auto *COwner = dyn_cast<CXXRecordDecl>(Owner);
      if (CRD && COwner && CRD->hasDefinition() && !CRD->isDependentType() &&
          CRD->isDerivedFrom(COwner)) {
        SelfArg = E;
        Found = true;
        break;
      }
    }
    const auto *UO = dyn_cast<UnaryOperator>(Inner);
    if (Pointer) {
      // Only the address of an object leads back to it.
      if (!UO || UO->getOpcode() != UO_AddrOf)
        break;
      E = UO->getSubExpr();
    } else if (const auto *ME = dyn_cast<MemberExpr>(Inner)) {
      E = ME->getBase();
    } else if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Inner)) {
      E = ASE->getBase();
    } else if (UO && UO->getOpcode() == UO_Deref) {
      E = UO->getSubExpr();
    } else {
      break;
    }
  }
  return translate(SelfArg, Ctx->Prev);
}

/// Translate the Objective-C object owning \p Owner's ivar named in an
/// attribute without an explicit base. Mirrors translateFieldOwner, walking
/// outward from subobject accesses (structs, arrays, `*`, `&`) to the nearest
/// object whose interface is \p Owner or a subclass of it, stopping at pointer
/// members.
til::SExpr *SExprBuilder::translateObjCIvarOwner(const ObjCInterfaceDecl *Owner,
                                                 CallingContext *Ctx,
                                                 bool &Found) {
  Found = true;
  const auto *SelfArg = dyn_cast_if_present<const Expr *>(Ctx->SelfArg);
  if (!SelfArg)
    return cast<til::SExpr *>(Ctx->SelfArg);
  Found = false;
  for (const Expr *E = SelfArg;;) {
    const Expr *Inner = E->IgnoreParenImpCasts();
    QualType T = Inner->getType();
    const ObjCInterfaceDecl *ID = nullptr;
    if (const auto *OPT = T->getAs<ObjCObjectPointerType>())
      ID = OPT->getInterfaceDecl();
    else if (const auto *OT = T->getAs<ObjCObjectType>())
      ID = OT->getInterface();
    if (ID) {
      for (const ObjCInterfaceDecl *Cur = ID; Cur; Cur = Cur->getSuperClass()) {
        if (declaresSameEntity(Cur, Owner)) {
          SelfArg = E;
          Found = true;
          break;
        }
      }
      if (Found)
        break;
    }
    const auto *UO = dyn_cast<UnaryOperator>(Inner);
    if (T->isAnyPointerType()) {
      // Only the address of an object leads back to it.
      if (!UO || UO->getOpcode() != UO_AddrOf)
        break;
      E = UO->getSubExpr();
    } else if (const auto *IVRE = dyn_cast<ObjCIvarRefExpr>(Inner)) {
      E = IVRE->getBase();
    } else if (const auto *ME = dyn_cast<MemberExpr>(Inner)) {
      E = ME->getBase();
    } else if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Inner)) {
      E = ASE->getBase();
    } else if (UO && UO->getOpcode() == UO_Deref) {
      E = UO->getSubExpr();
    } else {
      break;
    }
  }
  return translate(SelfArg, Ctx->Prev);
}

til::Project *SExprBuilder::translateProject(til::SExpr *BE,
                                             const NamedDecl *D) {
  til::SExpr *E = new (Arena) til::SApply(BE);
  til::Project *P = new (Arena) til::Project(E, D);
  if (hasAnyPointerType(BE))
    P->setArrow(true);
  return P;
}

til::SExpr *SExprBuilder::translateCXXThisExpr(const CXXThisExpr *TE,
                                               CallingContext *Ctx) {
  // Substitute for 'this'
  if (Ctx && Ctx->SelfArg) {
    if (const auto *SelfArg = dyn_cast<const Expr *>(Ctx->SelfArg))
      return translate(SelfArg, Ctx->Prev);
    else
      return cast<til::SExpr *>(Ctx->SelfArg);
  }
  assert(SelfVar && "We have no variable for 'this'!");
  return SelfVar;
}

// Grab the very first declaration of virtual method D
static const CXXMethodDecl *getFirstVirtualDecl(const CXXMethodDecl *D) {
  while (true) {
    D = D->getCanonicalDecl();
    auto OverriddenMethods = D->overridden_methods();
    if (OverriddenMethods.begin() == OverriddenMethods.end())
      return D; // Method does not override anything
    // FIXME: this does not work with multiple inheritance.
    D = *OverriddenMethods.begin();
  }
  return nullptr;
}

til::SExpr *SExprBuilder::translateMemberExpr(const MemberExpr *ME,
                                              CallingContext *Ctx) {
  til::SExpr *BE = translate(ME->getBase(), Ctx);
  if (!BE)
    return nullptr;

  const auto *D = cast<ValueDecl>(ME->getMemberDecl()->getCanonicalDecl());
  if (const auto *VD = dyn_cast<CXXMethodDecl>(D))
    D = getFirstVirtualDecl(VD);

  return translateProject(BE, D);
}

til::SExpr *SExprBuilder::translateObjCIVarRefExpr(const ObjCIvarRefExpr *IVRE,
                                                   CallingContext *Ctx) {
  til::SExpr *BE = translate(IVRE->getBase(), Ctx);
  if (!BE)
    return nullptr;
  const auto *D = cast<ObjCIvarDecl>(IVRE->getDecl()->getCanonicalDecl());
  return translateProject(BE, D);
}

void threadSafety::getObjCMethodAttrDecls(
    const ObjCMethodDecl *MD, SmallVectorImpl<const ObjCMethodDecl *> &Decls) {
  if (!MD)
    return;

  auto Add = [&](const ObjCMethodDecl *M) {
    if (M && !llvm::is_contained(Decls, M))
      Decls.push_back(M);
  };

  Selector Sel = MD->getSelector();
  bool IsInstance = MD->isInstanceMethod();

  // Named categories and their implementations are matched as a pair.
  if (const auto *CatImpl =
          dyn_cast<ObjCCategoryImplDecl>(MD->getDeclContext())) {
    Add(MD);
    if (const ObjCCategoryDecl *Cat = CatImpl->getCategoryDecl())
      Add(Cat->getMethod(Sel, IsInstance));
    return;
  }
  if (const auto *Cat = dyn_cast<ObjCCategoryDecl>(MD->getDeclContext());
      Cat && !Cat->IsClassExtension()) {
    if (const ObjCCategoryImplDecl *CatImpl = Cat->getImplementation())
      Add(CatImpl->getMethod(Sel, IsInstance));
    Add(MD);
    return;
  }

  // Primary @interface, class extensions (@interface Foo ()), and
  // @implementation do not get fully merged onto a single ObjCMethodDecl by
  // Clang's OverrideSearch, so collect all matching declarations in the class.
  if (const ObjCInterfaceDecl *ID = MD->getClassInterface()) {
    if (const ObjCImplementationDecl *Impl = ID->getImplementation())
      Add(Impl->getMethod(Sel, IsInstance));
    for (const ObjCCategoryDecl *Ext : ID->known_extensions())
      Add(Ext->getMethod(Sel, IsInstance));
    Add(ID->getMethod(Sel, IsInstance));
  }
  Add(MD);
}

til::SExpr *SExprBuilder::translateObjCSuperReceiver(CallingContext *Ctx) {
  if (Ctx && Ctx->SelfArg) {
    if (const auto *SelfArg = dyn_cast<const Expr *>(Ctx->SelfArg))
      return translate(SelfArg, Ctx->Prev);
    return cast<til::SExpr *>(Ctx->SelfArg);
  }
  if (CurrentSelfDecl)
    return new (Arena) til::LiteralPtr(CurrentSelfDecl);
  return nullptr;
}

void SExprBuilder::populateObjCMessageCallingContext(const ObjCMessageExpr *ME,
                                                     CallingContext &CallCtx,
                                                     CallingContext *OuterCtx) {
  if (const Expr *Recv = ME->getInstanceReceiver()) {
    CallCtx.SelfArg = Recv;
  } else if (ME->getReceiverKind() == ObjCMessageExpr::SuperInstance) {
    if (til::SExpr *SuperSelf = translateObjCSuperReceiver(OuterCtx))
      CallCtx.SelfArg = SuperSelf;
  } else if (ME->getReceiverKind() == ObjCMessageExpr::Class) {
    if (const ObjCInterfaceDecl *ID = ME->getReceiverInterface())
      CallCtx.SelfArg = new (Arena) til::LiteralPtr(ID->getCanonicalDecl());
  } else if (ME->getReceiverKind() == ObjCMessageExpr::SuperClass) {
    if (til::SExpr *SuperSelf = translateObjCSuperReceiver(OuterCtx))
      CallCtx.SelfArg = SuperSelf;
    else if (const auto *OIT = ME->getSuperType()->getAs<ObjCInterfaceType>())
      CallCtx.SelfArg =
          new (Arena) til::LiteralPtr(OIT->getDecl()->getCanonicalDecl());
  }
  CallCtx.NumArgs = ME->getNumArgs();
  CallCtx.FunArgs = ME->getArgs();
}

til::SExpr *SExprBuilder::translateObjCMessageExpr(const ObjCMessageExpr *ME,
                                                   CallingContext *Ctx) {
  const ObjCMethodDecl *MD = ME->getMethodDecl();
  if (CapabilityExprMode && MD) {
    SmallVector<const ObjCMethodDecl *, 4> AttrDecls;
    getObjCMethodAttrDecls(MD, AttrDecls);
    for (const ObjCMethodDecl *AttrMD : AttrDecls) {
      const auto *At = AttrMD->getAttr<LockReturnedAttr>();
      if (!At)
        continue;
      bool InCycle = false;
      for (const CallingContext *Cur = Ctx; Cur; Cur = Cur->Prev) {
        if (Cur->AttrDecl &&
            (Cur->AttrDecl == AttrMD ||
             Cur->AttrDecl->getCanonicalDecl() == AttrMD->getCanonicalDecl())) {
          InCycle = true;
          break;
        }
      }
      if (InCycle)
        break;
      CallingContext LRCallCtx(Ctx);
      LRCallCtx.AttrDecl = AttrMD;
      populateObjCMessageCallingContext(ME, LRCallCtx, Ctx);
      return const_cast<til::SExpr *>(
          translateAttrExpr(At->getArg(), &LRCallCtx).sexpr());
    }
  }

  if (!MD)
    return new (Arena) til::Undefined(ME);

  const ObjCMethodDecl *RootMD = getFirstOverriddenObjCMethod(MD);
  til::SExpr *E = nullptr;
  switch (ME->getReceiverKind()) {
  case ObjCMessageExpr::Instance: {
    til::SExpr *BE = translate(ME->getInstanceReceiver(), Ctx);
    if (!BE)
      return nullptr;
    E = translateProject(BE, RootMD);
    break;
  }
  case ObjCMessageExpr::SuperInstance: {
    til::SExpr *SelfE = translateObjCSuperReceiver(Ctx);
    if (!SelfE)
      return new (Arena) til::Undefined(ME);
    E = translateProject(SelfE, RootMD);
    break;
  }
  case ObjCMessageExpr::Class:
    if (const ObjCInterfaceDecl *ID = ME->getReceiverInterface())
      E = translateProject(new (Arena) til::LiteralPtr(ID->getCanonicalDecl()),
                           RootMD);
    else
      E = new (Arena) til::LiteralPtr(RootMD);
    break;
  case ObjCMessageExpr::SuperClass:
    if (const auto *OIT = ME->getSuperType()->getAs<ObjCInterfaceType>())
      E = translateProject(
          new (Arena) til::LiteralPtr(OIT->getDecl()->getCanonicalDecl()),
          RootMD);
    else
      E = new (Arena) til::LiteralPtr(RootMD);
    break;
  }

  for (const auto *Arg : ME->arguments()) {
    til::SExpr *A = translate(Arg, Ctx);
    if (!A)
      return nullptr;
    E = new (Arena) til::Apply(E, A);
  }
  return new (Arena) til::Call(E, ME);
}

til::SExpr *SExprBuilder::translateCallExpr(const CallExpr *CE,
                                            CallingContext *Ctx,
                                            const Expr *SelfE) {
  if (CapabilityExprMode) {
    // Handle LOCK_RETURNED, on a function or a function pointer.
    if (const auto *D = dyn_cast_or_null<NamedDecl>(CE->getCalleeDecl())) {
      const NamedDecl *AttrD = D;
      if (const auto *FD = dyn_cast<FunctionDecl>(D))
        AttrD = FD->getMostRecentDecl();
      if (const auto *At = AttrD->getAttr<LockReturnedAttr>()) {
        CallingContext LRCallCtx(Ctx);
        LRCallCtx.AttrDecl = D;
        LRCallCtx.SelfArg = SelfE;
        if (!SelfE)
          if (const Expr *Base = getFunPtrFieldBase(CE, D))
            LRCallCtx.SelfArg = Base;
        LRCallCtx.NumArgs = CE->getNumArgs();
        LRCallCtx.FunArgs = CE->getArgs();
        return const_cast<til::SExpr *>(
            translateAttrExpr(At->getArg(), &LRCallCtx).sexpr());
      }
    }
  }

  til::SExpr *E = translate(CE->getCallee(), Ctx);
  // Explicitly propagate null/Undefined when the callee couldn't be analyzed.
  if (!E || isa<til::Undefined>(E))
    return E;
  for (const auto *Arg : CE->arguments()) {
    til::SExpr *A = translate(Arg, Ctx);
    E = new (Arena) til::Apply(E, A);
  }
  return new (Arena) til::Call(E, CE);
}

til::SExpr *SExprBuilder::translateCXXMemberCallExpr(
    const CXXMemberCallExpr *ME, CallingContext *Ctx) {
  if (CapabilityExprMode) {
    // Ignore calls to get() on smart pointers. A call through a pointer to
    // member function has no method declaration.
    const CXXMethodDecl *MD = ME->getMethodDecl();
    if (ME->getNumArgs() == 0 && MD && MD->getIdentifier() &&
        MD->getIdentifier()->isStr("get")) {
      auto *E = translate(ME->getImplicitObjectArgument(), Ctx);
      return new (Arena) til::Cast(til::CAST_objToPtr, E);
      // return E;
    }
  }
  return translateCallExpr(cast<CallExpr>(ME), Ctx,
                           ME->getImplicitObjectArgument());
}

til::SExpr *SExprBuilder::translateCXXOperatorCallExpr(
    const CXXOperatorCallExpr *OCE, CallingContext *Ctx) {
  if (CapabilityExprMode) {
    // Ignore operator * and operator -> on smart pointers.
    OverloadedOperatorKind k = OCE->getOperator();
    if (k == OO_Star || k == OO_Arrow) {
      auto *E = translate(OCE->getArg(0), Ctx);
      return new (Arena) til::Cast(til::CAST_objToPtr, E);
      // return E;
    }
  }
  return translateCallExpr(cast<CallExpr>(OCE), Ctx);
}

til::SExpr *SExprBuilder::translateUnaryOperator(const UnaryOperator *UO,
                                                 CallingContext *Ctx) {
  switch (UO->getOpcode()) {
  case UO_PostInc:
  case UO_PostDec:
  case UO_PreInc:
  case UO_PreDec:
    return new (Arena) til::Undefined(UO);

  case UO_AddrOf:
    if (CapabilityExprMode) {
      // A pointer-to-member expression, &MyClass::mu_, is read as a wildcard.
      if (UO->getType()->isMemberPointerType())
        if (const auto *DRE = dyn_cast<DeclRefExpr>(UO->getSubExpr())) {
          // Name a member of an anonymous struct/union by its field, as a
          // projection of it does.
          const ValueDecl *D = DRE->getDecl();
          if (const auto *IFD = dyn_cast<IndirectFieldDecl>(D))
            D = IFD->getAnonField();
          auto *W = new (Arena) til::Wildcard();
          return new (Arena) til::Project(W, D);
        }
    }
    // otherwise, & is a no-op
    return translate(UO->getSubExpr(), Ctx);

  // We treat these as no-ops
  case UO_Deref:
  case UO_Plus:
    return translate(UO->getSubExpr(), Ctx);

  case UO_Minus:
    return new (Arena)
      til::UnaryOp(til::UOP_Minus, translate(UO->getSubExpr(), Ctx));
  case UO_Not:
    return new (Arena)
      til::UnaryOp(til::UOP_BitNot, translate(UO->getSubExpr(), Ctx));
  case UO_LNot:
    return new (Arena)
      til::UnaryOp(til::UOP_LogicNot, translate(UO->getSubExpr(), Ctx));

  // Currently unsupported
  case UO_Real:
  case UO_Imag:
  case UO_Extension:
  case UO_Coawait:
    return new (Arena) til::Undefined(UO);
  }
  return new (Arena) til::Undefined(UO);
}

til::SExpr *SExprBuilder::translateBinOp(til::TIL_BinaryOpcode Op,
                                         const BinaryOperator *BO,
                                         CallingContext *Ctx, bool Reverse) {
   til::SExpr *E0 = translate(BO->getLHS(), Ctx);
   til::SExpr *E1 = translate(BO->getRHS(), Ctx);
   if (Reverse)
     return new (Arena) til::BinaryOp(Op, E1, E0);
   else
     return new (Arena) til::BinaryOp(Op, E0, E1);
}

til::SExpr *SExprBuilder::translateBinAssign(til::TIL_BinaryOpcode Op,
                                             const BinaryOperator *BO,
                                             CallingContext *Ctx,
                                             bool Assign) {
  const Expr *LHS = BO->getLHS();
  const Expr *RHS = BO->getRHS();
  til::SExpr *E0 = translate(LHS, Ctx);
  til::SExpr *E1 = translate(RHS, Ctx);

  const ValueDecl *VD = nullptr;
  til::SExpr *CV = nullptr;
  if (const auto *DRE = dyn_cast<DeclRefExpr>(LHS)) {
    VD = DRE->getDecl();
    CV = lookupVarDecl(VD);
  }

  if (!Assign) {
    til::SExpr *Arg = CV ? CV : new (Arena) til::Load(E0);
    E1 = new (Arena) til::BinaryOp(Op, Arg, E1);
    E1 = addStatement(E1, nullptr, VD);
  }
  if (VD && CV)
    return updateVarDecl(VD, E1);
  return new (Arena) til::Store(E0, E1);
}

til::SExpr *SExprBuilder::translateBinaryOperator(const BinaryOperator *BO,
                                                  CallingContext *Ctx) {
  switch (BO->getOpcode()) {
  case BO_PtrMemD:
  case BO_PtrMemI:
    return new (Arena) til::Undefined(BO);

  case BO_Mul:  return translateBinOp(til::BOP_Mul, BO, Ctx);
  case BO_Div:  return translateBinOp(til::BOP_Div, BO, Ctx);
  case BO_Rem:  return translateBinOp(til::BOP_Rem, BO, Ctx);
  case BO_Add:  return translateBinOp(til::BOP_Add, BO, Ctx);
  case BO_Sub:  return translateBinOp(til::BOP_Sub, BO, Ctx);
  case BO_Shl:  return translateBinOp(til::BOP_Shl, BO, Ctx);
  case BO_Shr:  return translateBinOp(til::BOP_Shr, BO, Ctx);
  case BO_LT:   return translateBinOp(til::BOP_Lt,  BO, Ctx);
  case BO_GT:   return translateBinOp(til::BOP_Lt,  BO, Ctx, true);
  case BO_LE:   return translateBinOp(til::BOP_Leq, BO, Ctx);
  case BO_GE:   return translateBinOp(til::BOP_Leq, BO, Ctx, true);
  case BO_EQ:   return translateBinOp(til::BOP_Eq,  BO, Ctx);
  case BO_NE:   return translateBinOp(til::BOP_Neq, BO, Ctx);
  case BO_Cmp:  return translateBinOp(til::BOP_Cmp, BO, Ctx);
  case BO_And:  return translateBinOp(til::BOP_BitAnd,   BO, Ctx);
  case BO_Xor:  return translateBinOp(til::BOP_BitXor,   BO, Ctx);
  case BO_Or:   return translateBinOp(til::BOP_BitOr,    BO, Ctx);
  case BO_LAnd: return translateBinOp(til::BOP_LogicAnd, BO, Ctx);
  case BO_LOr:  return translateBinOp(til::BOP_LogicOr,  BO, Ctx);

  case BO_Assign:    return translateBinAssign(til::BOP_Eq,  BO, Ctx, true);
  case BO_MulAssign: return translateBinAssign(til::BOP_Mul, BO, Ctx);
  case BO_DivAssign: return translateBinAssign(til::BOP_Div, BO, Ctx);
  case BO_RemAssign: return translateBinAssign(til::BOP_Rem, BO, Ctx);
  case BO_AddAssign: return translateBinAssign(til::BOP_Add, BO, Ctx);
  case BO_SubAssign: return translateBinAssign(til::BOP_Sub, BO, Ctx);
  case BO_ShlAssign: return translateBinAssign(til::BOP_Shl, BO, Ctx);
  case BO_ShrAssign: return translateBinAssign(til::BOP_Shr, BO, Ctx);
  case BO_AndAssign: return translateBinAssign(til::BOP_BitAnd, BO, Ctx);
  case BO_XorAssign: return translateBinAssign(til::BOP_BitXor, BO, Ctx);
  case BO_OrAssign:  return translateBinAssign(til::BOP_BitOr,  BO, Ctx);

  case BO_Comma:
    // The clang CFG should have already processed both sides.
    return translate(BO->getRHS(), Ctx);
  }
  return new (Arena) til::Undefined(BO);
}

til::SExpr *SExprBuilder::translateCastExpr(const CastExpr *CE,
                                            CallingContext *Ctx) {
  CastKind K = CE->getCastKind();
  switch (K) {
  case CK_LValueToRValue: {
    if (const auto *DRE = dyn_cast<DeclRefExpr>(CE->getSubExpr())) {
      til::SExpr *E0 = lookupVarDecl(DRE->getDecl());
      if (E0)
        return E0;
    }
    til::SExpr *E0 = translate(CE->getSubExpr(), Ctx);
    return E0;
    // FIXME!! -- get Load working properly
    // return new (Arena) til::Load(E0);
  }
  case CK_ArrayToPointerDecay:
    // Keep the decay, so that a member of an element is spelled as reached
    // through the pointer, `arr->mu`, unlike one of the array, `arr[0].mu`.
    return new (Arena)
        til::Cast(til::CAST_objToPtr, translate(CE->getSubExpr(), Ctx));
  case CK_NoOp:
  case CK_DerivedToBase:
  case CK_UncheckedDerivedToBase:
  case CK_FunctionToPointerDecay: {
    til::SExpr *E0 = translate(CE->getSubExpr(), Ctx);
    return E0;
  }
  default: {
    // FIXME: handle different kinds of casts.
    til::SExpr *E0 = translate(CE->getSubExpr(), Ctx);
    if (CapabilityExprMode)
      return E0;
    return new (Arena) til::Cast(til::CAST_none, E0);
  }
  }
}

til::SExpr *
SExprBuilder::translateArraySubscriptExpr(const ArraySubscriptExpr *E,
                                          CallingContext *Ctx) {
  til::SExpr *E0 = translate(E->getBase(), Ctx);
  til::SExpr *E1 = translate(E->getIdx(), Ctx);
  return new (Arena) til::ArrayIndex(E0, E1);
}

til::SExpr *
SExprBuilder::translateAbstractConditionalOperator(
    const AbstractConditionalOperator *CO, CallingContext *Ctx) {
  auto *C = translate(CO->getCond(), Ctx);
  auto *T = translate(CO->getTrueExpr(), Ctx);
  auto *E = translate(CO->getFalseExpr(), Ctx);
  return new (Arena) til::IfThenElse(C, T, E);
}

til::SExpr *
SExprBuilder::translateDeclStmt(const DeclStmt *S, CallingContext *Ctx) {
  DeclGroupRef DGrp = S->getDeclGroup();
  for (auto *I : DGrp) {
    if (auto *VD = dyn_cast_or_null<VarDecl>(I)) {
      Expr *E = VD->getInit();
      til::SExpr* SE = translate(E, Ctx);

      // Add local variables with trivial type to the variable map
      QualType T = VD->getType();
      if (T.isTrivialType(VD->getASTContext()))
        return addVarDecl(VD, SE);
      else {
        // TODO: add alloca
      }
    }
  }
  return nullptr;
}

til::SExpr *SExprBuilder::translateStmtExpr(const StmtExpr *SE,
                                            CallingContext *Ctx) {
  // The value of a statement expression is the value of the last statement,
  // which must be an expression.
  const CompoundStmt *CS = SE->getSubStmt();
  return CS->body_empty() ? new (Arena) til::Undefined(SE)
                          : translate(CS->body_back(), Ctx);
}

// If (E) is non-trivial, then add it to the current basic block, and
// update the statement map so that S refers to E.  Returns a new variable
// that refers to E.
// If E is trivial returns E.
til::SExpr *SExprBuilder::addStatement(til::SExpr* E, const Stmt *S,
                                       const ValueDecl *VD) {
  if (!E || !CurrentBB || E->block() || til::ThreadSafetyTIL::isTrivial(E))
    return E;
  if (VD)
    E = new (Arena) til::Variable(E, VD);
  CurrentInstructions.push_back(E);
  if (S)
    insertStmt(S, E);
  return E;
}

// Returns the current value of VD, if known, and nullptr otherwise.
til::SExpr *SExprBuilder::lookupVarDecl(const ValueDecl *VD) {
  auto It = LVarIdxMap.find(VD);
  if (It != LVarIdxMap.end()) {
    assert(CurrentLVarMap[It->second].first == VD);
    return CurrentLVarMap[It->second].second;
  }
  return nullptr;
}

// if E is a til::Variable, update its clangDecl.
static void maybeUpdateVD(til::SExpr *E, const ValueDecl *VD) {
  if (!E)
    return;
  if (auto *V = dyn_cast<til::Variable>(E)) {
    if (!V->clangDecl())
      V->setClangDecl(VD);
  }
}

// Adds a new variable declaration.
til::SExpr *SExprBuilder::addVarDecl(const ValueDecl *VD, til::SExpr *E) {
  maybeUpdateVD(E, VD);
  LVarIdxMap.insert(std::make_pair(VD, CurrentLVarMap.size()));
  CurrentLVarMap.makeWritable();
  CurrentLVarMap.push_back(std::make_pair(VD, E));
  return E;
}

// Updates a current variable declaration.  (E.g. by assignment)
til::SExpr *SExprBuilder::updateVarDecl(const ValueDecl *VD, til::SExpr *E) {
  maybeUpdateVD(E, VD);
  auto It = LVarIdxMap.find(VD);
  if (It == LVarIdxMap.end()) {
    til::SExpr *Ptr = new (Arena) til::LiteralPtr(VD);
    til::SExpr *St  = new (Arena) til::Store(Ptr, E);
    return St;
  }
  CurrentLVarMap.makeWritable();
  CurrentLVarMap.elem(It->second).second = E;
  return E;
}

// Make a Phi node in the current block for the i^th variable in CurrentVarMap.
// If E != null, sets Phi[CurrentBlockInfo->ArgIndex] = E.
// If E == null, this is a backedge and will be set later.
void SExprBuilder::makePhiNodeVar(unsigned i, unsigned NPreds, til::SExpr *E) {
  unsigned ArgIndex = CurrentBlockInfo->ProcessedPredecessors;
  assert(ArgIndex > 0 && ArgIndex < NPreds);

  til::SExpr *CurrE = CurrentLVarMap[i].second;
  if (CurrE->block() == CurrentBB) {
    // We already have a Phi node in the current block,
    // so just add the new variable to the Phi node.
    auto *Ph = dyn_cast<til::Phi>(CurrE);
    assert(Ph && "Expecting Phi node.");
    if (E)
      Ph->values()[ArgIndex] = E;
    return;
  }

  // Make a new phi node: phi(..., E)
  // All phi args up to the current index are set to the current value.
  til::Phi *Ph = new (Arena) til::Phi(Arena, NPreds);
  Ph->values().setValues(NPreds, nullptr);
  for (unsigned PIdx = 0; PIdx < ArgIndex; ++PIdx)
    Ph->values()[PIdx] = CurrE;
  if (E)
    Ph->values()[ArgIndex] = E;
  Ph->setClangDecl(CurrentLVarMap[i].first);
  // If E is from a back-edge, or either E or CurrE are incomplete, then
  // mark this node as incomplete; we may need to remove it later.
  if (!E || isIncompletePhi(E) || isIncompletePhi(CurrE))
    Ph->setStatus(til::Phi::PH_Incomplete);

  // Add Phi node to current block, and update CurrentLVarMap[i]
  CurrentArguments.push_back(Ph);
  if (Ph->status() == til::Phi::PH_Incomplete)
    IncompleteArgs.push_back(Ph);

  CurrentLVarMap.makeWritable();
  CurrentLVarMap.elem(i).second = Ph;
}

// Merge values from Map into the current variable map.
// This will construct Phi nodes in the current basic block as necessary.
void SExprBuilder::mergeEntryMap(LVarDefinitionMap Map) {
  assert(CurrentBlockInfo && "Not processing a block!");

  if (!CurrentLVarMap.valid()) {
    // Steal Map, using copy-on-write.
    CurrentLVarMap = std::move(Map);
    return;
  }
  if (CurrentLVarMap.sameAs(Map))
    return;  // Easy merge: maps from different predecessors are unchanged.

  unsigned NPreds = CurrentBB->numPredecessors();
  unsigned ESz = CurrentLVarMap.size();
  unsigned MSz = Map.size();
  unsigned Sz  = std::min(ESz, MSz);

  for (unsigned i = 0; i < Sz; ++i) {
    if (CurrentLVarMap[i].first != Map[i].first) {
      // We've reached the end of variables in common.
      CurrentLVarMap.makeWritable();
      CurrentLVarMap.downsize(i);
      break;
    }
    if (CurrentLVarMap[i].second != Map[i].second)
      makePhiNodeVar(i, NPreds, Map[i].second);
  }
  if (ESz > MSz) {
    CurrentLVarMap.makeWritable();
    CurrentLVarMap.downsize(Map.size());
  }
}

// Merge a back edge into the current variable map.
// This will create phi nodes for all variables in the variable map.
void SExprBuilder::mergeEntryMapBackEdge() {
  // We don't have definitions for variables on the backedge, because we
  // haven't gotten that far in the CFG.  Thus, when encountering a back edge,
  // we conservatively create Phi nodes for all variables.  Unnecessary Phi
  // nodes will be marked as incomplete, and stripped out at the end.
  //
  // An Phi node is unnecessary if it only refers to itself and one other
  // variable, e.g. x = Phi(y, y, x)  can be reduced to x = y.

  assert(CurrentBlockInfo && "Not processing a block!");

  if (CurrentBlockInfo->HasBackEdges)
    return;
  CurrentBlockInfo->HasBackEdges = true;

  CurrentLVarMap.makeWritable();
  unsigned Sz = CurrentLVarMap.size();
  unsigned NPreds = CurrentBB->numPredecessors();

  for (unsigned i = 0; i < Sz; ++i)
    makePhiNodeVar(i, NPreds, nullptr);
}

// Update the phi nodes that were initially created for a back edge
// once the variable definitions have been computed.
// I.e., merge the current variable map into the phi nodes for Blk.
void SExprBuilder::mergePhiNodesBackEdge(const CFGBlock *Blk) {
  til::BasicBlock *BB = lookupBlock(Blk);
  unsigned ArgIndex = BBInfo[Blk->getBlockID()].ProcessedPredecessors;
  assert(ArgIndex > 0 && ArgIndex < BB->numPredecessors());

  for (til::SExpr *PE : BB->arguments()) {
    auto *Ph = dyn_cast_or_null<til::Phi>(PE);
    assert(Ph && "Expecting Phi Node.");
    assert(Ph->values()[ArgIndex] == nullptr && "Wrong index for back edge.");

    til::SExpr *E = lookupVarDecl(Ph->clangDecl());
    assert(E && "Couldn't find local variable for Phi node.");
    Ph->values()[ArgIndex] = E;
  }
}

void SExprBuilder::enterCFG(CFG *Cfg, const NamedDecl *D,
                            const CFGBlock *First) {
  // Perform initial setup operations.
  unsigned NBlocks = Cfg->getNumBlockIDs();
  Scfg = new (Arena) til::SCFG(Arena, NBlocks);

  // allocate all basic blocks immediately, to handle forward references.
  BBInfo.resize(NBlocks);
  BlockMap.resize(NBlocks, nullptr);
  // create map from clang blockID to til::BasicBlocks
  for (auto *B : *Cfg) {
    auto *BB = new (Arena) til::BasicBlock(Arena);
    BB->reserveInstructions(B->size());
    BlockMap[B->getBlockID()] = BB;
  }

  CurrentBB = lookupBlock(&Cfg->getEntry());
  auto Parms = isa<ObjCMethodDecl>(D) ? cast<ObjCMethodDecl>(D)->parameters()
                                      : cast<FunctionDecl>(D)->parameters();
  for (auto *Pm : Parms) {
    QualType T = Pm->getType();
    if (!T.isTrivialType(Pm->getASTContext()))
      continue;

    // Add parameters to local variable map.
    // FIXME: right now we emulate params with loads; that should be fixed.
    til::SExpr *Lp = new (Arena) til::LiteralPtr(Pm);
    til::SExpr *Ld = new (Arena) til::Load(Lp);
    til::SExpr *V  = addStatement(Ld, nullptr, Pm);
    addVarDecl(Pm, V);
  }
}

void SExprBuilder::enterCFGBlock(const CFGBlock *B) {
  // Initialize TIL basic block and add it to the CFG.
  CurrentBB = lookupBlock(B);
  CurrentBB->reservePredecessors(B->pred_size());
  Scfg->add(CurrentBB);

  CurrentBlockInfo = &BBInfo[B->getBlockID()];

  // CurrentLVarMap is moved to ExitMap on block exit.
  // FIXME: the entry block will hold function parameters.
  // assert(!CurrentLVarMap.valid() && "CurrentLVarMap already initialized.");
}

void SExprBuilder::handlePredecessor(const CFGBlock *Pred) {
  // Compute CurrentLVarMap on entry from ExitMaps of predecessors

  CurrentBB->addPredecessor(BlockMap[Pred->getBlockID()]);
  BlockInfo *PredInfo = &BBInfo[Pred->getBlockID()];
  assert(PredInfo->UnprocessedSuccessors > 0);

  if (--PredInfo->UnprocessedSuccessors == 0)
    mergeEntryMap(std::move(PredInfo->ExitMap));
  else
    mergeEntryMap(PredInfo->ExitMap.clone());

  ++CurrentBlockInfo->ProcessedPredecessors;
}

void SExprBuilder::handlePredecessorBackEdge(const CFGBlock *Pred) {
  mergeEntryMapBackEdge();
}

void SExprBuilder::enterCFGBlockBody(const CFGBlock *B) {
  // The merge*() methods have created arguments.
  // Push those arguments onto the basic block.
  CurrentBB->arguments().reserve(
    static_cast<unsigned>(CurrentArguments.size()), Arena);
  for (auto *A : CurrentArguments)
    CurrentBB->addArgument(A);
}

void SExprBuilder::handleStatement(const Stmt *S) {
  til::SExpr *E = translate(S, nullptr);
  addStatement(E, S);
}

void SExprBuilder::handleDestructorCall(const VarDecl *VD,
                                        const CXXDestructorDecl *DD) {
  til::SExpr *Sf = new (Arena) til::LiteralPtr(VD);
  til::SExpr *Dr = new (Arena) til::LiteralPtr(DD);
  til::SExpr *Ap = new (Arena) til::Apply(Dr, Sf);
  til::SExpr *E = new (Arena) til::Call(Ap);
  addStatement(E, nullptr);
}

void SExprBuilder::exitCFGBlockBody(const CFGBlock *B) {
  CurrentBB->instructions().reserve(
    static_cast<unsigned>(CurrentInstructions.size()), Arena);
  for (auto *V : CurrentInstructions)
    CurrentBB->addInstruction(V);

  // Create an appropriate terminator
  unsigned N = B->succ_size();
  auto It = B->succ_begin();
  if (N == 1) {
    til::BasicBlock *BB = *It ? lookupBlock(*It) : nullptr;
    // TODO: set index
    unsigned Idx = BB ? BB->findPredecessorIndex(CurrentBB) : 0;
    auto *Tm = new (Arena) til::Goto(BB, Idx);
    CurrentBB->setTerminator(Tm);
  }
  else if (N == 2) {
    til::SExpr *C = translate(B->getTerminatorCondition(true), nullptr);
    til::BasicBlock *BB1 = *It ? lookupBlock(*It) : nullptr;
    ++It;
    til::BasicBlock *BB2 = *It ? lookupBlock(*It) : nullptr;
    // FIXME: make sure these aren't critical edges.
    auto *Tm = new (Arena) til::Branch(C, BB1, BB2);
    CurrentBB->setTerminator(Tm);
  }
}

void SExprBuilder::handleSuccessor(const CFGBlock *Succ) {
  ++CurrentBlockInfo->UnprocessedSuccessors;
}

void SExprBuilder::handleSuccessorBackEdge(const CFGBlock *Succ) {
  mergePhiNodesBackEdge(Succ);
  ++BBInfo[Succ->getBlockID()].ProcessedPredecessors;
}

void SExprBuilder::exitCFGBlock(const CFGBlock *B) {
  CurrentArguments.clear();
  CurrentInstructions.clear();
  CurrentBlockInfo->ExitMap = std::move(CurrentLVarMap);
  CurrentBB = nullptr;
  CurrentBlockInfo = nullptr;
}

void SExprBuilder::exitCFG(const CFGBlock *Last) {
  for (auto *Ph : IncompleteArgs) {
    if (Ph->status() == til::Phi::PH_Incomplete)
      simplifyIncompleteArg(Ph);
  }

  CurrentArguments.clear();
  CurrentInstructions.clear();
  IncompleteArgs.clear();
}

#ifndef NDEBUG
namespace {

class TILPrinter :
    public til::PrettyPrinter<TILPrinter, llvm::raw_ostream> {};

} // namespace

namespace clang {
namespace threadSafety {

void printSCFG(CFGWalker &Walker) {
  llvm::BumpPtrAllocator Bpa;
  til::MemRegionRef Arena(&Bpa);
  SExprBuilder SxBuilder(Arena);
  til::SCFG *Scfg = SxBuilder.buildCFG(Walker);
  TILPrinter::print(Scfg, llvm::errs());
}

} // namespace threadSafety
} // namespace clang
#endif // NDEBUG
