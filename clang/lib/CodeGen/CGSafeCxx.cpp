//===--- CGSafeCxx.cpp - Safe C++ expressions -----------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file generates code for the expressions that Safe C++ adds: matches,
// choices, slices and dyn types, and for the runtime checks of safe functions.
//
//===----------------------------------------------------------------------===//

#include "CGSafeCxx.h"
#include "CGCXXABI.h"
#include "CGCleanup.h"
#include "CodeGenFunction.h"
#include "CodeGenModule.h"
#include "ConstantEmitter.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Intrinsics.h"
#include <optional>

using namespace clang;
using namespace CodeGen;

llvm::Value *CodeGen::getSafeCxxSliceLength(CodeGenFunction &CGF, LValue LV,
                                            const Expr *E) {
  if (llvm::Value *Length = LV.getSafeCxxSliceLength())
    return Length;
  CGF.CGM.ErrorUnsupported(E, "slice expression");
  return llvm::PoisonValue::get(CGF.SizeTy);
}

void CodeGenFunction::EmitSafeCxxMatch(
    const SafeCxxMatchExpr *M,
    llvm::function_ref<void(const Expr *Body)> EmitArm,
    llvm::function_ref<void()> EmitNoMatch) {
  // The operand variable is a reference to the operand: its address is kept
  // in a temporary, without the lifetime markers and cleanups of a declared
  // variable, since a match may be evaluated conditionally. A temporary
  // operand is a full-expression temporary.
  const VarDecl *Var = M->getOperandVar();
  llvm::Value *Operand;
  const auto *MTE =
      dyn_cast<MaterializeTemporaryExpr>(Var->getInit()->IgnoreParens());
  collectSafeCxxEndedVarsOnce();
  if (MTE && !MTE->getExtendingDecl() &&
      (SafeCxxEndedVars->count(Var) || hasSafeCxxEndedFields(Var)) &&
      MTE->getType().isDestructedType() == QualType::DK_cxx_destructor) {
    // An arm relocates or drops a binding out of the temporary operand: it
    // is destroyed at the end of the full-expression only as far as its drop
    // flags say it still owns its value.
    QualType Ty = MTE->getType();
    RawAddress Tmp = CreateMemTemp(Ty, "match.tmp");
    // The bind would push a second, unflagged destructor cleanup.
    const Expr *Init = MTE->getSubExpr();
    if (const auto *Bind = dyn_cast<CXXBindTemporaryExpr>(Init))
      Init = Bind->getSubExpr();
    EmitAnyExprToMem(Init, Tmp, Ty.getQualifiers(),
                     /*IsInitializer=*/true);
    if (hasSafeCxxEndedFields(Var)) {
      pushSafeCxxPartialDestroy(Var, Tmp);
    } else {
      pushDestroy(NormalAndEHCleanup, Tmp, Ty, destroyCXXObject,
                  /*useEHCleanupForArray=*/true);
      pushSafeCxxDropFlag(Var);
    }
    Operand = Tmp.getPointer();
  } else {
    // A reference to a slice holds its length too.
    const Expr *Init = Var->getInit();
    Operand = Init->getType()->isSafeCxxUnsizedType()
                  ? EmitSafeCxxSliceAddress(Init)
                  : EmitLValue(Init).getPointer(*this);
  }
  RawAddress Slot = CreateMemTemp(Var->getType(), "match.operand");
  Builder.CreateStore(Operand, Slot);
  setAddrOfLocalVar(Var, Slot);

  // Guards and arm expressions are evaluated conditionally, so their
  // temporaries are destroyed conditionally. The flags that record whether
  // they were created are initialized in the block the arms start from.
  llvm::BasicBlock *ArmsBlock = createBasicBlock("match.arms");
  llvm::BasicBlock *ContBlock = createBasicBlock("match.end");
  Builder.CreateBr(ArmsBlock);
  ConditionalEvaluation Eval(*this);
  Eval.begin(*this);
  EmitBlock(ArmsBlock);

  bool CanFail = true;
  for (unsigned I = 0, N = M->getNumArms(); I != N && CanFail; ++I) {
    SafeCxxMatchExpr::Arm Arm = M->getArm(I);
    CanFail = Arm.Cond || Arm.Guard;
    llvm::BasicBlock *NextBlock =
        CanFail ? createBasicBlock("match.next") : nullptr;
    if (Arm.Cond) {
      llvm::BasicBlock *MatchedBlock = createBasicBlock("match.arm");
      EmitBranchOnBoolExpr(Arm.Cond, MatchedBlock, NextBlock, 0);
      EmitBlock(MatchedBlock);
    }
    {
      // The arm's holding variables ('^x', 'cpy x', 'rel x') live until the
      // arm is left, whether its guard fails or its expression is done.
      JumpDest NextDest =
          NextBlock ? getJumpDestInCurrentScope(NextBlock) : JumpDest();
      RunCleanupsScope ArmScope(*this);
      SmallVector<BindingDecl *, 4> Bindings;
      Arm.Pattern->collectBindings(Bindings);
      for (const BindingDecl *BD : Bindings) {
        if (const VarDecl *HV = SafeCxxPattern::getHoldingVar(BD))
          EmitAutoVarDecl(*HV);
        else
          pushSafeCxxBindingPartialDestroy(BD);
      }
      llvm::BasicBlock *FailBlock = NextBlock;
      if (Arm.Guard) {
        llvm::BasicBlock *BodyBlock = createBasicBlock("match.body");
        if (ArmScope.requiresCleanups())
          FailBlock = createBasicBlock("match.guard.fail");
        EmitBranchOnBoolExpr(Arm.Guard, BodyBlock, FailBlock, 0);
        if (FailBlock != NextBlock) {
          // The guard failed: leave the arm's scope, then try the next arm.
          EmitBlock(FailBlock);
          EmitBranchThroughCleanup(NextDest);
        }
        EmitBlock(BodyBlock);
      }
      const Expr *Body = Arm.Body ? Arm.Body->IgnoreParens() : nullptr;
      const auto *NoReturnCall = dyn_cast_or_null<CallExpr>(Body);
      if (NoReturnCall) {
        const auto *FD =
            dyn_cast_or_null<FunctionDecl>(NoReturnCall->getCalleeDecl());
        if (!NoReturnCall->getType()->isVoidType() || !FD || !FD->isNoReturn())
          NoReturnCall = nullptr;
      }
      if (const auto *Throw = dyn_cast_or_null<CXXThrowExpr>(Body)) {
        EmitCXXThrowExpr(Throw, /*KeepInsertionPoint=*/false);
      } else if (const Stmt *Jump = SafeCxxMatchExpr::getArmJump(Body)) {
        // An arm that returns, breaks or continues has no value. The jump
        // leaves through the cleanups of the arm and of everything around
        // the match.
        EmitStmt(Jump);
        if (HaveInsertPoint())
          Builder.ClearInsertionPoint();
      } else if (const CompoundStmt *Block =
                     SafeCxxMatchExpr::getDivergingArmBlock(Body)) {
        // A block arm whose last statement doesn't complete has no value
        // (Sema left it out of the result type); its statements run as a
        // block of their own.
        EmitStmt(Block);
        if (HaveInsertPoint()) {
          Builder.CreateUnreachable();
          Builder.ClearInsertionPoint();
        }
      } else if (NoReturnCall) {
        // An arm that calls a [[noreturn]] function has no value (Sema
        // left it out of the result type).
        EmitIgnoredExpr(NoReturnCall);
        if (HaveInsertPoint()) {
          Builder.CreateUnreachable();
          Builder.ClearInsertionPoint();
        }
      } else {
        EmitArm(Arm.Body);
      }
    }
    if (HaveInsertPoint())
      EmitBranch(ContBlock);
    if (NextBlock)
      EmitBlock(NextBlock);
  }

  if (CanFail) {
    if (EmitNoMatch) {
      EmitNoMatch();
    } else {
      // The arms are exhaustive, but only as long as no guard changes the
      // operand, which one could with an unsafe-block.
      if (isInSafeCxxSafeFunction() && !getLangOpts().SafeCxxNoPanic &&
          llvm::any_of(llvm::seq(M->getNumArms()),
                       [&](unsigned I) { return M->getArm(I).Guard; }))
        EmitSafeCxxRuntimeCheck(Builder.getFalse(), M->getExprLoc(),
                                "no arm matches the operand");
      Builder.CreateUnreachable();
    }
    if (HaveInsertPoint())
      EmitBranch(ContBlock);
  }
  Eval.end(*this);
  EmitBlock(ContBlock);
}

bool CodeGenFunction::safeCxxMatchArmsHaveCleanups(const SafeCxxMatchExpr *M) {
  collectSafeCxxEndedVarsOnce();
  for (unsigned I = 0, N = M->getNumArms(); I != N; ++I) {
    SmallVector<BindingDecl *, 4> Bindings;
    M->getArm(I).Pattern->collectBindings(Bindings);
    if (llvm::any_of(Bindings, [&](const BindingDecl *BD) {
          return SafeCxxPattern::getHoldingVar(BD) ||
                 SafeCxxEndedBindingFields.count(BD);
        }))
      return true;
  }
  return false;
}

LValue CodeGenFunction::EmitSafeCxxMatchLValue(const SafeCxxMatchExpr *M) {
  if (!M->isGLValue())
    return EmitAggExprToLValue(M);
  QualType T = M->getType();
  // The address of a slice or a 'dyn' object has its length or table with it.
  bool IsFat = T->isSafeCxxUnsizedType();
  llvm::Type *AddressTy = IsFat ? ConvertType(getContext().getPointerType(T))
                                : static_cast<llvm::Type *>(Builder.getPtrTy());
  auto EmitAddress = [&](const Expr *Body) {
    return IsFat ? EmitSafeCxxSliceAddress(Body)
                 : EmitLValue(Body).getPointer(*this);
  };
  auto MakeResult = [&](llvm::Value *V) {
    return IsFat ? MakeSafeCxxSliceLValue(V, T)
                 : MakeNaturalAlignAddrLValue(V, T);
  };
  if (safeCxxMatchArmsHaveCleanups(M)) {
    RawAddress Slot =
        CreateDefaultAlignTempAlloca(AddressTy, "match.lvalue.slot");
    EmitSafeCxxMatch(M, [&](const Expr *Body) {
      llvm::Value *V = EmitAddress(Body);
      if (HaveInsertPoint())
        Builder.CreateStore(V, Slot);
    });
    return MakeResult(Builder.CreateLoad(Slot, "match.lvalue"));
  }
  SmallVector<std::pair<llvm::Value *, llvm::BasicBlock *>, 4> Incoming;
  EmitSafeCxxMatch(M, [&](const Expr *Body) {
    llvm::Value *V = EmitAddress(Body);
    if (HaveInsertPoint())
      Incoming.push_back({V, Builder.GetInsertBlock()});
  });
  if (Incoming.empty())
    return MakeResult(llvm::PoisonValue::get(AddressTy));
  llvm::PHINode *Phi = Builder.CreatePHI(Incoming.front().first->getType(),
                                         Incoming.size(), "match.lvalue");
  for (auto &[V, BB] : Incoming)
    Phi->addIncoming(V, BB);
  return MakeResult(Phi);
}

llvm::Value *CodeGenFunction::EmitSafeCxxFatPointer(llvm::Value *Ptr,
                                                    llvm::Value *Length,
                                                    QualType FatTy) {
  llvm::Value *Fat = llvm::PoisonValue::get(ConvertType(FatTy));
  Fat = Builder.CreateInsertValue(Fat, Ptr, 0);
  return Builder.CreateInsertValue(Fat, Length, 1);
}

LValue CodeGenFunction::MakeSafeCxxSliceLValue(llvm::Value *Fat,
                                               QualType SliceTy) {
  if (SliceTy->isSafeCxxDynType()) {
    // Nothing is known of the object but its address and method table.
    Address Object(Builder.CreateExtractValue(Fat, 0, "dyn.ptr"), Int8Ty,
                   CharUnits::One());
    return MakeAddrLValue(Object, SliceTy, AlignmentSource::Type)
        .setSafeCxxSliceLength(Builder.CreateExtractValue(Fat, 1, "dyn.table"));
  }
  QualType ElemTy = getContext().getSafeCxxSliceElementType(SliceTy);
  llvm::Value *Ptr = Builder.CreateExtractValue(Fat, 0, "slice.ptr");
  llvm::Value *Length = Builder.CreateExtractValue(Fat, 1, "slice.len");
  // The element type may be incomplete when only the length or the data
  // pointer is used; an element access requires it complete.
  CharUnits Align = ElemTy->isIncompleteType()
                        ? CharUnits::One()
                        : getContext().getTypeAlignInChars(ElemTy);
  Address Addr(Ptr, ConvertTypeForMem(SliceTy), Align);
  return MakeAddrLValue(Addr, SliceTy, AlignmentSource::Type)
      .setSafeCxxSliceLength(Length);
}

llvm::Value *CodeGenFunction::EmitSafeCxxSliceAddress(const Expr *E) {
  LValue LV = EmitLValue(E);
  return EmitSafeCxxFatPointer(LV.getPointer(*this),
                               getSafeCxxSliceLength(*this, LV, E),
                               getContext().getPointerType(E->getType()));
}

llvm::Value *CodeGenFunction::EmitSafeCxxDynTable(QualType T, QualType DynTy) {
  ASTContext &Ctx = getContext();
  SmallVector<CXXMethodDecl *, 8> Methods;
  CXXRecordDecl *Impl =
      getSafeCxxDynTableMethods(Ctx, T, DynTy->getAsCXXRecordDecl(), Methods);
  if (!Impl) {
    CGM.Error(SourceLocation(), "cannot find the impl for a 'dyn' conversion");
    return llvm::PoisonValue::get(SizeTy);
  }

  // One table for each impl, whatever the markers of the dyn type are.
  SmallString<128> Name("__safecxx_dyn_table.");
  llvm::raw_svector_ostream OS(Name);
  CGM.getCXXABI().getMangleContext().mangleCanonicalTypeName(
      Ctx.getCanonicalTagType(Impl), OS);
  llvm::GlobalVariable *Table =
      CGM.getModule().getGlobalVariable(Name, /*AllowInternal=*/true);
  if (!Table) {
    // The size and alignment of the object, the function that destroys it, or
    // null, and the methods in the order of the interface.
    TypeInfoChars Info = Ctx.getTypeInfoInChars(T);
    llvm::Constant *Destroy = llvm::ConstantPointerNull::get(Int8PtrTy);
    if (const auto *RD = T->getAsCXXRecordDecl();
        RD && !RD->hasTrivialDestructor())
      if (CXXDestructorDecl *Dtor = RD->getDestructor();
          Dtor && !Dtor->isDeleted())
        Destroy = CGM.getAddrOfCXXStructor(GlobalDecl(Dtor, Dtor_Complete));
    SmallVector<llvm::Constant *, 8> Entries = {
        llvm::ConstantInt::get(SizeTy, Info.Width.getQuantity()),
        llvm::ConstantInt::get(SizeTy, Info.Align.getQuantity()), Destroy};
    for (CXXMethodDecl *M : Methods)
      Entries.push_back(CGM.GetAddrOfFunction(M));
    llvm::Constant *Init = llvm::ConstantStruct::getAnon(Entries);

    // An impl for a type that no other translation unit can name is local.
    bool Shared = isExternallyVisible(Impl->getLinkageInternal());
    Table = new llvm::GlobalVariable(
        CGM.getModule(), Init->getType(), /*isConstant=*/true,
        Shared ? llvm::GlobalValue::LinkOnceODRLinkage
               : llvm::GlobalValue::InternalLinkage,
        Init, Name);
    // The address of a table means nothing: two types can share one, and one
    // type can have two.
    Table->setUnnamedAddr(llvm::GlobalValue::UnnamedAddr::Global);
    Table->setAlignment(CGM.getPointerAlign().getAsAlign());
    if (Shared) {
      Table->setVisibility(llvm::GlobalValue::HiddenVisibility);
      if (CGM.supportsCOMDAT())
        Table->setComdat(CGM.getModule().getOrInsertComdat(Name));
    }
  }
  return Builder.CreatePtrToInt(Table, SizeTy);
}

llvm::Value *CodeGenFunction::EmitSafeCxxDynTableEntry(llvm::Value *Fat,
                                                       unsigned Index) {
  llvm::Value *Table = Builder.CreateIntToPtr(
      Builder.CreateExtractValue(Fat, 1, "dyn.table"), Int8PtrTy);
  bool IsNumber = Index == SafeCxxDynTableSize || Index == SafeCxxDynTableAlign;
  Address Slot(Builder.CreateConstInBoundsGEP1_64(
                   Int8Ty, Table, Index * CGM.getPointerSize().getQuantity()),
               IsNumber ? static_cast<llvm::Type *>(SizeTy) : Int8PtrTy,
               CGM.getPointerAlign());
  llvm::LoadInst *Entry = Builder.CreateLoad(Slot, "dyn.entry");
  Entry->setMetadata(llvm::LLVMContext::MD_invariant_load,
                     llvm::MDNode::get(getLLVMContext(), {}));
  return Entry;
}

/// Whether a complete object destructor returns 'this'
/// (CGCXXABI::HasThisReturn, which asks for the destructor). The type of an
/// indirect call must say so: WebAssembly checks it when running.
static bool destructorReturnsThis(const TargetInfo &Target) {
  switch (Target.getCXXABI().getKind()) {
  case TargetCXXABI::GenericARM:
  case TargetCXXABI::iOS:
  case TargetCXXABI::AppleARM64:
  case TargetCXXABI::WatchOS:
  case TargetCXXABI::Fuchsia:
  case TargetCXXABI::WebAssembly:
    return true;
  default:
    return false;
  }
}

void CodeGenFunction::EmitSafeCxxDynDestroy(llvm::Value *Fat) {
  llvm::Value *Destroy = EmitSafeCxxDynTableEntry(Fat, SafeCxxDynTableDestroy);
  llvm::BasicBlock *CallBB = createBasicBlock("dyn.destroy");
  llvm::BasicBlock *DoneBB = createBasicBlock("dyn.destroyed");
  Builder.CreateCondBr(Builder.CreateIsNotNull(Destroy), CallBB, DoneBB);
  EmitBlock(CallBB);
  llvm::Type *ResultTy = destructorReturnsThis(getTarget())
                             ? static_cast<llvm::Type *>(Int8PtrTy)
                             : VoidTy;
  llvm::FunctionType *FnTy =
      llvm::FunctionType::get(ResultTy, Int8PtrTy, /*isVarArg=*/false);
  llvm::CallBase *Call =
      EmitRuntimeCallOrInvoke(llvm::FunctionCallee(FnTy, Destroy),
                              Builder.CreateExtractValue(Fat, 0, "dyn.ptr"));
  // The convention of member functions, which 32-bit Windows has.
  Call->setCallingConv(CGM.getTypes().ClangCallConvToLLVMCallConv(
      getContext().getDefaultCallingConvention(/*IsVariadic=*/false,
                                               /*IsCXXMethod=*/true)));
  EmitBlock(DoneBB);
}

void CodeGenFunction::EmitSafeCxxDynMethodBody(const FunctionDecl *FD,
                                               unsigned Index,
                                               SourceLocation Loc) {
  ASTContext &Ctx = getContext();
  llvm::Value *Self =
      Builder.CreateLoad(GetAddrOfLocalVar(FD->getParamDecl(0)), "self");
  llvm::Value *Object = Builder.CreateExtractValue(Self, 0, "dyn.ptr");
  llvm::Value *Callee =
      EmitSafeCxxDynTableEntry(Self, SafeCxxDynTableMethods + Index);

  // The method takes the address of the object alone.
  const auto *FPT = FD->getType()->castAs<FunctionProtoType>();
  SmallVector<QualType, 8> ParamTypes(FPT->param_types());
  ParamTypes[0] = Ctx.VoidPtrTy;
  CallArgList Args;
  Args.add(RValue::get(Object), Ctx.VoidPtrTy);
  for (const ParmVarDecl *P : FD->parameters().drop_front())
    EmitDelegateCallArg(Args, P, Loc);
  FunctionProtoType::ExtProtoInfo EPI;
  EPI.ExtInfo = FPT->getExtInfo();
  EPI.ExceptionSpec.Type = FPT->isNothrow() ? EST_BasicNoexcept : EST_None;
  QualType ResultTy = FPT->getReturnType();
  QualType CalleeTy = Ctx.getFunctionType(ResultTy, ParamTypes, EPI);
  const CGFunctionInfo &Info = CGM.getTypes().arrangeFreeFunctionCall(
      Args, CalleeTy->castAs<FunctionType>(), /*ChainCall=*/false,
      /*ABIInfoFD=*/nullptr);

  ReturnValueSlot Slot2;
  if (!ResultTy->isVoidType() &&
      (Info.getReturnInfo().getKind() == ABIArgInfo::Indirect ||
       hasAggregateEvaluationKind(ResultTy)))
    Slot2 = ReturnValueSlot(ReturnValue, ResultTy.isVolatileQualified(),
                            /*IsUnused=*/false,
                            /*IsExternallyDestructed=*/true);
  RValue Result = EmitCall(
      Info,
      CGCallee(CGCalleeInfo(CalleeTy->castAs<FunctionProtoType>()), Callee),
      Slot2, Args, /*CallOrInvoke=*/nullptr, /*IsMustTail=*/false, Loc);
  if (FPT->getNoReturnAttr() || FD->isNoReturn()) {
    EmitUnreachable(Loc);
    Builder.ClearInsertionPoint();
    return;
  }
  if (!ResultTy->isVoidType() && Slot2.isNull())
    EmitReturnOfRValue(Result, ResultTy);
  else
    EmitBranchThroughCleanup(ReturnBlock);
  Builder.ClearInsertionPoint();
}

llvm::Value *CodeGenFunction::EmitSafeCxxLength(const Expr *E) {
  if (E->getType()->isSafeCxxSliceType())
    return getSafeCxxSliceLength(*this, EmitLValue(E), E);
  QualType ElemTy;
  uint64_t Length = 0;
  bool IsArray =
      getContext().getSafeCxxArrayElements(E->getType(), ElemTy, Length);
  assert(IsArray && "'~length' of a non-array");
  (void)IsArray;
  if (E->HasSideEffects(getContext()))
    EmitIgnoredExpr(E);
  return llvm::ConstantInt::get(SizeTy, Length);
}

llvm::Value *CodeGenFunction::EmitSafeCxxDataPointer(const Expr *E) {
  // The first element of an array, or of a Safe C++ array's one field, is at
  // its address.
  return EmitLValue(E).getPointer(*this);
}

LValue CodeGenFunction::EmitSafeCxxSliceSubscript(const ArraySubscriptExpr *E) {
  assert(E->getLHS() == E->getBase() &&
         "slice subscript with swapped operands");
  LValue Base = EmitLValue(E->getBase());
  llvm::Value *Length = getSafeCxxSliceLength(*this, Base, E->getBase());
  QualType IdxTy = E->getIdx()->getType();
  llvm::Value *Idx = Builder.CreateIntCast(
      EmitScalarExpr(E->getIdx()), SizeTy,
      IdxTy->isSignedIntegerOrEnumerationType(), "idxprom");

  // A negative index converts to a size_t no less than the length.
  if (E->hasSafeCxxRuntimeChecks() && !getLangOpts().SafeCxxNoPanic)
    EmitSafeCxxRuntimeCheck(
        Builder.CreateICmpULT(Idx, Length, "slice.inbounds"),
        E->getIdx()->getExprLoc(),
        "subscript is out-of-range of type " +
            E->getBase()->getType().getAsString(
                getContext().getPrintingPolicy()));

  QualType ElemTy = E->getType();
  llvm::Type *ElemLLVMTy = ConvertTypeForMem(ElemTy);
  Address Elem = Builder.CreateInBoundsGEP(
      Base.getAddress().withElementType(ElemLLVMTy), {Idx}, ElemLLVMTy,
      getContext().getTypeAlignInChars(ElemTy), "slice.elem");
  return MakeAddrLValue(Elem, ElemTy, Base.getBaseInfo(),
                        CGM.getTBAAAccessInfo(ElemTy));
}

LValue CodeGenFunction::EmitSafeCxxSlicePatternPlace(const CallExpr *E) {
  const Expr *Object = E->getArg(0);
  bool IsSlice = Object->getType()->isSafeCxxSliceType();
  LValue Base = EmitLValue(Object);
  QualType ElemTy;
  uint64_t Size = 0;
  llvm::Value *Length;
  if (IsSlice) {
    ElemTy = getContext().getSafeCxxSliceElementType(Object->getType());
    Length = getSafeCxxSliceLength(*this, Base, Object);
  } else {
    getContext().getSafeCxxArrayElements(Object->getType(), ElemTy, Size);
    Length = llvm::ConstantInt::get(SizeTy, Size);
  }
  auto Operand = [&](unsigned I) {
    return llvm::ConstantInt::get(
        SizeTy, cast<IntegerLiteral>(E->getArg(I))->getValue().getZExtValue());
  };

  bool IsElement = E->getBuiltinCallee() == Builtin::BI__slice_pattern_element;
  // The test of the pattern has established that these are in bounds.
  llvm::Value *Index = Operand(1);
  if (IsElement && !Operand(2)->isZero())
    Index = Builder.CreateNUWSub(Length, Index, "slice.index");
  llvm::Type *ElemLLVMTy = ConvertTypeForMem(ElemTy);
  Address Elem = Builder.CreateInBoundsGEP(
      Base.getAddress().withElementType(ElemLLVMTy), {Index}, ElemLLVMTy,
      getContext().getTypeAlignInChars(ElemTy), "slice.elem");
  if (IsElement)
    return MakeAddrLValue(Elem, ElemTy, Base.getBaseInfo(),
                          CGM.getTBAAAccessInfo(ElemTy));
  Length = Builder.CreateNUWSub(
      Length, Builder.CreateNUWAdd(Operand(1), Operand(2)), "slice.len");
  return MakeAddrLValue(Elem.withElementType(ConvertTypeForMem(E->getType())),
                        E->getType(), AlignmentSource::Type)
      .setSafeCxxSliceLength(Length);
}

/// The module's Safe C++ panic routine,
///   void __safecxx_panic(const char *Message)
/// which writes the message to stderr, flushes it and aborts, as the panics of
/// Circle and std2 do. It is defined linkonce_odr in each module that
/// panics, so no runtime library is needed.
static llvm::FunctionCallee getSafeCxxPanicFn(CodeGenModule &CGM) {
  static constexpr llvm::StringLiteral Name = "__safecxx_panic";
  llvm::Module &M = CGM.getModule();
  if (llvm::Function *F = M.getFunction(Name))
    return F;

  llvm::PointerType *PtrTy = CGM.DefaultPtrTy;
  auto *F = llvm::Function::Create(
      llvm::FunctionType::get(CGM.VoidTy, {PtrTy}, /*isVarArg=*/false),
      llvm::GlobalValue::LinkOnceODRLinkage, Name, M);
  F->setVisibility(llvm::GlobalValue::HiddenVisibility);
  if (CGM.supportsCOMDAT())
    F->setComdat(M.getOrInsertComdat(Name));
  F->setDoesNotReturn();
  F->setDoesNotThrow();
  F->addFnAttr(llvm::Attribute::Cold);
  F->addFnAttr(llvm::Attribute::NoInline);

  llvm::IRBuilder<> B(
      llvm::BasicBlock::Create(CGM.getLLVMContext(), "entry", F));
  const llvm::Triple &T = CGM.getTriple();
  llvm::Value *Stream;
  if (T.isOSWindows()) {
    // The UCRT's 'stderr' is '__acrt_iob_func(2)'.
    llvm::FunctionCallee Iob = M.getOrInsertFunction(
        "__acrt_iob_func",
        llvm::FunctionType::get(PtrTy, {CGM.Int32Ty}, /*isVarArg=*/false));
    Stream = B.CreateCall(Iob, {B.getInt32(2)});
  } else {
    StringRef StreamName = T.isOSDarwin() || T.isOSFreeBSD() ||
                                   T.isOSOpenBSD() || T.isOSDragonFly()
                               ? "__stderrp"
                               : "stderr";
    llvm::GlobalVariable *GV = M.getGlobalVariable(StreamName);
    if (!GV)
      GV = new llvm::GlobalVariable(M, PtrTy, /*isConstant=*/false,
                                    llvm::GlobalValue::ExternalLinkage,
                                    /*Initializer=*/nullptr, StreamName);
    Stream = B.CreateLoad(PtrTy, GV);
  }
  B.CreateCall(M.getOrInsertFunction(
                   "fputs", llvm::FunctionType::get(CGM.Int32Ty, {PtrTy, PtrTy},
                                                    /*isVarArg=*/false)),
               {F->getArg(0), Stream});
  B.CreateCall(M.getOrInsertFunction(
                   "fflush", llvm::FunctionType::get(CGM.Int32Ty, {PtrTy},
                                                     /*isVarArg=*/false)),
               {Stream});
  llvm::CallInst *Abort = B.CreateCall(M.getOrInsertFunction(
      "abort", llvm::FunctionType::get(CGM.VoidTy, /*isVarArg=*/false)));
  Abort->setDoesNotReturn();
  B.CreateUnreachable();
  return F;
}

void CodeGenFunction::EmitSafeCxxRuntimeCheck(llvm::Value *OK,
                                              SourceLocation Loc,
                                              const Twine &Reason) {
  if (const auto *C = dyn_cast<llvm::ConstantInt>(OK); C && C->isOne())
    return;
  llvm::BasicBlock *Cont = createBasicBlock("safecxx.cont");
  llvm::BasicBlock *Panic = createBasicBlock("safecxx.panic");
  Builder.CreateCondBr(
      OK, Cont, Panic,
      llvm::MDBuilder(getLLVMContext()).createLikelyBranchWeights());
  EmitBlock(Panic);

  std::string Message;
  llvm::raw_string_ostream OS(Message);
  PresumedLoc PLoc = getContext().getSourceManager().getPresumedLoc(Loc);
  if (PLoc.isValid())
    OS << PLoc.getFilename() << ':' << PLoc.getLine() << ':'
       << PLoc.getColumn();
  OS << '\n';
  if (CurCodeDecl) {
    OS << PredefinedExpr::ComputeName(PredefinedIdentKind::PrettyFunction,
                                      CurCodeDecl);
    if (const auto *FD = dyn_cast<FunctionDecl>(CurCodeDecl))
      if (const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
          FPT && FPT->isSafe())
        OS << " safe";
  }
  OS << '\n' << Reason << '\n';
  llvm::Constant *Str =
      CGM.GetAddrOfConstantCString(Message, ".safecxx.panic").getPointer();
  llvm::CallInst *Call = Builder.CreateCall(getSafeCxxPanicFn(CGM), {Str});
  Call->setDoesNotReturn();
  Call->setDoesNotThrow();
  Builder.CreateUnreachable();
  EmitBlock(Cont);
}

bool CodeGenFunction::isInSafeCxxSafeFunction() const {
  const auto *FD = dyn_cast_or_null<FunctionDecl>(CurCodeDecl);
  const auto *FPT = FD ? FD->getType()->getAs<FunctionProtoType>() : nullptr;
  return FPT && FPT->isSafe();
}

void CodeGenFunction::EmitSafeCxxDivChecks(llvm::Value *LHS, llvm::Value *RHS,
                                           QualType Ty, bool IsSigned,
                                           SourceLocation Loc) {
  if (getLangOpts().SafeCxxNoPanic)
    return;
  // The check of a vector holds when it does for every element.
  auto Check = [&](llvm::Value *OK, const Twine &Reason) {
    if (OK->getType()->isVectorTy())
      OK = Builder.CreateAndReduce(OK);
    EmitSafeCxxRuntimeCheck(OK, Loc, Reason);
  };
  std::string TyName = Ty.getAsString(getContext().getPrintingPolicy());
  llvm::Type *OpTy = RHS->getType();
  const auto *RHSConst = dyn_cast<llvm::ConstantInt>(RHS);
  if (!RHSConst || RHSConst->isZero())
    Check(Builder.CreateICmpNE(RHS, llvm::Constant::getNullValue(OpTy)),
          "cannot divide integer type " + TyName + " by 0");

  if (!IsSigned || (RHSConst && !RHSConst->isMinusOne()))
    return;
  llvm::APInt Min = llvm::APInt::getSignedMinValue(OpTy->getScalarSizeInBits());
  if (const auto *LHSConst = dyn_cast<llvm::ConstantInt>(LHS);
      LHSConst && LHSConst->getValue() != Min)
    return;
  Check(Builder.CreateOr(
            Builder.CreateICmpNE(LHS, llvm::ConstantInt::get(OpTy, Min)),
            Builder.CreateICmpNE(RHS, llvm::Constant::getAllOnesValue(OpTy))),
        "cannot divide " + TyName + " " +
            llvm::toString(Min, 10, /*Signed=*/true) + " by -1");
}

void CodeGenFunction::EmitSafeCxxBoundsCheck(const ArraySubscriptExpr *E,
                                             llvm::Value *Idx) {
  if (!E->hasSafeCxxRuntimeChecks() || getLangOpts().SafeCxxNoPanic)
    return;
  const auto *Decay = dyn_cast<ImplicitCastExpr>(E->getBase()->IgnoreParens());
  if (!Decay || Decay->getCastKind() != CK_ArrayToPointerDecay)
    return;
  const Expr *Array = Decay->getSubExpr();
  const ConstantArrayType *CAT =
      getContext().getAsConstantArrayType(Array->getType());
  if (!CAT)
    return;
  uint64_t Bound = CAT->getZExtSize();
  bool Signed = E->getIdx()->getType()->isSignedIntegerOrEnumerationType();
  if (const auto *C = dyn_cast<llvm::ConstantInt>(Idx);
      C && !(Signed && C->isNegative()) && C->getValue().ult(Bound))
    return;

  // A Safe C++ array '[T; N]' is subscripted through its one field, the
  // builtin array; the message names the Safe C++ array.
  QualType ArrayTy = Array->getType();
  if (const auto *ME = dyn_cast<MemberExpr>(Array->IgnoreParens()))
    if (const auto *FD = dyn_cast<FieldDecl>(ME->getMemberDecl());
        FD && FD->isImplicit() && isSafeCxxArrayRecord(FD->getParent()))
      ArrayTy = ME->isArrow() ? ME->getBase()->getType()->getPointeeType()
                              : ME->getBase()->getType();

  // A negative index converts to a value no less than the bound.
  unsigned Width = std::max(Idx->getType()->getIntegerBitWidth(),
                            SizeTy->getIntegerBitWidth());
  llvm::IntegerType *WideTy = Builder.getIntNTy(Width);
  llvm::Value *InBounds = Builder.CreateICmpULT(
      Builder.CreateIntCast(Idx, WideTy, Signed),
      llvm::ConstantInt::get(WideTy, Bound), "safecxx.inbounds");
  EmitSafeCxxRuntimeCheck(
      InBounds, E->getIdx()->getExprLoc(),
      "subscript is out-of-range of type " +
          ArrayTy.getAsString(getContext().getPrintingPolicy()));
}

LValue
CodeGen::emitSafeCxxChoicePayloadLValue(CodeGenFunction &CGF, LValue This,
                                        const ChoiceAlternativeDecl *Alt) {
  const FieldDecl *Payload = Alt->getStorageField();
  for (const FieldDecl *Storage : Alt->getParent()->fields())
    if (Storage->getType()->getAsRecordDecl() == Payload->getParent())
      return CGF.EmitLValueForField(CGF.EmitLValueForField(This, Storage),
                                    Payload);
  llvm_unreachable("choice payload outside the choice's storage");
}

/// For a choice whose tag is a niche: the address of the payload's first
/// pointer-sized word, and the alternatives with and without a payload.
static Address getSafeCxxChoiceNiche(CodeGenFunction &CGF, LValue Choice,
                                     const CXXRecordDecl *RD,
                                     const ChoiceAlternativeDecl *&Payload,
                                     const ChoiceAlternativeDecl *&Empty) {
  Payload = Empty = nullptr;
  for (const Decl *D : RD->decls())
    if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D))
      (Alt->getStorageField() ? Payload : Empty) = Alt;
  assert(Payload && Empty && "a niche choice has one payload and one empty");
  LValue LV = emitSafeCxxChoicePayloadLValue(CGF, Choice, Payload);
  return LV.getAddress().withElementType(CGF.IntPtrTy);
}

llvm::Value *
CodeGenFunction::EmitSafeCxxChoiceTagLoad(LValue Choice,
                                          const CXXRecordDecl *RD) {
  // The tag is the choice's first field.
  const FieldDecl *TagField = *RD->field_begin();
  if (!TagField->isSafeCxxChoiceNiche())
    return EmitLoadOfScalar(EmitLValueForField(Choice, TagField),
                            RD->getLocation());

  const ChoiceAlternativeDecl *Payload, *Empty;
  Address Niche = getSafeCxxChoiceNiche(*this, Choice, RD, Payload, Empty);
  llvm::Value *Word = Builder.CreateLoad(Niche, "choice.niche");
  llvm::Type *TagTy = ConvertType(TagField->getType());
  return Builder.CreateSelect(
      Builder.CreateIsNotNull(Word),
      llvm::ConstantInt::get(TagTy, Payload->getIndex()),
      llvm::ConstantInt::get(TagTy, Empty->getIndex()), "choice.tag");
}

void CodeGenFunction::EmitSafeCxxChoiceTagStore(LValue Choice,
                                                const CXXRecordDecl *RD,
                                                llvm::Value *Tag) {
  const FieldDecl *TagField = *RD->field_begin();
  if (!TagField->isSafeCxxChoiceNiche()) {
    EmitStoreThroughLValue(RValue::get(Tag),
                           EmitLValueForField(Choice, TagField),
                           /*isInit=*/true);
    return;
  }

  const ChoiceAlternativeDecl *Payload, *Empty;
  Address Niche = getSafeCxxChoiceNiche(*this, Choice, RD, Payload, Empty);
  llvm::Value *IsPayload = Builder.CreateICmpEQ(
      Tag, llvm::ConstantInt::get(Tag->getType(), Payload->getIndex()));
  Builder.CreateStore(Builder.CreateZExt(IsPayload, IntPtrTy), Niche);
}

void CodeGen::emitSafeCxxChoiceSwitch(
    CodeGenFunction &CGF, LValue This, const CXXRecordDecl *Choice,
    llvm::function_ref<bool(const ChoiceAlternativeDecl *)> Wanted,
    llvm::function_ref<void(const ChoiceAlternativeDecl *)> Body) {
  SmallVector<const ChoiceAlternativeDecl *, 8> Alts;
  for (const Decl *D : Choice->decls())
    if (const auto *Alt = dyn_cast<ChoiceAlternativeDecl>(D);
        Alt && Alt->getStorageField() && Wanted(Alt))
      Alts.push_back(Alt);
  if (Alts.empty())
    return;

  llvm::Value *Tag = CGF.EmitSafeCxxChoiceTagLoad(This, Choice);
  auto *TagTy = cast<llvm::IntegerType>(Tag->getType());
  llvm::BasicBlock *Cont = CGF.createBasicBlock("choice.cont");
  llvm::SwitchInst *Switch = CGF.Builder.CreateSwitch(Tag, Cont, Alts.size());
  for (const ChoiceAlternativeDecl *Alt : Alts) {
    llvm::BasicBlock *Case = CGF.createBasicBlock("choice.alt");
    Switch->addCase(llvm::ConstantInt::get(TagTy, Alt->getIndex()), Case);
    CGF.EmitBlock(Case);
    Body(Alt);
    if (CGF.HaveInsertPoint())
      CGF.Builder.CreateBr(Cont);
  }
  CGF.EmitBlock(Cont);
}

void CodeGen::emitSafeCxxChoicePayloadDestroy(CodeGenFunction &CGF, LValue This,
                                              const CXXRecordDecl *Choice,
                                              bool UseEHCleanupForArray) {
  emitSafeCxxChoiceSwitch(
      CGF, This, Choice,
      [](const ChoiceAlternativeDecl *Alt) {
        return Alt->getStorageField()->getType().isDestructedType();
      },
      [&](const ChoiceAlternativeDecl *Alt) {
        QualType T = Alt->getStorageField()->getType();
        LValue LV = emitSafeCxxChoicePayloadLValue(CGF, This, Alt);
        CGF.emitDestroy(LV.getAddress(), T,
                        CGF.getDestroyer(T.isDestructedType()),
                        UseEHCleanupForArray);
      });
}

bool CodeGen::isSafeCxxStd2InitializerList(const RecordDecl *RD) {
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  if (!Spec || !Spec->getIdentifier() ||
      !Spec->getIdentifier()->isStr("initializer_list"))
    return false;
  const auto *NS =
      dyn_cast<NamespaceDecl>(Spec->getDeclContext()->getRedeclContext());
  return NS && NS->getIdentifier() && NS->getIdentifier()->isStr("std2") &&
         NS->getParent()->getRedeclContext()->isTranslationUnit();
}

void CodeGen::emitSafeCxxStd2InitializerList(CodeGenFunction &CGF,
                                             CXXStdInitializerListExpr *E,
                                             LValue DestLV) {
  ASTContext &Ctx = CGF.getContext();
  const Expr *Init = E->getSubExpr();
  if (const auto *MTE = dyn_cast<MaterializeTemporaryExpr>(Init))
    Init = MTE->getSubExpr();
  QualType ArrayTy = Init->getType();
  const ConstantArrayType *CAT = Ctx.getAsConstantArrayType(ArrayTy);
  assert(CAT && "std2::initializer_list constructed from non-array");

  // The list destroys the elements, so the array is externally destructed.
  RawAddress Array = CGF.CreateMemTemp(ArrayTy, "std2.initlist");
  CGF.EmitAggExpr(
      Init, AggValueSlot::forAddr(
                Array, ArrayTy.getQualifiers(), AggValueSlot::IsDestructed,
                AggValueSlot::DoesNotNeedGCBarriers, AggValueSlot::IsNotAliased,
                AggValueSlot::DoesNotOverlap));
  llvm::Value *Start = CGF.Builder.CreateConstInBoundsGEP2_64(
      Array.getElementType(), Array.getPointer(), 0, 0, "std2.initlist.begin");
  llvm::Value *End = CGF.Builder.CreateConstInBoundsGEP2_64(
      Array.getElementType(), Array.getPointer(), 0,
      CAT->getSize().getZExtValue(), "std2.initlist.end");

  auto *Record = E->getType()->castAsRecordDecl();
  unsigned Index = 0;
  for (const FieldDecl *Field : Record->fields()) {
    if (Field->isSafeCxxPhantomData())
      continue;
    LValue FieldLV = CGF.EmitLValueForFieldInitialization(DestLV, Field);
    CGF.EmitStoreThroughLValue(RValue::get(Index == 1 ? End : Start), FieldLV);
    ++Index;
  }
}

//===----------------------------------------------------------------------===//
// Bitwise reads and writes, assignment of choices, and iterator loops
//===----------------------------------------------------------------------===//

RValue CodeGenFunction::EmitSafeCxxRelRead(const CallExpr *E,
                                           ReturnValueSlot ReturnValue) {
  QualType T = E->getType();
  Address Src = EmitPointerWithAlignment(E->getArg(0));
  LValue SrcLV = MakeAddrLValue(Src, T);
  switch (getEvaluationKind(T)) {
  case TEK_Scalar:
    return RValue::get(EmitLoadOfScalar(SrcLV, E->getExprLoc()));
  case TEK_Complex:
    return RValue::getComplex(EmitLoadOfComplex(SrcLV, E->getExprLoc()));
  case TEK_Aggregate: {
    Address Dest = ReturnValue.isNull() ? Address(CreateMemTemp(T, "rel.read"))
                                        : ReturnValue.getAddress();
    Builder.CreateMemCpy(Dest, Src,
                         getContext().getTypeSizeInChars(T).getQuantity());
    return RValue::getAggregate(Dest);
  }
  }
  llvm_unreachable("bad evaluation kind");
}

void CodeGenFunction::EmitSafeCxxRelWrite(const CallExpr *E) {
  // The pointer may point to a base class subobject whose tail padding holds
  // members of the derived class, so a value of a class that has any is
  // built in a temporary and copied without it.
  Address Dest = EmitPointerWithAlignment(E->getArg(0));
  QualType T = E->getArg(1)->getType();
  if (T->isRecordType() && getContext().getTypeInfoDataSizeInChars(T).Width !=
                               getContext().getTypeSizeInChars(T)) {
    Address Tmp = CreateMemTemp(T, "rel.write");
    EmitAnyExprToMem(E->getArg(1), Tmp, Qualifiers(), /*IsInitializer=*/true);
    Builder.CreateMemCpy(
        Dest, Tmp,
        getContext().getTypeInfoDataSizeInChars(T).Width.getQuantity());
    return;
  }
  EmitAnyExprToMem(E->getArg(1), Dest, Qualifiers(), /*IsInitializer=*/true);
}

void CodeGenFunction::EmitSafeCxxChoiceAssignment(
    const CXXMethodDecl *AssignOp) {
  const CXXRecordDecl *Choice = AssignOp->getParent();
  // A move assignment moves if the choice can be moved, else copies.
  auto FindCtor = [&](bool Move) -> const CXXConstructorDecl * {
    for (const CXXConstructorDecl *C : Choice->ctors())
      if ((Move ? C->isMoveConstructor() : C->isCopyConstructor()) &&
          !C->isDeleted())
        return C;
    return nullptr;
  };
  const CXXConstructorDecl *Ctor = nullptr;
  if (AssignOp->isMoveAssignmentOperator())
    Ctor = FindCtor(/*Move=*/true);
  if (!Ctor)
    Ctor = FindCtor(/*Move=*/false);
  assert(Ctor && "Sema marks the constructor a choice assignment uses");
  const CXXDestructorDecl *Dtor = Choice->getDestructor();
  QualType ChoiceTy = getContext().getCanonicalTagType(Choice);

  Address This = LoadCXXThisAddress();
  llvm::Value *Src =
      Builder.CreateLoad(GetAddrOfLocalVar(AssignOp->getNonObjectParameter(0)));
  llvm::BasicBlock *Assign = createBasicBlock("choice.assign");
  llvm::BasicBlock *Done = createBasicBlock("choice.assign.done");
  Builder.CreateCondBr(Builder.CreateICmpEQ(This.emitRawPointer(*this), Src),
                       Done, Assign);
  EmitBlock(Assign);
  EmitCXXDestructorCall(Dtor, Dtor_Complete, /*ForVirtualBase=*/false,
                        /*Delegating=*/false, This, ChoiceTy);
  CallArgList CtorArgs;
  CtorArgs.add(RValue::get(This.emitRawPointer(*this)), Ctor->getThisType());
  CtorArgs.add(RValue::get(Src), Ctor->getParamDecl(0)->getType());
  EmitCXXConstructorCall(Ctor, Ctor_Complete, /*ForVirtualBase=*/false,
                         /*Delegating=*/false, This, CtorArgs,
                         AggValueSlot::DoesNotOverlap, AssignOp->getLocation(),
                         /*NewPointerIsChecked=*/true);
  EmitBlock(Done);
}

/// The '__next' variable of \p S if it is a loop over a std2 iterator. Such a
/// loop declares '__iter' and '__next' (Sema's BuildSafeCxxIteratorForRange);
/// its increment is a call whose result is a new '__next'.
static const VarDecl *getSafeCxxIteratorForRangeNext(const ASTContext &Ctx,
                                                     const CXXForRangeStmt &S) {
  auto SingleVar = [](const DeclStmt *DS, StringRef Prefix) -> const VarDecl * {
    const auto *VD = DS && DS->isSingleDecl()
                         ? dyn_cast<VarDecl>(DS->getSingleDecl())
                         : nullptr;
    return VD && VD->getIdentifier() && VD->getName().starts_with(Prefix)
               ? VD
               : nullptr;
  };
  const VarDecl *Next = SingleVar(S.getEndStmt(), "__next");
  if (!SingleVar(S.getBeginStmt(), "__iter") || !Next || !S.getInc())
    return nullptr;
  const Expr *Inc = S.getInc()->IgnoreImplicit();
  if (!Inc->isPRValue() ||
      !Ctx.hasSameUnqualifiedType(Inc->getType(), Next->getType()))
    return nullptr;
  return Next;
}

bool CodeGenFunction::EmitSafeCxxIteratorForRangeInc(const CXXForRangeStmt &S) {
  const VarDecl *Next = getSafeCxxIteratorForRangeNext(getContext(), S);
  if (!Next)
    return false;
  // The old value is destroyed and the new one initialized in place. When the
  // loop variable relocated the payload out, '__next' has a drop flag: the old
  // value is destroyed only while the flag is set, and the new value sets it.
  RunCleanupsScope IncScope(*this);
  Address NextAddr = GetAddrOfLocalVar(Next);
  QualType NextTy = Next->getType();
  RawAddress Flag = RawAddress::invalid();
  if (auto It = SafeCxxDropFlags.find(Next); It != SafeCxxDropFlags.end())
    Flag = It->second;
  if (QualType::DestructionKind DK = NextTy.isDestructedType()) {
    llvm::BasicBlock *ContBB = nullptr;
    if (Flag.isValid()) {
      llvm::BasicBlock *DestroyBB = createBasicBlock("for.next.destroy");
      ContBB = createBasicBlock("for.next.destroyed");
      Builder.CreateCondBr(Builder.CreateLoad(Flag, "for.next.owned"),
                           DestroyBB, ContBB);
      EmitBlock(DestroyBB);
    }
    emitDestroy(NextAddr, NextTy, getDestroyer(DK),
                /*useEHCleanupForArray=*/false);
    if (ContBB)
      EmitBlock(ContBB);
  }
  EmitAggExpr(S.getInc()->IgnoreImplicit(),
              AggValueSlot::forAddr(
                  NextAddr, NextTy.getQualifiers(), AggValueSlot::IsDestructed,
                  AggValueSlot::DoesNotNeedGCBarriers,
                  AggValueSlot::IsNotAliased, AggValueSlot::DoesNotOverlap));
  if (Flag.isValid())
    Builder.CreateStore(Builder.getTrue(), Flag);
  return true;
}
