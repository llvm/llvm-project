//===--- CGSafeCxxDrop.cpp - Safe C++ ownership ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file generates code for the ownership rules of Safe C++: drop flags, the
// destruction of objects of which parts were relocated, and relocation.
//
//===----------------------------------------------------------------------===//

#include "CGCleanup.h"
#include "CodeGenFunction.h"
#include "CodeGenModule.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/ExprCXX.h"
#include "clang/Analysis/Analyses/SafeCxx/MIR.h"
#include <map>
#include <optional>

using namespace clang;
using namespace CodeGen;

/// If \p E is the payload of a choice, `c.<storage>.<alternative>`, the
/// choice \p c; otherwise null.
static const Expr *getSafeCxxPayloadChoice(const Expr *E) {
  const auto *Payload = dyn_cast<MemberExpr>(E->IgnoreParens());
  if (!Payload || Payload->isArrow())
    return nullptr;
  const auto *Union =
      dyn_cast<RecordDecl>(Payload->getMemberDecl()->getDeclContext());
  if (!Union || !Union->isUnion() || !Union->isImplicit())
    return nullptr;
  const auto *Storage =
      dyn_cast<MemberExpr>(Payload->getBase()->IgnoreParens());
  if (!Storage || Storage->isArrow())
    return nullptr;
  const auto *Choice =
      dyn_cast<CXXRecordDecl>(Storage->getMemberDecl()->getDeclContext());
  if (!Choice || !Choice->isChoice())
    return nullptr;
  return Storage->getBase();
}

/// The variable whose ownership the operand of a Safe C++ `rel` or `drp`
/// ends, if it ends all of it: the operand names the variable, or a match
/// binding to the active payload of a choice the variable holds (a choice has
/// nothing else to destroy), possibly through nested choices.
static const VarDecl *getSafeCxxEndedVar(const Expr *Operand) {
  const Expr *E = Operand->IgnoreParens();
  while (true) {
    while (const Expr *Choice = getSafeCxxPayloadChoice(E))
      E = Choice->IgnoreParens();
    const auto *DRE = dyn_cast<DeclRefExpr>(E);
    if (!DRE)
      return nullptr;
    if (const auto *BD = dyn_cast<BindingDecl>(DRE->getDecl())) {
      // A binding of a match names a subobject of the operand; only a
      // whole payload is ended entirely.
      const Expr *B = BD->getBinding();
      if (!B)
        return nullptr;
      // 'rel x' and 'cpy x' name a variable of their own.
      if (const VarDecl *Holding = SafeCxxPattern::getHoldingVar(BD))
        return Holding;
      if (!getSafeCxxPayloadChoice(B))
        return nullptr;
      E = B->IgnoreParens();
      continue;
    }
    const auto *VD = dyn_cast<VarDecl>(DRE->getDecl());
    if (!VD)
      return nullptr;
    // A match refers to its operand through its own variable. A temporary
    // operand belongs to the match (CodeGenFunction::EmitSafeCxxMatch), so
    // its variable stands for it.
    if (isa<DecompositionDecl>(VD) && VD->getType()->isReferenceType() &&
        VD->getInit()) {
      if (isa<MaterializeTemporaryExpr>(VD->getInit()->IgnoreParens()))
        return VD;
      E = VD->getInit()->IgnoreParenImpCasts();
      continue;
    }
    return VD;
  }
}

/// The declaration that \p Operand names a subobject of, through a non-empty
/// chain of '.' member accesses and constant array subscripts that \p Path
/// receives, outermost first. The payload of a choice is a member of the
/// choice's storage; a whole payload is the same as its choice, which has
/// nothing else to destroy, so \p Path never ends in one. A binding of a match
/// stands for the place it names, unless it names a whole payload whose owner
/// getSafeCxxEndedVar finds, and the match's variable for the operand, unless
/// that is a temporary. Null if there is no such chain or it passes through a
/// union.
static const ValueDecl *
getSafeCxxSubobjectRoot(ASTContext &Ctx, const Expr *Operand,
                        CodeGenFunction::SafeCxxSubobjectPath &Path) {
  Path.clear();
  const Expr *E = Operand->IgnoreParens();
  while (true) {
    if (Path.empty())
      while (const Expr *Choice = getSafeCxxPayloadChoice(E))
        E = Choice->IgnoreParens();
    if (const auto *ICE = dyn_cast<ImplicitCastExpr>(E);
        ICE && ICE->getCastKind() == CK_NoOp) {
      E = ICE->getSubExpr()->IgnoreParens();
      continue;
    }
    if (const auto *ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      std::optional<uint64_t> Index =
          safecxx::mir::constantArrayIndex(Ctx, ASE);
      if (!Index)
        return nullptr;
      Path.push_back({nullptr, *Index});
      E = cast<ImplicitCastExpr>(ASE->getBase()->IgnoreParens())
              ->getSubExpr()
              ->IgnoreParens();
      continue;
    }
    if (const auto *ME = dyn_cast<MemberExpr>(E)) {
      const auto *FD = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (ME->isArrow() || !FD ||
          (FD->getParent()->isUnion() && !getSafeCxxPayloadChoice(ME)))
        return nullptr;
      Path.push_back({FD, 0});
      E = ME->getBase()->IgnoreParens();
      continue;
    }
    const auto *DRE = dyn_cast<DeclRefExpr>(E);
    if (!DRE)
      return nullptr;
    const ValueDecl *D = DRE->getDecl();
    if (const auto *BD = dyn_cast<BindingDecl>(D)) {
      const Expr *B = BD->getBinding();
      if (!B)
        return nullptr;
      if (const VarDecl *Holding = SafeCxxPattern::getHoldingVar(BD)) {
        D = Holding;
      } else if (!getSafeCxxPayloadChoice(B) || !getSafeCxxEndedVar(B)) {
        E = B->IgnoreParens();
        continue;
      }
    } else if (const auto *DD = dyn_cast<DecompositionDecl>(D);
               DD && DD->getType()->isReferenceType() && DD->getInit() &&
               !isa<MaterializeTemporaryExpr>(DD->getInit()->IgnoreParens())) {
      E = DD->getInit()->IgnoreParenImpCasts();
      continue;
    }
    if (Path.empty())
      return nullptr;
    std::reverse(Path.begin(), Path.end());
    return D;
  }
}

/// The variable, parameter (not a reference) or match's temporary operand of
/// which the operand of a Safe C++ `rel` or `drp` names a subobject, at
/// \p Path. Null if the operand is not such a subobject.
static const VarDecl *
getSafeCxxEndedField(ASTContext &Ctx, const Expr *Operand,
                     CodeGenFunction::SafeCxxSubobjectPath &Path) {
  const auto *VD =
      dyn_cast_or_null<VarDecl>(getSafeCxxSubobjectRoot(Ctx, Operand, Path));
  if (!VD || !VD->hasLocalStorage())
    return nullptr;
  if (VD->getType()->isReferenceType() &&
      !(isa<DecompositionDecl>(VD) && VD->getInit() &&
        isa<MaterializeTemporaryExpr>(VD->getInit()->IgnoreParens())))
    return nullptr;
  return VD;
}

/// The match binding to a whole payload of a choice of which the operand of
/// a Safe C++ `rel` or `drp` names a subobject, at \p Path; and in \p Owner,
/// the variable that owns the payload (getSafeCxxEndedVar). Null if the
/// operand is not such a subobject.
static const BindingDecl *
getSafeCxxEndedBindingField(ASTContext &Ctx, const Expr *Operand,
                            CodeGenFunction::SafeCxxSubobjectPath &Path,
                            const VarDecl *&Owner) {
  Owner = nullptr;
  const auto *BD = dyn_cast_or_null<BindingDecl>(
      getSafeCxxSubobjectRoot(Ctx, Operand, Path));
  const Expr *B = BD ? BD->getBinding() : nullptr;
  if (!B || !getSafeCxxPayloadChoice(B))
    return nullptr;
  Owner = getSafeCxxEndedVar(B);
  return Owner ? BD : nullptr;
}

/// Add to \p Vars the variables named by the operands of `rel` and `drp` in
/// \p Root, including in its implicit statements, and to \p Fields the
/// member subobjects of variables that they name. A member subobject of a
/// match binding's payload goes in \p BindingFields, and the variable that
/// owns the payload in \p Vars: ending the member ends that variable's
/// ownership of the payload.
static void collectSafeCxxEndedVars(
    ASTContext &Ctx, const Stmt *Root,
    llvm::SmallPtrSetImpl<const VarDecl *> &Vars,
    llvm::DenseMap<const VarDecl *,
                   SmallVector<CodeGenFunction::SafeCxxSubobjectPath, 1>>
        &Fields,
    llvm::DenseMap<const BindingDecl *,
                   SmallVector<CodeGenFunction::SafeCxxSubobjectPath, 1>>
        &BindingFields) {
  SmallVector<const Stmt *, 32> Work;
  Work.push_back(Root);
  CodeGenFunction::SafeCxxSubobjectPath Path;
  while (!Work.empty()) {
    const Stmt *S = Work.pop_back_val();
    if (!S)
      continue;
    if (const auto *UO = dyn_cast<UnaryOperator>(S);
        UO && (UO->getOpcode() == UO_Rel || UO->getOpcode() == UO_Drp)) {
      const VarDecl *Owner = nullptr;
      if (const VarDecl *VD = getSafeCxxEndedVar(UO->getSubExpr()))
        Vars.insert(VD);
      else if (const VarDecl *VD =
                   getSafeCxxEndedField(Ctx, UO->getSubExpr(), Path)) {
        auto &Paths = Fields[VD];
        if (!llvm::is_contained(Paths, Path))
          Paths.emplace_back(Path.begin(), Path.end());
      } else if (const BindingDecl *BD = getSafeCxxEndedBindingField(
                     Ctx, UO->getSubExpr(), Path, Owner)) {
        Vars.insert(Owner);
        auto &Paths = BindingFields[BD];
        if (!llvm::is_contained(Paths, Path))
          Paths.emplace_back(Path.begin(), Path.end());
      }
    }
    if (const auto *M = dyn_cast<SafeCxxMatchExpr>(S)) {
      // A 'rel x' binding relocates in the initializer of its variable.
      SmallVector<BindingDecl *, 4> Bindings;
      for (unsigned I = 0, N = M->getNumArms(); I != N; ++I)
        M->getArm(I).Pattern->collectBindings(Bindings);
      for (const BindingDecl *BD : Bindings)
        if (const VarDecl *Holding = SafeCxxPattern::getHoldingVar(BD))
          Work.push_back(Holding->getInit());
    }
    for (const Stmt *Child : S->children())
      Work.push_back(Child);
  }
}

/// The parameter that \p Move, a statement of
/// CoroutineBodyStmt::getParamMoves, copies into the coroutine's frame, and
/// in \p Relocates, whether `rel` ends the parameter itself. Null if it isn't
/// a variable's initialization from a parameter.
static const ParmVarDecl *getCopiedParameter(const Stmt *Move,
                                             bool &Relocates) {
  Relocates = false;
  const auto *Copy = cast<VarDecl>(cast<DeclStmt>(Move)->getSingleDecl());
  SmallVector<const Stmt *, 4> Work{Copy->getInit()};
  while (!Work.empty()) {
    const Stmt *S = Work.pop_back_val();
    if (!S)
      continue;
    if (const auto *UO = dyn_cast<UnaryOperator>(S))
      Relocates |= UO->getOpcode() == UO_Rel;
    if (const auto *DRE = dyn_cast<DeclRefExpr>(S))
      if (const auto *PVD = dyn_cast<ParmVarDecl>(DRE->getDecl()))
        return PVD;
    Work.append(S->child_begin(), S->child_end());
  }
  return nullptr;
}

void CodeGenFunction::collectSafeCxxEndedVarsOnce() {
  if (SafeCxxEndedVars)
    return;
  SafeCxxEndedVars.emplace();
  if (const Decl *Code = CurCodeDecl) {
    auto Collect = [&](const Stmt *S) {
      collectSafeCxxEndedVars(getContext(), S, *SafeCxxEndedVars,
                              SafeCxxEndedFields, SafeCxxEndedBindingFields);
    };
    if (const auto *Coroutine =
            dyn_cast_or_null<CoroutineBodyStmt>(Code->getBody())) {
      // What the coroutine does to a parameter, it does to the copy in its
      // frame. The parameter itself ends where it is relocated into the copy.
      ArrayRef<const Stmt *> Moves = Coroutine->getParamMoves();
      for (const Stmt *Child : Coroutine->children())
        if (!llvm::is_contained(Moves, Child))
          Collect(Child);
      for (const Stmt *Move : Moves) {
        bool Relocates;
        const ParmVarDecl *Param = getCopiedParameter(Move, Relocates);
        const auto *Copy = cast<VarDecl>(cast<DeclStmt>(Move)->getSingleDecl());
        if (SafeCxxEndedVars->erase(Param))
          SafeCxxEndedVars->insert(Copy);
        if (auto It = SafeCxxEndedFields.find(Param);
            It != SafeCxxEndedFields.end()) {
          auto Paths = std::move(It->second);
          SafeCxxEndedFields.erase(It);
          SafeCxxEndedFields[Copy] = std::move(Paths);
        }
        if (Relocates && Param)
          SafeCxxEndedVars->insert(Param);
      }
    } else {
      Collect(Code->getBody());
    }
    if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(Code))
      for (const CXXCtorInitializer *Init : Ctor->inits())
        Collect(Init->getInit());
  }
}

void CodeGenFunction::useSafeCxxFlagsOfParameterCopy(const DeclStmt *Copy) {
  bool Relocates;
  const ParmVarDecl *Param = getCopiedParameter(Copy, Relocates);
  const auto *VD = cast<VarDecl>(Copy->getSingleDecl());
  SafeCxxDropFlags.erase(Param);
  if (auto It = SafeCxxDropFlags.find(VD); It != SafeCxxDropFlags.end()) {
    RawAddress Flag = It->second;
    SafeCxxDropFlags.insert({Param, Flag});
  }
  if (auto It = SafeCxxFieldDropFlags.find(VD);
      It != SafeCxxFieldDropFlags.end()) {
    auto Flags = It->second;
    SafeCxxFieldDropFlags[Param] = std::move(Flags);
  }
}

bool CodeGenFunction::hasSafeCxxEndedFields(const VarDecl *D) {
  collectSafeCxxEndedVarsOnce();
  return SafeCxxEndedFields.count(D);
}

namespace {
/// Destroys a variable some of whose member subobjects `rel` or `drp` may
/// have ended (CodeGenFunction::pushSafeCxxPartialDestroy).
struct SafeCxxPartialDestroy final : EHScopeStack::Cleanup {
  Address Addr;
  QualType Ty;
  const VarDecl *Var;
  SafeCxxPartialDestroy(Address Addr, QualType Ty, const VarDecl *Var)
      : Addr(Addr), Ty(Ty), Var(Var) {}
  void Emit(CodeGenFunction &CGF, Flags) override {
    CGF.emitSafeCxxPartialDestroy(Addr, Ty, Var);
  }
};

/// A subobject of a partially relocated variable: its drop flag, if `rel`
/// or `drp` names it, and the subobjects below it that they name.
struct SafeCxxDropNode {
  using Step = CodeGenFunction::SafeCxxSubobject;
  RawAddress Flag = RawAddress::invalid();
  std::map<Step, SafeCxxDropNode> Members;

  SafeCxxDropNode() = default;
  SafeCxxDropNode(
      ArrayRef<std::pair<CodeGenFunction::SafeCxxSubobjectPath, RawAddress>>
          Flags) {
    for (const auto &[Path, Flag] : Flags)
      get(Path).Flag = Flag;
  }
  SafeCxxDropNode &get(ArrayRef<Step> Path) {
    SafeCxxDropNode *N = this;
    for (const Step &St : Path)
      N = &N->Members[St];
    return *N;
  }
  /// Add the flags of this subobject and those below it to \p Flags.
  void collectFlags(SmallVectorImpl<RawAddress> &Flags) const {
    if (Flag.isValid())
      Flags.push_back(Flag);
    for (const auto &Member : Members)
      Member.second.collectFlags(Flags);
  }
};

/// Destroys what is left of a match binding's payload when its arm is left,
/// if `rel` or `drp` ended a member subobject of it
/// (CodeGenFunction::pushSafeCxxBindingPartialDestroy).
struct SafeCxxBindingPartialDestroy final : EHScopeStack::Cleanup {
  Address Addr;
  QualType Ty;
  RawAddress Active;
  CodeGenFunction::SafeCxxSubobjectFlags MemberFlags;
  SafeCxxBindingPartialDestroy(
      Address Addr, QualType Ty, RawAddress Active,
      const CodeGenFunction::SafeCxxSubobjectFlags &MemberFlags)
      : Addr(Addr), Ty(Ty), Active(Active), MemberFlags(MemberFlags) {}
  void Emit(CodeGenFunction &CGF, Flags) override;
};
} // namespace

static void emitSafeCxxDestroyOwned(CodeGenFunction &CGF, Address A, QualType T,
                                    const SafeCxxDropNode &N);

/// emitSafeCxxDestroyOwned for an array: the elements that \p N names one by
/// one, and those between them in loops.
static void emitSafeCxxDestroyOwnedElements(CodeGenFunction &CGF, Address A,
                                            const ConstantArrayType *T,
                                            const SafeCxxDropNode &N) {
  ASTContext &Ctx = CGF.getContext();
  QualType ElemTy = T->getElementType();
  QualType BaseTy = Ctx.getBaseElementType(ElemTy);
  CharUnits Size = Ctx.getTypeSizeInChars(ElemTy);
  Address First = A.withElementType(CGF.ConvertTypeForMem(ElemTy));
  auto DestroyRange = [&](uint64_t Begin, uint64_t End) {
    if (Begin == End)
      return;
    Address BeginA = CGF.Builder.CreateConstInBoundsGEP(First, Begin);
    Address EndA = CGF.Builder.CreateConstInBoundsGEP(First, End);
    CGF.emitArrayDestroy(
        BeginA.emitRawPointer(CGF), EndA.emitRawPointer(CGF), BaseTy,
        First.getAlignment().alignmentOfArrayElement(
            Ctx.getTypeSizeInChars(BaseTy)),
        CGF.getDestroyer(BaseTy.isDestructedType()),
        /*checkZeroLength=*/Size.isZero(), /*useEHCleanup=*/false);
  };
  uint64_t End = T->getZExtSize();
  for (const auto &[St, Element] : llvm::reverse(N.Members)) {
    DestroyRange(St.Index + 1, End);
    emitSafeCxxDestroyOwned(CGF,
                            CGF.Builder.CreateConstInBoundsGEP(First, St.Index),
                            ElemTy, Element);
    End = St.Index;
  }
  DestroyRange(0, End);
}

/// emitSafeCxxDestroyOwned for a choice, where \p N names parts of the
/// payloads of some alternatives. If one of those parts was ended, its
/// alternative is the active one, and the rest of its payload is destroyed;
/// if none was, the choice is.
static void emitSafeCxxDestroyOwnedPayload(CodeGenFunction &CGF, Address A,
                                           QualType T,
                                           const SafeCxxDropNode &N) {
  LValue Choice = CGF.MakeAddrLValue(A, T);
  llvm::BasicBlock *ContBB = CGF.createBasicBlock("choice.destroyed");
  for (const auto &[Storage, Payloads] : N.Members) {
    LValue Union = CGF.EmitLValueForField(Choice, Storage.Field);
    for (const auto &[Payload, Parts] : Payloads.Members) {
      SmallVector<RawAddress, 4> Flags;
      Parts.collectFlags(Flags);
      llvm::Value *Whole = CGF.Builder.getTrue();
      for (RawAddress Flag : Flags)
        Whole = CGF.Builder.CreateAnd(
            Whole, CGF.Builder.CreateLoad(Flag, "rel.owned"));
      llvm::BasicBlock *PartBB = CGF.createBasicBlock("choice.part.destroy");
      llvm::BasicBlock *NextBB = CGF.createBasicBlock("choice.part.next");
      CGF.Builder.CreateCondBr(Whole, NextBB, PartBB);
      CGF.EmitBlock(PartBB);
      emitSafeCxxDestroyOwned(
          CGF, CGF.EmitLValueForField(Union, Payload.Field).getAddress(),
          Payload.Field->getType(), Parts);
      CGF.Builder.CreateBr(ContBB);
      CGF.EmitBlock(NextBB);
    }
  }
  CGF.emitDestroy(A, T, CGF.getDestroyer(T.isDestructedType()),
                  /*useEHCleanupForArray=*/false);
  CGF.EmitBlock(ContBB);
}

/// Destroy the subobject at \p A of type \p T as far as it still owns its
/// value: nothing if \p N's flag is clear, all of it if no member below it
/// was named, and otherwise member by member or element by element in reverse
/// order, as its implicit destructor would (Sema rejects ending a subobject of
/// a class with a user-provided destructor).
static void emitSafeCxxDestroyOwned(CodeGenFunction &CGF, Address A, QualType T,
                                    const SafeCxxDropNode &N) {
  QualType::DestructionKind Kind = T.isDestructedType();
  if (!Kind)
    return;
  llvm::BasicBlock *ContBB = nullptr;
  if (N.Flag.isValid()) {
    llvm::BasicBlock *DestroyBB = CGF.createBasicBlock("rel.destroy");
    ContBB = CGF.createBasicBlock("rel.destroyed");
    CGF.Builder.CreateCondBr(CGF.Builder.CreateLoad(N.Flag, "rel.owned"),
                             DestroyBB, ContBB);
    CGF.EmitBlock(DestroyBB);
  }
  const auto *RD = T->getAsCXXRecordDecl();
  const auto *CAT = CGF.getContext().getAsConstantArrayType(T);
  if (N.Members.empty() || (!RD && !CAT)) {
    CGF.emitDestroy(A, T, CGF.getDestroyer(Kind),
                    /*useEHCleanupForArray=*/false);
  } else if (CAT) {
    emitSafeCxxDestroyOwnedElements(CGF, A, CAT, N);
  } else if (RD->isChoice()) {
    emitSafeCxxDestroyOwnedPayload(CGF, A, T, N);
  } else {
    SmallVector<const FieldDecl *, 8> Fields(RD->fields());
    LValue Base = CGF.MakeAddrLValue(A, T);
    for (const FieldDecl *FD : llvm::reverse(Fields)) {
      if (FD->isSafeCxxStorageless())
        continue;
      QualType FT = FD->getType();
      auto It = N.Members.find({FD, 0});
      if (It == N.Members.end() && !FT.isDestructedType())
        continue;
      Address FA = CGF.EmitLValueForField(Base, FD).getAddress();
      if (It != N.Members.end())
        emitSafeCxxDestroyOwned(CGF, FA, FT, It->second);
      else
        CGF.emitDestroy(FA, FT, CGF.getDestroyer(FT.isDestructedType()),
                        /*useEHCleanupForArray=*/false);
    }
    for (const CXXBaseSpecifier &B : llvm::reverse(RD->bases())) {
      QualType BT = B.getType();
      QualType::DestructionKind BK = BT.isDestructedType();
      if (!BK || B.isVirtual())
        continue;
      Address BA = CGF.GetAddressOfDirectBaseInCompleteClass(
          A, RD, BT->getAsCXXRecordDecl(), /*BaseIsVirtual=*/false);
      CGF.emitDestroy(BA, BT, CGF.getDestroyer(BK),
                      /*useEHCleanupForArray=*/false);
    }
  }
  if (ContBB) {
    CGF.Builder.CreateBr(ContBB);
    CGF.EmitBlock(ContBB);
  }
}

void SafeCxxBindingPartialDestroy::Emit(CodeGenFunction &CGF, Flags) {
  SafeCxxDropNode Root(MemberFlags);
  llvm::BasicBlock *DestroyBB = CGF.createBasicBlock("binding.rest.destroy");
  llvm::BasicBlock *ContBB = CGF.createBasicBlock("binding.rest.destroyed");
  CGF.Builder.CreateCondBr(CGF.Builder.CreateLoad(Active, "binding.partly"),
                           DestroyBB, ContBB);
  CGF.EmitBlock(DestroyBB);
  emitSafeCxxDestroyOwned(CGF, Addr, Ty, Root);
  CGF.Builder.CreateBr(ContBB);
  CGF.EmitBlock(ContBB);
}

/// The flag that \p Flags holds for \p D, or an invalid address.
template <typename DeclT>
static RawAddress
lookUpFlag(const llvm::DenseMap<const DeclT *, RawAddress> &Flags,
           const DeclT *D) {
  auto It = Flags.find(D);
  return It == Flags.end() ? RawAddress::invalid() : It->second;
}

RawAddress CodeGenFunction::createSafeCxxDropFlag(const Twine &Name) {
  RawAddress Flag =
      CreateTempAlloca(Builder.getInt1Ty(), CharUnits::One(), Name + ".owned");
  Builder.CreateStore(Builder.getTrue(), Flag);
  return Flag;
}

void CodeGenFunction::createSafeCxxFieldDropFlags(
    const ValueDecl *D, ArrayRef<SafeCxxSubobjectPath> Paths,
    SafeCxxSubobjectFlags &Flags) {
  Flags.clear();
  for (const SafeCxxSubobjectPath &Path : Paths) {
    std::string Name = D->getName().str();
    for (const SafeCxxSubobject &St : Path)
      Name += "." +
              (St.Field ? St.Field->getName().str() : std::to_string(St.Index));
    Flags.push_back({Path, createSafeCxxDropFlag(Name)});
  }
}

void CodeGenFunction::pushSafeCxxBindingPartialDestroy(const BindingDecl *BD) {
  collectSafeCxxEndedVarsOnce();
  auto It = SafeCxxEndedBindingFields.find(BD);
  if (It == SafeCxxEndedBindingFields.end())
    return;
  const Expr *Payload = BD->getBinding();
  QualType Ty = Payload->getType().getUnqualifiedType();
  if (!Ty.isDestructedType())
    return;
  Address Addr = EmitLValue(Payload).getAddress();

  // Each member subobject `rel` or `drp` names has a flag, set while it is
  // owned; the cleanup runs only once one of them has ended a member.
  auto &Flags = SafeCxxBindingFieldDropFlags[BD];
  createSafeCxxFieldDropFlags(BD, It->second, Flags);
  RawAddress Active = CreateTempAlloca(Builder.getInt1Ty(), CharUnits::One(),
                                       BD->getName() + ".partly");
  Builder.CreateStore(Builder.getFalse(), Active);
  SafeCxxBindingPartialActive.insert_or_assign(BD, Active);
  EHStack.pushCleanup<SafeCxxBindingPartialDestroy>(NormalAndEHCleanup, Addr,
                                                    Ty, Active, Flags);
}

bool CodeGenFunction::markSafeCxxBindingPartlyEnded(const Expr *Operand) {
  CodeGenFunction::SafeCxxSubobjectPath Path;
  const VarDecl *Owner = nullptr;
  const BindingDecl *BD =
      getSafeCxxEndedBindingField(getContext(), Operand, Path, Owner);
  if (!BD)
    return true;
  RawAddress Active = lookUpFlag(SafeCxxBindingPartialActive, BD);
  RawAddress OwnerFlag = lookUpFlag(SafeCxxDropFlags, Owner);
  if (!Active.isValid() || !OwnerFlag.isValid())
    return false;
  Builder.CreateStore(Builder.getFalse(), OwnerFlag);
  Builder.CreateStore(Builder.getTrue(), Active);
  return true;
}

void CodeGenFunction::pushSafeCxxPartialDestroy(const VarDecl *D,
                                                Address Addr) {
  // Each subobject `rel` or `drp` names has a flag, set while it is owned;
  // the variable itself has one too if they also name all of it.
  createSafeCxxFieldDropFlags(D, SafeCxxEndedFields.lookup(D),
                              SafeCxxFieldDropFlags[D]);
  if (SafeCxxEndedVars->count(D))
    SafeCxxDropFlags.insert_or_assign(D, createSafeCxxDropFlag(D->getName()));
  // The operand of a match may be a temporary of a conditionally evaluated
  // expression.
  pushFullExprCleanup<SafeCxxPartialDestroy>(
      NormalAndEHCleanup, Addr, D->getType().getNonReferenceType(), D);
}

void CodeGenFunction::emitSafeCxxPartialDestroy(Address Addr, QualType Ty,
                                                const VarDecl *D) {
  SafeCxxDropNode Root(SafeCxxFieldDropFlags.lookup(D));
  Root.Flag = lookUpFlag(SafeCxxDropFlags, D);
  emitSafeCxxDestroyOwned(*this, Addr, Ty, Root);
}

void CodeGenFunction::pushSafeCxxDropFlag(const VarDecl *D) {
  collectSafeCxxEndedVarsOnce();
  if (!SafeCxxEndedVars->count(D))
    return;

  EHCleanupScope &Scope = cast<EHCleanupScope>(*EHStack.begin());
  // A cleanup pushed in a conditionally evaluated expression already runs
  // only while its own flag is set, and that flag is false on the paths
  // that didn't create the object: it is the drop flag.
  if (Scope.hasActiveFlag()) {
    Address Active = Scope.getActiveFlag();
    SafeCxxDropFlags.insert_or_assign(
        D, RawAddress(Active.emitRawPointer(*this), Active.getElementType(),
                      Active.getAlignment()));
    return;
  }

  // The flag is set each time the variable is initialized, and the
  // destructor cleanup just pushed runs only while it is set.
  RawAddress Flag = createSafeCxxDropFlag(D->getName());
  Scope.setActiveFlag(Flag);
  Scope.setTestFlagInNormalCleanup();
  Scope.setTestFlagInEHCleanup();
  SafeCxxDropFlags.insert_or_assign(D, Flag);
}

void CodeGenFunction::EmitSafeCxxAutoVarCleanup(
    const AutoVarEmission &Emission, QualType::DestructionKind DtorKind) {
  const VarDecl &D = *Emission.Variable;
  if (DtorKind != QualType::DK_cxx_destructor || Emission.NRVOFlag ||
      Emission.IsEscapingByRef) {
    emitAutoVarTypeCleanup(Emission, DtorKind);
    return;
  }

  // A variable declared without a value ('T x;' for a class that can't be
  // default-initialized) is not owned until one is assigned.
  bool Deferred = !D.hasInit() && !D.isImplicit() && !D.isExceptionVariable() &&
                  D.getType()->isRecordType();
  if (Deferred) {
    collectSafeCxxEndedVarsOnce();
    SafeCxxEndedVars->insert(&D);
  }
  if (hasSafeCxxEndedFields(&D)) {
    pushSafeCxxPartialDestroy(&D, Emission.getObjectAddress(*this));
  } else {
    emitAutoVarTypeCleanup(Emission, DtorKind);
    pushSafeCxxDropFlag(&D);
  }
  if (!Deferred)
    return;
  if (RawAddress Flag = lookUpFlag(SafeCxxDropFlags, &D); Flag.isValid())
    Builder.CreateStore(Builder.getFalse(), Flag);
  if (auto It = SafeCxxFieldDropFlags.find(&D);
      It != SafeCxxFieldDropFlags.end())
    for (const auto &PathFlag : It->second)
      Builder.CreateStore(Builder.getFalse(), PathFlag.second);
}

RawAddress CodeGenFunction::getSafeCxxDropFlag(const Expr *Operand) {
  if (const VarDecl *VD = getSafeCxxEndedVar(Operand))
    return lookUpFlag(SafeCxxDropFlags, VD);
  CodeGenFunction::SafeCxxSubobjectPath Path;
  if (const VarDecl *VD = getSafeCxxEndedField(getContext(), Operand, Path)) {
    if (auto It = SafeCxxFieldDropFlags.find(VD);
        It != SafeCxxFieldDropFlags.end())
      for (const auto &[FlagPath, Flag] : It->second)
        if (FlagPath == Path)
          return Flag;
    return RawAddress::invalid();
  }
  const VarDecl *Owner = nullptr;
  if (const BindingDecl *BD =
          getSafeCxxEndedBindingField(getContext(), Operand, Path, Owner))
    if (auto It = SafeCxxBindingFieldDropFlags.find(BD);
        It != SafeCxxBindingFieldDropFlags.end())
      for (const auto &[FlagPath, Flag] : It->second)
        if (FlagPath == Path)
          return Flag;
  return RawAddress::invalid();
}

LValue CodeGenFunction::EmitSafeCxxRelocatingAssign(const BinaryOperator *E) {
  QualType Ty = E->getLHS()->getType().getUnqualifiedType();
  ASTContext &Ctx = getContext();

  // The new value first, in a temporary it is relocated out of: no cleanup.
  RawAddress Tmp = CreateMemTemp(Ty, "assign.tmp");
  EmitAggExpr(E->getRHS(),
              AggValueSlot::forAddr(
                  Tmp, Ty.getQualifiers(), AggValueSlot::IsDestructed,
                  AggValueSlot::DoesNotNeedGCBarriers,
                  AggValueSlot::IsNotAliased, AggValueSlot::DoesNotOverlap));
  LValue LHS = EmitLValue(E->getLHS());
  Address Addr = LHS.getAddress();

  // Then the old value is destroyed, as far as it is still owned: an object
  // with relocated subobjects member by member, and an object with a drop
  // flag only if the flag is set. A binding of a match to a whole payload
  // names an object that is owned whenever it is reachable.
  collectSafeCxxEndedVarsOnce();
  const Expr *L = E->getLHS()->IgnoreParens();
  const auto *DRE = dyn_cast<DeclRefExpr>(L);
  const BindingDecl *BD = nullptr;
  if (DRE)
    if (const auto *B = dyn_cast<BindingDecl>(DRE->getDecl());
        B && B->getBinding() && getSafeCxxPayloadChoice(B->getBinding()))
      BD = B;
  SmallVector<RawAddress, 4> Flags;
  const VarDecl *Owner = getSafeCxxEndedVar(L);
  SafeCxxSubobjectPath Path;
  if (BD && Owner) {
    // The variable that owns the payload lost it if all of it was ended, or
    // if a part was: then the cleanup of the binding owns the rest.
    SafeCxxDropNode Node(SafeCxxBindingFieldDropFlags.lookup(BD));
    Node.collectFlags(Flags);
    RawAddress Owned = lookUpFlag(SafeCxxDropFlags, Owner);
    RawAddress Partly = lookUpFlag(SafeCxxBindingPartialActive, BD);
    llvm::BasicBlock *ContBB = nullptr;
    llvm::Value *IsPartly = nullptr;
    if (Owned.isValid()) {
      IsPartly = Builder.getFalse();
      if (Partly.isValid())
        IsPartly = Builder.CreateLoad(Partly, "assign.partly");
      llvm::BasicBlock *DestroyBB = createBasicBlock("assign.destroy");
      ContBB = createBasicBlock("assign.destroyed");
      Builder.CreateCondBr(
          Builder.CreateOr(Builder.CreateLoad(Owned, "assign.owned"), IsPartly),
          DestroyBB, ContBB);
      EmitBlock(DestroyBB);
    }
    emitSafeCxxDestroyOwned(*this, Addr, Ty, Node);
    if (ContBB) {
      EmitBlock(ContBB);
      Builder.CreateStore(Builder.CreateNot(IsPartly), Owned);
    }
  } else if (Owner) {
    SafeCxxDropNode Node(SafeCxxFieldDropFlags.lookup(Owner));
    Node.Flag = lookUpFlag(SafeCxxDropFlags, Owner);
    Node.collectFlags(Flags);
    emitSafeCxxDestroyOwned(*this, Addr, Ty, Node);
  } else {
    SafeCxxDropNode Node;
    const VarDecl *PayloadOwner = nullptr;
    if (const VarDecl *VD = getSafeCxxEndedField(Ctx, L, Path))
      Node = SafeCxxDropNode(SafeCxxFieldDropFlags.lookup(VD)).get(Path);
    else if (const BindingDecl *Payload =
                 getSafeCxxEndedBindingField(Ctx, L, Path, PayloadOwner))
      Node = SafeCxxDropNode(SafeCxxBindingFieldDropFlags.lookup(Payload))
                 .get(Path);
    Node.collectFlags(Flags);
    // A payload has the flags of its choice, whose only part it is.
    const Expr *Object = BD ? BD->getBinding() : L;
    while (const Expr *Choice = getSafeCxxPayloadChoice(Object))
      Object = Choice->IgnoreParens();
    if (Object != (BD ? BD->getBinding() : L) && !Flags.empty())
      emitSafeCxxDestroyOwned(*this, EmitLValue(Object).getAddress(),
                              Object->getType().getUnqualifiedType(), Node);
    else
      emitSafeCxxDestroyOwned(*this, Addr, Ty, Node);
  }

  // The new value is relocated in, and the object owns it again. Tail
  // padding of a subobject may hold another object, so only the data is
  // copied.
  Builder.CreateMemCpy(Addr, Tmp,
                       CGM.getSize(Ctx.getTypeInfoDataSizeInChars(Ty).Width),
                       LHS.isVolatileQualified());
  for (RawAddress Flag : Flags)
    Builder.CreateStore(Builder.getTrue(), Flag);
  return LHS;
}

const CXXConstructorDecl *
CodeGenFunction::getSafeCxxCallerDestroyedParamMove(const Expr *Operand) {
  const auto *DRE = dyn_cast<DeclRefExpr>(Operand->IgnoreParens());
  const auto *PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
  if (!PVD || PVD->getType()->isReferenceType())
    return nullptr;
  const auto *RD = PVD->getType()->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition())
    return nullptr;
  RD = RD->getDefinition();
  if (RD->isParamDestroyedInCallee() || !RD->hasNonTrivialDestructor())
    return nullptr;
  // The move constructor Sema marked as used (BuildSafeCxxRelocation).
  for (const CXXConstructorDecl *Ctor : RD->ctors())
    if (Ctor->isMoveConstructor() && !Ctor->isDeleted() &&
        Ctor->getNumParams() == 1 && Ctor->isUsed())
      return Ctor;
  return nullptr;
}

void CodeGenFunction::EmitSafeCxxMoveConstruct(const CXXConstructorDecl *Ctor,
                                               Address Dest, Address Src,
                                               SourceLocation Loc) {
  CallArgList Args;
  Args.add(RValue::get(getAsNaturalPointerTo(Dest, Ctor->getThisType())),
           Ctor->getThisType());
  QualType ParamTy = Ctor->getParamDecl(0)->getType();
  Args.add(RValue::get(getAsNaturalPointerTo(Src, Ctor->getThisType())),
           ParamTy);
  EmitCXXConstructorCall(Ctor, Ctor_Complete, /*ForVirtualBase=*/false,
                         /*Delegating=*/false, Dest, Args,
                         AggValueSlot::DoesNotOverlap, Loc,
                         /*NewPointerIsChecked=*/false);
}

void CodeGenFunction::EmitSafeCxxDrop(const Expr *Operand, const Expr *E) {
  QualType T = Operand->getType();
  QualType::DestructionKind Kind = T.isDestructedType();
  if (!Kind)
    return;
  // A parameter its caller destroys is moved into a temporary that is
  // destroyed now; the caller destroys what is left.
  if (const CXXConstructorDecl *Move =
          getSafeCxxCallerDestroyedParamMove(Operand)) {
    LValue LV = EmitLValue(Operand);
    RawAddress Tmp = CreateMemTemp(T, "drp.tmp");
    EmitSafeCxxMoveConstruct(Move, Tmp, LV.getAddress(), E->getExprLoc());
    emitDestroy(Tmp, T, getDestroyer(Kind), /*useEHCleanupForArray=*/false);
    return;
  }
  // Only a variable or a member subobject of one (through '.') has a drop
  // flag.
  RawAddress Flag = getSafeCxxDropFlag(Operand);
  if (!Flag.isValid() || !markSafeCxxBindingPartlyEnded(Operand)) {
    CGM.ErrorUnsupported(E, "drop of a type with a non-trivial destructor");
    return;
  }
  // The flag is cleared first, so that the variable's cleanup doesn't destroy
  // the object again if the destructor throws.
  LValue LV = EmitLValue(Operand);
  Builder.CreateStore(Builder.getFalse(), Flag);
  emitDestroy(LV.getAddress(), T, getDestroyer(Kind),
              /*useEHCleanupForArray=*/false);
}
