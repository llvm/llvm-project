//===- RegionInference.cpp - Safe C++ liveness and regions ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Regions are sets of points. Regions of the signature (those of parameters,
// the return slot and non-local variables) and 'static hold every point.
// Other regions start with the points where a local whose type has them is
// live, and grow through outlives-constraints, which are location
// insensitive: 'a : 'b makes 'a a superset of 'b.
//
// The regions of a place follow its type, in the order of
// ASTContext::collectLifetimeArgs:
//  - Deref of a borrow drops the borrow's own region; pointers, references
//    and array elements keep the regions of what they point to or contain.
//  - A field's regions come from its declared type: a lifetime parameter of
//    the class, or a lifetime a template argument of the class brought in, is
//    the object's region for that parameter, '/static is 'static. Other
//    positions get a fresh region equal to every region of the object.
//
// In a member function, as in a Rust impl, the class's lifetime parameters
// are those of the object: the lifetimes of the object type of an explicit
// object parameter and those the class's template arguments bring into the
// signature are the class's, at a call those of the object called on.
//  - A base class subobject's regions are fresh regions equal to every
//    region of the object.
//
// Variance (ASTContext::collectLifetimeVariance): a position under a mutable
// borrow or a pointer to non-const, or a lifetime argument of a class for a
// parameter its members use invariantly, is invariant (constrained both
// ways); other positions are covariant (the source outlives the
// destination).
//
//===----------------------------------------------------------------------===//

#include "clang/Analysis/Analyses/SafeCxx/RegionInference.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/SafeCxxLifetime.h"
#include "clang/Basic/Builtins.h"
#include "llvm/Support/raw_ostream.h"
#include <optional>

using namespace clang;
using namespace clang::safecxx::mir;

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

static unsigned countRegions(const ASTContext &Ctx, QualType T) {
  if (T.isNull() || T->isDependentType())
    return 0;
  llvm::SmallVector<LifetimeArg, 4> Args;
  Ctx.collectLifetimeArgs(T, Args);
  return Args.size();
}

/// For each lifetime of \p T, in collectLifetimeArgs order, whether
/// destroying an object of type \p T may use it. Destroying a borrow, a
/// pointer or a class with a trivial destructor uses none. A class template
/// whose destructor is [[unsafe::drop_only]] uses the lifetimes of a type
/// template argument only as destroying that argument's type does (a
/// vector<const int^> uses none); its named lifetime parameters, and every
/// lifetime of any other class with a destructor, are used.
static void collectDropUses(const ASTContext &Ctx, QualType T,
                            llvm::SmallVectorImpl<bool> &Uses) {
  unsigned N = countRegions(Ctx, T);
  if (N == 0)
    return;
  size_t Begin = Uses.size();
  auto All = [&](bool Used) {
    Uses.resize(Begin);
    Uses.append(N, Used);
  };
  T = T.getCanonicalType();
  if (const ArrayType *AT = T->getAsArrayTypeUnsafe()) {
    collectDropUses(Ctx, AT->getElementType(), Uses);
    if (Uses.size() - Begin != N)
      All(true);
    return;
  }
  const CXXRecordDecl *RD = T->getAsCXXRecordDecl();
  if (!RD)
    return All(false);
  if (!RD->hasDefinition())
    return All(true);
  if (RD->hasTrivialDestructor())
    return All(false);
  const auto *Spec = dyn_cast<ClassTemplateSpecializationDecl>(RD);
  const CXXDestructorDecl *Dtor = RD->getDestructor();
  if (!Spec || !Dtor || !Dtor->hasAttr<SafeCxxDropOnlyAttr>())
    return All(true);
  // The named lifetime parameters come first, then those each type template
  // argument brings, in order.
  if (auto Named = Ctx.getClassLifetimeParams(RD))
    Uses.append(Named->size(), true);
  auto Visit = [&](const TemplateArgument &Arg, auto &Self) -> void {
    if (Arg.getKind() == TemplateArgument::Type)
      collectDropUses(Ctx, Arg.getAsType(), Uses);
    else if (Arg.getKind() == TemplateArgument::Pack)
      for (const TemplateArgument &Elem : Arg.pack_elements())
        Self(Elem, Self);
  };
  for (const TemplateArgument &Arg : Spec->getTemplateArgs().asArray())
    Visit(Arg, Visit);
  if (Uses.size() - Begin != N)
    All(true);
}

/// The lifetime positions of each parameter type and of the result type in
/// \p Fingerprint, the lifetimes of a function of type \p FPT, or false if they
/// don't add up.
static bool
sliceFingerprint(const ASTContext &Ctx, const FunctionProtoType *FPT,
                 llvm::ArrayRef<LifetimeArg> Fingerprint,
                 llvm::SmallVectorImpl<llvm::ArrayRef<LifetimeArg>> &Params,
                 llvm::ArrayRef<LifetimeArg> &Result) {
  size_t Pos = 0;
  for (QualType PT : FPT->getParamTypes()) {
    unsigned N = countRegions(Ctx, PT);
    if (Pos + N > Fingerprint.size())
      return false;
    Params.push_back(Fingerprint.slice(Pos, N));
    Pos += N;
  }
  unsigned N = countRegions(Ctx, FPT->getReturnType());
  if (Pos + N != Fingerprint.size())
    return false;
  Result = Fingerprint.slice(Pos, N);
  return true;
}

/// Whether \p Ctor is the Safe C++ form of a copy constructor: a
/// non-template constructor whose first parameter is a borrow of its own
/// class and whose other parameters have default arguments.
static bool isBorrowCopyConstructor(const CXXConstructorDecl *Ctor) {
  if (!Ctor->hasOneParamOrDefaultArgs() || Ctor->getPrimaryTemplate() ||
      Ctor->getDescribedFunctionTemplate())
    return false;
  const auto *Borrow = Ctor->getParamDecl(0)->getType()->getAs<BorrowType>();
  if (!Borrow)
    return false;
  ASTContext &Ctx = Ctor->getASTContext();
  return Ctx.hasSameUnqualifiedType(Borrow->getPointeeType(),
                                    Ctx.getCanonicalTagType(Ctor->getParent()));
}

/// For each of the \p NumRegions region positions of \p DeclTy, the type of a
/// parameter of the member function \p FD as declared (or of its return
/// type), the lifetime parameter of FD's class it is, if any: one a template
/// argument of the class brought in, one written as the class's, or one of
/// the object type's in the explicit object parameter (\p IsSelf) or in the
/// class-typed parameter and result of a copy or move constructor or
/// assignment operator (the object copied from or assigned to has the same
/// type, as Self does in Rust). Empty when there are none.
static void
collectClassPositions(const ASTContext &Ctx, const FunctionDecl *FD,
                      QualType DeclTy, bool IsSelf, size_t NumRegions,
                      llvm::SmallVectorImpl<std::optional<unsigned>> &Out) {
  Out.clear();
  const auto *MD = dyn_cast_or_null<CXXMethodDecl>(FD);
  if (!MD || DeclTy.isNull() || DeclTy->isDependentType())
    return;
  const CXXRecordDecl *Class = MD->getParent();
  unsigned NumClass = Ctx.getNumClassLifetimeParams(Class);
  if (NumClass == 0)
    return;
  llvm::SmallVector<LifetimeArg, 4> Args;
  Ctx.collectLifetimeArgs(DeclTy, Args, Class);
  if (Args.size() != NumRegions)
    return;
  Out.assign(NumRegions, std::nullopt);
  bool Any = false;
  for (size_t K = 0; K < NumRegions; ++K)
    if (Args[K].getKind() == LifetimeArg::ClassParam &&
        Args[K].getIndex() < NumClass) {
      Out[K] = Args[K].getIndex();
      Any = true;
    }
  if (const auto *Ctor = dyn_cast<CXXConstructorDecl>(MD))
    IsSelf |= Ctor->isCopyOrMoveConstructor() || isBorrowCopyConstructor(Ctor);
  else
    IsSelf |= MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator();
  if (IsSelf) {
    QualType Object = DeclTy.getCanonicalType();
    if (const auto *BT = Object->getAs<BorrowType>())
      Object = BT->getPointeeType();
    else if (Object->isPointerType() || Object->isReferenceType())
      Object = Object->getPointeeType();
    const CXXRecordDecl *RD = Object->getAsCXXRecordDecl();
    if (RD && RD->getCanonicalDecl() == Class->getCanonicalDecl() &&
        NumRegions >= NumClass) {
      for (unsigned I = 0; I < NumClass; ++I)
        Out[NumRegions - NumClass + I] = I;
      Any = true;
    }
  }
  if (!Any)
    Out.clear();
}

/// collectClassPositions for the parameter \p PVD of \p FD. The parameters
/// of a closure whose call operator is not const have lifetimes of their
/// own, as those of a Rust FnMut do: the call borrows the closure mutably,
/// so a parameter with the closure's lifetime would make every argument
/// outlive the closure, and one without it cannot be kept in a capture.
static void
collectParamClassPositions(const ASTContext &Ctx, const FunctionDecl *FD,
                           const ParmVarDecl *PVD, size_t NumRegions,
                           llvm::SmallVectorImpl<std::optional<unsigned>> &Out) {
  Out.clear();
  if (const auto *MD = dyn_cast_or_null<CXXMethodDecl>(FD);
      MD && MD->getParent()->isLambda() && !MD->isConst())
    return;
  collectClassPositions(Ctx, FD, PVD->getType(),
                        PVD->isExplicitObjectParameter(), NumRegions, Out);
}

/// The member of the closure object that the variable \p L stands for in the
/// body of the lambda it is captured by; null for any other local.
static const FieldDecl *captureFieldOf(const Body &B, const Local &L) {
  const auto *MD = dyn_cast_or_null<CXXMethodDecl>(B.Function);
  if (L.K != Local::NonLocal || !L.Decl || !MD || !MD->getParent()->isLambda())
    return nullptr;
  auto Field = MD->getParent()->field_begin();
  for (const LambdaCapture &C : MD->getParent()->captures()) {
    if (Field == MD->getParent()->field_end())
      return nullptr;
    if (C.capturesVariable() && C.getCapturedVar() == L.Decl)
      return *Field;
    ++Field;
  }
  return nullptr;
}

static const FunctionLifetimeInfo *lifetimeInfoOf(const FunctionDecl *FD) {
  // A function whose declarator is still being parsed (a lambda in the
  // signature of another lambda) has no type yet.
  if (FD->getType().isNull())
    return nullptr;
  const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
  return FPT ? FPT->getLifetimeInfo() : nullptr;
}

/// The function whose lifetime parameter \p A, a FunctionParam lifetime
/// argument written in \p Start (the signature of a function, or a closure's
/// captures), names: that function, or a function it is in (a lambda's call
/// operator and captures name the lifetimes of the function that contains
/// the lambda). Each function with lifetime parameters is one level of
/// depth, as Sema::ActOnLifetimeArg counts them. Null if there is none.
static const FunctionDecl *findLifetimeBinder(const DeclContext *Start,
                                              const LifetimeArg &A) {
  unsigned Depth = A.getDepth();
  for (const DeclContext *DC = Start; DC; DC = DC->getParent()) {
    if (const auto *Fn = dyn_cast<FunctionDecl>(DC)) {
      const FunctionLifetimeInfo *Info = lifetimeInfoOf(Fn);
      if (Info && Info->getNumParams()) {
        if (Depth == 0)
          return Fn;
        --Depth;
      }
      continue;
    }
    if (const auto *RD = dyn_cast<CXXRecordDecl>(DC); RD && RD->isLambda())
      continue;
    if (!isa<BlockDecl, CapturedDecl>(DC))
      return nullptr;
  }
  return nullptr;
}

std::optional<unsigned>
RegionInference::paramUniversal(const FunctionDecl *Binder,
                                unsigned Index) const {
  if (!Binder)
    return std::nullopt;
  auto It = ParamUniversals.find({Binder->getCanonicalDecl(), Index});
  if (It == ParamUniversals.end())
    return std::nullopt;
  return It->second;
}


static QualType pointeeOf(QualType T) {
  if (T.isNull())
    return T;
  if (const auto *BT = T->getAs<BorrowType>())
    return BT->getPointeeType();
  if (T->isPointerType() || T->isReferenceType())
    return T->getPointeeType();
  return QualType();
}

//===----------------------------------------------------------------------===//
// Constraint generation
//===----------------------------------------------------------------------===//

namespace clang {
namespace safecxx {
namespace mir {

class ConstraintBuilder {
public:
  ConstraintBuilder(RegionInference &RI, const ASTContext &Ctx)
      : RI(RI), Ctx(Ctx), B(RI.B) {}

  void build();

private:
  RegionInference &RI;
  const ASTContext &Ctx;
  const Body &B;
  Location Where;

  struct PlaceInfo {
    QualType Type;
    llvm::SmallVector<RegionId, 4> Regions;
    /// The own region of each borrow dereferenced along the place.
    llvm::SmallVector<RegionId, 2> DerefRegions;
  };

  void outlives(RegionId Longer, RegionId Shorter) {
    if (Longer != Shorter)
      RI.Constraints.push_back({Longer, Shorter, Where});
  }
  void equate(RegionId A, RegionId C) {
    outlives(A, C);
    outlives(C, A);
  }
  /// Adds \p C, a constraint between the lifetimes whose regions are
  /// \p Regions; one that names another lifetime is left out.
  void constrain(const LifetimeConstraint &C,
                 llvm::ArrayRef<RegionId> Regions) {
    if (C.Longer >= Regions.size())
      return;
    if (C.Shorter == LifetimeConstraint::Static)
      outlives(Regions[C.Longer], RI.StaticRegion);
    else if (C.Shorter < Regions.size())
      outlives(Regions[C.Longer], Regions[C.Shorter]);
  }
  /// A region equal to every region of \p Object, or 'static if it has
  /// none.
  RegionId tiedTo(llvm::ArrayRef<RegionId> Object) {
    if (Object.empty())
      return RI.StaticRegion;
    RegionId R = RI.newRegion();
    for (RegionId O : Object)
      equate(R, O);
    return R;
  }

  /// The regions of a place. This may make regions, so each call counts.
  PlaceInfo placeInfo(const Place &P);
  void projectDeref(PlaceInfo &Info, bool ThroughThis);
  void projectElement(PlaceInfo &Info);
  void projectField(PlaceInfo &Info, const FieldDecl *F);
  void projectBase(PlaceInfo &Info, const CXXRecordDecl *Base);
  /// The region of a lifetime \p A in the type of a member or base class of an
  /// object with the regions \p Object.
  RegionId memberRegion(const LifetimeArg &A, llvm::ArrayRef<RegionId> Object);

  llvm::SmallVector<RegionId, 4> operandRegions(const Operand &O);
  /// Constrains a value with regions \p Src flowing into a destination of
  /// type \p DestTy with regions \p Dest.
  void flow(llvm::ArrayRef<RegionId> Src, llvm::ArrayRef<RegionId> Dest,
            llvm::ArrayRef<bool> Invariant);
  void flow(llvm::ArrayRef<RegionId> Src, const PlaceInfo &Dest);
  /// Every region of \p Src outlives every region of \p Dest.
  void flowAll(llvm::ArrayRef<RegionId> Src, llvm::ArrayRef<RegionId> Dest);
  /// For each region of \p Info, whether it is invariant.
  llvm::SmallVector<bool, 4> variance(const PlaceInfo &Info);

  void visitAssign(const Statement &S);
  void visitBorrow(const Statement &S, const PlaceInfo &Dest);
  void visitToDyn(const Operand &Object, const PlaceInfo &Dest);
  void visitAggregate(const Statement &S, const PlaceInfo &Dest);
  void visitClosure(const Rvalue &RV, const PlaceInfo &Dest,
                    llvm::ArrayRef<ASTContext::ClosureOutlives> Relations);

  class CallConstraints;
};

} // namespace mir
} // namespace safecxx
} // namespace clang

ConstraintBuilder::PlaceInfo ConstraintBuilder::placeInfo(const Place &P) {
  PlaceInfo Info;
  const Local &L = B.Locals[P.Local];
  Info.Type = L.Type;
  Info.Regions.assign(L.Regions.begin(), L.Regions.end());
  // A captured copy is part of the closure object, which the call operator
  // reaches through a borrow, as a member function does its object. A
  // variable captured by reference is reached through the shared borrow that
  // the closure holds.
  if (RI.ImplicitObject)
    if (const FieldDecl *Capture = captureFieldOf(B, L)) {
      if (!Capture->getType()->isReferenceType())
        Info.DerefRegions.push_back(RI.Universals[*RI.ImplicitObject].Region);
      else if (RI.ClosureLifetime)
        Info.DerefRegions.push_back(RI.Universals[*RI.ClosureLifetime].Region);
    }
  bool IsThis = L.K == Local::Param && !L.Decl;
  for (const Projection &Proj : P.Projections) {
    bool ThroughThis = std::exchange(IsThis, false);
    switch (Proj.K) {
    case Projection::Deref:
      projectDeref(Info, ThroughThis);
      break;
    case Projection::Subslice: {
      QualType Element;
      uint64_t Size;
      if (!Info.Type.isNull() &&
          Ctx.getSafeCxxArrayElements(Info.Type, Element, Size))
        Info.Type = Ctx.getSafeCxxSliceType(Element);
      break;
    }
    case Projection::Index:
    case Projection::ConstantIndex:
      projectElement(Info);
      break;
    case Projection::Field:
      projectField(Info, Proj.Member);
      break;
    case Projection::Base:
      projectBase(Info, Proj.BaseClass);
      break;
    }
  }
  return Info;
}

void ConstraintBuilder::projectDeref(PlaceInfo &Info, bool ThroughThis) {
  if (ThroughThis && RI.ImplicitObject)
    Info.DerefRegions.push_back(RI.Universals[*RI.ImplicitObject].Region);
  const auto *BT =
      Info.Type.isNull() ? nullptr : Info.Type->getAs<BorrowType>();
  if (BT && !Info.Regions.empty()) {
    // What a shared borrow refers to stays borrowed for as long as that
    // borrow's lifetime, however the borrow was reached: it could have
    // been copied out. A mutable one can only be used through the path.
    if (BT->getPointeeType().getCanonicalType().isConstQualified())
      Info.DerefRegions.clear();
    Info.DerefRegions.push_back(Info.Regions.front());
    Info.Regions.erase(Info.Regions.begin());
  }
  Info.Type = pointeeOf(Info.Type);
}

void ConstraintBuilder::projectElement(PlaceInfo &Info) {
  if (Info.Type.isNull())
    return;
  if (const ArrayType *AT = Info.Type->getAsArrayTypeUnsafe())
    Info.Type = AT->getElementType();
  else if (Info.Type->isSafeCxxSliceType())
    Info.Type = Ctx.getSafeCxxSliceElementType(Info.Type);
  else
    Info.Type = pointeeOf(Info.Type);
}

RegionId ConstraintBuilder::memberRegion(const LifetimeArg &A,
                                         llvm::ArrayRef<RegionId> Object) {
  if (A.getKind() == LifetimeArg::ClassParam && A.getIndex() < Object.size())
    return Object[A.getIndex()];
  if (A.getKind() == LifetimeArg::Static)
    return RI.StaticRegion;
  return tiedTo(Object);
}

void ConstraintBuilder::projectField(PlaceInfo &Info, const FieldDecl *F) {
  QualType FT = F->getType();
  Info.Type = FT;
  // A choice's storage union has no lifetime parameters of its own: its
  // payloads use the choice's, so the choice's regions pass through.
  if (F->getParent()->isChoice() && FT->isUnionType())
    return;
  // A payload in a choice's storage union is written in terms of the
  // choice's lifetime parameters.
  const auto *Owner = dyn_cast<CXXRecordDecl>(F->getParent());
  const CXXRecordDecl *LifetimeOwner = Owner;
  if (Owner && Owner->isUnion())
    if (const auto *Outer = dyn_cast<CXXRecordDecl>(Owner->getDeclContext());
        Outer && Outer->isChoice())
      LifetimeOwner = Outer;
  llvm::SmallVector<LifetimeArg, 4> Args;
  if (!FT->isDependentType())
    Ctx.collectMemberLifetimeArgs(FT, Args, LifetimeOwner);
  llvm::SmallVector<RegionId, 4> Object = std::move(Info.Regions);
  Info.Regions.clear();
  for (const LifetimeArg &A : Args) {
    // A capture of a closure that names a lifetime of the function the
    // lambda is in.
    std::optional<unsigned> U;
    if (A.getKind() == LifetimeArg::FunctionParam && Owner && Owner->isLambda())
      U = RI.paramUniversal(findLifetimeBinder(Owner, A), A.getIndex());
    Info.Regions.push_back(U ? RI.Universals[*U].Region
                             : memberRegion(A, Object));
  }
}

void ConstraintBuilder::projectBase(PlaceInfo &Info,
                                    const CXXRecordDecl *Base) {
  // The lifetimes of a base class are those its type is written with in the
  // derived class, as for a member.
  llvm::SmallVector<LifetimeArg, 4> Args;
  const CXXRecordDecl *Derived =
      Info.Type.isNull() ? nullptr : Info.Type->getAsCXXRecordDecl();
  if (Derived && Derived->hasDefinition())
    for (const CXXBaseSpecifier &BS : Derived->bases())
      if (Args.empty() &&
          declaresSameEntity(BS.getType()->getAsCXXRecordDecl(), Base))
        Ctx.collectMemberLifetimeArgs(BS.getType(), Args, Derived);
  if (unsigned N = Ctx.getNumClassLifetimeParams(Base); Args.size() != N)
    Args.assign(N, LifetimeArg::getUnbound());
  llvm::SmallVector<RegionId, 4> Object = std::move(Info.Regions);
  Info.Regions.clear();
  for (const LifetimeArg &A : Args)
    Info.Regions.push_back(memberRegion(A, Object));
  Info.Type = Ctx.getCanonicalTagType(Base);
}

llvm::SmallVector<RegionId, 4>
ConstraintBuilder::operandRegions(const Operand &O) {
  if (O.K != Operand::Constant)
    return placeInfo(O.P).Regions;
  // A constant with lifetimes (a null borrow) outlives everything.
  llvm::SmallVector<RegionId, 4> R;
  if (O.Value)
    R.append(countRegions(Ctx, O.Value->getType()), RI.StaticRegion);
  return R;
}

void ConstraintBuilder::flowAll(llvm::ArrayRef<RegionId> Src,
                                llvm::ArrayRef<RegionId> Dest) {
  for (RegionId S : Src)
    for (RegionId D : Dest)
      outlives(S, D);
}

void ConstraintBuilder::flow(llvm::ArrayRef<RegionId> Src,
                             llvm::ArrayRef<RegionId> Dest,
                             llvm::ArrayRef<bool> Invariant) {
  if (Src.size() != Dest.size()) {
    flowAll(Src, Dest);
    return;
  }
  for (size_t I = 0; I < Src.size(); ++I) {
    outlives(Src[I], Dest[I]);
    if (I < Invariant.size() && Invariant[I])
      outlives(Dest[I], Src[I]);
  }
}

llvm::SmallVector<bool, 4> ConstraintBuilder::variance(const PlaceInfo &Info) {
  llvm::SmallVector<bool, 4> Inv;
  Ctx.collectLifetimeVariance(Info.Type, Inv);
  if (Inv.size() != Info.Regions.size())
    Inv.assign(Info.Regions.size(), true);
  return Inv;
}

void ConstraintBuilder::flow(llvm::ArrayRef<RegionId> Src,
                             const PlaceInfo &Dest) {
  flow(Src, Dest.Regions, variance(Dest));
}

/// The field each operand of the aggregate \p RV initializes, when it is a
/// braced or parenthesized initialization of a class of type \p Ty that has
/// no base classes, or makes a std2::initializer_list. False when the operands
/// can't be matched to fields.
static bool aggregateFields(const Rvalue &RV, QualType Ty,
                            llvm::SmallVectorImpl<const FieldDecl *> &Fields) {
  if (const auto *List =
          dyn_cast_or_null<CXXStdInitializerListExpr>(RV.Origin)) {
    Fields.push_back(getListElements(List));
    return true;
  }
  if (Ty.isNull() || !RV.Origin ||
      !isa<InitListExpr, CXXParenListInitExpr>(RV.Origin))
    return false;
  const CXXRecordDecl *RD = Ty->getAsCXXRecordDecl();
  if (!RD || !RD->hasDefinition() || RD->isUnion() || RD->isChoice() ||
      RD->isLambda() || RD->getNumBases() != 0)
    return false;
  for (const FieldDecl *FD : RD->fields()) {
    if (FD->isUnnamedBitField())
      continue;
    if (Fields.size() == RV.Operands.size())
      break;
    Fields.push_back(FD);
  }
  return Fields.size() == RV.Operands.size();
}

void ConstraintBuilder::visitAssign(const Statement &S) {
  const Rvalue &RV = S.Value;
  PlaceInfo Dest = placeInfo(*S.Dest);
  switch (RV.K) {
  case Rvalue::Borrow:
  case Rvalue::SharedBorrow:
    visitBorrow(S, Dest);
    return;
  case Rvalue::AddressOf:
    flow(placeInfo(RV.P).Regions, Dest);
    return;
  case Rvalue::Cast:
    if (RV.Opcode == CK_SafeCxxToDyn && RV.Operands.size() == 1) {
      visitToDyn(RV.Operands[0], Dest);
      return;
    }
    [[fallthrough]];
  case Rvalue::Use:
  case Rvalue::Unary:
  case Rvalue::Binary:
    for (const Operand &O : RV.Operands)
      flow(operandRegions(O), Dest);
    return;
  case Rvalue::Aggregate:
    visitAggregate(S, Dest);
    return;
  case Rvalue::Opaque: {
    // `new T(v)` puts v where the pointer points: each lifetime of the pointer
    // is that of v in the same place.
    const auto *New = dyn_cast_or_null<CXXNewExpr>(RV.Origin);
    for (const Operand &O : RV.Operands) {
      llvm::SmallVector<RegionId, 4> Src = operandRegions(O);
      if (New && !New->isArray() && O.K != Operand::Constant &&
          Src.size() == Dest.Regions.size() &&
          Ctx.hasSameUnqualifiedType(placeInfo(O.P).Type,
                                     New->getAllocatedType()))
        flow(Src, Dest);
      else
        flowAll(Src, Dest.Regions);
    }
    return;
  }
  }
}

void ConstraintBuilder::visitBorrow(const Statement &S, const PlaceInfo &Dest) {
  const Rvalue &RV = S.Value;
  PlaceInfo Src = placeInfo(RV.P);
  // A reborrow through a borrow can't outlive that borrow.
  for (RegionId R : Src.DerefRegions)
    outlives(R, RV.LoanRegion);
  if (llvm::ArrayRef<RegionId> DestRegions = Dest.Regions;
      !DestRegions.empty()) {
    outlives(RV.LoanRegion, DestRegions.front());
    llvm::SmallVector<bool, 4> Inv = variance(Dest);
    flow(Src.Regions, DestRegions.drop_front(),
         llvm::ArrayRef<bool>(Inv).drop_front());
  }
  Loan L;
  L.P = RV.P;
  L.Mutable = RV.K == Rvalue::Borrow;
  L.TwoPhase = L.Mutable && RV.TwoPhase;
  L.Shallow = RV.Shallow;
  L.Region = RV.LoanRegion;
  L.Where = Where;
  L.Loc = RV.Origin ? RV.Origin->getExprLoc() : S.Loc;
  RI.Loans.push_back(std::move(L));
}

/// The last region of a borrow of 'dyn I' is the bound of what the object
/// borrows: every region of the object's own type outlives it. A raw
/// pointer has no region of its own.
void ConstraintBuilder::visitToDyn(const Operand &Object,
                                   const PlaceInfo &Dest) {
  llvm::SmallVector<RegionId, 4> Src = operandRegions(Object);
  size_t Own = Dest.Regions.empty() ? 0 : Dest.Regions.size() - 1;
  if (Src.size() < Own || Dest.Regions.empty()) {
    flowAll(Src, Dest.Regions);
    return;
  }
  for (size_t I = 0; I != Own; ++I)
    outlives(Src[I], Dest.Regions[I]);
  flowAll(llvm::ArrayRef<RegionId>(Src).drop_front(Own), Dest.Regions.back());
}

/// The member of a choice that holds its payloads, in which \p Payload is.
static const FieldDecl *choiceStorage(const FieldDecl *Payload,
                                      const RecordDecl *Choice) {
  const FieldDecl *Storage = nullptr;
  for (const FieldDecl *FD : Choice->fields())
    if (FD->getType()->getAsCXXRecordDecl() == Payload->getParent())
      Storage = FD;
  return Storage;
}

void ConstraintBuilder::visitAggregate(const Statement &S,
                                       const PlaceInfo &Dest) {
  const Rvalue &RV = S.Value;
  // Array elements have the array's regions.
  if (!Dest.Type.isNull() && Dest.Type->isArrayType()) {
    for (const Operand &O : RV.Operands)
      flow(operandRegions(O), Dest);
    return;
  }
  // The initializers of a class without bases are its fields in order:
  // each flows into the regions its field has in the object.
  llvm::SmallVector<const FieldDecl *, 4> Fields;
  if (aggregateFields(RV, Dest.Type, Fields)) {
    for (size_t I = 0; I < RV.Operands.size(); ++I)
      flow(operandRegions(RV.Operands[I]),
           placeInfo(S.Dest->project(Projection::field(Fields[I]))));
    return;
  }
  // A choice built from an alternative: the payload flows into the regions
  // its storage member has in the choice.
  if (const auto *CE = dyn_cast_or_null<SafeCxxChoiceExpr>(RV.Origin);
      CE && RV.Operands.size() == 1 && CE->getAlternative() &&
      CE->getAlternative()->getStorageField()) {
    const FieldDecl *Payload = CE->getAlternative()->getStorageField();
    if (const FieldDecl *Storage =
            choiceStorage(Payload, CE->getAlternative()->getParent())) {
      flow(operandRegions(RV.Operands[0]),
           placeInfo(S.Dest->project(Projection::field(Storage))
                         .project(Projection::field(Payload))));
      return;
    }
  }
  if (const auto *LE = dyn_cast_or_null<LambdaExpr>(RV.Origin))
    if (auto It = Ctx.SafeCxxClosureOutlives.find(LE->getLambdaClass());
        It != Ctx.SafeCxxClosureOutlives.end()) {
      visitClosure(RV, Dest, It->second);
      return;
    }
  // Otherwise (a lambda's captures, a class with bases) the operands don't
  // record which lifetime parameters they map onto. What is behind a mutable
  // borrow can be given a value with any of the object's lifetimes, so those
  // outlive the lifetimes that are invariant there.
  for (const Operand &O : RV.Operands) {
    llvm::SmallVector<RegionId, 4> Src = operandRegions(O);
    flowAll(Src, Dest.Regions);
    if (O.K == Operand::Constant)
      continue;
    llvm::SmallVector<bool, 4> Inv;
    Ctx.collectLifetimeVariance(placeInfo(O.P).Type, Inv);
    for (size_t I = 0; I < Src.size() && I < Inv.size(); ++I)
      if (Inv[I])
        flowAll(Dest.Regions, Src[I]);
  }
}

/// The captures of a lambda outlive the closure, and are related as its body
/// needs, which \p Relations says.
void ConstraintBuilder::visitClosure(
    const Rvalue &RV, const PlaceInfo &Dest,
    llvm::ArrayRef<ASTContext::ClosureOutlives> Relations) {
  using ClosureOutlives = ASTContext::ClosureOutlives;
  for (const Operand &O : RV.Operands)
    flowAll(operandRegions(O), Dest.Regions);
  auto RegionOf = [&](unsigned Capture, unsigned Position,
                      unsigned Positions) -> std::optional<RegionId> {
    if (Capture == ClosureOutlives::Static)
      return RI.StaticRegion;
    if (Capture == ClosureOutlives::Closure)
      return Dest.Regions.empty() ? std::nullopt
                                  : std::optional(Dest.Regions.front());
    if (Capture >= RV.Operands.size())
      return std::nullopt;
    // A capture by reference is a borrow of the variable.
    llvm::SmallVector<RegionId, 4> Regions =
        operandRegions(RV.Operands[Capture]);
    if (Regions.size() < Positions)
      return std::nullopt;
    return Regions[Regions.size() - Positions + Position];
  };
  for (const ClosureOutlives &C : Relations) {
    std::optional<RegionId> Longer =
        RegionOf(C.LongerCapture, C.LongerPosition, C.LongerPositions);
    std::optional<RegionId> Shorter =
        RegionOf(C.ShorterCapture, C.ShorterPosition, C.ShorterPositions);
    if (Longer && Shorter)
      outlives(*Longer, *Shorter);
  }
}

/// The number of leading arguments of a call that aren't in the callee's
/// parameter list (the object argument of a member call).
static unsigned objectArgumentCount(const Statement &S) {
  if (!S.Origin || S.Args.empty())
    return 0;
  if (const auto *MCE = dyn_cast<CXXMemberCallExpr>(S.Origin))
    return MCE->getImplicitObjectArgument() ? 1 : 0;
  if (const auto *OCE = dyn_cast<CXXOperatorCallExpr>(S.Origin))
    if (const auto *M = dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee()))
      return M->isImplicitObjectMemberFunction() ? 1 : 0;
  return 0;
}

/// The constraints of one call: the callee's signature with its lifetimes
/// replaced by regions, met by the regions of the arguments and the result.
class ConstraintBuilder::CallConstraints {
public:
  CallConstraints(ConstraintBuilder &CB, const Statement &S);
  void add();

private:
  ConstraintBuilder &CB;
  RegionInference &RI;
  const ASTContext &Ctx;
  const Statement &S;
  const FunctionProtoType *FPT;
  const FunctionLifetimeInfo *Info;
  const CXXMethodDecl *CalleeMD;
  bool IsCtor;
  /// The number of arguments that come before the callee's parameters.
  unsigned Offset;
  std::optional<PlaceInfo> Dest;
  llvm::SmallVector<llvm::SmallVector<RegionId, 4>, 4> ArgRegions;

  /// The lifetimes of the callee's type, and those of each parameter and of
  /// the result.
  llvm::SmallVector<LifetimeArg, 8> Fingerprint;
  llvm::SmallVector<llvm::ArrayRef<LifetimeArg>, 4> ParamArgs;
  llvm::ArrayRef<LifetimeArg> ResultArgs;

  /// The regions of the callee's lifetime parameters and of its class's.
  llvm::SmallVector<RegionId, 4> Params;
  llvm::SmallVector<RegionId, 4> ClassRegions;
  /// The regions of the lifetimes of functions that the call can't see.
  llvm::SmallDenseMap<std::pair<unsigned, unsigned>, RegionId, 2> Foreign;

  using Positions = llvm::SmallVector<std::optional<unsigned>, 4>;

  llvm::ArrayRef<LifetimeConstraint> declaredConstraints() const {
    return Info ? Info->getConstraints() : llvm::ArrayRef<LifetimeConstraint>();
  }
  /// The regions of every argument flow into the destination.
  void flowEverything();
  bool addBuiltin();
  bool sliceSignature();
  void instantiateParams();
  void findClassRegions();
  void instantiateClassParams();
  void relateParamsToClass();
  void passArguments();
  void returnResult();
  void requireWellFormed(QualType T,
                         llvm::ArrayRef<std::optional<RegionId>> At);
  RegionId foreignRegion(const LifetimeArg &A);
  /// The region that stands for the lifetime \p A of the signature, if any.
  std::optional<RegionId> map(const LifetimeArg &A);
  /// The same for the lifetime \p A at position \p K of a type whose
  /// positions \p ClassPositions says are the class's lifetime parameters.
  std::optional<RegionId> mapAt(const LifetimeArg &A, size_t K,
                                const Positions &ClassPositions);
};

ConstraintBuilder::CallConstraints::CallConstraints(ConstraintBuilder &CB,
                                                    const Statement &S)
    : CB(CB), RI(CB.RI), Ctx(CB.Ctx), S(S), FPT(S.CalleeType),
      Info(FPT ? FPT->getLifetimeInfo() : nullptr),
      CalleeMD(dyn_cast_or_null<CXXMethodDecl>(S.Callee)),
      IsCtor(isa_and_nonnull<CXXConstructorDecl>(S.Callee)),
      Offset(objectArgumentCount(S)) {
  if (S.Dest)
    Dest = CB.placeInfo(*S.Dest);
  for (const Operand &O : S.Args)
    ArgRegions.push_back(CB.operandRegions(O));
}

void ConstraintBuilder::CallConstraints::add() {
  if (addBuiltin())
    return;
  if (!FPT || !sliceSignature()) {
    flowEverything();
    return;
  }
  instantiateParams();
  findClassRegions();
  relateParamsToClass();
  passArguments();
  if (!IsCtor)
    returnResult();
}

void ConstraintBuilder::CallConstraints::flowEverything() {
  if (Dest)
    for (const auto &R : ArgRegions)
      CB.flowAll(R, Dest->Regions);
}

/// The lifetimes of these builtins are not in a signature. __slice_pointer(p,
/// n) points to the elements p points to and __rel_read(p) is the object p
/// points to: their results have the regions of p, position for position.
/// __rel_write(p, v) puts v there.
bool ConstraintBuilder::CallConstraints::addBuiltin() {
  unsigned Builtin = S.Callee ? S.Callee->getBuiltinID() : 0;
  if ((Builtin == Builtin::BI__slice_pointer ||
       Builtin == Builtin::BI__rel_read) &&
      Dest && !ArgRegions.empty() &&
      ArgRegions.front().size() == Dest->Regions.size()) {
    CB.flow(ArgRegions.front(), *Dest);
    return true;
  }
  if (Builtin == Builtin::BI__rel_write && ArgRegions.size() == 2 &&
      ArgRegions[0].size() == ArgRegions[1].size()) {
    for (auto [To, From] : llvm::zip(ArgRegions[0], ArgRegions[1]))
      CB.outlives(From, To);
    return true;
  }
  return false;
}

bool ConstraintBuilder::CallConstraints::sliceSignature() {
  if (Info) {
    Fingerprint.assign(Info->getArgs().begin(), Info->getArgs().end());
  } else {
    // A signature without a lifetime parameterization has every lifetime
    // unbound: only the class's lifetime parameters relate its positions.
    unsigned Total = countRegions(Ctx, FPT->getReturnType());
    for (QualType PT : FPT->getParamTypes())
      Total += countRegions(Ctx, PT);
    Fingerprint.assign(Total, LifetimeArg::getUnbound());
  }
  return sliceFingerprint(Ctx, FPT, Fingerprint, ParamArgs, ResultArgs);
}

/// Each call instantiates the callee's lifetime parameters afresh.
void ConstraintBuilder::CallConstraints::instantiateParams() {
  for (unsigned I = 0, N = Info ? Info->getNumParams() : 0; I < N; ++I)
    Params.push_back(RI.newRegion());
  for (const LifetimeConstraint &C : declaredConstraints())
    CB.constrain(C, Params);
}

/// The class's lifetime parameters, for a constructor or member function:
/// the regions of the object constructed or called on.
void ConstraintBuilder::CallConstraints::findClassRegions() {
  if (IsCtor && Dest)
    ClassRegions = Dest->Regions;
  else if (Offset)
    ClassRegions = ArgRegions.front();
  else if (CalleeMD && CalleeMD->isExplicitObjectMemberFunction() &&
           !ArgRegions.empty()) {
    // The object is what the explicit object argument borrows or is.
    llvm::ArrayRef<RegionId> Object = ArgRegions.front();
    unsigned N = Ctx.getNumClassLifetimeParams(CalleeMD->getParent());
    if (Object.size() >= N)
      ClassRegions.assign(Object.end() - N, Object.end());
  }
  if (ClassRegions.empty())
    instantiateClassParams();
}

/// Without an object (a static member function, or a function pointer
/// whose type names the lifetimes of the class it is a member of), each
/// class lifetime parameter is instantiated afresh for the call, as a
/// function's own are: every position that names it gets the same region,
/// so the arguments are related to one another through it.
void ConstraintBuilder::CallConstraints::instantiateClassParams() {
  const CXXRecordDecl *Class =
      CalleeMD && !IsCtor ? CalleeMD->getParent() : nullptr;
  unsigned NumClass = Class ? Ctx.getNumClassLifetimeParams(Class) : 0;
  unsigned N = NumClass;
  for (const LifetimeArg &A : Fingerprint)
    if (A.getKind() == LifetimeArg::ClassParam)
      N = std::max(N, A.getIndex() + 1);
  for (unsigned I = 0; I < N; ++I)
    ClassRegions.push_back(RI.newRegion());
  if (Class && NumClass == N)
    for (const LifetimeConstraint &C : Ctx.getClassLifetimeOutlives(Class))
      CB.constrain(C, ClassRegions);
}

void ConstraintBuilder::CallConstraints::relateParamsToClass() {
  for (const LifetimeConstraint &C : declaredConstraints())
    if (LifetimeConstraint::isClassParam(C.Shorter) &&
        C.Longer < Params.size() &&
        LifetimeConstraint::classParamIndex(C.Shorter) < ClassRegions.size())
      CB.outlives(Params[C.Longer],
                  ClassRegions[LifetimeConstraint::classParamIndex(C.Shorter)]);

  // Where a parameter's type shows both a lifetime parameter of the callee
  // and a class lifetime for one position, the lifetime parameter stands for
  // the class lifetime everywhere in the signature, as it does when the
  // callee's body is checked.
  if (!S.Callee || ClassRegions.empty())
    return;
  for (size_t I = 0; I < ParamArgs.size() && I < S.Callee->getNumParams();
       ++I) {
    Positions ClassPositions;
    collectParamClassPositions(Ctx, S.Callee, S.Callee->getParamDecl(I),
                               ParamArgs[I].size(), ClassPositions);
    for (size_t K = 0; K < ClassPositions.size(); ++K) {
      const LifetimeArg &A = ParamArgs[I][K];
      if (ClassPositions[K] && *ClassPositions[K] < ClassRegions.size() &&
          A.getKind() == LifetimeArg::FunctionParam && A.getDepth() == 0 &&
          A.getIndex() < Params.size())
        CB.equate(Params[A.getIndex()], ClassRegions[*ClassPositions[K]]);
    }
  }
}

/// The region of a lifetime of a function that the call can't see, which the
/// signature of a lambda written in it names. The body holds for any lifetimes
/// that meet that function's constraints, so each stands for one of the call's;
/// it is also that of anything the lambda captured with it.
RegionId
ConstraintBuilder::CallConstraints::foreignRegion(const LifetimeArg &A) {
  auto [It, New] =
      Foreign.try_emplace({A.getDepth(), A.getIndex()}, RI.StaticRegion);
  if (!New)
    return It->second;
  const FunctionDecl *Binder =
      S.Callee ? findLifetimeBinder(S.Callee, A) : nullptr;
  const FunctionLifetimeInfo *Outer = Binder ? lifetimeInfoOf(Binder) : nullptr;
  if (Outer && !Outer->getConstraints().empty())
    return It->second;
  RegionId R = It->second = RI.newRegion();
  if (CalleeMD && CalleeMD->getParent()->isLambda())
    for (RegionId C : ClassRegions)
      CB.equate(R, C);
  return R;
}

std::optional<RegionId>
ConstraintBuilder::CallConstraints::map(const LifetimeArg &A) {
  switch (A.getKind()) {
  case LifetimeArg::FunctionParam:
    if (A.getDepth() == 0 && A.getIndex() < Params.size())
      return Params[A.getIndex()];
    // A lifetime of the function the callee (a lambda's call operator) is
    // in: the caller's own, or one the caller sees from where it is.
    if (S.Callee)
      if (const FunctionDecl *Binder = findLifetimeBinder(S.Callee, A);
          Binder && !declaresSameEntity(Binder, S.Callee))
        if (std::optional<unsigned> U = RI.paramUniversal(Binder, A.getIndex()))
          return RI.Universals[*U].Region;
    return foreignRegion(A);
  case LifetimeArg::ClassParam:
    if (A.getIndex() < ClassRegions.size())
      return ClassRegions[A.getIndex()];
    return std::nullopt;
  case LifetimeArg::Static:
    return RI.StaticRegion;
  default:
    return std::nullopt;
  }
}

std::optional<RegionId>
ConstraintBuilder::CallConstraints::mapAt(const LifetimeArg &A, size_t K,
                                          const Positions &ClassPositions) {
  if (K < ClassPositions.size() && ClassPositions[K] &&
      *ClassPositions[K] < ClassRegions.size())
    return ClassRegions[*ClassPositions[K]];
  return map(A);
}

/// The callee's body relies on what the types of its parameters and result
/// imply (what a borrow refers to outlives it; a class's where-clause), so
/// the call meets it, as Rust's well-formedness of the instantiated
/// signature. An unnamed position has the region of the value there.
void ConstraintBuilder::CallConstraints::requireWellFormed(
    QualType T, llvm::ArrayRef<std::optional<RegionId>> At) {
  llvm::SmallVector<LifetimeConstraint, 4> Outlives;
  unsigned Pos = 0;
  Ctx.collectLifetimeOutlives(T, Pos, Outlives);
  if (Pos != At.size())
    return;
  for (const LifetimeConstraint &C : Outlives) {
    if (!At[C.Longer])
      continue;
    if (C.Shorter == LifetimeConstraint::Static)
      CB.outlives(*At[C.Longer], RI.StaticRegion);
    else if (At[C.Shorter])
      CB.outlives(*At[C.Longer], *At[C.Shorter]);
  }
}

/// Arguments outlive the parameters they're passed to.
void ConstraintBuilder::CallConstraints::passArguments() {
  for (size_t I = 0; I < ParamArgs.size(); ++I) {
    if (Offset + I >= ArgRegions.size())
      break;
    llvm::ArrayRef<RegionId> Arg = ArgRegions[Offset + I];
    llvm::ArrayRef<LifetimeArg> Formal = ParamArgs[I];
    llvm::SmallVector<bool, 4> Inv;
    Ctx.collectLifetimeVariance(FPT->getParamType(I), Inv);
    Positions ClassPositions;
    if (S.Callee && I < S.Callee->getNumParams())
      collectParamClassPositions(Ctx, S.Callee, S.Callee->getParamDecl(I),
                                 Formal.size(), ClassPositions);
    llvm::SmallVector<std::optional<RegionId>, 4> At(Formal.size());
    for (size_t K = 0; K < Formal.size() && K < Arg.size(); ++K) {
      std::optional<RegionId> R = mapAt(Formal[K], K, ClassPositions);
      At[K] = R.value_or(Arg[K]);
      if (!R) {
        // A constructor may store an argument whose lifetime names nothing
        // anywhere in the object.
        if (IsCtor && Dest)
          CB.flowAll(Arg[K], Dest->Regions);
        continue;
      }
      CB.outlives(Arg[K], *R);
      if (K < Inv.size() && Inv[K])
        CB.outlives(*R, Arg[K]);
    }
    requireWellFormed(FPT->getParamType(I), At);
    if (IsCtor && Dest && Arg.size() > Formal.size())
      CB.flowAll(Arg.drop_front(Formal.size()), Dest->Regions);
  }
  // A constructor's result is the object: its regions are the class's
  // lifetime parameters, which the parameters name. Arguments without a
  // parameter (variadic) may be stored anywhere.
  if (IsCtor && Dest)
    for (size_t I = Offset + ParamArgs.size(); I < ArgRegions.size(); ++I)
      CB.flowAll(ArgRegions[I], Dest->Regions);
}

/// The result's lifetimes are outlived by the parameters they name. A
/// result lifetime that names none (elision failed) may come from any
/// argument.
void ConstraintBuilder::CallConstraints::returnResult() {
  Positions ClassPositions;
  if (S.Callee)
    collectClassPositions(Ctx, S.Callee, S.Callee->getReturnType(),
                          /*IsSelf=*/false, ResultArgs.size(), ClassPositions);
  llvm::SmallVector<std::optional<RegionId>, 4> At;
  for (size_t K = 0; K < ResultArgs.size(); ++K)
    At.push_back(mapAt(ResultArgs[K], K, ClassPositions));
  requireWellFormed(FPT->getReturnType(), At);
  if (!Dest)
    return;
  llvm::ArrayRef<RegionId> DestRegions = Dest->Regions;
  if (DestRegions.size() != ResultArgs.size()) {
    flowEverything();
    return;
  }
  llvm::SmallVector<bool, 4> Inv;
  Ctx.collectLifetimeVariance(FPT->getReturnType(), Inv);
  for (size_t K = 0; K < ResultArgs.size(); ++K) {
    if (!At[K]) {
      for (const auto &A : ArgRegions)
        CB.flowAll(A, DestRegions[K]);
      continue;
    }
    CB.outlives(*At[K], DestRegions[K]);
    if (K < Inv.size() && Inv[K])
      CB.outlives(DestRegions[K], *At[K]);
  }
}

void ConstraintBuilder::build() {
  for (BlockId BB = 0; BB < B.Blocks.size(); ++BB) {
    const BasicBlock &Block = B.Blocks[BB];
    for (unsigned I = 0; I < Block.Statements.size(); ++I) {
      Where = {BB, I};
      const Statement &S = Block.Statements[I];
      if (S.K == Statement::Assign && S.Dest)
        visitAssign(S);
      else if (S.K == Statement::Call)
        CallConstraints(*this, S).add();
    }
  }
}

//===----------------------------------------------------------------------===//
// Regions of the signature
//===----------------------------------------------------------------------===//

namespace clang {
namespace safecxx {
namespace mir {

/// Makes the universal regions of a body, one for each lifetime of its
/// signature, ties the regions of the signature's locals to them, and adds the
/// constraints that the signature and the types of the locals state. The order
/// in which regions are made is visible in the dump.
class UniversalRegionBuilder {
public:
  explicit UniversalRegionBuilder(RegionInference &RI);
  void build();

private:
  RegionInference &RI;
  const ASTContext &Ctx;
  const Body &B;
  const FunctionDecl *FD;
  const FunctionProtoType *FPT;
  const FunctionLifetimeInfo *Info;
  const CXXMethodDecl *MD;
  /// Static members name the class's lifetimes too, as associated functions
  /// of an `impl<'a> C<'a>` do in Rust.
  const CXXRecordDecl *Class;

  /// Where the universal regions of the function's lifetime parameters begin,
  /// and those of the class's begin and end.
  unsigned FirstFunctionParam = 0, FirstClassParam = 0, EndClassParam = 0;
  /// 'First : Second' between universal regions: implied bounds, and those the
  /// functions a lambda is in declare.
  using Outlives = std::pair<unsigned, unsigned>;
  llvm::SmallVector<Outlives, 8> Implied;
  llvm::SmallVector<Outlives, 4> EnclosingDeclared;
  /// The lifetimes of each parameter's type and of the result's.
  llvm::SmallVector<llvm::ArrayRef<LifetimeArg>, 4> ParamArgs;
  llvm::ArrayRef<LifetimeArg> ResultArgs;
  /// The universal region of the class lifetime that a lifetime parameter of
  /// the function is.
  llvm::SmallDenseMap<unsigned, unsigned, 4> ClassLifetimeOfParam;
  /// The regions of the signature's locals, and the universal region of each.
  struct Binding {
    RegionId Local;
    unsigned Universal;
  };
  llvm::SmallVector<Binding, 8> Bindings;
  /// Whether the captures of a closure have lifetimes of their own.
  bool TellCapturesApart = false;

  /// A local of the signature.
  struct SignatureLocal {
    const Local &L;
    /// The lifetimes its type is written with.
    llvm::SmallVector<LifetimeArg, 4> Args;
    /// The lifetime parameter of the class that each position is, if any.
    llvm::SmallVector<std::optional<unsigned>, 4> ClassPositions;
    bool IsThis = false;
    /// The closure's member, for a captured variable.
    const FieldDecl *Capture = nullptr;
    /// How a diagnostic names a lifetime of it.
    std::string LifetimeName;
  };

  unsigned addUniversal(UniversalRegion::Kind K, unsigned Index,
                        std::string Name) {
    RI.Universals.push_back({K, Index, 0, std::move(Name)});
    return RI.Universals.size() - 1;
  }
  std::optional<unsigned> classUniversal(unsigned Index) const {
    if (FirstClassParam + Index < EndClassParam)
      return FirstClassParam + Index;
    return std::nullopt;
  }
  static bool isSignatureLocal(const Local &L) {
    return L.K == Local::Return || L.K == Local::Param ||
           L.K == Local::NonLocal;
  }

  void addParams(const FunctionDecl *Fn, const FunctionLifetimeInfo *Lifetimes,
                 UniversalRegion::Kind K);
  void addClassParams();
  void addEnclosingParams();
  void findClassLifetimesOfParams();
  void addImplicitObject();
  SignatureLocal describe(const Local &L) const;
  std::optional<unsigned> universalAt(const SignatureLocal &SL, size_t K);
  void bindLocal(const Local &L);
  void addStaticMemberBounds();
  void nameTheRest();
  void createRegions();
  void addSignatureConstraints();
  void addLocalConstraints();
};

} // namespace mir
} // namespace safecxx
} // namespace clang

UniversalRegionBuilder::UniversalRegionBuilder(RegionInference &RI)
    : RI(RI), Ctx(RI.Ctx), B(RI.B), FD(B.Function),
      FPT(FD ? FD->getType()->getAs<FunctionProtoType>() : nullptr),
      Info(FPT ? FPT->getLifetimeInfo() : nullptr),
      MD(dyn_cast_or_null<CXXMethodDecl>(FD)),
      Class(MD ? MD->getParent() : nullptr) {}

void UniversalRegionBuilder::build() {
  // The universal regions with a name of their own, then one per position
  // that names nothing.
  addUniversal(UniversalRegion::Static, 0, "/static");
  FirstFunctionParam = RI.Universals.size();
  if (Info)
    addParams(FD, Info, UniversalRegion::FunctionParam);
  addClassParams();
  addEnclosingParams();
  if (Info &&
      !sliceFingerprint(Ctx, FPT, Info->getArgs(), ParamArgs, ResultArgs)) {
    ParamArgs.clear();
    ResultArgs = {};
  }
  findClassLifetimesOfParams();
  addImplicitObject();
  for (const Local &L : B.Locals)
    if (!L.Regions.empty() && isSignatureLocal(L))
      bindLocal(L);
  addStaticMemberBounds();
  nameTheRest();

  createRegions();
  addSignatureConstraints();
  addLocalConstraints();
}

static std::string lifetimeName(const IdentifierInfo *II) {
  return II ? "/" + II->getName().str() : std::string();
}

void UniversalRegionBuilder::addParams(const FunctionDecl *Fn,
                                       const FunctionLifetimeInfo *Lifetimes,
                                       UniversalRegion::Kind K) {
  for (unsigned I = 0; I < Lifetimes->getNumParams(); ++I)
    RI.ParamUniversals[{Fn->getCanonicalDecl(), I}] =
        addUniversal(K, I, lifetimeName(Lifetimes->getParamName(I)));
}

void UniversalRegionBuilder::addClassParams() {
  FirstClassParam = RI.Universals.size();
  if (Class) {
    std::optional<ArrayRef<const IdentifierInfo *>> Names =
        Ctx.getClassLifetimeParams(Class);
    for (unsigned I = 0, N = Ctx.getNumClassLifetimeParams(Class); I < N; ++I)
      addUniversal(
          UniversalRegion::ClassParam, I,
          lifetimeName(Names && I < Names->size() ? (*Names)[I] : nullptr));
  }
  EndClassParam = RI.Universals.size();
}

/// The lifetime parameters of the functions a lambda is in, with the
/// constraints those functions declare between them.
void UniversalRegionBuilder::addEnclosingParams() {
  for (const DeclContext *DC = FD ? FD->getParent() : nullptr; DC;
       DC = DC->getParent()) {
    const auto *Outer = dyn_cast<FunctionDecl>(DC);
    if (!Outer) {
      if (const auto *RD = dyn_cast<CXXRecordDecl>(DC);
          (RD && RD->isLambda()) || isa<BlockDecl, CapturedDecl>(DC))
        continue;
      return;
    }
    const FunctionLifetimeInfo *OuterInfo = lifetimeInfoOf(Outer);
    if (!OuterInfo || !OuterInfo->getNumParams())
      continue;
    unsigned First = RI.Universals.size();
    addParams(Outer, OuterInfo, UniversalRegion::EnclosingParam);
    // A closure doesn't see the lifetimes of the class its function is a
    // member of, so it can't rely on a bound by one.
    for (const LifetimeConstraint &C : OuterInfo->getConstraints())
      if (C.Longer < OuterInfo->getNumParams() &&
          !LifetimeConstraint::isClassParam(C.Shorter))
        EnclosingDeclared.push_back(
            {First + C.Longer,
             C.Shorter == LifetimeConstraint::Static ? 0 : First + C.Shorter});
  }
}

/// A lifetime that a template argument brings into the class is a class
/// lifetime where it appears through the type of self, and a lifetime
/// parameter of the function in the signature's own arguments. They are
/// one lifetime: where a parameter's type shows both for a position, the
/// function parameter stands for the class lifetime everywhere in the
/// signature (the item type of an iterator held in self).
void UniversalRegionBuilder::findClassLifetimesOfParams() {
  for (const Local &L : B.Locals) {
    const auto *PVD = dyn_cast_or_null<ParmVarDecl>(L.Decl);
    if (L.K != Local::Param || !PVD || L.Regions.empty())
      continue;
    unsigned Index = PVD->getFunctionScopeIndex();
    if (Index >= ParamArgs.size() ||
        ParamArgs[Index].size() != L.Regions.size())
      continue;
    llvm::SmallVector<std::optional<unsigned>, 4> Positions;
    collectParamClassPositions(Ctx, FD, PVD, L.Regions.size(), Positions);
    for (size_t K = 0; K < Positions.size(); ++K) {
      const LifetimeArg &A = ParamArgs[Index][K];
      if (!Positions[K] || A.getKind() != LifetimeArg::FunctionParam ||
          A.getDepth() != 0)
        continue;
      if (std::optional<unsigned> U = classUniversal(*Positions[K]))
        ClassLifetimeOfParam.try_emplace(A.getIndex(), *U);
    }
  }
}

/// The lifetime of the borrow through which a member function reaches its
/// object, or a closure's body the closure.
void UniversalRegionBuilder::addImplicitObject() {
  bool IsClosure = Class && Class->isLambda() && Class->capture_size() != 0;
  if (!IsClosure &&
      (!MD || Class->isLambda() || !MD->isImplicitObjectMemberFunction()))
    return;
  // What the object holds outlives it.
  RI.ImplicitObject = addUniversal(UniversalRegion::Unrelated, 0,
                                   IsClosure ? "the lifetime of the closure"
                                             : "the lifetime of '*this'");
  unsigned End = IsClosure ? *RI.ImplicitObject : EndClassParam;
  for (unsigned U = FirstClassParam; U != End; ++U)
    Implied.push_back({U, *RI.ImplicitObject});
  if (IsClosure && FirstClassParam != EndClassParam)
    RI.ClosureLifetime = FirstClassParam;
  // The creator of a closure whose call operator is a template doesn't see what
  // the body relies on, so there the captures share the closure's lifetime.
  TellCapturesApart = RI.ClosureLifetime && !Class->isGenericLambda();
}

UniversalRegionBuilder::SignatureLocal
UniversalRegionBuilder::describe(const Local &L) const {
  SignatureLocal SL{L, {}, {}, false, nullptr, {}};
  SL.LifetimeName = "the lifetime of " +
                    (L.K == Local::Return ? std::string("the return value")
                     : L.Decl ? "'" + L.Decl->getNameAsString() + "'"
                              : std::string("'this'"));
  // A captured variable has the lifetimes of the closure's member; any other
  // variable from outside the function is static.
  SL.Capture = captureFieldOf(B, L);
  if (SL.Capture) {
    Ctx.collectMemberLifetimeArgs(SL.Capture->getType().getNonReferenceType(),
                                  SL.Args, Class);
    return SL;
  }
  if (L.K == Local::Return) {
    SL.Args.assign(ResultArgs.begin(), ResultArgs.end());
    if (FD)
      collectClassPositions(Ctx, FD, FD->getReturnType(), /*IsSelf=*/false,
                            L.Regions.size(), SL.ClassPositions);
    return SL;
  }
  if (L.K != Local::Param)
    return SL;
  const auto *PVD = dyn_cast_or_null<ParmVarDecl>(L.Decl);
  if (!PVD) {
    SL.IsThis = true;
    return SL;
  }
  if (unsigned Index = PVD->getFunctionScopeIndex(); Index < ParamArgs.size())
    SL.Args.assign(ParamArgs[Index].begin(), ParamArgs[Index].end());
  collectParamClassPositions(Ctx, FD, PVD, L.Regions.size(), SL.ClassPositions);
  return SL;
}

/// The universal region that position \p K of \p SL names, or none.
std::optional<unsigned>
UniversalRegionBuilder::universalAt(const SignatureLocal &SL, size_t K) {
  if (SL.L.K == Local::NonLocal && !SL.Capture)
    return 0;
  if (SL.IsThis)
    return classUniversal(K);
  if (K < SL.ClassPositions.size() && SL.ClassPositions[K])
    if (std::optional<unsigned> U = classUniversal(*SL.ClassPositions[K]))
      return U;
  if (SL.Args.size() != SL.L.Regions.size())
    return std::nullopt;

  const LifetimeArg &A = SL.Args[K];
  switch (A.getKind()) {
  case LifetimeArg::Static:
    return 0;
  case LifetimeArg::FunctionParam: {
    if (!SL.Capture && A.getDepth() == 0)
      if (auto It = ClassLifetimeOfParam.find(A.getIndex());
          It != ClassLifetimeOfParam.end())
        return It->second;
    const DeclContext *Start = FD;
    if (SL.Capture)
      Start = Class;
    return RI.paramUniversal(findLifetimeBinder(Start, A), A.getIndex());
  }
  case LifetimeArg::ClassParam: {
    if (!SL.Capture || !TellCapturesApart)
      return classUniversal(A.getIndex());
    // Each is known only to outlive the closure's own.
    unsigned U = addUniversal(UniversalRegion::Unrelated, 0, SL.LifetimeName);
    RI.CaptureUniversals[U] = {unsigned(SL.Capture->getFieldIndex()),
                               unsigned(K), unsigned(SL.L.Regions.size())};
    Implied.push_back({U, *RI.ClosureLifetime});
    return U;
  }
  default:
    return std::nullopt;
  }
}

void UniversalRegionBuilder::bindLocal(const Local &L) {
  SignatureLocal SL = describe(L);
  size_t FirstBinding = Bindings.size();
  for (size_t K = 0; K < L.Regions.size(); ++K) {
    std::optional<unsigned> U = universalAt(SL, K);
    if (!U)
      U = addUniversal(UniversalRegion::Unrelated, 0, SL.LifetimeName);
    // What a closure holds is named by the capture that holds it.
    if (RI.Universals[*U].Name.empty() && !(SL.IsThis && Class->isLambda()))
      RI.Universals[*U].Name = SL.LifetimeName;
    Bindings.push_back({L.Regions[K], *U});
  }
  if (L.K == Local::NonLocal)
    return;
  // Implied bounds: what a borrow of the signature refers to outlives it.
  llvm::SmallVector<LifetimeConstraint, 4> Bounds;
  unsigned Pos = 0;
  Ctx.collectLifetimeOutlives(L.Type, Pos, Bounds);
  if (Pos != L.Regions.size())
    return;
  for (const LifetimeConstraint &C : Bounds) {
    unsigned Longer = Bindings[FirstBinding + C.Longer].Universal;
    unsigned Shorter = C.Shorter == LifetimeConstraint::Static
                           ? 0
                           : Bindings[FirstBinding + C.Shorter].Universal;
    if (Longer != Shorter)
      Implied.push_back({Longer, Shorter});
  }
}

/// A static member function has no object parameter whose type would relate
/// the class's lifetimes. Its callers meet the class's constraints all the
/// same (ConstraintBuilder::CallConstraints).
void UniversalRegionBuilder::addStaticMemberBounds() {
  if (!MD || !MD->isStatic())
    return;
  for (const LifetimeConstraint &C : Ctx.getClassLifetimeOutlives(Class)) {
    std::optional<unsigned> Longer = classUniversal(C.Longer);
    std::optional<unsigned> Shorter =
        C.Shorter == LifetimeConstraint::Static ? 0 : classUniversal(C.Shorter);
    if (Longer && Shorter)
      Implied.push_back({*Longer, *Shorter});
  }
}

void UniversalRegionBuilder::nameTheRest() {
  for (UniversalRegion &U : RI.Universals) {
    if (!U.Name.empty())
      continue;
    if (RI.ClosureLifetime && &U == &RI.Universals[*RI.ClosureLifetime])
      U.Name = "the lifetime of what the closure captured";
    else if (U.K == UniversalRegion::ClassParam)
      U.Name =
          "lifetime parameter " + std::to_string(U.Index) + " of the class";
    else
      U.Name = "an unused lifetime parameter";
  }
}

void UniversalRegionBuilder::createRegions() {
  RI.NumElements = RI.NumPoints + RI.Universals.size();
  RI.RegionValues.assign(B.NumRegions, llvm::BitVector(RI.NumElements));
  RI.Universal.resize(B.NumRegions);
  for (UniversalRegion &U : RI.Universals) {
    U.Region = RI.newRegion();
    RI.Universal.set(U.Region);
  }
  RI.StaticRegion = RI.Universals[0].Region;
  for (const Local &L : B.Locals)
    if (isSignatureLocal(L))
      for (RegionId R : L.Regions)
        RI.Universal.set(R);
}

void UniversalRegionBuilder::addSignatureConstraints() {
  Location Signature{OutlivesConstraint::NoBlock, 0};
  // A local's region is the universal region its position names.
  for (const Binding &Bd : Bindings) {
    RegionId UR = RI.Universals[Bd.Universal].Region;
    RI.SignatureUniversals[Bd.Local] = Bd.Universal;
    RI.Constraints.push_back({Bd.Local, UR, Signature});
    RI.Constraints.push_back({UR, Bd.Local, Signature});
  }

  // Declared outlives-constraints, and those implied by the types.
  RI.DeclaredEdges.resize(RI.Universals.size());
  auto Declare = [&](unsigned Longer, unsigned Shorter) {
    RI.DeclaredEdges[Longer].push_back(Shorter);
    RI.Constraints.push_back({RI.Universals[Longer].Region,
                              RI.Universals[Shorter].Region, Signature});
  };
  for (auto [Longer, Shorter] : Implied)
    Declare(Longer, Shorter);
  for (auto [Longer, Shorter] : EnclosingDeclared)
    Declare(Longer, Shorter);
  if (!Info)
    return;
  for (const LifetimeConstraint &C : Info->getConstraints()) {
    unsigned Longer = FirstFunctionParam + C.Longer;
    std::optional<unsigned> Shorter;
    if (C.Shorter == LifetimeConstraint::Static)
      Shorter = 0;
    else if (LifetimeConstraint::isClassParam(C.Shorter))
      Shorter = classUniversal(LifetimeConstraint::classParamIndex(C.Shorter));
    else if (FirstFunctionParam + C.Shorter < FirstClassParam)
      Shorter = FirstFunctionParam + C.Shorter;
    if (Longer < FirstClassParam && Shorter)
      Declare(Longer, *Shorter);
  }
}

/// The type of every other local is well-formed: its lifetimes are related
/// as the type requires (what a borrow refers to outlives it; a class's
/// lifetimes as getClassLifetimeOutlives says). What a signature's types
/// imply for the function, an object built in its body must meet.
void UniversalRegionBuilder::addLocalConstraints() {
  Location Signature{OutlivesConstraint::NoBlock, 0};
  llvm::SmallVector<LifetimeConstraint, 4> Bounds;
  for (const Local &L : B.Locals) {
    if (L.Regions.empty() || isSignatureLocal(L))
      continue;
    Bounds.clear();
    unsigned Pos = 0;
    Ctx.collectLifetimeOutlives(L.Type, Pos, Bounds);
    if (Pos != L.Regions.size())
      continue;
    for (const LifetimeConstraint &C : Bounds)
      RI.Constraints.push_back({L.Regions[C.Longer],
                                C.Shorter == LifetimeConstraint::Static
                                    ? RI.StaticRegion
                                    : L.Regions[C.Shorter],
                                Signature});
  }
}

//===----------------------------------------------------------------------===//
// Liveness
//===----------------------------------------------------------------------===//

namespace {
/// The locals a statement or terminator reads (uses) and overwrites
/// whole (defs).
struct UseDef {
  llvm::SmallVector<LocalId, 4> Uses;
  llvm::SmallVector<LocalId, 2> Defs;
  /// The locals destroyed as a whole: a use of only the lifetimes their
  /// destructor may use.
  llvm::SmallVector<LocalId, 1> Drops;
  /// The locals whose whole value is taken (relocated out or destroyed):
  /// nothing is left for a later destruction to use.
  llvm::SmallVector<LocalId, 1> Taken;

  void usePlace(const Place &P) {
    Uses.push_back(P.Local);
    for (const Projection &Proj : P.Projections)
      if (Proj.K == Projection::Index)
        Uses.push_back(Proj.IndexLocal);
  }
  void useOperand(const Operand &O) {
    if (O.K != Operand::Constant)
      usePlace(O.P);
    if (O.K == Operand::Move && O.P.isLocal())
      Taken.push_back(O.P.Local);
  }
  /// Writing a whole local defines it; writing part of one, or through
  /// it, reads it.
  void writePlace(const Place &P) {
    if (P.isLocal())
      Defs.push_back(P.Local);
    else
      usePlace(P);
  }

  explicit UseDef(const Statement &S) {
    switch (S.K) {
    case Statement::Assign:
      for (const Operand &O : S.Value.Operands)
        useOperand(O);
      if (S.Value.K == Rvalue::Borrow || S.Value.K == Rvalue::SharedBorrow ||
          (S.Value.K == Rvalue::AddressOf && !S.Value.Overwrites))
        usePlace(S.Value.P);
      if (S.Dest)
        writePlace(*S.Dest);
      break;
    case Statement::Call:
      if (S.CalleeOperand)
        useOperand(*S.CalleeOperand);
      for (const Operand &O : S.Args)
        useOperand(O);
      if (S.Overwritten)
        Defs.push_back(*S.Overwritten);
      if (S.Dest)
        writePlace(*S.Dest);
      break;
    case Statement::StorageLive:
    case Statement::StorageDead:
      Defs.push_back(S.Target.Local);
      break;
    case Statement::Drop:
      if (S.Target.isLocal()) {
        Drops.push_back(S.Target.Local);
        Taken.push_back(S.Target.Local);
      } else
        usePlace(S.Target);
      break;
    }
  }

  UseDef(const Terminator &T, const Body &B) {
    if (T.Condition)
      useOperand(*T.Condition);
    if (T.K == Terminator::Return && !B.Locals.empty() &&
        B.Locals[0].K == Local::Return)
      Uses.push_back(0);
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// RegionInference
//===----------------------------------------------------------------------===//

RegionInference::RegionInference(const ASTContext &Ctx, const Body &B)
    : Ctx(Ctx), B(B) {
  for (const BasicBlock &Block : B.Blocks) {
    BlockStart.push_back(NumPoints);
    NumPoints += Block.Statements.size() + 1;
  }

  UniversalRegionBuilder(*this).build();
  ConstraintBuilder(*this, Ctx).build();
  computeLiveness();
  addLivenessToRegions();
  solve();
  computeLoansInScope();
}

RegionId RegionInference::newRegion() {
  RegionValues.emplace_back(NumElements);
  Universal.resize(RegionValues.size());
  return RegionValues.size() - 1;
}

Location RegionInference::location(PointId P) const {
  auto It = llvm::upper_bound(BlockStart, P);
  BlockId BB = (It - BlockStart.begin()) - 1;
  return {BB, P - BlockStart[BB]};
}

//===----------------------------------------------------------------------===//
// Comparing signatures
//===----------------------------------------------------------------------===//

namespace {
/// The lifetimes of two signatures as nodes of a graph, for
/// findUnpromisedOutlives. An edge from A to B is 'A : B'.
class SignatureGraph {
public:
  static constexpr unsigned Static = 0;

  /// One signature: the node at each lifetime position.
  struct Signature {
    llvm::SmallVector<llvm::SmallVector<unsigned, 4>, 4> Params;
    llvm::SmallVector<unsigned, 4> Result;
    llvm::SmallVector<unsigned, 4> ClassParams;
    /// The result's lifetimes that the declaration doesn't relate to anything:
    /// those an associated type brought into it alone, such as the iterator
    /// type of an interface whose impls return one that borrows self.
    llvm::BitVector UnspecifiedResult;
  };

  using Edges = llvm::SmallVector<llvm::SmallVector<unsigned, 2>, 16>;

  explicit SignatureGraph(const ASTContext &Ctx) : Ctx(Ctx) {
    newNode("'/static'");
  }

  unsigned size() const { return Names.size(); }
  const std::string &name(unsigned N) const { return Names[N]; }

  static void add(Edges &E, unsigned Longer, unsigned Shorter) {
    if (Longer == Shorter)
      return;
    if (E.size() <= Longer)
      E.resize(Longer + 1);
    E[Longer].push_back(Shorter);
  }

  /// The nodes that \p From outlives by the relations \p E.
  llvm::BitVector reachable(const Edges &E, unsigned From) const {
    llvm::BitVector Seen(size());
    llvm::SmallVector<unsigned, 8> Work{From};
    Seen.set(From);
    while (!Work.empty()) {
      unsigned N = Work.pop_back_val();
      if (N >= E.size())
        continue;
      for (unsigned To : E[N])
        if (!Seen.test(To)) {
          Seen.set(To);
          Work.push_back(To);
        }
    }
    return Seen;
  }

  /// Adds nodes for the lifetimes of \p FD, and to \p E what its declaration
  /// says of them: its constraints and those its types imply. False if the
  /// signature's lifetimes can't be followed.
  bool addSignature(const FunctionDecl *FD, Signature &Sig, Edges &E) {
    const auto *FPT = FD->getType()->getAs<FunctionProtoType>();
    if (!FPT || FPT->isDependentType() ||
        FPT->getNumParams() != FD->getNumParams())
      return false;
    const FunctionLifetimeInfo *Info = FPT->getLifetimeInfo();
    llvm::SmallVector<llvm::ArrayRef<LifetimeArg>, 4> ParamArgs;
    llvm::ArrayRef<LifetimeArg> ResultArgs;
    if (Info &&
        !sliceFingerprint(Ctx, FPT, Info->getArgs(), ParamArgs, ResultArgs))
      return false;

    llvm::SmallVector<unsigned, 4> Own;
    if (Info) {
      for (unsigned I = 0; I < Info->getNumParams(); ++I) {
        const IdentifierInfo *II = Info->getParamName(I);
        Own.push_back(
            newNode(II ? "'/" + II->getName().str() + "'" : std::string()));
      }
    }
    if (const auto *MD = dyn_cast<CXXMethodDecl>(FD)) {
      const CXXRecordDecl *Class = MD->getParent();
      for (unsigned I = 0, N = Ctx.getNumClassLifetimeParams(Class); I < N; ++I)
        Sig.ClassParams.push_back(newNode(std::string()));
      for (const LifetimeConstraint &C : Ctx.getClassLifetimeOutlives(Class))
        add(E, Sig.ClassParams[C.Longer], atOrStatic(Sig.ClassParams, C.Shorter));
    }
    if (Info)
      for (const LifetimeConstraint &C : Info->getConstraints()) {
        if (C.Longer >= Own.size())
          continue;
        if (!LifetimeConstraint::isClassParam(C.Shorter))
          add(E, Own[C.Longer], atOrStatic(Own, C.Shorter));
        else if (unsigned I = LifetimeConstraint::classParamIndex(C.Shorter);
                 I < Sig.ClassParams.size())
          add(E, Own[C.Longer], Sig.ClassParams[I]);
      }

    // The node at each position of T, one of the signature's types.
    auto Resolve = [&](QualType T, llvm::ArrayRef<LifetimeArg> Args,
                       llvm::ArrayRef<std::optional<unsigned>> ClassPositions,
                       const std::string &Owner, bool IsResult,
                       llvm::SmallVectorImpl<unsigned> &Out) {
      for (unsigned K = 0, N = countRegions(Ctx, T); K < N; ++K) {
        std::optional<unsigned> Node;
        bool Unspecified = false;
        if (K < Args.size()) {
          const LifetimeArg &A = Args[K];
          if (A.getKind() == LifetimeArg::Static)
            Node = Static;
          else if (A.getKind() == LifetimeArg::FunctionParam &&
                   A.getDepth() == 0 && A.getIndex() < Own.size()) {
            Node = Own[A.getIndex()];
            // The parameters come first and name the lifetimes they show.
            Unspecified = IsResult && Names[*Node].empty();
          } else if (A.getKind() == LifetimeArg::ClassParam &&
                   A.getIndex() < Sig.ClassParams.size())
            Node = Sig.ClassParams[A.getIndex()];
        }
        // A position may show both a lifetime parameter of the function and
        // one of the class: they are one lifetime.
        if (K < ClassPositions.size() && ClassPositions[K] &&
            *ClassPositions[K] < Sig.ClassParams.size()) {
          unsigned Class = Sig.ClassParams[*ClassPositions[K]];
          if (Node && *Node != Static) {
            add(E, *Node, Class);
            add(E, Class, *Node);
          }
          Node = Class;
          Unspecified = false;
        }
        if (IsResult)
          Sig.UnspecifiedResult.push_back(Unspecified);
        if (!Node) {
          Node = newNode(std::string());
          // A lifetime of the result that names nothing may be that of any
          // argument, so it ends before each of them.
          if (IsResult)
            for (const auto &Param : Sig.Params)
              for (unsigned P : Param)
                add(E, P, *Node);
        }
        if (Names[*Node].empty())
          Names[*Node] = "the lifetime of " + Owner;
        Out.push_back(*Node);
      }
      // What a borrow refers to outlives it, and so on.
      llvm::SmallVector<LifetimeConstraint, 4> Outlives;
      unsigned Pos = 0;
      Ctx.collectLifetimeOutlives(T, Pos, Outlives);
      if (Pos == Out.size())
        for (const LifetimeConstraint &C : Outlives)
          add(E, Out[C.Longer], atOrStatic(Out, C.Shorter));
    };

    llvm::SmallVector<std::optional<unsigned>, 4> ClassPositions;
    for (unsigned I = 0; I < FPT->getNumParams(); ++I) {
      QualType T = FPT->getParamType(I);
      const ParmVarDecl *PVD = FD->getParamDecl(I);
      collectParamClassPositions(Ctx, FD, PVD, countRegions(Ctx, T),
                                 ClassPositions);
      std::string Name = PVD->getNameAsString();
      Sig.Params.emplace_back();
      Resolve(T, I < ParamArgs.size() ? ParamArgs[I] : ResultArgs.take_front(0),
              ClassPositions,
              Name.empty() ? "parameter " + std::to_string(I + 1)
                           : "'" + Name + "'",
              /*IsResult=*/false, Sig.Params.back());
    }
    QualType ResultTy = FPT->getReturnType();
    collectClassPositions(Ctx, FD, FD->getReturnType(), /*IsSelf=*/false,
                          countRegions(Ctx, ResultTy), ClassPositions);
    Resolve(ResultTy, ResultArgs, ClassPositions, "the return value",
            /*IsResult=*/true, Sig.Result);
    return true;
  }

  /// Adds nodes for the class lifetimes of \p Derived, whose member function
  /// overrides one of its base class \p Base, whose lifetimes are the nodes
  /// \p BaseNodes: whoever calls through the base class doesn't know them all,
  /// only what the classes say of them. Returns false if \p Base's lifetimes
  /// can't be told from \p Derived's.
  bool addDerivedClass(const CXXRecordDecl *Derived, const CXXRecordDecl *Base,
                       llvm::ArrayRef<unsigned> BaseNodes, Edges &E,
                       llvm::SmallVectorImpl<unsigned> &Out) {
    llvm::SmallVector<LifetimeArg, 4> Identity;
    for (unsigned I = 0, N = Ctx.getNumClassLifetimeParams(Derived); I < N; ++I)
      Identity.push_back(LifetimeArg::getClassParam(I, nullptr));
    llvm::SmallVector<LifetimeArg, 4> Args;
    if (!mapToBase(Derived, Base, Identity, Args) ||
        Args.size() != BaseNodes.size())
      return false;
    for (unsigned I = 0; I < Identity.size(); ++I)
      Out.push_back(
          newNode("a lifetime of '" + Derived->getNameAsString() + "'"));
    for (const LifetimeConstraint &C : Ctx.getClassLifetimeOutlives(Derived))
      add(E, Out[C.Longer], atOrStatic(Out, C.Shorter));
    for (unsigned I = 0; I < Args.size(); ++I) {
      std::optional<unsigned> Node;
      if (Args[I].getKind() == LifetimeArg::Static)
        Node = Static;
      else if (Args[I].getKind() == LifetimeArg::ClassParam &&
               Args[I].getIndex() < Out.size())
        Node = Out[Args[I].getIndex()];
      if (!Node)
        continue;
      add(E, *Node, BaseNodes[I]);
      add(E, BaseNodes[I], *Node);
    }
    return true;
  }

private:
  /// The lifetimes of the base class \p Base of \p Class, in terms of those
  /// that \p Of names \p Class's by.
  bool mapToBase(const CXXRecordDecl *Class, const CXXRecordDecl *Base,
                 llvm::ArrayRef<LifetimeArg> Of,
                 llvm::SmallVectorImpl<LifetimeArg> &Out) const {
    if (declaresSameEntity(Class, Base)) {
      Out.assign(Of.begin(), Of.end());
      return true;
    }
    if (!Class->hasDefinition())
      return false;
    for (const CXXBaseSpecifier &BS : Class->bases()) {
      const CXXRecordDecl *Next = BS.getType()->getAsCXXRecordDecl();
      if (!Next)
        continue;
      llvm::SmallVector<LifetimeArg, 4> Args;
      Ctx.collectMemberLifetimeArgs(BS.getType(), Args, Class);
      for (LifetimeArg &A : Args)
        if (A.getKind() == LifetimeArg::ClassParam && A.getIndex() < Of.size())
          A = Of[A.getIndex()];
      if (mapToBase(Next, Base, Args, Out))
        return true;
    }
    return false;
  }

  const ASTContext &Ctx;
  /// What each node is called in a diagnostic.
  llvm::SmallVector<std::string, 16> Names;

  unsigned newNode(std::string Name) {
    Names.push_back(std::move(Name));
    return Names.size() - 1;
  }

  static unsigned atOrStatic(llvm::ArrayRef<unsigned> Nodes, unsigned Index) {
    return Index == LifetimeConstraint::Static ? Static : Nodes[Index];
  }
};
} // namespace

std::optional<UnpromisedOutlives>
safecxx::mir::findUnpromisedOutlives(const ASTContext &Ctx,
                                     const FunctionDecl *Impl,
                                     const FunctionDecl *Interface) {
  // The interface's lifetimes are any that meet what its signature says
  // (Promised). The impl's are chosen by the call: each is some lifetime that
  // meets what the impl's signature says and what passing the arguments and
  // the result requires (Needed). A choice exists if every relation that
  // Needed implies between lifetimes of the interface is promised.
  SignatureGraph Graph(Ctx);
  SignatureGraph::Signature Outer, Inner;
  SignatureGraph::Edges Promised, Needed;
  if (!Graph.addSignature(Interface, Outer, Promised))
    return std::nullopt;
  // A member function that overrides another is called on objects of its own
  // class, whose lifetimes the call through the base class can't choose.
  const auto *ImplMD = dyn_cast<CXXMethodDecl>(Impl);
  const auto *InterfaceMD = dyn_cast<CXXMethodDecl>(Interface);
  llvm::SmallVector<unsigned, 4> Derived;
  bool Overrides = ImplMD && InterfaceMD &&
                   ImplMD->getParent()->isDerivedFrom(InterfaceMD->getParent());
  if (Overrides &&
      !Graph.addDerivedClass(ImplMD->getParent(), InterfaceMD->getParent(),
                             Outer.ClassParams, Promised, Derived))
    return std::nullopt;
  unsigned NumOuter = Graph.size();
  if (!Graph.addSignature(Impl, Inner, Needed) ||
      Outer.Params.size() != Inner.Params.size())
    return std::nullopt;
  if (Overrides)
    for (unsigned I = 0; I < Derived.size() && I < Inner.ClassParams.size();
         ++I) {
      SignatureGraph::add(Needed, Derived[I], Inner.ClassParams[I]);
      SignatureGraph::add(Needed, Inner.ClassParams[I], Derived[I]);
    }

  // The impl exists only for types that meet its class's constraints.
  if (const auto *MD = dyn_cast<CXXMethodDecl>(Impl);
      MD && !Overrides &&
      Inner.ClassParams.size() == Outer.ClassParams.size())
    for (const LifetimeConstraint &C :
         Ctx.getClassLifetimeOutlives(MD->getParent()))
      SignatureGraph::add(Promised, Outer.ClassParams[C.Longer],
                          C.Shorter == LifetimeConstraint::Static
                              ? SignatureGraph::Static
                              : Outer.ClassParams[C.Shorter]);

  // A value flows from the positions From to the positions To.
  auto Flow = [&](QualType T, llvm::ArrayRef<unsigned> From,
                  llvm::ArrayRef<unsigned> To,
                  const llvm::BitVector &Unspecified) {
    llvm::SmallVector<bool, 4> Inv;
    Ctx.collectLifetimeVariance(T, Inv);
    for (size_t K = 0; K < From.size() && K < To.size(); ++K) {
      if (K < Unspecified.size() && Unspecified.test(K))
        continue;
      SignatureGraph::add(Needed, From[K], To[K]);
      if (K < Inv.size() && Inv[K])
        SignatureGraph::add(Needed, To[K], From[K]);
    }
  };
  const auto *FPT = Interface->getType()->castAs<FunctionProtoType>();
  for (size_t I = 0; I < Outer.Params.size(); ++I)
    Flow(FPT->getParamType(I), Outer.Params[I], Inner.Params[I], {});
  // The result of an override can be a borrow of or a pointer to a derived
  // class with more lifetimes.
  if (Inner.Result.size() == Outer.Result.size())
    Flow(FPT->getReturnType(), Inner.Result, Outer.Result,
         Outer.UnspecifiedResult);
  else
    for (unsigned From : Inner.Result)
      for (unsigned To : Outer.Result)
        SignatureGraph::add(Needed, From, To);

  for (unsigned Longer = 1; Longer < NumOuter; ++Longer) {
    llvm::BitVector Need = Graph.reachable(Needed, Longer);
    llvm::BitVector Have = Graph.reachable(Promised, Longer);
    // '/static' outlives everything.
    if (Have.test(SignatureGraph::Static))
      continue;
    for (unsigned Shorter = 0; Shorter < NumOuter; ++Shorter) {
      if (!Need.test(Shorter) || Have.test(Shorter))
        continue;
      UnpromisedOutlives Result;
      Result.Longer = Graph.name(Longer);
      Result.ShorterIsStatic = Shorter == SignatureGraph::Static;
      if (!Result.ShorterIsStatic)
        Result.Shorter = Graph.name(Shorter);
      return Result;
    }
  }
  return std::nullopt;
}


/// What \p St does to whether each local may hold a value: the locals it
/// may give one, and those it leaves without one. A local in both may hold
/// one afterwards.
static void initEffects(const Statement &St,
                        llvm::SmallVectorImpl<LocalId> &Assigned,
                        llvm::SmallVectorImpl<LocalId> &Moved) {
  UseDef UD(St);
  Moved.append(UD.Taken.begin(), UD.Taken.end());
  switch (St.K) {
  case Statement::Assign:
    // A mutable address may be used to give the object a value.
    if (St.Value.K == Rvalue::AddressOf && St.Value.Mutable)
      Assigned.push_back(St.Value.P.Local);
    if (St.Dest)
      Assigned.push_back(St.Dest->Local);
    break;
  case Statement::Call:
    if (St.Overwritten)
      Assigned.push_back(*St.Overwritten);
    if (St.Dest)
      Assigned.push_back(St.Dest->Local);
    break;
  case Statement::StorageLive:
  case Statement::StorageDead:
    Moved.push_back(St.Target.Local);
    break;
  case Statement::Drop:
    break;
  }
}

static UseDef useDefAt(const RegionInference &RI, PointId P) {
  if (const Statement *S = RI.statementAt(P))
    return UseDef(*S);
  const Body &B = RI.getBody();
  return UseDef(B.Blocks[RI.location(P).Block].Term, B);
}

void RegionInference::getLivenessEffects(
    PointId P, llvm::SmallVectorImpl<LocalId> &Uses,
    llvm::SmallVectorImpl<LocalId> &Defs,
    llvm::SmallVectorImpl<LocalId> &Drops) const {
  UseDef UD = useDefAt(*this, P);
  Uses.append(UD.Uses.begin(), UD.Uses.end());
  Defs.append(UD.Defs.begin(), UD.Defs.end());
  Drops.append(UD.Drops.begin(), UD.Drops.end());
}

void RegionInference::getInitEffects(
    PointId P, llvm::SmallVectorImpl<LocalId> &Assigned,
    llvm::SmallVectorImpl<LocalId> &Moved) const {
  if (const Statement *S = statementAt(P))
    initEffects(*S, Assigned, Moved);
}

void RegionInference::getDropUses(LocalId L,
                                  llvm::SmallVectorImpl<bool> &Uses) const {
  const Local &Loc = B.Locals[L];
  collectDropUses(Ctx, Loc.Type, Uses);
  if (Uses.size() != Loc.Regions.size())
    Uses.assign(Loc.Regions.size(), true);
}

void RegionInference::getUses(PointId P,
                              llvm::SmallVectorImpl<LocalId> &Uses) const {
  UseDef UD = useDefAt(*this, P);
  Uses.append(UD.Uses.begin(), UD.Uses.end());
  Uses.append(UD.Drops.begin(), UD.Drops.end());
}

void RegionInference::getSuccessors(
    PointId P, llvm::SmallVectorImpl<PointId> &Succs) const {
  if (statementAt(P)) {
    Succs.push_back(P + 1);
    return;
  }
  for (BlockId T : B.Blocks[location(P).Block].Term.Targets)
    Succs.push_back(point({T, 0}));
}

bool RegionInference::isDeclaredOutlives(unsigned A, unsigned Bx) const {
  if (A == Bx || A == 0)
    return true;
  llvm::SmallVector<unsigned, 8> Work{A};
  llvm::BitVector Seen(Universals.size());
  Seen.set(A);
  while (!Work.empty()) {
    unsigned U = Work.pop_back_val();
    for (unsigned V : DeclaredEdges[U]) {
      // 'a : static outlives everything.
      if (V == Bx || V == 0)
        return true;
      if (!Seen.test(V)) {
        Seen.set(V);
        Work.push_back(V);
      }
    }
  }
  return false;
}

SourceLocation RegionInference::getSourceLocation(PointId P) const {
  if (const Statement *S = statementAt(P))
    return S->Loc;
  return B.Blocks[location(P).Block].Term.Loc;
}

std::optional<ASTContext::ClosureOutlives>
RegionInference::closureRelation(unsigned Longer, unsigned Shorter) const {
  using ClosureOutlives = ASTContext::ClosureOutlives;
  if (CaptureUniversals.empty())
    return std::nullopt;
  ClosureOutlives Result{};
  if (auto It = CaptureUniversals.find(Longer); It != CaptureUniversals.end()) {
    Result.LongerCapture = It->second.Capture;
    Result.LongerPosition = It->second.Position;
    Result.LongerPositions = It->second.Positions;
  } else if (Longer == ClosureLifetime) {
    Result.LongerCapture = ClosureOutlives::Closure;
  } else {
    return std::nullopt;
  }
  if (auto It = CaptureUniversals.find(Shorter);
      It != CaptureUniversals.end()) {
    Result.ShorterCapture = It->second.Capture;
    Result.ShorterPosition = It->second.Position;
    Result.ShorterPositions = It->second.Positions;
  } else if (Shorter == ClosureLifetime) {
    Result.ShorterCapture = ClosureOutlives::Closure;
  } else if (Shorter == 0) {
    Result.ShorterCapture = ClosureOutlives::Static;
  } else {
    return std::nullopt;
  }
  return Result;
}

void RegionInference::checkUniversalRegions(
    llvm::function_ref<void(const FreeRegionError &)> Report) const {
  for (unsigned U = 1; U < Universals.size(); ++U) {
    const llvm::BitVector &Value = RegionValues[Universals[U].Region];
    auto Missing = [&](unsigned V) {
      return Value.test(NumPoints + V) && !isDeclaredOutlives(U, V);
    };
    for (unsigned V = 0; V < Universals.size(); ++V) {
      if (!Missing(V))
        continue;
      // Report only what isn't a consequence of another missing relation:
      // if U must outlive W and W outlives V, U : V follows from U : W.
      bool Implied = false;
      for (unsigned W = 0; W < Universals.size() && !Implied; ++W)
        Implied = W != V && Missing(W) && isDeclaredOutlives(W, V) &&
                  !isDeclaredOutlives(V, W);
      if (Implied)
        continue;
      // Follow the end marker back to the first statement that moved it.
      SourceLocation Loc;
      RegionId R = Universals[U].Region;
      for (unsigned Steps = 0; Steps < Constraints.size(); ++Steps) {
        auto It = EndCause.find({R, V});
        if (It == EndCause.end())
          break;
        const OutlivesConstraint &C = Constraints[It->second];
        if (C.Where.Block != OutlivesConstraint::NoBlock) {
          Loc = getSourceLocation(point(C.Where));
          break;
        }
        R = C.Shorter;
      }
      if (Loc.isInvalid() && B.Function)
        Loc = B.Function->getLocation();
      bool CanDeclare = Universals[U].K == UniversalRegion::FunctionParam &&
                        (V == 0 || Universals[V].K ==
                                       UniversalRegion::FunctionParam);
      Report({U, V, Loc, CanDeclare, closureRelation(U, V)});
    }
  }
}

void RegionInference::checkCoroutineParameters(
    llvm::function_ref<void(const ParmVarDecl *, unsigned)> Report) const {
  if (!B.IsCoroutine)
    return;
  // Whoever holds the returned object keeps every lifetime of its type alive,
  // so a parameter is safe if what it borrows outlives one of them.
  const std::vector<RegionId> Result(B.Locals[0].Regions.begin(),
                                     B.Locals[0].Regions.end());
  for (const Local &L : B.Locals) {
    const auto *PVD = dyn_cast_or_null<ParmVarDecl>(L.Decl);
    if (L.K != Local::Param || !PVD)
      continue;
    llvm::SmallDenseSet<unsigned, 4> Reported;
    for (RegionId R : L.Regions) {
      unsigned U = SignatureUniversals.lookup(R);
      if (isDeclaredOutlives(U, 0) ||
          llvm::any_of(Result, [&](RegionId Returned) {
            return isDeclaredOutlives(U, SignatureUniversals.lookup(Returned));
          }))
        continue;
      if (Reported.insert(U).second)
        Report(PVD, U);
    }
  }
}

void RegionInference::computeLiveness() {
  // Only locals with regions matter; they're numbered densely.
  TrackedIndex.assign(B.Locals.size(), -1);
  for (LocalId L = 0; L < B.Locals.size(); ++L)
    if (!B.Locals[L].Regions.empty()) {
      TrackedIndex[L] = Tracked.size();
      Tracked.push_back(L);
    }
  unsigned NumLocals = Tracked.size();
  // A local is use-live where its value may be read later, and drop-live
  // where it may be destroyed later without being read first. The first
  // NumLocals bits are use-liveness, the rest drop-liveness.
  // Whether each local may hold a value before each statement. Destroying a
  // local that certainly holds none (it was relocated out or destroyed
  // already) does nothing, so it is not a use. Everything starts as maybe
  // holding a value, which errs toward counting a destruction.
  std::vector<llvm::BitVector> MaybeInit(NumPoints,
                                         llvm::BitVector(NumLocals));
  {
    std::vector<llvm::BitVector> BlockIn(B.Blocks.size(),
                                         llvm::BitVector(NumLocals));
    std::vector<bool> Reached(B.Blocks.size(), false);
    if (!B.Blocks.empty()) {
      BlockIn[0].set();
      Reached[0] = true;
    }
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (BlockId BB = 0; BB < B.Blocks.size(); ++BB) {
        if (!Reached[BB])
          continue;
        const BasicBlock &Block = B.Blocks[BB];
        llvm::BitVector Init = BlockIn[BB];
        auto Set = [&](LocalId L, bool V) {
          if (TrackedIndex[L] < 0)
            return;
          if (V)
            Init.set(TrackedIndex[L]);
          else
            Init.reset(TrackedIndex[L]);
        };
        for (unsigned I = 0; I < Block.Statements.size(); ++I) {
          MaybeInit[point({BB, I})] = Init;
          llvm::SmallVector<LocalId, 4> Assigned, Moved;
          initEffects(Block.Statements[I], Assigned, Moved);
          for (LocalId L : Moved)
            Set(L, false);
          for (LocalId L : Assigned)
            Set(L, true);
        }
        MaybeInit[point({BB, (unsigned)Block.Statements.size()})] = Init;
        for (BlockId Succ : Block.Term.Targets) {
          llvm::BitVector Before = BlockIn[Succ];
          BlockIn[Succ] |= Init;
          if (!Reached[Succ] || BlockIn[Succ] != Before) {
            Reached[Succ] = true;
            Changed = true;
          }
        }
      }
    }
  }

  LiveIn.assign(NumPoints, llvm::BitVector(NumLocals));
  UseLiveIn.assign(NumPoints, llvm::BitVector(NumLocals));
  std::vector<llvm::BitVector> BlockLiveIn(B.Blocks.size(),
                                           llvm::BitVector(2 * NumLocals));
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (BlockId BB = B.Blocks.size(); BB-- > 0;) {
      const BasicBlock &Block = B.Blocks[BB];
      llvm::BitVector Live(2 * NumLocals);
      for (BlockId Succ : Block.Term.Targets)
        Live |= BlockLiveIn[Succ];
      auto Transfer = [&](const UseDef &UD, PointId P) {
        for (LocalId D : UD.Defs)
          if (TrackedIndex[D] >= 0) {
            Live.reset(TrackedIndex[D]);
            Live.reset(NumLocals + TrackedIndex[D]);
          }
        for (LocalId D : UD.Taken)
          if (TrackedIndex[D] >= 0)
            Live.reset(NumLocals + TrackedIndex[D]);
        for (LocalId D : UD.Drops)
          if (TrackedIndex[D] >= 0 && MaybeInit[P].test(TrackedIndex[D]))
            Live.set(NumLocals + TrackedIndex[D]);
        for (LocalId U : UD.Uses)
          if (TrackedIndex[U] >= 0)
            Live.set(TrackedIndex[U]);
        for (unsigned L = 0; L < NumLocals; ++L) {
          UseLiveIn[P][L] = Live.test(L);
          LiveIn[P][L] = Live.test(L) || Live.test(NumLocals + L);
        }
      };
      Transfer(UseDef(Block.Term, B), point({BB, (unsigned)Block.Statements.size()}));
      for (unsigned I = Block.Statements.size(); I-- > 0;)
        Transfer(UseDef(Block.Statements[I]), point({BB, I}));
      if (Live != BlockLiveIn[BB]) {
        BlockLiveIn[BB] = Live;
        Changed = true;
      }
    }
  }
}

void RegionInference::addLivenessToRegions() {
  for (RegionId R = 0; R < RegionValues.size(); ++R)
    if (Universal.test(R))
      RegionValues[R].set(0, NumPoints);
  for (unsigned U = 0; U < Universals.size(); ++U)
    RegionValues[Universals[U].Region].set(NumPoints + U);
  RegionValues[StaticRegion].set(NumPoints, NumElements);
  // Where a local is only waiting to be destroyed, the lifetimes its
  // destructor may use are live; where it may still be read, all are.
  std::vector<llvm::SmallVector<bool, 4>> DropUses(Tracked.size());
  for (unsigned L = 0; L < Tracked.size(); ++L)
    getDropUses(Tracked[L], DropUses[L]);
  for (PointId P = 0; P < NumPoints; ++P)
    for (unsigned L : LiveIn[P].set_bits()) {
      const auto &Regions = B.Locals[Tracked[L]].Regions;
      bool UseLive = UseLiveIn[P].test(L);
      for (size_t I = 0; I < Regions.size(); ++I)
        if (UseLive || DropUses[L][I])
          RegionValues[Regions[I]].set(P);
    }
}

void RegionInference::solve() {
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (const OutlivesConstraint &C : Constraints) {
      llvm::BitVector &Longer = RegionValues[C.Longer];
      const llvm::BitVector &Shorter = RegionValues[C.Shorter];
      if (!Shorter.test(Longer))
        continue;
      // Remember where each end marker came from, for diagnostics.
      for (int E = Shorter.find_next(NumPoints - 1); E != -1;
           E = Shorter.find_next(E))
        if (!Longer.test(E))
          EndCause.try_emplace({C.Longer, E - NumPoints}, &C - &Constraints[0]);
      Longer |= Shorter;
      Changed = true;
    }
  }
}

/// Whether a loan of \p Borrowed reaches its memory through \p L: \p
/// Borrowed starts at local \p L and dereferences it.
static bool isThroughLocal(const Place &Borrowed, LocalId L) {
  if (Borrowed.Local != L)
    return false;
  for (const Projection &Proj : Borrowed.Projections)
    if (Proj.K == Projection::Deref)
      return true;
  return false;
}

bool RegionInference::killsLoan(PointId P, LoanId L) const {
  const Statement *S = statementAt(P);
  if (!S)
    return false;
  // Overwriting or ending a local ends the loans that reach their place
  // through its old value; ending a local also ends the loans of the local
  // itself.
  if ((S->K == Statement::Assign || S->K == Statement::Call) && S->Dest &&
      S->Dest->isLocal())
    return isThroughLocal(Loans[L].P, S->Dest->Local);
  if (S->K == Statement::StorageDead)
    return isThroughLocal(Loans[L].P, S->Target.Local) ||
           Loans[L].P.Local == S->Target.Local;
  return false;
}

void RegionInference::computeLoansInScope() {
  unsigned NumLoans = Loans.size();
  LoansInScope.assign(NumPoints, llvm::BitVector(NumLoans));
  if (!NumLoans)
    return;

  // The loans each point issues.
  std::vector<llvm::SmallVector<LoanId, 1>> Issued(NumPoints);
  for (LoanId I = 0; I < NumLoans; ++I)
    Issued[point(Loans[I].Where)].push_back(I);

  std::vector<llvm::BitVector> BlockIn(B.Blocks.size(),
                                       llvm::BitVector(NumLoans));
  bool Changed = true;
  while (Changed) {
    Changed = false;
    for (BlockId BB = 0; BB < B.Blocks.size(); ++BB) {
      const BasicBlock &Block = B.Blocks[BB];
      llvm::BitVector State = BlockIn[BB];
      for (unsigned I = 0; I <= Block.Statements.size(); ++I) {
        PointId P = point({BB, I});
        // A loan whose region doesn't reach this point has ended.
        for (unsigned L : State.set_bits())
          if (!RegionValues[Loans[L].Region].test(P))
            State.reset(L);
        LoansInScope[P] = State;
        if (I == Block.Statements.size())
          break;
        for (unsigned L : State.set_bits())
          if (killsLoan(P, L))
            State.reset(L);
        for (LoanId L : Issued[P])
          State.set(L);
      }
      for (BlockId Succ : Block.Term.Targets) {
        llvm::BitVector Old = BlockIn[Succ];
        BlockIn[Succ] |= State;
        if (BlockIn[Succ] != Old)
          Changed = true;
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Printing
//===----------------------------------------------------------------------===//

/// Prints a set of points as bbN[a-b] ranges.
static void printPoints(llvm::raw_ostream &OS, const RegionInference &RI,
                        const llvm::BitVector &Points) {
  OS << "{";
  bool First = true;
  int NumPoints = RI.getNumPoints();
  int P = Points.find_first();
  while (P != -1 && P < NumPoints) {
    Location Start = RI.location(P);
    int End = P;
    while (true) {
      int Next = Points.find_next(End);
      if (Next != End + 1 || Next >= NumPoints ||
          RI.location(Next).Block != Start.Block)
        break;
      End = Next;
    }
    OS << (First ? "" : ", ") << "bb" << Start.Block << "[" << Start.Index;
    if (End != P)
      OS << "-" << RI.location(End).Index;
    OS << "]";
    First = false;
    P = Points.find_next(End);
  }
  for (; P != -1; P = Points.find_next(P)) {
    OS << (First ? "" : ", ") << "end("
       << RI.getUniversalRegions()[P - NumPoints].Name << ")";
    First = false;
  }
  OS << "}";
}

void RegionInference::print(llvm::raw_ostream &OS,
                            const ASTContext &Ctx) const {
  OS << "regions";
  if (const auto *ND = dyn_cast_or_null<NamedDecl>(B.Function)) {
    OS << " ";
    ND->printName(OS, Ctx.getPrintingPolicy());
  }
  OS << "\n";
  for (LocalId L = 0; L < B.Locals.size(); ++L) {
    const Local &Loc = B.Locals[L];
    if (Loc.Regions.empty())
      continue;
    OS << "  live _" << L << ": ";
    llvm::BitVector Points(NumPoints);
    for (PointId P = 0; P < NumPoints; ++P)
      if (isLiveAt(L, P))
        Points.set(P);
    printPoints(OS, *this, Points);
    OS << "\n";
  }
  for (const UniversalRegion &U : Universals)
    OS << "  universal '" << U.Region << ": " << U.Name << "\n";
  for (RegionId R = 0; R < RegionValues.size(); ++R) {
    OS << "  '";
    if (R == StaticRegion)
      OS << "static";
    else
      OS << R;
    OS << ": ";
    if (Universal.test(R)) {
      // Every point; list only the end markers.
      OS << "universal ";
      llvm::BitVector Ends = RegionValues[R];
      Ends.reset(0, NumPoints);
      printPoints(OS, *this, Ends);
    } else {
      printPoints(OS, *this, RegionValues[R]);
    }
    OS << "\n";
  }
  for (const OutlivesConstraint &C : Constraints) {
    auto Name = [&](RegionId R) {
      return R == StaticRegion ? std::string("static") : std::to_string(R);
    };
    OS << "  '" << Name(C.Longer) << " : '" << Name(C.Shorter);
    if (C.Where.Block == OutlivesConstraint::NoBlock)
      OS << " @ signature\n";
    else
      OS << " @ bb" << C.Where.Block << "[" << C.Where.Index << "]\n";
  }
  for (LoanId L = 0; L < Loans.size(); ++L) {
    const Loan &Ln = Loans[L];
    OS << "  loan L" << L << ": " << (Ln.Mutable ? "^'" : "^const'")
       << Ln.Region << (Ln.TwoPhase ? " two_phase " : " ");
    printPlace(OS, Ln.P);
    OS << " at bb" << Ln.Where.Block << "[" << Ln.Where.Index
       << "], in scope at ";
    llvm::BitVector Points(NumPoints);
    for (PointId P = 0; P < NumPoints; ++P)
      if (LoansInScope[P].test(L))
        Points.set(P);
    printPoints(OS, *this, Points);
    OS << "\n";
  }
}
