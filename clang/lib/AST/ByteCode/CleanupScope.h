//===---------------------- CleanupScope.h ----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_AST_INTERP_CLEANUPSCOPE_H
#define LLVM_CLANG_AST_INTERP_CLEANUPSCOPE_H

#include "Compiler.h"
#include "llvm/Support/SaveAndRestore.h"

namespace clang {
namespace interp {

/// Entry on the cleanup stack: what unwinding must emit when an exception
/// propagates out of the entry's region. Entries are pushed and popped RAII
/// style; unwinding walks them innermost first, up to the enclosing try block.
///
/// VariableScope is the entry for local variables. Other entries clean up
/// things that aren't locals, e.g. the storage of a new-expression whose
/// initializer throws.
template <class Emitter> class CleanupScope {
public:
  explicit CleanupScope(Compiler<Emitter> *Ctx)
      : Ctx(Ctx), Parent(Ctx->Cleanups) {
    Ctx->Cleanups = this;
  }
  virtual ~CleanupScope() {
    assert(Ctx->Cleanups == this);
    Ctx->Cleanups = Parent;
  }
  CleanupScope(const CleanupScope &) = delete;
  CleanupScope &operator=(const CleanupScope &) = delete;

  /// Emit the cleanup for unwinding.
  virtual bool emitEHCleanup() = 0;
  /// Emit the cleanup for leaving the region normally via break, continue or
  /// return.
  virtual bool emitNormalCleanup() { return true; }
  /// Whether emitEHCleanup() emits anything.
  virtual bool needsEHCleanup() const = 0;
  /// Whether unwinding stops after this entry.
  virtual bool isTryBoundary() const { return false; }
  /// Whether code emitted inside this entry is part of unwinding, where an
  /// exception escaping a destructor terminates ([except.terminate]).
  virtual bool isTerminate() const { return false; }

  CleanupScope *getParent() const { return Parent; }

protected:
  Compiler<Emitter> *Ctx;
  CleanupScope *Parent;
};

/// Unwinding stops here; the try block's handlers take over. Pushed below the
/// try block's own scope, so its locals are destroyed first.
template <class Emitter>
class TryBoundary final : public CleanupScope<Emitter> {
public:
  TryBoundary(Compiler<Emitter> *Ctx, typename Emitter::LabelTy LandingPad)
      : CleanupScope<Emitter>(Ctx), LandingPad(LandingPad) {}

  bool emitEHCleanup() override { return true; }
  bool needsEHCleanup() const override { return false; }
  bool isTryBoundary() const override { return true; }

  /// Where the try block's handlers are matched; see emitCatchHandlers().
  const typename Emitter::LabelTy LandingPad;
};

/// Active while unwinding code is emitted; see isTerminate().
template <class Emitter>
class TerminateScope final : public CleanupScope<Emitter> {
public:
  using CleanupScope<Emitter>::CleanupScope;

  bool emitEHCleanup() override { return true; }
  bool needsEHCleanup() const override { return false; }
  bool isTerminate() const override { return true; }
};

/// The exception object of a handler: destroyed whenever the handler is left,
/// normally or by unwinding. Pushed below the handler's own scope, so the
/// catch parameter is destroyed first.
template <class Emitter>
class ExceptionObjectCleanup final : public CleanupScope<Emitter> {
public:
  /// \p PtrOffset is a local holding a pointer to the exception object.
  ExceptionObjectCleanup(Compiler<Emitter> *Ctx, unsigned PtrOffset,
                         bool DtorMayThrow)
      : CleanupScope<Emitter>(Ctx), PtrOffset(PtrOffset),
        DtorMayThrow(DtorMayThrow) {}

  bool emitEHCleanup() override { return emitDestroy(); }
  bool emitNormalCleanup() override { return emitDestroy(); }
  bool needsEHCleanup() const override { return true; }

  /// Destroy the exception object (unless it's being rethrown).
  bool emitDestroy() const {
    if (!DtorMayThrow) {
      if (!this->Ctx->emitGetLocal(PT_Ptr, PtrOffset, {}))
        return false;
      return this->Ctx->emitDestroyException({});
    }

    // The exception object's destructor may throw.
    if (!this->Ctx->emitPushThrowTrap({}))
      return false;
    if (!this->Ctx->emitGetLocal(PT_Ptr, PtrOffset, {}))
      return false;
    if (!this->Ctx->emitDestroyException({}))
      return false;
    if (!this->Ctx->emitPopThrowTrap({}))
      return false;
    typename Emitter::LabelTy SkipLabel = this->Ctx->getLabel();
    if (!this->Ctx->jumpFalse(SkipLabel, {}))
      return false;

    if (this->Ctx->isTerminating()) {
      // The handler is exited by unwinding: terminate.
      if (!this->Ctx->emitInvalidThrow({}))
        return false;
    } else {
      // Propagate from here; the entries above are already destroyed.
      if (!this->Ctx->emitUnwindScopes({}, this->getParent()))
        return false;
      if (!this->Ctx->emitDispatch({}))
        return false;
    }
    this->Ctx->emitLabel(SkipLabel);
    return true;
  }

private:
  unsigned PtrOffset;
  /// Whether destroying the exception object may throw.
  bool DtorMayThrow;
};

/// Destroys the already constructed subobjects of an aggregate or array under
/// construction when a later initializer throws:
///   P p = {S{}, mayThrow()};  // Destroys p.a, but not p.b.
/// Normal completion emits nothing; the complete object owns its subobjects.
template <class Emitter>
class SubobjectCleanupScope final : public CleanupScope<Emitter> {
public:
  /// \p PtrOffset is a local holding a pointer to the object; none means the
  /// object is 'this' (a constructor's member initializers).
  SubobjectCleanupScope(Compiler<Emitter> *Ctx, UnsignedOrNone PtrOffset)
      : CleanupScope<Emitter>(Ctx), PtrOffset(PtrOffset) {}

  void addField(unsigned Offset, const Descriptor *Desc) {
    if (!Desc->hasTrivialDtor())
      Subobjects.push_back({Subobject::Field, Offset, Desc});
  }
  void addBase(unsigned Offset, const Descriptor *Desc) {
    if (!Desc->hasTrivialDtor())
      Subobjects.push_back({Subobject::Base, Offset, Desc});
  }
  void addElem(unsigned Index, const Descriptor *Desc) {
    if (!Desc->hasTrivialDtor())
      Subobjects.push_back({Subobject::Elem, Index, Desc});
  }
  /// Only constructed (and so only destroyed) in the most-derived object.
  void addVirtBase(const Descriptor *Desc) {
    if (!Desc->hasTrivialDtor())
      Subobjects.push_back({Subobject::VirtBase, 0, Desc});
  }

  bool needsEHCleanup() const override { return !Subobjects.empty(); }

  bool emitEHCleanup() override {
    for (const Subobject &S : llvm::reverse(Subobjects)) {
      if (PtrOffset ? !this->Ctx->emitGetLocal(PT_Ptr, *PtrOffset, {})
                    : !this->Ctx->emitThis({}))
        return false;

      if (S.K == Subobject::VirtBase) {
        // Skip if the object is a base class subobject; see
        // compileConstructorBody().
        typename Emitter::LabelTy SkipLabel = this->Ctx->getLabel();
        if (!this->Ctx->emitIsBaseClass({}) ||
            !this->Ctx->jumpTrue(SkipLabel, {}))
          return false;
        if (!this->Ctx->emitGetPtrVirtBase(
                cast<CXXRecordDecl>(S.Desc->asDecl()), {}) ||
            !this->Ctx->emitDestructionPop(S.Desc, {}))
          return false;
        this->Ctx->fallthrough(SkipLabel);
        this->Ctx->emitLabel(SkipLabel);
        if (!this->Ctx->emitPopPtr({}))
          return false;
        continue;
      }

      switch (S.K) {
      case Subobject::Field:
        if (!this->Ctx->emitGetPtrFieldPop(S.Offset, {}))
          return false;
        break;
      case Subobject::Base:
        if (!this->Ctx->emitGetPtrBasePop(S.Offset, /*NullOK=*/false, {}))
          return false;
        break;
      case Subobject::Elem:
        if (!this->Ctx->emitConstUint32(S.Offset, {}) ||
            !this->Ctx->emitArrayElemPtrPopUint32({}))
          return false;
        break;
      case Subobject::VirtBase:
        llvm_unreachable("Handled above");
      }

      if (!this->Ctx->emitDestructionPop(S.Desc, {}))
        return false;
    }
    return true;
  }

private:
  struct Subobject {
    enum Kind { Field, Base, Elem, VirtBase } K;
    /// Field/base offset or element index.
    unsigned Offset;
    const Descriptor *Desc;
  };

  UnsignedOrNone PtrOffset;
  /// Constructed so far, in construction order.
  llvm::SmallVector<Subobject, 4> Subobjects;
};

/// Destroys a destructor's subobjects after its body, also when the body is
/// left by a return or an exception ([except.ctor]p3):
///   ~T() {
///     return;
///   }
/// Members and bases are still destroyed.
template <class Emitter>
class DtorSubobjectsCleanup final : public CleanupScope<Emitter> {
public:
  DtorSubobjectsCleanup(Compiler<Emitter> *Ctx, const CXXDestructorDecl *Dtor,
                        const Record *R)
      : CleanupScope<Emitter>(Ctx), Dtor(Dtor) {
    // Destruction order: fields, bases, virtual bases; each in reverse.
    if (!R->isUnion()) {
      for (const Record::Field &F : llvm::reverse(R->fields())) {
        if (F.Desc->hasTrivialDtor())
          continue;
        Subobjects.push_back({Subobject::Field, F.Offset, F.Desc, nullptr});
        AnyMayThrow |= !F.Desc->hasNothrowDtor();
      }
    }
    for (const Record::Base &B : llvm::reverse(R->bases())) {
      if (B.R->hasTrivialDtor())
        continue;
      Subobjects.push_back({Subobject::Base, B.Offset, nullptr, B.R});
      AnyMayThrow |= !B.R->hasNothrowDtor();
    }
    for (const Record::Base &B : llvm::reverse(R->virtual_bases())) {
      if (B.R->hasTrivialDtor())
        continue;
      Subobjects.push_back({Subobject::VirtBase, 0, nullptr, B.R});
      AnyMayThrow |= !B.R->hasNothrowDtor();
    }
  }

  bool emitNormalCleanup() override { return emitDestroy(); }
  bool emitEHCleanup() override { return emitDestroy(); }
  bool needsEHCleanup() const override { return true; }

  /// Destroy the subobjects not destroyed yet and end the object's lifetime.
  bool emitDestroy() {
    Compiler<Emitter> *Ctx = this->Ctx;
    if (!Ctx->Ctx.ExceptionsEnabled || !AnyMayThrow)
      return emitDestroyAll();

    if (DestroyedUpTo == 0) {
      if (!Ctx->emitThis(Dtor) || !Ctx->emitCheckDestruction(Dtor) ||
          !Ctx->emitPopPtr(Dtor))
        return false;
    }

    for (unsigned I = DestroyedUpTo, N = Subobjects.size(); I != N; ++I) {
      // If subobject I's destructor throws, unwinding destroys the rest.
      llvm::SaveAndRestore SR(DestroyedUpTo, I + 1);
      if (!emitDestroy(Subobjects[I]))
        return false;
    }

    return Ctx->emitThis(Dtor) && Ctx->emitMarkDestroyed(Dtor) &&
           Ctx->emitPopPtr(Dtor);
  }

private:
  /// Without exceptions, or if no subobject's destructor may throw, no
  /// destruction is ever resumed partway, so 'this' stays on the stack
  /// throughout.
  bool emitDestroyAll() {
    Compiler<Emitter> *Ctx = this->Ctx;
    if (!Ctx->emitThis(Dtor) || !Ctx->emitCheckDestruction(Dtor))
      return false;

    LocOverrideScope<Emitter> LOS(Ctx, SourceInfo{});
    std::optional<typename Emitter::LabelTy> VirtBasesEnd;
    for (const Subobject &S : Subobjects) {
      switch (S.K) {
      case Subobject::Field:
        if (!Ctx->emitGetPtrField(S.Offset, {}) ||
            !Ctx->emitDestructionPop(S.Desc, {}))
          return false;
        break;
      case Subobject::Base:
        if (!Ctx->emitGetPtrBase(S.Offset, {}) ||
            !Ctx->emitRecordDestructionPop(S.R, {}))
          return false;
        break;
      case Subobject::VirtBase:
        // Only the most-derived object destroys virtual bases. They come
        // last, so skip all of them at once.
        if (!VirtBasesEnd) {
          VirtBasesEnd = Ctx->getLabel();
          if (!Ctx->emitIsBaseClass({}) || !Ctx->jumpTrue(*VirtBasesEnd, {}))
            return false;
        }
        if (!Ctx->emitGetPtrVirtBase(cast<CXXRecordDecl>(S.R->getDecl()), {}) ||
            !Ctx->emitRecordDestructionPop(S.R, {}))
          return false;
        break;
      }
    }

    if (VirtBasesEnd) {
      Ctx->fallthrough(*VirtBasesEnd);
      Ctx->emitLabel(*VirtBasesEnd);
    }
    return Ctx->emitMarkDestroyed(Dtor) && Ctx->emitPopPtr(Dtor);
  }

  struct Subobject {
    enum Kind { Field, Base, VirtBase } K;
    unsigned Offset;
    /// Field descriptor; may be an array.
    const Descriptor *Desc;
    /// Base record.
    const Record *R;
  };

  bool emitDestroy(const Subobject &S) {
    Compiler<Emitter> *Ctx = this->Ctx;
    LocOverrideScope<Emitter> LOS(Ctx, SourceInfo{});
    if (!Ctx->emitThis({}))
      return false;

    switch (S.K) {
    case Subobject::Field:
      return Ctx->emitGetPtrFieldPop(S.Offset, {}) &&
             Ctx->emitDestructionPop(S.Desc, {});
    case Subobject::Base:
      return Ctx->emitGetPtrBasePop(S.Offset, /*NullOK=*/false, {}) &&
             Ctx->emitRecordDestructionPop(S.R, {});
    case Subobject::VirtBase: {
      // Only the most-derived object destroys virtual bases.
      typename Emitter::LabelTy SkipLabel = Ctx->getLabel();
      if (!Ctx->emitIsBaseClass({}) || !Ctx->jumpTrue(SkipLabel, {}))
        return false;
      if (!Ctx->emitGetPtrVirtBase(cast<CXXRecordDecl>(S.R->getDecl()), {}) ||
          !Ctx->emitRecordDestructionPop(S.R, {}))
        return false;
      Ctx->fallthrough(SkipLabel);
      Ctx->emitLabel(SkipLabel);
      return Ctx->emitPopPtr({});
    }
    }
    llvm_unreachable("Unhandled subobject kind");
  }

  const CXXDestructorDecl *Dtor;
  llvm::SmallVector<Subobject, 4> Subobjects;
  /// While destroying subobject I: I + 1, i.e. subobjects before that are
  /// destroyed (or being destroyed).
  unsigned DestroyedUpTo = 0;
  /// Whether any subobject's destructor may throw.
  bool AnyMayThrow = false;
};

/// Once the target constructor of a delegating constructor completes, the
/// object is complete: an exception from the delegating constructor's body
/// runs its destructor ([except.ctor]p4):
///   T(int) : T() {
///     throw 1;
///   }  // ~T() runs.
template <class Emitter>
class DelegatingCtorCleanup final : public CleanupScope<Emitter> {
public:
  DelegatingCtorCleanup(Compiler<Emitter> *Ctx, const Record *R)
      : CleanupScope<Emitter>(Ctx), R(R) {
    assert(R);
  }

  bool needsEHCleanup() const override { return true; }
  bool emitEHCleanup() override {
    return this->Ctx->emitThis({}) &&
           this->Ctx->emitRecordDestructionPop(R, {});
  }

private:
  const Record *R;
};

/// Destroys the remaining elements of an array when an element's destructor
/// throws ([except.ctor]p3):
///   S a[3];
///   // ~S() of a[1] throws -> a[0] is still destroyed.
/// While element I > 0 is destroyed, the array pointer is on top of the stack.
template <class Emitter>
class ArrayDestroyCleanup final : public CleanupScope<Emitter> {
public:
  ArrayDestroyCleanup(Compiler<Emitter> *Ctx, const Descriptor *ElemDesc,
                      SourceInfo Loc)
      : CleanupScope<Emitter>(Ctx), ElemDesc(ElemDesc), Loc(Loc) {}

  bool needsEHCleanup() const override { return Remaining != 0; }
  bool emitEHCleanup() override {
    if (Remaining == 0)
      return true;
    return this->Ctx->emitArrayElemsDestructionPop(ElemDesc, Remaining,
                                                   /*Cleanup=*/nullptr, Loc);
  }

  /// While element I is destroyed: I, i.e. elements [0, I) are still alive.
  unsigned Remaining = 0;

private:
  const Descriptor *ElemDesc;
  SourceInfo Loc;
};

/// Frees the storage of a new-expression whose initializer throws, without
/// running destructors ([expr.new]p26):
///   new T(mayThrow());  // T never existed; only the memory is released.
template <class Emitter>
class NewAllocCleanup final : public CleanupScope<Emitter> {
public:
  /// \p PtrOffset is a local holding the pointer returned by the allocation.
  NewAllocCleanup(Compiler<Emitter> *Ctx, unsigned PtrOffset, bool IsArray)
      : CleanupScope<Emitter>(Ctx), PtrOffset(PtrOffset), IsArray(IsArray) {}

  bool needsEHCleanup() const override { return true; }
  bool emitEHCleanup() override {
    return this->Ctx->emitGetLocal(PT_Ptr, PtrOffset, {}) &&
           this->Ctx->emitFree(IsArray, /*IsGlobalDelete=*/false,
                               /*RunDtors=*/false, {});
  }

  unsigned getPtrOffset() const { return PtrOffset; }

private:
  unsigned PtrOffset;
  bool IsArray;
};

/// Destroys the elements of an array new-expression constructed so far by its
/// runtime loop, in reverse order:
///   new S[n];  // Element I throws -> destroys I-1, ..., 0.
/// The loop counter holds the number of constructed elements.
template <class Emitter>
class ArrayElemsCleanup final : public CleanupScope<Emitter> {
public:
  ArrayElemsCleanup(Compiler<Emitter> *Ctx, const Expr *Source,
                    unsigned PtrOffset, unsigned IterOffset, PrimType IterT,
                    const Descriptor *ElemDesc)
      : CleanupScope<Emitter>(Ctx), Source(Source), PtrOffset(PtrOffset),
        IterOffset(IterOffset), IterT(IterT), ElemDesc(ElemDesc) {}

  bool needsEHCleanup() const override { return true; }
  bool emitEHCleanup() override {
    Compiler<Emitter> *Ctx = this->Ctx;
    typename Emitter::LabelTy StartLabel = Ctx->getLabel();
    typename Emitter::LabelTy EndLabel = Ctx->getLabel();

    // while (Iter > 0)
    Ctx->fallthrough(StartLabel);
    Ctx->emitLabel(StartLabel);
    if (!Ctx->emitGetLocal(IterT, IterOffset, Source))
      return false;
    if (!Ctx->emitZero(IterT, Source))
      return false;
    if (!Ctx->emitGT(IterT, Source))
      return false;
    if (!Ctx->jumpFalse(EndLabel, Source))
      return false;

    // --Iter;
    if (!Ctx->emitGetPtrLocal(IterOffset, Source))
      return false;
    if (!Ctx->emitDecPop(IterT, /*CanOverflow=*/false, Source))
      return false;
    // destroy Ptr[Iter];
    if (!Ctx->emitGetLocal(PT_Ptr, PtrOffset, Source))
      return false;
    if (!Ctx->emitGetLocal(IterT, IterOffset, Source))
      return false;
    if (!Ctx->emitArrayElemPtrPop(IterT, Source))
      return false;
    if (!Ctx->emitDestructionPop(ElemDesc, Source))
      return false;
    if (!Ctx->jump(StartLabel, Source))
      return false;

    Ctx->fallthrough(EndLabel);
    Ctx->emitLabel(EndLabel);
    return true;
  }

private:
  const Expr *Source;
  const unsigned PtrOffset;
  const unsigned IterOffset;
  const PrimType IterT;
  const Descriptor *ElemDesc;
};

} // namespace interp
} // namespace clang

#endif
