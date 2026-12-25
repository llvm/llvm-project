//===- InvalidationRequest.h - Describes a region invalidation --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Defines InvalidationRequest, a named description of a region invalidation:
// which memory gets unknown contents, and which side effects the invalidation
// has on the globals and on the checker callbacks.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONREQUEST_H
#define LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONREQUEST_H

#include "clang/StaticAnalyzer/Core/PathSensitive/MemRegion.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/ProgramState_Fwd.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/SVals.h"
#include "llvm/ADT/SmallVector.h"

namespace clang {
class StackFrame;

namespace ento {
class CallEvent;

/// Describes a region invalidation.
///
/// The contents of the invalidated regions become unknown: they are bound to
/// fresh conjured symbols. The memory reachable from them is invalidated as
/// well, and the checkRegionChanges callbacks are run.
/// By default, an invalidated region widens to its base region, the callbacks
/// do not get a call, and no checker learns about escaped pointers.
/// Every other behavior has to be asked for by name:
///
/// \code
///   State = InvalidationRequest::forCall(Call)
///               .invalidate(Buffer)
///               .doNotInvalidateSuperRegion(BufferRegion)
///               .apply(State);
/// \endcode
///
/// Unlike ProgramState::invalidateRegions(), which derives three distinct
/// behaviors from a single CallEvent argument, the request names each of them:
/// invalidateGlobalsVisibleToCall(), passCallToPointerEscape(), and
/// passCallToRegionChanges().
class InvalidationRequest {
public:
  /// An invalidation in \p SF.
  explicit InvalidationRequest(const StackFrame *SF) : SF(SF) {}

  /// An invalidation that happens because of \p Call, in the caller's stack
  /// frame. This alone does not imply any call-specific side effect.
  static InvalidationRequest forCall(const CallEvent &Call);

  /// \name Memory to invalidate.
  /// @{
  InvalidationRequest &invalidate(SVal V) {
    Values.push_back(V);
    return *this;
  }
  InvalidationRequest &invalidate(ArrayRef<SVal> Vs) {
    Values.append(Vs.begin(), Vs.end());
    return *this;
  }
  InvalidationRequest &invalidate(const MemRegion *R);
  /// @}

  /// \name Exceptions to the default handling of particular regions.
  /// @{

  /// The contents of \p R do not change, but the values bound in it are still
  /// visited: the memory they point to is invalidated, and their symbols
  /// escape. If \p R is a SymbolicRegion, the escape of its own symbol is
  /// reported to the checkConstPointerEscape callbacks instead.
  /// The store decides this per invalidated cluster, which is keyed by the
  /// base region, so this has no effect unless \p R is a base region or is
  /// marked with doNotInvalidateSuperRegion().
  InvalidationRequest &keepContents(const MemRegion *R) {
    return addTrait(R, RegionAndSymbolInvalidationTraits::TK_PreserveContents);
  }

  /// The escape of the symbol of \p R is not reported to the checkers.
  /// The checkers filter the escaped symbols, not regions, so this has no
  /// effect unless \p R is a SymbolicRegion.
  InvalidationRequest &suppressEscape(const MemRegion *R) {
    return addTrait(R, RegionAndSymbolInvalidationTraits::TK_SuppressEscape);
  }
  /// The escape of \p Sym is not reported to the checkers.
  InvalidationRequest &suppressEscape(SymbolRef Sym) {
    Traits.setTrait(Sym, RegionAndSymbolInvalidationTraits::TK_SuppressEscape);
    return *this;
  }

  /// Only \p R is invalidated, not the base region it is part of.
  InvalidationRequest &doNotInvalidateSuperRegion(const MemRegion *R) {
    return addTrait(
        R, RegionAndSymbolInvalidationTraits::TK_DoNotInvalidateSuperRegion);
  }

  /// Every region in the memory space \p MS is invalidated.
  InvalidationRequest &invalidateEntireMemSpace(const MemSpaceRegion *MS) {
    return addTrait(MS, RegionAndSymbolInvalidationTraits::TK_EntireMemSpace);
  }

  /// The traits computed so far, for code that sets them generically, like
  /// CallEvent::getExtraInvalidatedValues().
  RegionAndSymbolInvalidationTraits &traits() { return Traits; }
  /// @}

  /// \name Side effects.
  /// @{

  /// Runs the checkPointerEscape callbacks for the pointers reachable from the
  /// invalidated regions. Checkers that track resources behind pointers (e.g.
  /// MallocChecker, StreamChecker) usually stop tracking them then, because
  /// code the analyzer does not follow may have released them.
  InvalidationRequest &notifyPointerEscape();

  /// Passes the call to the checkPointerEscape callbacks, so that the checkers
  /// can inspect the callee, e.g. to keep tracking a pointer passed to a
  /// function that is known not to release it. The escape is then reported as
  /// PSK_DirectEscapeOnCall or PSK_IndirectEscapeOnCall, depending on whether
  /// the pointer was passed directly; otherwise as PSK_EscapeOther.
  /// Requires a call (see forCall()) and notifyPointerEscape().
  InvalidationRequest &passCallToPointerEscape();

  /// Also invalidates the non-static globals the call may change: all of them,
  /// or only the ones declared in system headers if the callee is in a system
  /// header.
  /// Requires a call; see forCall().
  InvalidationRequest &invalidateGlobalsVisibleToCall();

  /// Passes the call to the checkRegionChanges callbacks, which may treat
  /// the changes differently then (e.g. MoveChecker).
  /// Requires a call; see forCall().
  InvalidationRequest &passCallToRegionChanges();
  /// @}

  /// Performs the invalidation on \p State.
  [[nodiscard]] ProgramStateRef apply(ProgramStateRef State) const;

private:
  friend class ProgramState;

  InvalidationRequest &
  addTrait(const MemRegion *R,
           RegionAndSymbolInvalidationTraits::InvalidationKinds K) {
    Traits.setTrait(R, K);
    return *this;
  }

  SmallVector<SVal, 8> Values;
  RegionAndSymbolInvalidationTraits Traits;
  const StackFrame *SF;
  const CallEvent *Call = nullptr;
  bool NotifyPointerEscape = false;
  bool PassCallToPointerEscape = false;
  bool InvalidateGlobals = false;
  bool PassCallToRegionChanges = false;
};

} // namespace ento
} // namespace clang

#endif // LLVM_CLANG_STATICANALYZER_CORE_PATHSENSITIVE_INVALIDATIONREQUEST_H
