//===- InvalidationRequest.cpp - Describes a region invalidation ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/PathSensitive/InvalidationRequest.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/CallEvent.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/ProgramState.h"

using namespace clang;
using namespace ento;

InvalidationRequest InvalidationRequest::forCall(const CallEvent &Call) {
  InvalidationRequest Req(Call.getStackFrame());
  Req.Call = &Call;
  return Req;
}

InvalidationRequest &InvalidationRequest::invalidate(const MemRegion *R) {
  return invalidate(loc::MemRegionVal(R));
}

InvalidationRequest &InvalidationRequest::notifyPointerEscape() {
  NotifyPointerEscape = true;
  return *this;
}

InvalidationRequest &InvalidationRequest::passCallToPointerEscape() {
  assert(Call && "Passing a call to the pointer escape requires a call");
  PassCallToPointerEscape = true;
  return *this;
}

InvalidationRequest &InvalidationRequest::invalidateGlobalsVisibleToCall() {
  assert(Call && "Invalidating the globals of a call requires a call");
  InvalidateGlobals = true;
  return *this;
}

InvalidationRequest &InvalidationRequest::passCallToRegionChanges() {
  assert(Call && "Passing a call to the region changes requires a call");
  PassCallToRegionChanges = true;
  return *this;
}

ProgramStateRef InvalidationRequest::apply(ProgramStateRef State) const {
  // The checker callbacks take the traits as mutable.
  RegionAndSymbolInvalidationTraits ITraits = Traits;
  return State->invalidate(*this, ITraits, /*IS=*/nullptr);
}
