//===- MemoryEffects.cpp - Declarative region invalidation ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "clang/StaticAnalyzer/Core/PathSensitive/MemoryEffects.h"
#include "clang/StaticAnalyzer/Core/PathSensitive/ProgramState.h"

using namespace clang;
using namespace ento;

void MemoryEffects::setEscapes(bool E) {
  assert((!Escapes || *Escapes == E) &&
         "Effects that let pointers escape cannot be mixed with ones that "
         "do not; use separate MemoryEffects");
  Escapes = E;
  if (E)
    Req.notifyPointerEscape();
}

void MemoryEffects::noteChanged(const MemRegion *Root) {
#ifndef NDEBUG
  assert(!KeptRoots.contains(Root) &&
         "The contents of an object cannot both change and stay the same; "
         "use separate MemoryEffects");
  ChangedRoots.insert(Root);
#endif
}

void MemoryEffects::noteKept(const MemRegion *Root) {
#ifndef NDEBUG
  assert(!ChangedRoots.contains(Root) &&
         "The contents of an object cannot both change and stay the same; "
         "use separate MemoryEffects");
  KeptRoots.insert(Root);
#endif
}

MemoryEffects &MemoryEffects::overwrites(SVal V) {
  setEscapes(false);
  if (const MemRegion *R = V.getAsRegion())
    noteChanged(R->getBaseRegion());
  Req.invalidate(V);
  return *this;
}

MemoryEffects &MemoryEffects::overwritesOnly(const MemRegion *R) {
  setEscapes(false);
  // The store invalidates R on its own, not as part of its base region.
  noteChanged(R);
  Req.invalidate(R).doNotInvalidateSuperRegion(R);
  return *this;
}

MemoryEffects &MemoryEffects::escapes(SVal V) {
  setEscapes(true);
  if (const MemRegion *R = V.getAsRegion())
    noteChanged(R->getBaseRegion());
  Req.invalidate(V);
  return *this;
}

ProgramStateRef MemoryEffects::apply(ProgramStateRef State) const {
  return Req.apply(State);
}

MemoryEffects &MemoryEffects::copiesFrom(const MemRegion *R) {
  setEscapes(true);
  noteKept(R->getBaseRegion());
  Req.invalidate(R).keepContents(R->getBaseRegion()).suppressEscape(R);
  return *this;
}
