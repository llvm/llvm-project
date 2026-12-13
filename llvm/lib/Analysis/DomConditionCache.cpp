//===- DomConditionCache.cpp ----------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Analysis/DomConditionCache.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Support/CommandLine.h"

using namespace llvm;

// Controls the max number of dominating br conditions stored
// for a value. Zero means unlimited.
static cl::opt<unsigned> MaxDomConditions("max-dom-conditions",
                                              cl::Hidden, cl::init(64));
static void findAffectedValues(Value *Cond,
                               SmallVectorImpl<Value *> &Affected) {
  auto InsertAffected = [&Affected](Value *V) { Affected.push_back(V); };
  findValuesAffectedByCondition(Cond, /*IsAssume=*/false, InsertAffected);
}

void DomConditionCache::registerBranch(CondBrInst *BI) {
  SmallVector<Value *, 16> Affected;
  findAffectedValues(BI->getCondition(), Affected);
  for (Value *V : Affected) {
    auto &AB = AffectedValues[V];
    auto &AV = AB.Branches;
    auto &NextDomBr = AB.Next;
    if (!is_contained(AV, BI)) {
      if (MaxDomConditions == 0 || AV.size() != MaxDomConditions)
        AV.push_back(BI);
      else {
        AV[NextDomBr] = BI;
        NextDomBr = (NextDomBr + 1) % MaxDomConditions;
      }
    }
  }
}
