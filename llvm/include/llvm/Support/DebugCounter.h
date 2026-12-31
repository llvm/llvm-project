//===- llvm/Support/DebugCounter.h - Debug counter support ------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
/// This file provides an implementation of debug counters.  Debug
/// counters are a tool that let you narrow down a miscompilation to a specific
/// thing happening.
///
/// To give a use case: Imagine you have a file, very large, and you
/// are trying to understand the minimal transformation that breaks it.
/// llvm-reduce and bisection is often helpful here in narrowing it down to a
/// specific pass, but it's still a very large file, and a very complicated pass
/// to try to debug.  That is where debug counting steps in.  You can instrument
/// the pass with a debug counter before it does a certain thing, and depending
/// on the counts, it will either execute that thing or not.  The debug counter
/// itself consists of a list of chunks (inclusive numeric intervals).
/// `shouldExecute` returns true iff the list is empty or the current count is
/// in one of the chunks.
///
/// Note that a counter set to a negative number will always execute. For a
/// concrete example, during predicateinfo creation, the renaming pass replaces
/// each use with a renamed use.
////
/// If I use DEBUG_COUNTER to create a counter called "predicateinfo", and
/// variable name RenameCounter, and then instrument this renaming with a debug
/// counter, like so:
///
/// if (!Context.getDebugCounters().shouldExecute(RenameCounter))
/// <continue or return or whatever not executing looks like>
///
/// Now I can, from the command line, make it rename or not rename certain uses
/// by setting the chunk list.
/// So for example
/// bin/opt -debug-counter=predicateinfo=47
/// will skip renaming the first 47 uses, then rename one, then skip the rest.
//===----------------------------------------------------------------------===//

#ifndef LLVM_SUPPORT_DEBUGCOUNTER_H
#define LLVM_SUPPORT_DEBUGCOUNTER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/IntegerInclusiveInterval.h"
#include <string>

namespace llvm {

class Error;
class raw_ostream;

class DebugCounters {
  struct Counter {
    int64_t Count = 0;
    uint64_t CurrChunkIdx = 0;
    IntegerInclusiveIntervalUtils::IntervalList Chunks;
  };

  /// Whether shouldExecute should go through the slow path, either because some
  /// counters are enabled or because all calls should be logged.
  bool Active = false;

  bool CountAll = false;
  bool PrintCounterQueries = false;
  bool BreakOnLast = false;
  DenseMap<StringRef, Counter> Counters;

public:
  DebugCounters(bool CountAll = false, bool PrintCounterQueries = false,
                bool BreakOnLast = false)
      : Active(CountAll || PrintCounterQueries), CountAll(CountAll),
        PrintCounterQueries(PrintCounterQueries), BreakOnLast(BreakOnLast) {}

  /// Register and enable a new counter of the form "name=spec".
  LLVM_ABI Error addCounter(StringRef Spec);

private:
  bool handleCounterIncrement(Counter &Info);

public:
  LLVM_ABI bool shouldExecuteImpl(StringRef Name);
  inline bool shouldExecute(StringRef Name) {
    if (LLVM_LIKELY(!Active))
      return true;
    return shouldExecuteImpl(Name);
  }

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
  // Dump or print the current counter set into llvm::dbgs().
  LLVM_DUMP_METHOD void dump() const;
#endif
  LLVM_ABI void print(raw_ostream &OS) const;
};

#define DEBUG_COUNTER(VARNAME, COUNTERNAME, DESC)                              \
  static constexpr StringLiteral VARNAME = COUNTERNAME

} // namespace llvm
#endif
