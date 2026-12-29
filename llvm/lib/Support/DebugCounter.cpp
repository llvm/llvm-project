//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/Support/DebugCounter.h"

#include "DebugOptions.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/ManagedStatic.h"

using namespace llvm;

Error DebugCounters::addCounter(StringRef Spec) {
  // The strings should come in as counter=chunk_list
  auto CounterPair = Spec.split('=');
  if (CounterPair.second.empty())
    return createStringError("DebugCounter Error: " + Spec +
                             " does not have an = in it");
  StringRef CounterName = CounterPair.first;

  auto [It, Inserted] = Counters.try_emplace(CounterName);
  if (!Inserted)
    return createStringError("DebugCounter Error: duplicate debug counter " +
                             CounterName);
  Counter &Counter = It->second;

  auto ExpectedChunks =
      IntegerInclusiveIntervalUtils::parseIntervals(CounterPair.second, ':');
  if (!ExpectedChunks) {
    Counters.erase(It);
    return createStringError("DebugCounter Error: " +
                             toString(ExpectedChunks.takeError()));
  }
  Counter.Chunks = std::move(*ExpectedChunks);
  Active = true; // We have active counters now.
  return Error::success();
}

bool DebugCounters::handleCounterIncrement(Counter &Info) {
  int64_t CurrCount = Info.Count++;
  uint64_t CurrIdx = Info.CurrChunkIdx;

  if (Info.Chunks.empty())
    return true;
  if (CurrIdx >= Info.Chunks.size())
    return false;

  bool Res = Info.Chunks[CurrIdx].contains(CurrCount);
  if (BreakOnLast && CurrIdx == (Info.Chunks.size() - 1) &&
      CurrCount == Info.Chunks[CurrIdx].getEnd()) {
    LLVM_BUILTIN_DEBUGTRAP;
  }
  if (CurrCount > Info.Chunks[CurrIdx].getEnd()) {
    Info.CurrChunkIdx++;

    /// Handle consecutive blocks.
    if (Info.CurrChunkIdx < Info.Chunks.size() &&
        CurrCount == Info.Chunks[Info.CurrChunkIdx].getBegin())
      return true;
  }
  return Res;
}

bool DebugCounters::shouldExecuteImpl(StringRef Name) {
  auto It = CountAll ? Counters.try_emplace(Name).first : Counters.find(Name);
  if (It == Counters.end())
    return true;
  bool Res = handleCounterIncrement(It->second);
  if (PrintCounterQueries) {
    dbgs() << "DebugCounter " << Name << "=" << (It->second.Count - 1)
           << (Res ? " execute" : " skip") << "\n";
  }
  return Res;
}

#if !defined(NDEBUG) || defined(LLVM_ENABLE_DUMP)
LLVM_DUMP_METHOD void DebugCounters::dump() const { print(dbgs()); }
#endif

void DebugCounters::print(raw_ostream &OS) const {
  SmallVector<StringRef, 16> CounterNames(Counters.keys());
  llvm::sort(CounterNames);

  OS << "Counters and values:\n";
  for (StringRef CounterName : CounterNames) {
    const Counter &C = Counters.find(CounterName)->second;
    OS << left_justify(CounterName, 32) << ": {" << C.Count << ",";
    IntegerInclusiveIntervalUtils::printIntervals(OS, C.Chunks, ':');
    OS << "}\n";
  }
}
