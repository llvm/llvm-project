//===-- LVRange.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This implements the LVRange class.
//
//===----------------------------------------------------------------------===//

#include "llvm/DebugInfo/LogicalView/Core/LVRange.h"
#include "llvm/DebugInfo/LogicalView/Core/LVLocation.h"
#include "llvm/DebugInfo/LogicalView/Core/LVOptions.h"
#include "llvm/Support/FormatVariadic.h"
#include <queue>

using namespace llvm;
using namespace llvm::logicalview;

void LVRange::startSearch() {
  sort();
  SmallVector<LVAddress> Bounds;
  for (const LVRangeEntry &RangeEntry : RangeEntries)
    Bounds.append({RangeEntry.lower(), RangeEntry.upper() + 1});
  llvm::sort(Bounds);
  Bounds.erase(llvm::unique(Bounds), Bounds.end());

  // Sweep the addresses, with the deepest started range on top. For ranges of
  // the same level, which overlap in relocatable files, prefer the first.
  // Ended ranges are popped only when they reach the top.
  auto Less = [](const LVRangeEntry *A, const LVRangeEntry *B) {
    return std::pair(A->scope()->getLevel(), B) <
           std::pair(B->scope()->getLevel(), A);
  };
  std::priority_queue<const LVRangeEntry *, std::vector<const LVRangeEntry *>,
                      decltype(Less)>
      Started(Less);
  Segments.clear();
  const LVRangeEntry *Next = RangeEntries.data();
  const LVRangeEntry *End = Next + RangeEntries.size();
  for (LVAddress Bound : Bounds) {
    for (; Next != End && Next->lower() == Bound; ++Next)
      Started.push(Next);
    while (!Started.empty() && Started.top()->upper() < Bound)
      Started.pop();
    Segments.emplace_back(Bound,
                          Started.empty() ? nullptr : Started.top()->scope());
  }
}

// Add the pair in an ascending order, with the smallest ranges at the
// start; in that way, enclosing scopes ranges are at the end of the
// list; we assume that low <= high.
void LVRange::addEntry(LVScope *Scope, LVAddress LowerAddress,
                       LVAddress UpperAddress) {
  // We assume the low <= high.
  if (LowerAddress > UpperAddress)
    std::swap(LowerAddress, UpperAddress);

  // Record the lowest and highest seen addresses.
  if (LowerAddress < Lower)
    Lower = LowerAddress;
  if (UpperAddress > Upper)
    Upper = UpperAddress;

  // Just add the scope and range pair, in no particular order.
  RangeEntries.emplace_back(LowerAddress, UpperAddress, Scope);
  AddressRanges.insert({LowerAddress, UpperAddress});
}

void LVRange::addEntry(LVScope *Scope) {
  assert(Scope && "Scope must not be nullptr");
  // Traverse the ranges and update the ranges set only if the ranges
  // values are not already recorded.
  if (const LVLocations *Locations = Scope->getRanges())
    for (const LVLocation *Location : *Locations) {
      LVAddress LowPC = Location->getLowerAddress();
      LVAddress HighPC = Location->getUpperAddress();
      if (!hasEntry(LowPC, HighPC))
        // Add the pair of addresses.
        addEntry(Scope, LowPC, HighPC);
    }
}

// Get the scope associated with the input address.
LVScope *LVRange::getEntry(LVAddress Address) const {
  auto It = llvm::partition_point(
      Segments, [=](const auto &Segment) { return Segment.first <= Address; });
  return It == Segments.begin() ? nullptr : std::prev(It)->second;
}

// Find the associated Scope for the given ranges values.
LVScope *LVRange::getEntry(LVAddress LowerAddress,
                           LVAddress UpperAddress) const {
  for (const LVRangeEntry &RangeEntry : RangeEntries)
    if (LowerAddress >= RangeEntry.lower() && UpperAddress < RangeEntry.upper())
      return RangeEntry.scope();
  return nullptr;
}

// True if the range addresses contain the pair [LowerAddress, UpperAddress].
bool LVRange::hasEntry(LVAddress LowerAddress, LVAddress UpperAddress) const {
  return AddressRanges.contains({LowerAddress, UpperAddress});
}

// Sort the range elements for the whole Compile Unit.
void LVRange::sort() {
  auto CompareRangeEntry = [](const LVRangeEntry &lhs,
                              const LVRangeEntry &rhs) -> bool {
    if (lhs.lower() < rhs.lower())
      return true;

    // If the lower address is the same, use the upper address value in
    // order to put first the smallest interval.
    if (lhs.lower() == rhs.lower())
      return lhs.upper() < rhs.upper();

    return false;
  };

  // Sort the ranges using low address and range size.
  llvm::stable_sort(RangeEntries, CompareRangeEntry);
}

void LVRange::print(raw_ostream &OS, bool Full) const {
  size_t Indentation = 0;
  for (const LVRangeEntry &RangeEntry : RangeEntries) {
    LVScope *Scope = RangeEntry.scope();
    Scope->printAttributes(OS, Full);
    Indentation = options().indentationSize();
    if (Indentation)
      OS << " ";
    OS << formatv("[{0:x8},{1:x8}] ", RangeEntry.lower(), RangeEntry.upper())
       << formattedKind(Scope->kind()) << " " << formattedName(Scope->getName())
       << "\n";
  }
  printExtra(OS, Full);
}
