//===- bolt/Passes/ReorderSection.cpp - Reordering of section data --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements ReorderData class.
//
//===----------------------------------------------------------------------===//

// TODO:
// - make sure writable data isn't put on same cache line unless temporally
// local
// - estimate temporal locality by looking at CFG?

#include "bolt/Passes/ReorderData.h"
#include "bolt/Utils/CommandLineOpts.h"
#include "llvm/ADT/MapVector.h"
#include <algorithm>

#undef  DEBUG_TYPE
#define DEBUG_TYPE "reorder-data"

using namespace llvm;
using namespace bolt;

namespace opts {
extern cl::OptionCategory BoltCategory;
extern cl::OptionCategory BoltOptCategory;
extern cl::opt<JumpTableSupportLevel> JumpTables;

static cl::opt<bool>
    PrintReorderedData("print-reordered-data",
                       cl::desc("print section contents after reordering"),
                       cl::Hidden, cl::cat(BoltCategory));

enum ReorderAlgo : char {
  REORDER_COUNT         = 0,
  REORDER_FUNCS         = 1
};

static cl::opt<ReorderAlgo>
ReorderAlgorithm("reorder-data-algo",
  cl::desc("algorithm used to reorder data sections"),
  cl::init(REORDER_COUNT),
  cl::values(
    clEnumValN(REORDER_COUNT,
      "count",
      "sort hot data by read counts"),
    clEnumValN(REORDER_FUNCS,
      "funcs",
      "sort hot data by hot function usage and count")),
  cl::cat(BoltOptCategory));

static cl::opt<unsigned>
    ReorderDataMaxSymbols("reorder-data-max-symbols",
                          cl::desc("maximum number of symbols to reorder"),
                          cl::init(std::numeric_limits<unsigned>::max()),
                          cl::cat(BoltOptCategory));

static cl::opt<unsigned> ReorderDataMaxBytes(
    "reorder-data-max-bytes", cl::desc("maximum number of bytes to reorder"),
    cl::init(std::numeric_limits<unsigned>::max()), cl::cat(BoltOptCategory));

static cl::list<std::string>
ReorderSymbols("reorder-symbols",
  cl::CommaSeparated,
  cl::desc("list of symbol names that can be reordered"),
  cl::value_desc("symbol1,symbol2,symbol3,..."),
  cl::Hidden,
  cl::cat(BoltCategory));

static cl::list<std::string>
SkipSymbols("reorder-skip-symbols",
  cl::CommaSeparated,
  cl::desc("list of symbol names that cannot be reordered"),
  cl::value_desc("symbol1,symbol2,symbol3,..."),
  cl::Hidden,
  cl::cat(BoltCategory));

cl::opt<bool> ReorderInplace("reorder-data-inplace",
                             cl::desc("reorder data sections in place"),

                             cl::cat(BoltOptCategory));
}

namespace llvm {
namespace bolt {

namespace {

static constexpr uint16_t MinAlignment = 16;

bool isSupported(const BinarySection &BS) { return BS.isData() && !BS.isTLS(); }

bool filterSymbol(const BinaryData *BD, bool MovesWithGroup = false) {
  if (BD->isJumpTable() || BD->isAbsolute() ||
      (!MovesWithGroup && !BD->isMoveable()))
    return false;

  bool IsValid = true;

  if (!opts::ReorderSymbols.empty()) {
    IsValid = llvm::any_of(opts::ReorderSymbols, [&](const std::string &Name) {
      return BD->hasName(Name);
    });
  }

  if (!IsValid)
    return false;

  if (!opts::SkipSymbols.empty()) {
    for (const std::string &Name : opts::SkipSymbols) {
      if (BD->hasName(Name)) {
        IsValid = false;
        break;
      }
    }
  }

  return IsValid;
}

} // namespace

using DataOrder = ReorderData::DataOrder;

uint64_t ReorderData::getSize(BinaryData *BD, const DataGroups *Groups) {
  return Groups ? Groups->find(BD)->second.Size : BD->getSize();
}

void ReorderData::printOrder(BinaryContext &BC, const BinarySection &Section,
                             DataOrder::const_iterator Begin,
                             DataOrder::const_iterator End,
                             const DataGroups *Groups) const {
  uint64_t TotalSize = 0;
  bool PrintHeader = false;
  while (Begin != End) {
    BinaryData *BD = Begin->first;
    const uint64_t Size = getSize(BD, Groups);

    if (!PrintHeader) {
      BC.outs() << "BOLT-INFO: Hot global symbols for " << Section.getName()
                << ":\n";
      PrintHeader = true;
    }

    BC.outs() << "BOLT-INFO: " << *BD << ", moveable=" << BD->isMoveable()
              << format(", weight=%.5f\n",
                        Size ? double(Begin->second) / Size : 0.0);

    TotalSize += Size;
    ++Begin;
  }
  if (TotalSize)
    BC.outs() << "BOLT-INFO: Total hot symbol size = " << TotalSize << "\n";
}

DataOrder ReorderData::baseOrder(BinaryContext &BC,
                                 const BinarySection &Section,
                                 const DataGroups *Groups) const {
  DataOrder Order;
  if (Groups) {
    for (const auto &[Root, Group] : *Groups)
      if (Group.Size)
        Order.emplace_back(Root, Group.Count);
    return Order;
  }

  for (auto &Entry : BC.getBinaryDataForSection(Section)) {
    BinaryData *BD = Entry.second;
    if (!BD->isAtomic()) // skip sub-symbols
      continue;
    auto BDCI = BinaryDataCounts.find(BD);
    uint64_t BDCount = BDCI == BinaryDataCounts.end() ? 0 : BDCI->second;
    Order.emplace_back(BD, BDCount);
  }
  return Order;
}

void ReorderData::assignMemData(BinaryContext &BC) {
  // Map of sections (or heap/stack) to count/size.
  MapVector<StringRef, uint64_t> Counts;
  MapVector<StringRef, uint64_t> JumpTableCounts;
  uint64_t TotalCount = 0;
  for (auto &BFI : BC.getBinaryFunctions()) {
    const BinaryFunction &BF = BFI.second;
    if (!BF.hasMemoryProfile())
      continue;

    for (const BinaryBasicBlock &BB : BF) {
      for (const MCInst &Inst : BB) {
        auto ErrorOrMemAccessProfile =
            BC.MIB->tryGetAnnotationAs<MemoryAccessProfile>(
                Inst, "MemoryAccessProfile");
        if (!ErrorOrMemAccessProfile)
          continue;

        const MemoryAccessProfile &MemAccessProfile =
            ErrorOrMemAccessProfile.get();
        for (const AddressAccess &AccessInfo :
             MemAccessProfile.AddressAccessInfo) {
          if (BinaryData *BD = AccessInfo.MemoryObject) {
            BinaryDataCounts[BD->getAtomicRoot()] += AccessInfo.Count;
            Counts[BD->getSectionName()] += AccessInfo.Count;
            if (BD->getAtomicRoot()->isJumpTable())
              JumpTableCounts[BD->getSectionName()] += AccessInfo.Count;
          } else {
            Counts["Heap/stack"] += AccessInfo.Count;
          }
          TotalCount += AccessInfo.Count;
        }
      }
    }
  }

  if (!Counts.empty()) {
    BC.outs() << "BOLT-INFO: Memory stats breakdown:\n";
    for (const auto &KV : Counts) {
      StringRef Section = KV.first;
      const uint64_t Count = KV.second;
      BC.outs() << "BOLT-INFO:   " << Section << " = " << Count
                << format(" (%.1f%%)\n", 100.0 * Count / TotalCount);
      if (JumpTableCounts.count(Section) != 0) {
        const uint64_t JTCount = JumpTableCounts[Section];
        BC.outs() << "BOLT-INFO:     jump tables = " << JTCount
                  << format(" (%.1f%%)\n", 100.0 * JTCount / Count);
      }
    }
    BC.outs() << "BOLT-INFO: Total memory events: " << TotalCount << "\n";
  }
}

/// Only consider moving data that is used by the hottest functions with
/// valid profiles.
std::pair<DataOrder, unsigned>
ReorderData::sortedByFunc(BinaryContext &BC, const BinarySection &Section,
                          std::map<uint64_t, BinaryFunction> &BFs,
                          const DataGroups *Groups) const {
  std::map<BinaryData *, uint64_t> BDtoFuncCount;

  auto dataUses = [&BC](const BinaryFunction &BF, bool OnlyHot) {
    std::set<BinaryData *> Uses;
    for (const BinaryBasicBlock &BB : BF) {
      if (OnlyHot && BB.isCold())
        continue;

      for (const MCInst &Inst : BB) {
        auto ErrorOrMemAccessProfile =
            BC.MIB->tryGetAnnotationAs<MemoryAccessProfile>(
                Inst, "MemoryAccessProfile");
        if (!ErrorOrMemAccessProfile)
          continue;

        const MemoryAccessProfile &MemAccessProfile =
            ErrorOrMemAccessProfile.get();
        for (const AddressAccess &AccessInfo :
             MemAccessProfile.AddressAccessInfo) {
          if (AccessInfo.MemoryObject)
            Uses.insert(AccessInfo.MemoryObject);
        }
      }
    }
    return Uses;
  };

  for (auto &Entry : BFs) {
    BinaryFunction &BF = Entry.second;
    if (BF.hasValidProfile()) {
      SmallPtrSet<BinaryData *, 8> SeenGroups;
      for (BinaryData *BD : dataUses(BF, true)) {
        if (!BC.getFunctionForSymbol(BD->getSymbol())) {
          BinaryData *Root = BD->getAtomicRoot();
          if (Groups) {
            if (&Root->getSection() != &Section)
              continue;
            Root = BC.BinaryDataUnions.getRootUnion(Root);
            if (!SeenGroups.insert(Root).second)
              continue;
          }
          BDtoFuncCount[Root] += BF.getKnownExecutionCount();
        }
      }
    }
  }

  DataOrder Order = baseOrder(BC, Section, Groups);
  unsigned SplitPoint = Order.size();

  llvm::sort(
      Order,
      [&](const DataOrder::value_type &A, const DataOrder::value_type &B) {
        // Total execution counts of functions referencing BD.
        const uint64_t ACount = BDtoFuncCount[A.first];
        const uint64_t BCount = BDtoFuncCount[B.first];
        // Weight by number of loads/data size.
        const uint64_t ASize = getSize(A.first, Groups);
        const uint64_t BSize = getSize(B.first, Groups);
        const double AWeight = ASize ? double(A.second) / ASize : 0.0;
        const double BWeight = BSize ? double(B.second) / BSize : 0.0;
        return (ACount > BCount ||
                (ACount == BCount &&
                 (AWeight > BWeight ||
                  (AWeight == BWeight &&
                   A.first->getAddress() < B.first->getAddress()))));
      });

  for (unsigned Idx = 0; Idx < Order.size(); ++Idx) {
    if (!BDtoFuncCount[Order[Idx].first]) {
      SplitPoint = Idx;
      break;
    }
  }

  return std::make_pair(Order, SplitPoint);
}

std::pair<DataOrder, unsigned>
ReorderData::sortedByCount(BinaryContext &BC, const BinarySection &Section,
                           const DataGroups *Groups) const {
  DataOrder Order = baseOrder(BC, Section, Groups);
  unsigned SplitPoint = Order.size();

  llvm::sort(Order, [Groups](const DataOrder::value_type &A,
                             const DataOrder::value_type &B) {
    // Weight by number of loads/data size.
    const uint64_t ASize = getSize(A.first, Groups);
    const uint64_t BSize = getSize(B.first, Groups);
    const double AWeight = ASize ? double(A.second) / ASize : 0.0;
    const double BWeight = BSize ? double(B.second) / BSize : 0.0;
    return (AWeight > BWeight ||
            (AWeight == BWeight &&
             (ASize < BSize || (ASize == BSize && A.first->getAddress() <
                                                      B.first->getAddress()))));
  });

  for (unsigned Idx = 0; Idx < Order.size(); ++Idx) {
    if (!Order[Idx].second) {
      SplitPoint = Idx;
      break;
    }
  }

  return std::make_pair(Order, SplitPoint);
}

// TODO
// add option for cache-line alignment (or just use cache-line when section
// is writable)?
void ReorderData::setSectionOrder(BinaryContext &BC,
                                  BinarySection &OutputSection,
                                  DataOrder::iterator Begin,
                                  DataOrder::iterator End) {
  std::vector<BinaryData *> NewOrder;
  unsigned NumReordered = 0;
  uint64_t Offset = 0;
  uint64_t Count = 0;

  // Get the total count just for stats
  uint64_t TotalCount = 0;
  for (auto Itr = Begin; Itr != End; ++Itr)
    TotalCount += Itr->second;

  LLVM_DEBUG(dbgs() << "BOLT-DEBUG: setSectionOrder for "
                    << OutputSection.getName() << "\n");

  for (; Begin != End; ++Begin) {
    BinaryData *BD = Begin->first;

    // We can't move certain symbols.
    if (!filterSymbol(BD) ||
        (opts::ReorderInplace &&
         BC.overlapsJumpTable(BD->getAddress(), BD->getEndAddress())))
      continue;

    ++NumReordered;
    if (NumReordered > opts::ReorderDataMaxSymbols) {
      if (!NewOrder.empty())
        LLVM_DEBUG(dbgs() << "BOLT-DEBUG: processing ending on symbol "
                          << *NewOrder.back() << "\n");
      break;
    }

    uint16_t Alignment = std::max(BD->getAlignment(), MinAlignment);
    Offset = alignTo(Offset, Alignment);

    if ((Offset + BD->getSize()) > opts::ReorderDataMaxBytes) {
      if (!NewOrder.empty())
        LLVM_DEBUG(dbgs() << "BOLT-DEBUG: processing ending on symbol "
                          << *NewOrder.back() << "\n");
      break;
    }

    LLVM_DEBUG(dbgs() << "BOLT-DEBUG: " << BD->getName() << " @ 0x"
                      << Twine::utohexstr(Offset) << "\n");

    BD->setOutputLocation(OutputSection, Offset);

    // reorder sub-symbols
    for (std::pair<const uint64_t, BinaryData *> &SubBD :
         BC.getSubBinaryData(BD)) {
      if (!SubBD.second->isJumpTable()) {
        uint64_t SubOffset =
            Offset + SubBD.second->getAddress() - BD->getAddress();
        LLVM_DEBUG(dbgs() << "BOLT-DEBUG: SubBD " << SubBD.second->getName()
                          << " @ " << SubOffset << "\n");
        SubBD.second->setOutputLocation(OutputSection, SubOffset);
      }
    }

    Offset += BD->getSize();
    Count += Begin->second;
    NewOrder.push_back(BD);
  }

  OutputSection.reorderContents(NewOrder, /*Inplace=*/false);

  BC.outs() << "BOLT-INFO: reorder-data: " << Count << "/" << TotalCount
            << format(" (%.1f%%)", 100.0 * Count / TotalCount) << " events, "
            << Offset << " hot bytes\n";
}

// Build data groups from unions for in-place reordering.
ReorderData::DataGroups
ReorderData::buildGroups(BinaryContext &BC,
                         const BinarySection &Section) const {
  // Unite each hole with both neighbors.
  // TODO: Identify padding in HOLEat ranges so we can reuse it.
  BinaryData *Prev = nullptr;
  for (const auto &Entry : BC.getBinaryDataForSection(Section)) {
    BinaryData *BD = Entry.second;
    if (!BD->isAtomic() || !BD->getSize())
      continue;

    if (Prev &&
        (Prev->nameStartsWith("HOLEat") || BD->nameStartsWith("HOLEat")))
      BC.BinaryDataUnions.merge(Prev, BD);

    Prev = BD;
  }

  DataGroups Groups;
  for (const auto &Entry : BC.getBinaryDataForSection(Section)) {
    BinaryData *BD = Entry.second;

    BinaryData *Root = BC.BinaryDataUnions.getRootUnion(BD->getAtomicRoot());
    DataGroup &Group = Groups[Root];

    Group.Members.emplace_back(BD);

    // Otherwise, size will be double-counted for this union.
    if (!BD->isAtomic())
      continue;

    Group.Size += BD->getSize();

    auto Count = BinaryDataCounts.find(BD);
    if (Count != BinaryDataCounts.end())
      Group.Count += Count->second;
  }
  return Groups;
}

/// Check that all groups fit before moving any of them.
bool ReorderData::tryReorderInplace(BinarySection &Section,
                                    const DataOrder &Order,
                                    const DataGroups &Groups) {
  if (Section.getSize() > opts::ReorderDataMaxBytes)
    return false;

  uint64_t Offset = 0;
  size_t NumObjects = 0;
  for (const auto &Entry : Order) {
    BinaryData *Root = Entry.first;
    const DataGroup &Group = Groups.find(Root)->second;
    const uint64_t Start = Root->getOffset();
    Align Alignment(1);

    // An immovable atomic object can move with another atomic object.
    const bool HasPeers = llvm::any_of(Group.Members, [Root](BinaryData *BD) {
      return BD != Root && BD->isAtomic();
    });

    for (BinaryData *BD : Group.Members) {
      if (!filterSymbol(BD, HasPeers || !BD->isAtomic()) ||
          (BD->isAtomic() && BD->getSize() &&
           ++NumObjects > opts::ReorderDataMaxSymbols))
        return false;

      // Keep the alignment implied by the original offset.
      Alignment = std::max(
          {Alignment, commonAlignment(Section.getAlign(), BD->getOffset()),
           Align(BD->getAlignment())});
    }

    // Check that all members of the group will keep their original alignment
    // after reordering.
    if (alignTo(Offset, Alignment, Start) != Offset)
      return false;

    Offset += Group.Size;
  }

  std::vector<BinaryData *> NewOrder;
  Offset = 0;
  for (const auto &Entry : Order) {
    const DataGroup &Group = Groups.find(Entry.first)->second;
    const uint64_t Start = Entry.first->getOffset();

    for (BinaryData *BD : Group.Members) {
      BD->setOutputOffset(Offset + (BD->getOffset() - Start));
      if (BD->isAtomic() && BD->getSize())
        NewOrder.push_back(BD);
    }
    Offset += Group.Size;
  }
  if (llvm::any_of(NewOrder, [](BinaryData *BD) { return BD->isMoved(); }))
    Section.reorderContents(NewOrder, /*Inplace=*/true);
  return true;
}

bool ReorderData::markUnmoveableSymbols(BinaryContext &BC,
                                        BinarySection &Section) const {
  // Private symbols currently can't be moved because data can "leak" across
  // the boundary of one symbol to the next, e.g. a string that has a common
  // suffix might start in one private symbol and end with the common
  // suffix in another.
  auto isPrivate = [&](const BinaryData *BD) {
    auto Prefix = std::string("PG") + BC.AsmInfo->getInternalSymbolPrefix();
    return BD->getName().starts_with(Prefix.str());
  };
  auto Range = BC.getBinaryDataForSection(Section);
  bool FoundUnmoveable = false;
  for (auto Itr = Range.begin(); Itr != Range.end(); ++Itr) {
    BinaryData *Next =
        std::next(Itr) != Range.end() ? std::next(Itr)->second : nullptr;
    if (Itr->second->getName().starts_with("PG.")) {
      BinaryData *Prev =
          Itr != Range.begin() ? std::prev(Itr)->second : nullptr;
      bool PrevIsPrivate = Prev && isPrivate(Prev);
      bool NextIsPrivate = Next && isPrivate(Next);
      if (isPrivate(Itr->second) && (PrevIsPrivate || NextIsPrivate)) {
        Itr->second->setIsMoveable(false);
        FoundUnmoveable = true;
      }
    } else {
      // check for overlapping symbols.
      if (Next && Itr->second->getEndAddress() != Next->getAddress() &&
          Next->containsAddress(Itr->second->getEndAddress())) {
        // TODO: Merge overlapping objects once we can copy shared bytes only
        // once.
        Itr->second->setIsMoveable(false);
        Next->setIsMoveable(false);
        FoundUnmoveable = true;
      }
    }
  }
  return FoundUnmoveable;
}

Error ReorderData::runOnFunctions(BinaryContext &BC) {
  static const char *DefaultSections[] = {".rodata", ".data", ".bss", nullptr};

  if (!BC.HasRelocations || opts::ReorderData.empty())
    return Error::success();

  // For now
  if (opts::JumpTables > JTS_BASIC) {
    BC.outs() << "BOLT-WARNING: jump table support must be basic for "
              << "data reordering to work.\n";
    return Error::success();
  }

  assignMemData(BC);

  std::vector<BinarySection *> Sections;

  for (const std::string &SectionName : opts::ReorderData) {
    if (SectionName == "default") {
      for (unsigned I = 0; DefaultSections[I]; ++I)
        if (ErrorOr<BinarySection &> Section =
                BC.getUniqueSectionByName(DefaultSections[I]))
          Sections.push_back(&*Section);
      continue;
    }

    ErrorOr<BinarySection &> Section = BC.getUniqueSectionByName(SectionName);
    if (!Section) {
      BC.outs() << "BOLT-WARNING: Section " << SectionName
                << " not found, skipping.\n";
      continue;
    }

    if (!isSupported(*Section)) {
      BC.errs() << "BOLT-ERROR: Section " << SectionName << " not supported.\n";
      return createFatalBOLTError("");
    }

    Sections.push_back(&*Section);
  }

  // Dynamic relocations can only be updated for exact object starts.
  auto FixedSections = BC.SectionsWithPCRelativeDataRefs;
  if (opts::ReorderInplace) {
    for (const BinarySection &Source : BC.allocatableSections()) {
      auto Relocations = Source.dynamicRelocations();
      if (Relocations.empty())
        continue;
      FixedSections.insert(&Source);
      for (const Relocation &Rel : Relocations) {
        uint64_t Target = Rel.Addend;
        if (Rel.Symbol) {
          if (!Rel.Addend)
            continue;
          const BinaryData *Base =
              BC.getBinaryDataByName(Rel.Symbol->getName());
          if (!Base)
            continue;
          FixedSections.insert(&Base->getSection());
          Target += Base->getAddress();
        }
        if (auto Section = BC.getSectionForAddress(Target))
          FixedSections.insert(&*Section);
      }
    }
  }

  // An ignored function may use an undiscovered jump table.
  const bool CanTryInplace =
      opts::ReorderInplace &&
      llvm::none_of(BC.getBinaryFunctions(), [](const auto &Entry) {
        return Entry.second.isIgnored() && !Entry.second.hasCFG();
      });

  for (BinarySection *Section : Sections) {
    if (opts::ReorderInplace && Section->isVirtual())
      continue;

    if (opts::ReorderInplace && FixedSections.contains(Section)) {
      BC.outs() << "BOLT-INFO: keeping " << Section->getName()
                << " in place due to unsupported data relocations\n";
      continue;
    }

    const bool FoundUnmoveable = markUnmoveableSymbols(BC, *Section);
    bool Inplace =
        CanTryInplace && !FoundUnmoveable &&
        !BC.SectionsWithUnresolvedDataBoundaries.contains(Section) &&
        llvm::is_contained(opts::ReorderData, Section->getName()) &&
        !BC.overlapsJumpTable(Section->getAddress(), Section->getEndAddress());
    DataGroups Groups;
    if (Inplace)
      Groups = buildGroups(BC, *Section);
    Inplace = !Groups.empty();

    DataOrder Order;
    unsigned SplitPointIdx;

    if (opts::ReorderAlgorithm == opts::ReorderAlgo::REORDER_COUNT) {
      BC.outs() << "BOLT-INFO: reorder-sections: ordering data by count\n";
      std::tie(Order, SplitPointIdx) =
          sortedByCount(BC, *Section, Inplace ? &Groups : nullptr);
    } else {
      BC.outs() << "BOLT-INFO: reorder-sections: ordering data by funcs\n";
      std::tie(Order, SplitPointIdx) = sortedByFunc(
          BC, *Section, BC.getBinaryFunctions(), Inplace ? &Groups : nullptr);
    }

    if (Inplace && !tryReorderInplace(*Section, Order, Groups)) {
      Inplace = false;
      std::tie(Order, SplitPointIdx) =
          opts::ReorderAlgorithm == opts::ReorderAlgo::REORDER_COUNT
              ? sortedByCount(BC, *Section, nullptr)
              : sortedByFunc(BC, *Section, BC.getBinaryFunctions(), nullptr);
    }
    auto SplitPoint = Order.begin() + SplitPointIdx;

    if (opts::PrintReorderedData)
      printOrder(BC, *Section, Order.begin(), SplitPoint,
                 Inplace ? &Groups : nullptr);

    if (!Inplace) {
      if (opts::ReorderInplace)
        BC.outs()
            << "BOLT-INFO: " << Section->getName()
            << " falling back to splitting instead of in-place reordering.\n";

      // Rename sections.
      BinarySection &Hot =
          BC.registerSection(Section->getName() + ".hot", *Section);
      Hot.setOutputName(Section->getName());
      Section->setOutputName(".bolt.org" + Section->getName());

      // Reorder contents of original section.
      setSectionOrder(BC, Hot, Order.begin(), SplitPoint);

      // This keeps the original data from thinking it has been moved.
      for (std::pair<const uint64_t, BinaryData *> &Entry :
           BC.getBinaryDataForSection(*Section)) {
        if (!Entry.second->isMoved()) {
          Entry.second->setSection(*Section);
          Entry.second->setOutputSection(*Section);
        }
      }
    } else {
      BC.outs() << "BOLT-INFO: reordered " << Section->getName()
                << " in place\n";
    }
  }
  return Error::success();
}

} // namespace bolt
} // namespace llvm
