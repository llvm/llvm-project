//===- OutputSegment.cpp --------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "OutputSegment.h"
#include "ConcatOutputSection.h"
#include "Config.h"
#include "InputSection.h"
#include "Relocations.h"
#include "Sections.h"
#include "SymbolTable.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"

#include "lld/Common/CommonLinkerContext.h"
#include "lld/Common/Memory.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PointerIntPair.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/BinaryFormat/MachO.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/TimeProfiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace llvm;
using namespace llvm::MachO;
using namespace lld;
using namespace lld::macho;

static uint32_t initProt(StringRef name) {
  auto it = find_if(
      config->segmentProtections,
      [&](const SegmentProtection &segprot) { return segprot.name == name; });
  if (it != config->segmentProtections.end())
    return it->initProt;

  if (name == segment_names::text)
    return VM_PROT_READ | VM_PROT_EXECUTE;
  if (name == segment_names::pageZero)
    return 0;
  if (name == segment_names::linkEdit)
    return VM_PROT_READ;
  return VM_PROT_READ | VM_PROT_WRITE;
}

static uint32_t maxProt(StringRef name) {
  assert(config->arch() != AK_i386 &&
         "TODO: i386 has different maxProt requirements");
  auto it = find_if(
      config->segmentProtections,
      [&](const SegmentProtection &segprot) { return segprot.name == name; });
  if (it != config->segmentProtections.end())
    return it->maxProt;

  return initProt(name);
}

static uint32_t flags(StringRef name) {
  // If we ever implement shared cache output support, SG_READ_ONLY should not
  // be used for dylibs that can be placed in it.
  return name == segment_names::dataConst ? (uint32_t)SG_READ_ONLY : 0;
}

size_t OutputSegment::numNonHiddenSections() const {
  size_t count = 0;
  for (const OutputSection *osec : sections)
    count += (!osec->isHidden() ? 1 : 0);
  return count;
}

void OutputSegment::addOutputSection(OutputSection *osec) {
  inputOrder = std::min(inputOrder, osec->inputOrder);

  osec->parent = this;
  sections.push_back(osec);

  for (const SectionAlign &sectAlign : config->sectionAlignments)
    if (sectAlign.segName == name && sectAlign.sectName == osec->name)
      osec->align = sectAlign.align;
}

template <typename T, typename F> static auto compareByOrder(F ord) {
  return [=](T a, T b) { return ord(a) < ord(b); };
}

static int segmentOrder(OutputSegment *seg) {
  return StringSwitch<int>(seg->name)
      .Case(segment_names::pageZero, -4)
      .Case(segment_names::text, -3)
      .Case(segment_names::dataConst, -2)
      .Case(segment_names::data, -1)
      .Case(segment_names::llvm, std::numeric_limits<int>::max() - 1)
      // Make sure __LINKEDIT is the last segment (i.e. all its hidden
      // sections must be ordered after other sections).
      .Case(segment_names::linkEdit, std::numeric_limits<int>::max())
      .Default(seg->inputOrder);
}

static int sectionOrder(OutputSection *osec) {
  StringRef segname = osec->parent->name;
  // Sections are uniquely identified by their segment + section name.
  if (segname == segment_names::text) {
    if (osec->name == section_names::header)
      return -8;
    // `__text` needs to precede the other code sections since its
    // expected to be the largest. This means in effect that it will
    // be the section that determines whether we need thunks or not.
    if (osec->name == section_names::text)
      return -7;

    // Prioritize specific section ordering based on our knowledge. This ensures
    // that certain sections are placed in a particular order, even if they
    // are also categorized as code sections. This explicit ordering takes
    // precedence over the general code section ordering.
    int knownPriority =
        StringSwitch<int>(osec->name)
            .Case(section_names::stubs, -5)
            // needsThunks() assumes that the stubs follow __text.
            .Case(section_names::authStubs, -4)
            .Case(section_names::stubHelper, -3)
            .Case(section_names::objcStubs, -2)
            .Case(section_names::initOffsets, -1)
            .Case(section_names::unwindInfo,
                  std::numeric_limits<int>::max() - 1)
            .Case(section_names::ehFrame, std::numeric_limits<int>::max())
            .Default(0);

    if (knownPriority != 0)
      return knownPriority;

    // Ensure all code sections are contiguous with `__text` for thunk
    // calculations.
    if (sections::isCodeSection(osec->name, segment_names::text, osec->flags)) {
      return -6;
    }

    return osec->inputOrder;
  } else if (segname == segment_names::data ||
             segname == segment_names::dataConst) {
    // For each thread spawned, dyld will initialize its TLVs by copying the
    // address range from the start of the first thread-local data section to
    // the end of the last one. We therefore arrange these sections contiguously
    // to minimize the amount of memory used. Additionally, since zerofill
    // sections must be at the end of their segments, and since TLV data
    // sections can be zerofills, we end up putting all TLV data sections at the
    // end of the segment.
    switch (sectionType(osec->flags)) {
    case S_THREAD_LOCAL_VARIABLE_POINTERS:
      return std::numeric_limits<int>::max() - 3;
    case S_THREAD_LOCAL_REGULAR:
      return std::numeric_limits<int>::max() - 2;
    case S_THREAD_LOCAL_ZEROFILL:
      return std::numeric_limits<int>::max() - 1;
    case S_ZEROFILL:
      return std::numeric_limits<int>::max();
    default:
      return StringSwitch<int>(osec->name)
          .Case(section_names::authGot, -4)
          .Case(section_names::got, -3)
          .Case(section_names::lazySymbolPtr, -2)
          .Case(section_names::const_, -1)
          .Default(osec->inputOrder);
    }
  } else if (segname == segment_names::linkEdit) {
    return StringSwitch<int>(osec->name)
        .Case(section_names::chainFixups, -11)
        .Case(section_names::rebase, -10)
        .Case(section_names::binding, -9)
        .Case(section_names::weakBinding, -8)
        .Case(section_names::lazyBinding, -7)
        .Case(section_names::export_, -6)
        .Case(section_names::functionStarts, -5)
        .Case(section_names::dataInCode, -4)
        .Case(section_names::symbolTable, -3)
        .Case(section_names::indirectSymbolTable, -2)
        .Case(section_names::stringTable, -1)
        .Case(section_names::codeSignature, std::numeric_limits<int>::max())
        .Default(osec->inputOrder);
  }
  // ZeroFill sections must always be the at the end of their segments:
  // dyld checks if a segment's file size is smaller than its in-memory
  // size to detect if a segment has zerofill sections, and if so it maps
  // the missing tail as zerofill.
  if (sectionType(osec->flags) == S_ZEROFILL)
    return std::numeric_limits<int>::max();
  return osec->inputOrder;
}

void OutputSegment::sortOutputSections() {
  // Must be stable_sort() to keep special sections such as
  // S_THREAD_LOCAL_REGULAR in input order.
  llvm::stable_sort(sections, compareByOrder<OutputSection *>(sectionOrder));
}

void OutputSegment::assignAddressesToStartEndSymbols() {
  for (Defined *d : segmentStartSymbols)
    d->value = addr;
  for (Defined *d : segmentEndSymbols)
    d->value = addr + vmSize;
}

void macho::sortOutputSegments() {
  llvm::stable_sort(outputSegments,
                    compareByOrder<OutputSegment *>(segmentOrder));
}

static DenseMap<StringRef, OutputSegment *> nameToOutputSegment;
std::vector<OutputSegment *> macho::outputSegments;

void macho::resetOutputSegments() {
  outputSegments.clear();
  nameToOutputSegment.clear();
}

static StringRef maybeRenameSegment(StringRef name) {
  auto newName = config->segmentRenameMap.find(name);
  if (newName != config->segmentRenameMap.end())
    return newName->second;
  return name;
}

OutputSegment *macho::getOrCreateOutputSegment(StringRef name) {
  name = maybeRenameSegment(name);

  OutputSegment *&segRef = nameToOutputSegment[name];
  if (segRef)
    return segRef;

  segRef = make<OutputSegment>();
  segRef->name = name;
  segRef->maxProt = maxProt(name);
  segRef->initProt = initProt(name);
  segRef->flags = flags(name);

  outputSegments.push_back(segRef);
  return segRef;
}

namespace {
class BoundaryTable;
struct BranchExtension;

// Allocated only for boundaries that have hosted a proposed extension.
struct BoundaryPlan {
  uint32_t reservedSize = 0;
  uint32_t plannedSize = 0;
  SmallVector<BranchExtension *, 2> extensions;
};
} // namespace

namespace lld::macho {
/// Models an extender insertion point after an input section.
///
/// \code
/// current isec (i)  planned extensions   padding      next isec (i+1)
/// |----------------|--- boundary (i) ---|............|
/// ^                ^                    ^
/// getInputVA()     getInputEndVA()      getNextExtensionVA()
/// \endcode
class InputSectionBoundary {
public:
  InputSectionBoundary(ConcatOutputSection *osec, ConcatInputSection *isec,
                       const uint64_t &isecVA)
      : osec(osec), isec(isec), isecSize(isec->getSize()),
        isecAlign(isec->align), isecVA(isecVA) {}

  uint64_t getInputVA() const { return isecVA; }
  uint64_t getInputEndVA() const { return isecVA + isecSize; }
  uint64_t getNextExtensionVA(const BranchExtender &extender) const {
    return alignToPowerOf2(getInputEndVA() + getPlannedSize(),
                           extender.getAlign());
  }
  ConcatOutputSection *const osec;
  ConcatInputSection *const isec;
  // Copied from isec, so that evaluating a layout does not touch the inputs.
  const uint64_t isecSize;
  const uint32_t isecAlign;

  // Space retained from prior proposals to account for extensions when
  // computing callsite and callee addresses for the next planning pass.
  uint32_t getReservedSize() const { return plan ? plan->reservedSize : 0; }
  // Space used by this pass's proposed extensions, including alignment padding.
  // Recomputed each pass; it may be smaller or larger than the reservation.
  uint32_t getPlannedSize() const { return plan ? plan->plannedSize : 0; }
  ArrayRef<BranchExtension *> getPlannedExtensions() const {
    return plan ? ArrayRef<BranchExtension *>(plan->extensions)
                : ArrayRef<BranchExtension *>();
  }

private:
  friend class ::BoundaryTable;
  // The isec's address under the current layout, kept in BoundaryTable.
  const uint64_t &isecVA;
  BoundaryPlan *plan = nullptr;
};
} // namespace lld::macho

namespace {
// Prefer the first usable boundary in ascending (lowest) or descending
// (highest) address order.
enum class BoundaryPreference { lowest, highest };

// Tracks eligible boundaries in output-segment layout order and supports
// searching for extension placements.
class BoundaryTable {
public:
  BoundaryTable(ArrayRef<OutputSection *> sections,
                const OutputSectionAttributesMap &osecAttrs);

  auto begin() { return boundaries.begin(); }
  auto end() { return boundaries.end(); }
  bool empty() const { return boundaries.empty(); }
  size_t size() const { return boundaries.size(); }
  const InputSectionBoundary &operator[](size_t i) const {
    return boundaries[i];
  }

  InputSectionBoundary *
  findExtenderPlacementInRange(uint64_t lowVA, uint64_t highVA,
                               BoundaryPreference preference,
                               const BranchExtender &extender);
  BoundaryPlan &getOrCreatePlan(InputSectionBoundary &boundary);
  void resetPlannedSpace() {
    for (const auto &plan : activePlans) {
      plan->plannedSize = 0;
      plan->extensions.clear();
    }
  }
  bool growReservations() {
    bool grew = false;
    for (const auto &plan : activePlans)
      if (plan->reservedSize < plan->plannedSize) {
        plan->reservedSize = plan->plannedSize;
        grew = true;
      }
    return grew;
  }

private:
  friend class BranchExtensionPlanner;
  // Search coarse boundaries before the full table to concentrate extensions at
  // shared boundaries for locality.
  SpecificBumpPtrAllocator<InputSectionBoundary> boundaryAllocator;
  MutableArrayRef<InputSectionBoundary> boundaries;
  // A flat table storing each isec's VA under the proposed layout, to avoid
  // scattered memory accesses during planning.
  SmallVector<uint64_t, 0> isecVAs;
  SmallVector<size_t, 0> coarseBoundaryIndices;
  // Each coarse boundary's input end address under the current layout, kept
  // together so that searching them does not touch the boundaries.
  SmallVector<uint64_t, 0> coarseInputEndVAs;
  // Each plan is registered once on first allocation. Inactive boundaries
  // need no per-pass reset or reservation-growth work.
  SmallVector<std::unique_ptr<BoundaryPlan>, 0> activePlans;
};

static bool inBranchRange(uint64_t from, uint64_t to) {
  return to >= from ? to - from <= target->forwardBranchRange
                    : from - to <= target->backwardBranchRange;
}

BoundaryTable::BoundaryTable(ArrayRef<OutputSection *> sections,
                             const OutputSectionAttributesMap &osecAttrs) {
  // Concentrate extensions at shared insertion points to improve their code
  // locality. Select these points from input sizes and alignment before any
  // extensions are reserved so the candidate set stays stable across retries.
  // The backend controls spacing; searches fall back to all input boundaries
  // when no coarse candidate fits, preserving placements in narrow ranges.
  SmallVector<ConcatOutputSection *, 2> extenderHostOsecs;
  size_t numIsecs = 0;
  for (auto *osec : sections) {
    if (!osec->isNeeded() || !osecAttrs.at(osec).containsBranchSource)
      continue;
    // Only a ConcatOutputSection can contain a branch source.
    auto *section = cast<ConcatOutputSection>(osec);
    extenderHostOsecs.push_back(section);
    numIsecs += section->inputs.size();
  }

  boundaries = {boundaryAllocator.Allocate(numIsecs), numIsecs};
  // Zero the table first, on one thread: threads faulting its pages in at the
  // same time contend with each other.
  std::memset(static_cast<void *>(boundaries.data()), 0,
              numIsecs * sizeof(InputSectionBoundary));
  isecVAs.resize(numIsecs);
  size_t firstBoundary = 0;
  for (auto *section : extenderHostOsecs) {
    parallelFor(0, section->inputs.size(), [&](size_t i) {
      // For performance, borrow outSecOff to hold the input's position in the
      // boundary table.
      section->inputs[i]->outSecOff = firstBoundary + i;
      new (&boundaries[firstBoundary + i]) InputSectionBoundary(
          section, section->inputs[i], isecVAs[firstBoundary + i]);
    });
    firstBoundary += section->inputs.size();
  }

  uint64_t va = sections.front()->parent->addr;
  uint64_t lastVA = va;
  size_t index = 0;
  for (auto *osec : sections) {
    if (!osec->isNeeded())
      continue;
    va = alignToPowerOf2(va, osec->align);
    const auto &attrs = osecAttrs.at(osec);
    auto *section = dyn_cast<ConcatOutputSection>(osec);
    if (!section || !attrs.containsBranchSource) {
      va += attrs.size;
      continue;
    }
    uint64_t sectionVA = va;
    for (const auto &boundary :
         boundaries.slice(index, section->inputs.size())) {
      va = sectionVA + alignToPowerOf2(va - sectionVA, boundary.isecAlign) +
           boundary.isecSize;
      if (coarseBoundaryIndices.empty() ||
          va - lastVA >= target->coarseBoundarySpacing) {
        coarseBoundaryIndices.push_back(&boundary - boundaries.begin());
        lastVA = va;
      }
    }
    index += section->inputs.size();
  }
  assert(!boundaries.empty() && "segment must contain a code input section");
  if (coarseBoundaryIndices.back() != boundaries.size() - 1)
    coarseBoundaryIndices.push_back(boundaries.size() - 1);
}

BoundaryPlan &BoundaryTable::getOrCreatePlan(InputSectionBoundary &boundary) {
  if (!boundary.plan) {
    activePlans.push_back(std::make_unique<BoundaryPlan>());
    boundary.plan = activePlans.back().get();
  }
  return *boundary.plan;
}

template <typename BoundaryRange, typename Predicate>
static InputSectionBoundary *findInDirection(BoundaryRange &&boundaries,
                                             BoundaryPreference preference,
                                             Predicate predicate) {
  for (auto *boundary : llvm::reverse_conditionally(
           boundaries, preference == BoundaryPreference::highest))
    if (predicate(*boundary))
      return boundary;
  return nullptr;
}

InputSectionBoundary *
BoundaryTable::findExtenderPlacementInRange(uint64_t lowVA, uint64_t highVA,
                                            BoundaryPreference preference,
                                            const BranchExtender &extender) {
  if (lowVA > highVA)
    return nullptr;

  auto isUsable = [&](const InputSectionBoundary &boundary) {
    uint64_t va = boundary.getNextExtensionVA(extender);
    return lowVA <= va && va <= highVA;
  };

  size_t coarseBegin =
      llvm::lower_bound(coarseInputEndVAs, lowVA) - coarseInputEndVAs.begin();
  size_t coarseEnd =
      llvm::upper_bound(coarseInputEndVAs, highVA) - coarseInputEndVAs.begin();
  auto coarseRange = llvm::map_range(
      llvm::make_range(coarseBoundaryIndices.begin() + coarseBegin,
                       coarseBoundaryIndices.begin() + coarseEnd),
      [&](size_t index) { return &boundaries[index]; });
  if (auto *boundary = findInDirection(coarseRange, preference, isUsable))
    return boundary;

  auto begin =
      partition_point(boundaries, [&](const InputSectionBoundary &boundary) {
        return boundary.getInputEndVA() < lowVA;
      });
  auto end =
      partition_point(boundaries, [&](const InputSectionBoundary &boundary) {
        return boundary.getInputEndVA() <= highVA;
      });
  auto range =
      llvm::map_range(llvm::make_range(begin, end),
                      [](InputSectionBoundary &boundary) { return &boundary; });
  return findInDirection(range, preference, isUsable);
}

struct CallSite {
  Relocation &reloc;
  // Stored inline to avoid repeatedly dereferencing reloc.
  const uint32_t relocOffset;
  // The position of the callsite's input in BoundaryTable, or within its chunk
  // while the callsite is in a CallChunk.
  uint32_t isecIndex;
};

// A run of a callee's callsites that take the same first hop in this proposal.
// Callsites in no run are direct calls.
struct FarCallSiteRange {
  // Positions in Callee::callsites.
  size_t begin;
  size_t end;
  BranchExtension *extension;
};

// Where a callee is: at an offset from an address that each layout updates, at
// an address that no layout changes, or unknown.
class CalleeLocation {
public:
  // Unknown.
  CalleeLocation() = default;
  static CalleeLocation getRelative(const uint64_t *baseVA, uint64_t offset) {
    return {baseVA, /*isAbsolute=*/false, offset};
  }
  static CalleeLocation getAbsolute(uint64_t va) {
    return {nullptr, /*isAbsolute=*/true, va};
  }

  // The VA under the current layout.
  std::optional<uint64_t> getVA() const {
    if (const auto *baseVA = baseVAAndIsAbsolute.getPointer())
      return *baseVA + offset;
    if (baseVAAndIsAbsolute.getInt())
      return offset;
    return std::nullopt;
  }

private:
  CalleeLocation(const uint64_t *baseVA, bool isAbsolute, uint64_t offset)
      : baseVAAndIsAbsolute(baseVA, isAbsolute), offset(offset) {}

  // Without a base, the bit says whether offset is itself the VA.
  PointerIntPair<const uint64_t *, 1, bool> baseVAAndIsAbsolute;
  uint64_t offset = 0;
};

struct Callee {
  Callee(const Relocation &reloc, CalleeLocation location)
      : sym(cast<Symbol *>(reloc.referent)), addend(reloc.getAddend()),
        location(location) {}

  Symbol *const sym;
  const int64_t addend;
  MutableArrayRef<CallSite> callsites;
  // The callsites a proposal must visit in the reserved layout: those before
  // farLowerEnd are below the callee, those from farUpperBegin on are at or
  // above it, and those between stay direct. An unknown callee VA visits all of
  // them as upper.
  size_t farLowerEnd = 0;
  size_t farUpperBegin = 0;
  // This callee's extensions in BranchExtensionPlanner::extensionsByCallee,
  // which are rebuilt for each layout proposal.
  size_t extensionsBegin = 0;
  size_t extensionsEnd = 0;
  // This callee's runs in BranchExtensionPlanner::farCallSites, in address
  // order.
  size_t farCallSitesBegin = 0;
  size_t farCallSitesEnd = 0;
  // If its VA is unknown, pessimistically choose one hop of the enabled
  // extender with the greatest reach. Otherwise, optimistically try extenders
  // in ascending order of reach.
  const CalleeLocation location;
};

struct BranchExtension {
  BranchExtension(Callee &callee, InputSectionBoundary &boundary,
                  const BranchExtender &extender,
                  BranchExtension *inwardChainedExtension, uint64_t va)
      : callee(callee), boundary(boundary), extender(extender),
        inwardChainedExtension(inwardChainedExtension), va(va) {}

  size_t size() const { return extender.getSize(); }
  uint32_t align() const { return extender.getAlign(); }
  uint64_t lowestCallVAInRange() const {
    return va - std::min(va, target->forwardBranchRange);
  }
  uint64_t highestCallVAInRange() const {
    return SaturatingAdd(va, target->backwardBranchRange);
  }

  // The ultimate destination is needed to materialize the extension body.
  Callee &callee;

  // The insertion boundary connects the proposal to its owning text section.
  InputSectionBoundary &boundary;
  const BranchExtender &extender;

  // The next extension toward the callee. A null pointer means this extension
  // branches directly to the final target.
  BranchExtension *inwardChainedExtension;

  // The proposed or exact address is used for branch-range validation.
  uint64_t va = 0;
  ConcatInputSection *isec = nullptr;
  Defined *sym = nullptr;
};

// Canonical callee identity has two forms: <isec*, offset> for non-binding
// definitions, or <sym*, addend> for other targets.
using CalleeKey = std::pair<const void *, uint64_t>;

static CalleeKey makeCalleeKey(Symbol *sym, int64_t addend) {
  if (const auto *defined = dyn_cast<Defined>(sym);
      defined && !needsBinding(sym))
    return {defined->isec(), defined->value + addend};
  return {sym, static_cast<uint64_t>(addend)};
}

class BranchExtensionPlanner {
public:
  BranchExtensionPlanner(OutputSegment &segment,
                         const OutputSectionAttributesMap &osecAttrs);

  void run();

private:
  OutputSegment &segment;
  BoundaryTable boundaries;
  SpecificBumpPtrAllocator<CallSite> callsiteAllocator;
  std::vector<SpecificBumpPtrAllocator<Callee>> calleeAllocators;
  SmallVector<Callee *, 0> callees;
  // The callees the current proposal plans, in planning order. They include
  // every callee with extensions.
  SmallVector<Callee *, 0> calleesToPlan;
  // Identifies branch-source sections that can host extenders and provides
  // fixed sizes for other sections when evaluating tentative layouts.
  const OutputSectionAttributesMap &osecAttrs;
  // Direct relocs valid in reservation layout may be invalid in proposal.
  // Register these relocs to use extension so that reservation may be updated.
  DenseSet<const Relocation *> requiredExtenderRelocs;
  // The extensions of the current proposal, grouped by callee.
  SpecificBumpPtrAllocator<BranchExtension> extensionAllocator;
  SmallVector<BranchExtension *, 0> extensionsByCallee;
  // The extension each far callsite takes, grouped by callee. Neighbors mostly
  // take the same one, and each proposal can start over by just discarding the
  // vector's contents.
  SmallVector<FarCallSiteRange, 0> farCallSites;

  uint64_t getCallVA(const CallSite &callsite) const {
    return boundaries.isecVAs[callsite.isecIndex] + callsite.relocOffset;
  }
  // Whether a direct branch from the callsite reaches va.
  bool canReachDirectly(const CallSite &callsite, uint64_t va) const {
    return inBranchRange(getCallVA(callsite), va);
  }
  // Only the ends of a range of callsites are checked against a branch range,
  // which holds for a sorted range.
  bool isSortedByAddress(ArrayRef<CallSite> callsites) const {
    return llvm::is_sorted(callsites,
                           [&](const CallSite &a, const CallSite &b) {
                             return getCallVA(a) < getCallVA(b);
                           });
  }

  ArrayRef<BranchExtension *> getExtensions(const Callee &callee) const {
    if (callee.extensionsBegin == callee.extensionsEnd)
      return {};
    return ArrayRef(extensionsByCallee.begin() + callee.extensionsBegin,
                    extensionsByCallee.begin() + callee.extensionsEnd);
  }

  ArrayRef<FarCallSiteRange> getFarCallSites(const Callee &callee) const {
    if (callee.farCallSitesBegin == callee.farCallSitesEnd)
      return {};
    return ArrayRef(farCallSites.begin() + callee.farCallSitesBegin,
                    farCallSites.begin() + callee.farCallSitesEnd);
  }

  // fn returns false to stop.
  template <typename Fn>
  void forEachDirectCallSiteRange(const Callee &callee, Fn fn) const {
    ArrayRef<CallSite> callsites = callee.callsites;
    size_t next = 0;
    for (const auto &neighbors : getFarCallSites(callee)) {
      assert(next <= neighbors.begin && "entries must be in callsite order");
      if (next != neighbors.begin &&
          !fn(callsites.slice(next, neighbors.begin - next)))
        return;
      next = neighbors.end;
    }
    if (next != callsites.size())
      fn(callsites.drop_front(next));
  }

  template <typename Fn> void forEachExtenderHostOutputSections(Fn fn) {
    for (auto *osec : segment.getSections())
      if (auto *section = dyn_cast<ConcatOutputSection>(osec);
          section && section->isNeeded() &&
          osecAttrs.at(osec).containsBranchSource)
        fn(section);
  }

  CalleeLocation locateCallee(const Relocation &reloc) const;
  template <typename Fn> void evaluateLayout(Fn preserveSpaceForBoundary);
  void computeCallsitesToVisit();
  void computeCalleesToPlan();

  InputSectionBoundary *
  findChainBoundaryTowardCallsite(uint64_t callVA, uint64_t chainTipVA,
                                  const BranchExtender &extender);
  BranchExtension *planRoute(Callee &callee, uint64_t callVA,
                             BoundaryPreference preference,
                             const BranchExtender &extender);
  template <typename CallSiteRange>
  void planSide(Callee &callee, CallSiteRange &&callsites,
                BoundaryPreference preference);
  void planExtensionsForCallee(Callee &callee);
  void buildProposal();

  bool recoverFromInvalidProposal();
  bool promoteOutOfRangeDirectCalls();
  bool isLayoutValid();
  void instantiateExtension(BranchExtension &extension, StringRef name,
                            bool includeInSymtab);
  void finalize();
};
} // namespace

namespace lld::macho {
constexpr size_t numShards = 32;
static size_t getInputsPerChunk(size_t numInputs) {
  return std::max<size_t>(numInputs / (4 * parallel::getThreadCount()), 4096);
}

// The planner needs the segment's branch calls grouped by callee: one Callee
// per target, holding all of its callsites. Both finding the calls and
// grouping them run in parallel.
//
// computeOsecAttrs() finds the calls. It reads the inputs in chunks, each on
// its own thread, and leaves every chunk's calls in its section's attributes.
//
// The planner's constructor groups them. Two threads must never create the
// same callee, so callees are divided among numShards shards, and each shard
// is grouped on its own thread with its own map and no locks. A call's shard
// is taken from a hash of its callee: every call to a callee then has the same
// shard, and callees spread evenly over the shards. So that a shard's thread
// can read just its own calls, each chunk keeps one list of calls per shard.
//
// Each callee's symbol and its callsite order follow the order in which the
// calls were found, the scan order. A shard reads its calls chunk by chunk,
// which is scan order, so the first call it sees for a callee is the first in
// the whole scan.
struct CallChunk {
  // Each shard's calls in scan order, each with its callee's key so that
  // grouping needs no trip to the relocation or its symbol.
  std::array<SmallVector<std::pair<CalleeKey, CallSite>, 0>, numShards>
      shardCalls;
};

OutputSectionAttributes::OutputSectionAttributes() = default;
OutputSectionAttributes::OutputSectionAttributes(OutputSectionAttributes &&) =
    default;
OutputSectionAttributes &
OutputSectionAttributes::operator=(OutputSectionAttributes &&) = default;
OutputSectionAttributes::~OutputSectionAttributes() = default;
} // namespace lld::macho

namespace {
// Group the segment's branch calls by callee, once. Identity and callsite
// locations survive retries; addresses and routes belong to each proposal.
BranchExtensionPlanner::BranchExtensionPlanner(
    OutputSegment &segment, const OutputSectionAttributesMap &osecAttrs)
    : segment(segment), boundaries(segment.getSections(), osecAttrs),
      osecAttrs(osecAttrs) {
  // CallSite::isecIndex stores positions in boundaries in 32 bits for
  // performance.
  if (!isUInt<32>(boundaries.size()))
    fatal("too many input sections (" + Twine(boundaries.size()) +
          ") to plan branch extensions");

  // Each chunk of calls, and where its inputs start in boundaries.
  SmallVector<std::pair<const CallChunk *, uint32_t>, 0> callChunks;
  for (auto *osec : segment.getSections()) {
    if (!osec->isNeeded())
      continue;
    const auto &attrs = osecAttrs.at(osec);
    if (!attrs.containsBranchSource)
      continue;
    ArrayRef<ConcatInputSection *> inputs =
        cast<ConcatOutputSection>(osec)->inputs;
    // outSecOff is borrowed to hold the input's position in the boundary table.
    uint32_t firstIsecIndex = inputs.front()->outSecOff;
    size_t inputsPerChunk = getInputsPerChunk(inputs.size());
    for (const auto &callChunk : attrs.callChunks) {
      callChunks.push_back({&callChunk, firstIsecIndex});
      firstIsecIndex += inputsPerChunk;
    }
  }

  // Each shard owns a contiguous range of the callsite storage.
  std::array<size_t, numShards> shardBase;
  size_t numCalls = 0;
  for (size_t shard = 0; shard != numShards; ++shard) {
    shardBase[shard] = numCalls;
    for (const auto *callChunk : make_first_range(callChunks))
      numCalls += callChunk->shardCalls[shard].size();
  }
  CallSite *storage = callsiteAllocator.Allocate(numCalls);

  calleeAllocators.resize(numShards);
  struct PendingCallee {
    Callee *callee = nullptr;
    // The first call to the callee.
    const Relocation *firstReloc = nullptr;
    size_t numCallsites = 0;
    // Where the next callsite goes, so that filling them in needs no trip to
    // the callee.
    CallSite *nextCallsite = nullptr;
  };
  std::array<SmallVector<Callee *, 0>, numShards> shardCallees;
  parallelFor(0, numShards, [&](size_t shard) {
    // A MapVector is used for speed. It keeps the callees in the order the
    // shard first saw them, and planning is faster with them handed over, and
    // their callsites laid out, in that order.
    MapVector<CalleeKey, PendingCallee> pendingCallees;
    // Find the shard's callees, and count each callee's callsites.
    for (const auto *callChunk : make_first_range(callChunks)) {
      for (const auto &[calleeKey, callsite] : callChunk->shardCalls[shard]) {
        auto &pending = pendingCallees[calleeKey];
        // Creating the callee takes several cache misses in a row. They are
        // created together below, where the misses of different callees
        // overlap.
        if (!pending.firstReloc)
          pending.firstReloc = &callsite.reloc;
        ++pending.numCallsites;
      }
    }
    // Create the callees, and give each its part of the callsite storage, now
    // that its size is known.
    SpecificBumpPtrAllocator<Callee> localAllocator;
    CallSite *next = storage + shardBase[shard];
    for (auto &pending : make_second_range(pendingCallees)) {
      pending.callee = new (localAllocator.Allocate())
          Callee(*pending.firstReloc, locateCallee(*pending.firstReloc));
      pending.callee->callsites = {next, pending.numCallsites};
      pending.nextCallsite = next;
      next += pending.numCallsites;
    }
    // Fill in the callsites.
    for (const auto &[callChunk, firstIsecIndex] : callChunks) {
      for (const auto &[calleeKey, callsite] : callChunk->shardCalls[shard]) {
        auto &pending = pendingCallees[calleeKey];
        new (pending.nextCallsite)
            CallSite{callsite.reloc, callsite.relocOffset,
                     firstIsecIndex + callsite.isecIndex};
        ++pending.nextCallsite;
      }
    }
    for (const auto &pending : make_second_range(pendingCallees))
      shardCallees[shard].push_back(pending.callee);
    calleeAllocators[shard] = std::move(localAllocator);
  });

  size_t numCallees = 0;
  for (const auto &local : shardCallees)
    numCallees += local.size();
  callees.reserve(numCallees);
  for (const auto &local : shardCallees)
    callees.append(local.begin(), local.end());
}

// Locate the callee of a branch relocation, including stubs anywhere in the
// segment, without relying on addresses having been finalized.
CalleeLocation
BranchExtensionPlanner::locateCallee(const Relocation &reloc) const {
  // Try to locate targets in the current segment, plus absolute symbols and
  // finalized stubs; other targets are unknown.
  auto *sym = cast<Symbol *>(reloc.referent);
  int64_t addend = reloc.getAddend();

  if (sym->isInStubs() && addend == 0) {
    if (in.stubs->isFinal)
      return CalleeLocation::getAbsolute(sym->getStubVA());
    if (in.stubs->isNeeded() && in.stubs->parent == &segment)
      return CalleeLocation::getRelative(
          &in.stubs->addr, uint64_t(sym->stubsIndex) * target->stubSize);
    return {};
  }

  auto *defined = dyn_cast<Defined>(sym);
  if (!defined)
    return {};

  if (in.objcStubs && defined->isec() == in.objcStubs->isec &&
      in.objcStubs->isNeeded()) {
    if (in.objcStubs->isec->isFinal)
      return CalleeLocation::getAbsolute(defined->getVA() + addend);
    if (in.objcStubs->parent == &segment)
      return CalleeLocation::getRelative(&in.objcStubs->addr,
                                         defined->value + addend);
    return {};
  }

  if (defined->isAbsolute())
    return CalleeLocation::getAbsolute(defined->getVA() + addend);
  if (auto *isec = dyn_cast_or_null<ConcatInputSection>(defined->isec());
      isec && isec->parent && isec->parent->isNeeded() &&
      isec->parent->parent == &segment) {
    // For an input in the boundary table, outSecOff is borrowed to hold its
    // position there.
    if (isec->outSecOff < boundaries.size() &&
        boundaries[isec->outSecOff].isec == isec)
      return CalleeLocation::getRelative(&boundaries.isecVAs[isec->outSecOff],
                                         defined->value + addend);
    return CalleeLocation::getRelative(
        &isec->parent->addr, isec->outSecOff + defined->value + addend);
  }
  return {};
}

// Recompute section and input addresses.
// Addresses based on reserved space feed proposal building; addresses based
// on planned extensions feed validation.
template <typename Fn>
void BranchExtensionPlanner::evaluateLayout(Fn preserveSpaceForBoundary) {
  uint64_t va = segment.addr;
  auto boundaryIt = boundaries.begin();
  for (auto *osec : segment.getSections()) {
    if (!osec->isNeeded())
      continue;
    va = alignToPowerOf2(va, osec->align);
    uint64_t sectionVA = va;
    osec->addr = sectionVA;
    const auto &attrs = osecAttrs.at(osec);
    if (!attrs.containsBranchSource) {
      va += attrs.size;
      continue;
    }

    while (boundaryIt != boundaries.end() && boundaryIt->osec == osec) {
      auto &boundary = *boundaryIt++;

      va = sectionVA + alignToPowerOf2(va - sectionVA, boundary.isecAlign);
      boundaries.isecVAs[&boundary - boundaries.begin()] = va;
      va += boundary.isecSize;

      preserveSpaceForBoundary(boundary, va);
    }
  }
  assert(boundaryIt == boundaries.end());
  boundaries.coarseInputEndVAs.clear();
  for (size_t index : boundaries.coarseBoundaryIndices)
    boundaries.coarseInputEndVAs.push_back(boundaries[index].getInputEndVA());
}

void BranchExtensionPlanner::computeCallsitesToVisit() {
  // A registered relocation needs an extension even when it is in range, so
  // those proposals visit every callsite.
  const bool visitAll = !requiredExtenderRelocs.empty();
  parallelForEach(callees, [&](const auto &callee) {
    callee->farLowerEnd = 0;
    callee->farUpperBegin = 0;
    std::optional<uint64_t> va = callee->location.getVA();
    if (!va)
      return;

    const uint64_t calleeVA = *va;
    MutableArrayRef<CallSite> callsites = callee->callsites;
    // Callsites are sorted by address, so the first and last decide the common
    // case of a callee that all of them reach directly.
    if (!visitAll && canReachDirectly(callsites.front(), calleeVA) &&
        canReachDirectly(callsites.back(), calleeVA)) {
      callee->farUpperBegin = callsites.size();
    } else {
      size_t split =
          llvm::partition_point(callsites,
                                [&](const CallSite &callsite) {
                                  return getCallVA(callsite) < calleeVA;
                                }) -
          callsites.begin();
      callee->farLowerEnd = callee->farUpperBegin = split;
      if (!visitAll) {
        // Those beyond direct range are a prefix of lower and a suffix of
        // upper.
        callee->farLowerEnd =
            llvm::partition_point(callsites.take_front(split),
                                  [&](const CallSite &callsite) {
                                    return !canReachDirectly(callsite,
                                                             calleeVA);
                                  }) -
            callsites.begin();
        callee->farUpperBegin =
            llvm::partition_point(callsites.drop_front(split),
                                  [&](const CallSite &callsite) {
                                    return canReachDirectly(callsite, calleeVA);
                                  }) -
            callsites.begin();
      }
    }
  });
}

void BranchExtensionPlanner::computeCalleesToPlan() {
  // Planning does nothing for a callee with no callsites to visit and no stale
  // extensions to clear, which is most callees.
  SmallVector<char, 0> toPlan(callees.size());
  parallelFor(0, callees.size(), [&](size_t i) {
    const auto &callee = *callees[i];
    toPlan[i] = callee.extensionsBegin != callee.extensionsEnd ||
                callee.farLowerEnd != 0 ||
                callee.farUpperBegin != callee.callsites.size();
  });
  calleesToPlan.clear();
  for (auto [callee, selected] : zip(callees, toPlan))
    if (selected)
      calleesToPlan.push_back(callee);
  // Sorting the few callees planned in each proposal is cheaper than sorting
  // every callee once. Their keys are copied out first: a comparison would
  // otherwise load the callee and then its first callsite, both likely cache
  // misses.
  struct SortKey {
    uint32_t isecIndex;
    const Relocation *reloc;
    Callee *callee;
  };
  SmallVector<SortKey, 0> keys(calleesToPlan.size());
  parallelFor(0, keys.size(), [&](size_t i) {
    const CallSite &first = calleesToPlan[i]->callsites.front();
    keys[i] = {first.isecIndex, &first.reloc, calleesToPlan[i]};
  });
  parallelSort(keys, [](const SortKey &a, const SortKey &b) {
    return std::tie(a.isecIndex, a.reloc) < std::tie(b.isecIndex, b.reloc);
  });
  llvm::transform(keys, calleesToPlan.begin(),
                  [](const SortKey &key) { return key.callee; });
}

// Find a boundary between the callsite and chain tip where a new extender
// can reach the tip, preferring placements toward the callsite.
InputSectionBoundary *BranchExtensionPlanner::findChainBoundaryTowardCallsite(
    uint64_t callVA, uint64_t chainTipVA, const BranchExtender &extender) {
  if (callVA == chainTipVA)
    return nullptr;
  bool upper = callVA > chainTipVA;
  auto [low, high] = extender.getSourceRange(chainTipVA);
  // callVA < chainTipVA: [low, high] = sourceRange ∩ [callVA + 1, chainTipVA
  // - 1]. chainTipVA < callVA: [low, high] = sourceRange ∩ [chainTipVA + 1,
  // callVA - 1].
  low = std::max(low, SaturatingAdd(std::min(callVA, chainTipVA), uint64_t{1}));
  high = std::min(high, std::max(callVA, chainTipVA) - 1);
  return boundaries.findExtenderPlacementInRange(
      low, high,
      upper ? BoundaryPreference::highest : BoundaryPreference::lowest,
      extender);
}

BranchExtension *
BranchExtensionPlanner::planRoute(Callee &callee, uint64_t callVA,
                                  BoundaryPreference preference,
                                  const BranchExtender &extender) {
  if (extender.maxHops == 0)
    return nullptr;
  std::optional<uint64_t> calleeVA = callee.location.getVA();
  if (calleeVA) {
    uint64_t distance =
        callVA < *calleeVA ? *calleeVA - callVA : callVA - *calleeVA;
    // Optimistic: placement boundaries and alignment can require more hops.
    if (distance / extender.maxReach > extender.maxHops)
      return nullptr;
  }
  // An unknown target cannot anchor a chain. Use a single hop even when the
  // configured limit permits more; final relocations validate its reach.
  const uint32_t maxHops = calleeVA ? extender.maxHops : 1;
  uint64_t tipVA = calleeVA.value_or(0);
  // The head of the extension chain.
  BranchExtension *tip = nullptr;
  SmallVector<BranchExtension *, 4> route;
  for (uint32_t depth = 0; depth < maxHops; ++depth) {
    InputSectionBoundary *boundary;
    if (maxHops > 1) {
      boundary = findChainBoundaryTowardCallsite(callVA, tipVA, extender);
    } else {
      auto [low, high] = calleeVA
                             ? extender.getSourceRange(tipVA)
                             : std::pair<uint64_t, uint64_t>{0, UINT64_MAX};
      // Known callee VA: [lowVA, highVA] = callsiteReachableRange ∩
      // extenderSourceRange(tipVA). Unknown callee VA: [lowVA, highVA] =
      // callsiteReachableRange.
      boundary = boundaries.findExtenderPlacementInRange(
          std::max(low, callVA - std::min(callVA, target->backwardBranchRange)),
          std::min(high, SaturatingAdd(callVA, target->forwardBranchRange)),
          preference, extender);
    }
    if (!boundary)
      break;
    tipVA = boundary->getNextExtensionVA(extender);
    tip = new (extensionAllocator.Allocate())
        BranchExtension(callee, *boundary, extender, tip, tipVA);
    route.push_back(tip);
    if (inBranchRange(callVA, tipVA)) {
      // Each hop uses a distinct boundary. Commit only the complete route.
      for (auto *extension : route) {
        auto &plan = boundaries.getOrCreatePlan(extension->boundary);
        plan.plannedSize = extension->va + extension->size() -
                           extension->boundary.getInputEndVA();
        plan.extensions.push_back(extension);
        extensionsByCallee.push_back(extension);
      }
      callee.extensionsEnd = extensionsByCallee.size();
      return tip;
    }
  }
  return nullptr;
}

template <typename CallSiteRange>
void BranchExtensionPlanner::planSide(Callee &callee, CallSiteRange &&callsites,
                                      BoundaryPreference preference) {
  std::optional<uint64_t> calleeVA = callee.location.getVA();
  // Without a target VA we cannot plan a chain. Pessimistically choose the
  // enabled extender with the greatest reach and use one hop. Place it toward
  // the remaining callsites to maximize sharing. Final relocations check reach.
  ArrayRef<const BranchExtender *> extenders = target->branchExtenders;
  if (!calleeVA) {
    while (!extenders.empty() && extenders.back()->maxHops == 0)
      extenders = extenders.drop_back();
    if (!extenders.empty())
      extenders = extenders.take_back(1);
  }
  const bool ascending = preference == BoundaryPreference::highest;
  iterator_range remainingCallsites(callsites);
  while (!remainingCallsites.empty()) {
    auto &callsite = *remainingCallsites.begin();
    remainingCallsites = drop_begin(remainingCallsites);
    uint64_t callVA = getCallVA(callsite);
    if (calleeVA && inBranchRange(callVA, *calleeVA) &&
        !requiredExtenderRelocs.contains(&callsite.reloc))
      continue;

    // A large callee's callsites mostly repeat one decision, so the decision
    // made below is shared with the next callsites up to limit.
    uint64_t limit = ascending ? std::numeric_limits<uint64_t>::max() : 0;
    auto shareDecisionUntil = [&](uint64_t lastCallVA) {
      limit =
          ascending ? std::min(limit, lastCallVA) : std::max(limit, lastCallVA);
    };
    auto shareDecisionUntilReachable = [&](const BranchExtension &extension) {
      if (ascending && extension.lowestCallVAInRange() > callVA)
        shareDecisionUntil(extension.lowestCallVAInRange() - 1);
      else if (!ascending && extension.highestCallVAInRange() < callVA)
        shareDecisionUntil(extension.highestCallVAInRange() + 1);
    };
    BranchExtension *chosenExtension = nullptr;
    for (const BranchExtender *extender : extenders) {
      if (extender->maxHops == 0)
        continue;
      for (auto *extension : getExtensions(callee)) {
        if (&extension->extender != extender)
          continue;
        if (inBranchRange(callVA, extension->va)) {
          chosenExtension = extension;
          break;
        }
        // This callsite cannot reuse the extension, which is out of range, but
        // a later callsite in range would, and so would decide differently.
        // limit is adjusted to share the decision only before that callsite.
        shareDecisionUntilReachable(*extension);
      }
      if (!chosenExtension)
        chosenExtension = planRoute(callee, callVA, preference, *extender);
      if (chosenExtension)
        break;
      // planRoute() gave this callsite no route with this extender, but may
      // give one to a later callsite nearer the callee. It rejects outright
      // only at minDistance from the callee or more, so limit is adjusted to
      // share the decision only with callsites that far away.
      if (calleeVA) {
        uint64_t minDistance = SaturatingMultiply(
            uint64_t{extender->maxHops} + 1, extender->maxReach);
        if (ascending)
          shareDecisionUntil(*calleeVA - std::min(*calleeVA, minDistance));
        else
          shareDecisionUntil(SaturatingAdd(*calleeVA, minDistance));
      }
    }
    if (!chosenExtension)
      fatal("cannot place branch extension for " + toString(*callee.sym));
    size_t index = &callsite - callee.callsites.data();
    farCallSites.push_back({index, index + 1, chosenExtension});
    // Sharing needs every callsite passed in to be out of direct range, which
    // holds unless a relocation is registered to require an extension.
    if (!requiredExtenderRelocs.empty() || remainingCallsites.empty())
      continue;

    // The decision is shared only with callsites in range of chosenExtension.
    shareDecisionUntil(ascending ? chosenExtension->highestCallVAInRange()
                                 : chosenExtension->lowestCallVAInRange());
    // The hops of chosenExtension's route nearer the callee come before it in
    // getExtensions(). A later callsite in range of one would reuse it, so
    // limit is adjusted to share the decision only before that callsite.
    for (const auto *hop = chosenExtension->inwardChainedExtension; hop;
         hop = hop->inwardChainedExtension)
      shareDecisionUntilReachable(*hop);

    auto sharingEnd =
        llvm::partition_point(remainingCallsites, [&](const CallSite &next) {
          return ascending ? getCallVA(next) <= limit
                           : getCallVA(next) >= limit;
        });
    size_t count = sharingEnd - remainingCallsites.begin();
    auto &neighbors = farCallSites.back();
    if (ascending)
      neighbors.end += count;
    else
      neighbors.begin -= count;
    remainingCallsites = make_range(sharingEnd, remainingCallsites.end());
  }
}

void BranchExtensionPlanner::planExtensionsForCallee(Callee &callee) {
  callee.extensionsBegin = callee.extensionsEnd = extensionsByCallee.size();
  callee.farCallSitesBegin = farCallSites.size();

  auto lower = callee.callsites.take_front(callee.farLowerEnd);
  auto upper = callee.callsites.drop_front(callee.farUpperBegin);

  // Sweep each side from farthest to nearest. Push single-hop extensions toward
  // the callsites still to be visited so they can share them.
  planSide(callee, lower, BoundaryPreference::highest);
  std::optional<uint64_t> calleeVA = callee.location.getVA();
  if (calleeVA) {
    size_t size = farCallSites.size();
    planSide(callee, reverse(upper), BoundaryPreference::lowest);
    // Planning in reverse appends the entries in descending order of their
    // callsites, so reverse them: forEachDirectCallSiteRange() needs a callee's
    // entries in callsite order.
    std::reverse(farCallSites.begin() + size, farCallSites.end());
  } else {
    // Without a target VA, use a deterministic ascending sweep.
    planSide(callee, upper, BoundaryPreference::highest);
  }
  callee.farCallSitesEnd = farCallSites.size();
}

void BranchExtensionPlanner::buildProposal() {
  boundaries.resetPlannedSpace();
  farCallSites.clear();
  extensionsByCallee.clear();
  extensionAllocator.DestroyAll();

  // use reservedSize to update boundaries and callees' VA
  evaluateLayout([](const InputSectionBoundary &boundary, uint64_t &va) {
    va += boundary.getReservedSize();
  });

  computeCallsitesToVisit();
  computeCalleesToPlan();

  // once VAs are updated, plan branch extensions
  for (auto *callee : calleesToPlan)
    planExtensionsForCallee(*callee);

  // update VAs to reflect actual planned extensions
  evaluateLayout([](const InputSectionBoundary &boundary, uint64_t &va) {
    for (auto *extension : boundary.getPlannedExtensions()) {
      va = alignToPowerOf2(va, extension->align());
      extension->va = va;
      va += extension->size();
    }
  });
}

bool BranchExtensionPlanner::isLayoutValid() {
  std::atomic_bool valid{true};
  parallelForEach(callees, [&](const auto &callee) {
    if (!valid.load(std::memory_order_relaxed))
      return;
    std::optional<uint64_t> calleeVA = callee->location.getVA();

    // Every extension must still reach its next target after layout changes.
    for (auto *extension : getExtensions(*callee)) {
      // Unknown final targets are checked by relocation validation once all
      // segments have addresses. Callsite-to-extension reach is checked below.
      if (!calleeVA && !extension->inwardChainedExtension)
        continue;
      uint64_t targetVA = extension->inwardChainedExtension
                              ? extension->inwardChainedExtension->va
                              : *calleeVA;
      if (!extension->extender.canReach(extension->va, targetVA)) {
        valid.store(false, std::memory_order_relaxed);
        return;
      }
    }

    // Every callsite must reach its selected target: an extension for a
    // rewritten relocation or the callee for a direct relocation.
    for (const auto &neighbors : getFarCallSites(*callee)) {
      uint64_t extensionVA = neighbors.extension->va;
      assert(isSortedByAddress(callee->callsites.slice(
          neighbors.begin, neighbors.end - neighbors.begin)));
      if (!canReachDirectly(callee->callsites[neighbors.begin], extensionVA) ||
          !canReachDirectly(callee->callsites[neighbors.end - 1],
                            extensionVA)) {
        valid.store(false, std::memory_order_relaxed);
        return;
      }
    }
    if (!calleeVA)
      return;
    bool reachable = true;
    forEachDirectCallSiteRange(*callee, [&](ArrayRef<CallSite> direct) {
      assert(isSortedByAddress(direct));
      reachable = canReachDirectly(direct.front(), *calleeVA) &&
                  canReachDirectly(direct.back(), *calleeVA);
      return /*keepVisiting=*/reachable;
    });
    if (!reachable)
      valid.store(false, std::memory_order_relaxed);
  });
  return valid.load(std::memory_order_relaxed);
}

void BranchExtensionPlanner::instantiateExtension(BranchExtension &extension,
                                                  StringRef name,
                                                  bool includeInSymtab) {
  auto *section = extension.boundary.osec;
  auto *isec = makeSyntheticInputSection(segment.name, section->name);
  isec->parent = section;
  auto *sym = make<Defined>(
      name, /*file=*/nullptr, isec, /*value=*/0, /*size=*/extension.size(),
      /*isWeakDef=*/false, /*isExternal=*/false, /*isPrivateExtern=*/false,
      includeInSymtab, /*isReferencedDynamically=*/false,
      /*noDeadStrip=*/false, /*isWeakDefCanBeHidden=*/false);
  sym->used = true;
  sym->branchExtensionThunk = true;
  extension.isec = isec;
  extension.sym = sym;
}

void BranchExtensionPlanner::finalize() {
  parallelForEach(calleesToPlan, [&](auto *callee) {
    auto byVA = [](const auto &lhs, const auto &rhs) {
      return lhs->va < rhs->va;
    };
    llvm::sort(extensionsByCallee.begin() + callee->extensionsBegin,
               extensionsByCallee.begin() + callee->extensionsEnd, byVA);
  });

  // Build the extensions' names and symtab presence in parallel.
  SmallVector<std::string, 0> names(extensionsByCallee.size());
  SmallVector<char, 0> includeInSymtab(extensionsByCallee.size());
  parallelForEach(calleesToPlan, [&](auto *callee) {
    Symbol *targetSym = callee->sym;
    int64_t addend = callee->addend;
    bool external = true;
    if (const auto *defined = dyn_cast<Defined>(targetSym))
      external = defined->isExternal();
    int sequence = 0;
    for (auto *extension : getExtensions(*callee)) {
      SmallString<128> nameStorage;
      // Each segment planner starts numbering at zero. Qualify global symbols
      // outside __TEXT so extenders in different segments cannot collide.
      if (external && segment.name != segment_names::text) {
        nameStorage += segment.name;
        nameStorage += ".";
      }
      nameStorage += targetSym->getName();
      if (addend != 0) {
        if (addend > 0)
          nameStorage += "+";
        nameStorage += Twine(addend).str();
      }
      nameStorage += extension->extender.getSuffix();
      nameStorage += Twine(sequence).str();
      names[callee->extensionsBegin + sequence] = std::string(nameStorage);
      includeInSymtab[callee->extensionsBegin + sequence] =
          !isPrivateLabel(targetSym->getName());
      ++sequence;
    }
  });

  // Declare every extension before populating any body so chains may
  // refer an existing extension via the corresponding isec.
  for (auto *callee : calleesToPlan) {
    size_t index = callee->extensionsBegin;
    for (auto *extension : getExtensions(*callee)) {
      instantiateExtension(*extension, saver().save(names[index]),
                           includeInSymtab[index]);
      ++index;
    }
  }
  if (parallel::strategy.ThreadsRequested != 1)
    std::thread([names = std::move(names)] {}).detach();

  auto boundaryIt = boundaries.begin();
  // Each host starts at its planned address, accounting for intervening data
  // and alignment. Record each section's boundary range for finalization.
  forEachExtenderHostOutputSections([&](ConcatOutputSection *section) {
    auto boundaryStart = boundaryIt;
    boundaryIt += section->inputs.size();
    const auto &last = *(boundaryIt - 1);
    assert(last.osec == section && "boundaries must follow section order");
    section->setBoundaries(ArrayRef(boundaryStart, boundaryIt),
                           last.getInputEndVA() + last.getPlannedSize() -
                               section->addr);
  });
  assert(boundaryIt == boundaries.end());

  parallelForEach(calleesToPlan, [this](auto *callee) {
    for (auto *extension : getExtensions(*callee)) {
      Symbol *target = extension->inwardChainedExtension
                           ? extension->inwardChainedExtension->sym
                           : extension->callee.sym;
      int64_t addend =
          extension->inwardChainedExtension ? 0 : extension->callee.addend;
      extension->extender.populate(extension->isec, target, addend);
    }
  });

  // A callee can have hundreds of thousands of callsites to rewrite, so divide
  // the work by callsite rather than by range or callee.
  SmallVector<size_t, 0> numCallsitesPrefixSum;
  numCallsitesPrefixSum.reserve(farCallSites.size());
  size_t numRewrites = 0;
  for (const auto &neighbors : farCallSites) {
    numCallsitesPrefixSum.push_back(numRewrites);
    numRewrites += neighbors.end - neighbors.begin;
  }
  size_t rewritesPerChunk = getInputsPerChunk(numRewrites);
  size_t numChunks = divideCeil(numRewrites, rewritesPerChunk);
  parallelFor(0, numChunks, [&](size_t chunkIndex) {
    size_t chunkBegin = chunkIndex * rewritesPerChunk;
    size_t chunkEnd = std::min(chunkBegin + rewritesPerChunk, numRewrites);
    // The chunk begins in the last range whose prefix sum is not above
    // chunkBegin.
    size_t firstRange = llvm::upper_bound(numCallsitesPrefixSum, chunkBegin) -
                        numCallsitesPrefixSum.begin() - 1;
    // The callsites of that range that the previous chunk rewrites.
    size_t numSkipped = chunkBegin - numCallsitesPrefixSum[firstRange];
    // The callsites this chunk still has to rewrite.
    size_t numRemaining = chunkEnd - chunkBegin;
    for (const auto *neighbors = &farCallSites[firstRange]; numRemaining != 0;
         ++neighbors) {
      const auto &callsites = neighbors->extension->callee.callsites;
      Symbol *sym = neighbors->extension->sym;
      size_t firstCallsite = neighbors->begin + numSkipped;
      // Stop at the end of the range, or earlier if the chunk ends inside it.
      size_t numCallsites =
          std::min(neighbors->end - firstCallsite, numRemaining);
      for (const auto &callsite :
           callsites.slice(firstCallsite, numCallsites)) {
        callsite.reloc.referent = sym;
        callsite.reloc.setAddend(0);
      }
      numSkipped = 0;
      numRemaining -= numCallsites;
    }
  });
}

bool BranchExtensionPlanner::promoteOutOfRangeDirectCalls() {
  bool promoted = false;
  for (const auto &callee : callees) {
    std::optional<uint64_t> calleeVA = callee->location.getVA();
    if (!calleeVA)
      continue;

    forEachDirectCallSiteRange(*callee, [&](ArrayRef<CallSite> direct) {
      for (const auto &callsite : direct)
        if (!canReachDirectly(callsite, *calleeVA)) {
          bool inserted = requiredExtenderRelocs.insert(&callsite.reloc).second;
          assert(inserted && "direct call already requires an extension");
          promoted |= inserted;
        }
      return /*keepVisiting=*/true;
    });
  }
  return promoted;
}

// A proposed layout is invalid if an extension cannot reach its next
// target or a callsite cannot reach its selected target.
bool BranchExtensionPlanner::recoverFromInvalidProposal() {
  // The extensions in a rejected proposal are discarded before replanning, so
  // grow the reservations for those extensions to preserve their space.
  if (boundaries.growReservations()) {
    // Registered callsites are specific to a fixed reservation layout.
    // Reconsider direct calls from scratch after growth changes that layout.
    requiredExtenderRelocs.clear();
    return true;
  }
  // If a direct callsite-to-callee edge becomes invalid, routing the call
  // through an extension may recover the layout.
  if (promoteOutOfRangeDirectCalls())
    return true;
  return false;
}

void BranchExtensionPlanner::run() {
  TimeTraceScope timeScope("Branch extension");
  constexpr size_t maxPassCount = 30;
  size_t pass = 1;
  for (; pass <= maxPassCount; ++pass) {
    buildProposal();
    if (isLayoutValid())
      break;
    if (!recoverFromInvalidProposal())
      fatal("branch extension can't recover from failure");
  }
  if (pass > maxPassCount)
    fatal("branch extension did not converge");
  finalize();
  if (!errorHandler().verbose)
    return;
  size_t extensionTargetCount = count_if(callees, [&](const auto &callee) {
    return callee->extensionsBegin != callee->extensionsEnd;
  });
  size_t extensionCount = 0;
  for (const InputSectionBoundary &boundary : boundaries)
    extensionCount += boundary.getPlannedExtensions().size();
  log("branch extender for " + segment.name + ": passes = " +
      std::to_string(pass) + ", inputs = " + std::to_string(boundaries.size()) +
      ", targets = " + std::to_string(extensionTargetCount) +
      ", total extenders = " + std::to_string(extensionCount));
}
} // namespace

void ConcatOutputSection::setBoundaries(
    ArrayRef<InputSectionBoundary> boundaries, uint64_t expectedSize) {
  assert(extenders.empty() && "extenders have already been finalized");
  assert(!plannedSize && "boundaries have already been set");
  this->boundaries = boundaries;
  plannedSize = expectedSize;
}

void ConcatOutputSection::finalizeContents() {
  assert(size == 0 && fileSize == 0 && extenders.empty() &&
         "concat section has already been finalized");
  if (plannedSize) {
    assert(boundaries.size() == inputs.size());
    parallelForEach(boundaries, [this](const InputSectionBoundary &boundary) {
      boundary.isec->outSecOff =
          boundary.getInputEndVA() - boundary.isecSize - addr;
      boundary.isec->isFinal = true;
      for (const auto *extension : boundary.getPlannedExtensions()) {
        extension->isec->outSecOff = extension->va - addr;
        extension->isec->isFinal = true;
      }
    });
    for (const InputSectionBoundary &boundary : boundaries)
      for (const auto *extension : boundary.getPlannedExtensions())
        extenders.push_back(extension->isec);
    size = *plannedSize;
    fileSize = isZeroFill(flags) ? 0 : *plannedSize;
#ifndef NDEBUG
    uint64_t expected = 0;
    auto check = [&](const ConcatInputSection *isec) {
      expected = alignToPowerOf2(expected, isec->align);
      assert(isec->outSecOff == expected &&
             "finalized input differs from extender plan");
      expected += isec->getSize();
    };
    for (const InputSectionBoundary &boundary : boundaries) {
      check(boundary.isec);
      for (const auto *extension : boundary.getPlannedExtensions())
        check(extension->isec);
    }
    assert(expected == size &&
           "finalized section size differs from extender plan");
#endif
    boundaries = {};
  } else {
    for (auto *isec : inputs)
      finalizeOne(isec);
  }
}

// The output sections that the scanned branches target.
static DenseSet<const OutputSection *>
findBranchTargets(ArrayRef<OutputSection *> sections,
                  const OutputSectionAttributesMap &osecAttrs) {
  SmallVector<const CallChunk *, 0> callChunks;
  for (const auto *osec : sections)
    if (osec->isNeeded())
      for (const auto &callChunk : osecAttrs.at(osec).callChunks)
        callChunks.push_back(&callChunk);
  SmallVector<DenseSet<const OutputSection *>, 0> chunkTargets(
      callChunks.size());
  parallelFor(0, callChunks.size(), [&](size_t chunkIndex) {
    for (const auto &calls : callChunks[chunkIndex]->shardCalls) {
      for (const auto &callsite : make_second_range(calls)) {
        auto *sym = cast<Symbol *>(callsite.reloc.referent);
        if (sym->isInStubs() && callsite.reloc.getAddend() == 0) {
          chunkTargets[chunkIndex].insert(in.stubs);
        } else if (auto *defined = dyn_cast<Defined>(sym)) {
          if (auto *targetIsec = defined->isec())
            chunkTargets[chunkIndex].insert(targetIsec->parent);
        }
      }
    }
  });

  DenseSet<const OutputSection *> targets;
  for (const auto &set : chunkTargets)
    targets.insert(set.begin(), set.end());
  return targets;
}

// Estimate branch space from the start of the first section to the end of the
// last section which contains a branch source or branch target, including
// everything between them.
bool OutputSegment::codeSpanExceedsBranchRange(
    const OutputSectionAttributesMap &osecAttrs,
    function_ref<bool(const OutputSection *)> containsBranchTarget) const {
  uint64_t firstCodeVA = UINT64_MAX;
  uint64_t lastCodeEndVA = 0;
  uint64_t endVA = addr;
  for (const OutputSection *osec : sections) {
    if (!osec->isNeeded())
      continue;
    const auto &attrs = osecAttrs.at(osec);
    endVA = alignToPowerOf2(endVA, osec->align);
    uint64_t sectionVA = endVA;
    endVA += attrs.size;
    if (attrs.containsBranchSource || containsBranchTarget(osec)) {
      firstCodeVA = std::min(firstCodeVA, sectionVA);
      lastCodeEndVA = endVA;
    }
  }
  uint64_t span = lastCodeEndVA - firstCodeVA;
  return span > target->backwardBranchRange ||
         span > target->forwardBranchRange;
}

bool OutputSegment::needsBranchExtension(
    const OutputSectionAttributesMap &osecAttrs) const {
  assert(target->needsBranchExtension());
  if (none_of(sections, [&](const OutputSection *osec) {
        return osec->isNeeded() && osecAttrs.at(osec).containsBranchSource;
      }))
    return false;

  // Fast path for binaries with a large __text: if the sections with branch
  // sources exceed the branch range on their own, the branch targets need not
  // be scanned for.
  if (codeSpanExceedsBranchRange(osecAttrs, [](const OutputSection *) {
        // No section is taken to contain a branch target.
        return false;
      }))
    return true;
  // Fast path for small binaries: if the whole segment is within the branch
  // range, the branch targets need not be scanned for either.
  if (!codeSpanExceedsBranchRange(osecAttrs, [](const OutputSection *) {
        // Every section is taken to contain a branch target.
        return true;
      }))
    return false;
  // Slow path for everything in between: finding the branch targets takes a
  // scan of every branch.
  auto branchTargets = findBranchTargets(sections, osecAttrs);
  return codeSpanExceedsBranchRange(osecAttrs, [&](const OutputSection *osec) {
    return branchTargets.contains(osec);
  });
}

void OutputSegment::computeOsecAttrs(OutputSectionAttributesMap &osecAttrs) {
  TimeTraceScope timeScope("Compute section sizes and branch endpoints");
  // Compute each section's size and cut its inputs into chunks.
  SmallVector<std::pair<CallChunk *, ArrayRef<ConcatInputSection *>>, 0>
      callChunks;
  for (const auto *osec : sections) {
    if (!osec->isNeeded())
      continue;
    auto &attrs = osecAttrs[osec];
    auto *section = dyn_cast<ConcatOutputSection>(osec);
    if (!section) {
      attrs.size = osec->getSize();
      continue;
    }
    for (const auto *isec : section->inputs)
      attrs.size = alignToPowerOf2(attrs.size, isec->align) + isec->getSize();

    ArrayRef<ConcatInputSection *> inputs = section->inputs;
    size_t inputsPerChunk = getInputsPerChunk(inputs.size());
    attrs.callChunks.resize(divideCeil(inputs.size(), inputsPerChunk));
    for (auto &callChunk : attrs.callChunks) {
      size_t numInputs = std::min(inputs.size(), inputsPerChunk);
      callChunks.push_back({&callChunk, inputs.take_front(numInputs)});
      inputs = inputs.drop_front(numInputs);
    }
  }

  parallelFor(0, callChunks.size(), [&](size_t chunkIndex) {
    // Add each of the chunk's calls to the list of its callee's shard, in scan
    // order, that is input by input and by offset within an input.
    auto [callChunk, inputs] = callChunks[chunkIndex];
    uint32_t inputIndex = 0;
    for (auto *isec : inputs) {
      // Visit calls in address order, the order parseRelocations() stores
      // relocations in: the first call to a callee decides which symbol
      // represents it, and callees and callsites are planned in visit order.
      for (auto &reloc : isec->relocs) {
        if (!target->hasAttr(reloc.type, RelocAttrBits::BRANCH))
          continue;
        CalleeKey calleeKey =
            makeCalleeKey(cast<Symbol *>(reloc.referent), reloc.getAddend());
        // See the comment above CallChunk for why calls are sharded by callee.
        // The top bits of the hash are used to avoid collisions in the DenseMap
        // inside pendingCallees in BranchExtensionPlanner's constructor.
        uint32_t hash = DenseMapInfo<CalleeKey>::getHashValue(calleeKey);
        uint32_t shard = hash >> (32 - countr_zero(numShards));
        callChunk->shardCalls[shard].push_back(
            {calleeKey, {reloc, reloc.offset, inputIndex}});
      }
      ++inputIndex;
    }
  });

  for (const auto *osec : sections) {
    if (!osec->isNeeded())
      continue;
    auto &attrs = osecAttrs[osec];
    attrs.containsBranchSource =
        any_of(attrs.callChunks, [](const CallChunk &callChunk) {
          return any_of(callChunk.shardCalls,
                        [](const auto &calls) { return !calls.empty(); });
        });
  }
}

void OutputSegment::finalize(const OutputSectionAttributesMap *osecAttrs) {
  const bool supportsBranchExtension = target->needsBranchExtension();

  const bool planExtenders =
      supportsBranchExtension && osecAttrs && needsBranchExtension(*osecAttrs);
  std::unique_ptr<BranchExtensionPlanner> planner;
  if (planExtenders) {
    planner = std::make_unique<BranchExtensionPlanner>(*this, *osecAttrs);
    planner->run();
  }

  if (osecAttrs) {
    // Finalize the branch-source sections deferred by Writer.
    for (OutputSection *osec : sections) {
      if (!osec->isNeeded() || !osecAttrs->at(osec).containsBranchSource)
        continue;
      if (auto *section = dyn_cast<ConcatOutputSection>(osec))
        section->finalizeContents();
    }
  }

  uint64_t sectionAddr = addr;
  uint64_t sectionFileOff = fileOff;
  for (OutputSection *osec : sections) {
    if (!osec->isNeeded())
      continue;
    sectionAddr = alignToPowerOf2(sectionAddr, osec->align);
    sectionFileOff = alignToPowerOf2(sectionFileOff, osec->align);
    if (planExtenders && osecAttrs->at(osec).containsBranchSource)
      assert(osec->addr == sectionAddr);
    osec->addr = sectionAddr;
    osec->fileOff = isZeroFill(osec->flags) ? 0 : sectionFileOff;
    osec->finalize();
    osec->assignAddressesToStartEndSymbols();
    sectionAddr += osec->getSize();
    sectionFileOff += osec->getFileSize();
  }
  vmSize = sectionAddr - addr;
  fileSize = sectionFileOff - fileOff;

  if (planner && parallel::strategy.ThreadsRequested != 1)
    std::thread([planner = std::move(planner)] {}).detach();
}
