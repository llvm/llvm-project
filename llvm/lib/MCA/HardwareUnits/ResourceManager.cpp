//===--------------------- ResourceManager.cpp ------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
/// \file
///
/// The classes here represent processor resource units and their management
/// strategy.  These classes are managed by the Scheduler.
///
//===----------------------------------------------------------------------===//

#include "llvm/MCA/HardwareUnits/ResourceManager.h"
#include "llvm/MCA/Support.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"

namespace llvm {
namespace mca {

#define DEBUG_TYPE "llvm-mca"
ResourceStrategy::~ResourceStrategy() = default;

// The helpers below are equivalent to APInt::ugt() and APInt::flipBit(), which
// are not inlined. They are used in the hot path of the simulation, where
// most masks fit in a single word.
static bool isGreaterMask(const APInt &LHS, const APInt &RHS) {
  if (LLVM_LIKELY(LHS.getBitWidth() <= 64))
    return LHS.getZExtValue() > RHS.getZExtValue();
  return LHS.ugt(RHS);
}

static void toggleBit(APInt &Mask, unsigned Index) {
  Mask.setBitVal(Index, !Mask[Index]);
}

// Note: the methods below update masks in place (rather than using operators
// that return new APInt objects) because they are in the hot path of the
// simulation.

void DefaultResourceStrategy::resetNextInSequence() {
  NextInSequenceMask = ResourceUnitMask;
  NextInSequenceMask ^= RemovedFromNextInSequence;
  RemovedFromNextInSequence.clearAllBits();
}

APInt DefaultResourceStrategy::select(const APInt &ReadyMask) {
  // This method assumes that ReadyMask cannot be zero.
  if (!ReadyMask.intersects(NextInSequenceMask)) {
    resetNextInSequence();
    if (!ReadyMask.intersects(NextInSequenceMask))
      NextInSequenceMask = ResourceUnitMask;
  }

  // The upper bit set in the set of candidates identifies our next candidate
  // resource.
  ScratchMask = ReadyMask;
  ScratchMask &= NextInSequenceMask;
  unsigned CandidateIndex = getResourceStateIndex(ScratchMask);
  NextInSequenceMask.clearBits(CandidateIndex + 1,
                               NextInSequenceMask.getBitWidth());
  return APInt::getOneBitSet(ReadyMask.getBitWidth(), CandidateIndex);
}

void DefaultResourceStrategy::used(const APInt &Mask) {
  if (isGreaterMask(Mask, NextInSequenceMask)) {
    RemovedFromNextInSequence |= Mask;
    return;
  }

  // Clear the bits of Mask from NextInSequenceMask.
  ScratchMask = NextInSequenceMask;
  ScratchMask &= Mask;
  NextInSequenceMask ^= ScratchMask;
  if (!NextInSequenceMask.isZero())
    return;

  resetNextInSequence();
}

static APInt computeResourceSizeMask(const APInt &Mask, bool IsAGroup,
                                     unsigned NumUnits) {
  if (IsAGroup) {
    APInt SizeMask = Mask;
    SizeMask.clearBit(getResourceStateIndex(Mask));
    return SizeMask;
  }

  // Resource units are identified by ResourceRef::second, which is 64 bits.
  assert(NumUnits <= 64 &&
         "Processor resources with more than 64 units are not supported!");
  return APInt::getLowBitsSet(Mask.getBitWidth(), NumUnits);
}

ResourceState::ResourceState(const MCProcResourceDesc &Desc, unsigned Index,
                             const APInt &Mask, const MCSchedModel &SM,
                             float ReservationStationScaleFactor)
    : ProcResourceDescIndex(Index), ResourceMask(Mask),
      IsAGroup(ResourceMask.popcount() > 1),
      ResourceSizeMask(computeResourceSizeMask(Mask, IsAGroup, Desc.NumUnits)),
      BufferSize(
          SM.getResourceBufferSize(Index, ReservationStationScaleFactor)) {
  ReadyMask = ResourceSizeMask;
  AvailableSlots = BufferSize == -1 ? 0U : static_cast<unsigned>(BufferSize);
  Unavailable = false;
}

bool ResourceState::isReady(unsigned NumUnits) const {
  return (!isReserved() || isADispatchHazard()) &&
         ReadyMask.popcount() >= NumUnits;
}

ResourceStateEvent ResourceState::isBufferAvailable() const {
  if (isADispatchHazard() && isReserved())
    return RS_RESERVED;
  if (!isBuffered() || AvailableSlots)
    return RS_BUFFER_AVAILABLE;
  return RS_BUFFER_UNAVAILABLE;
}

#ifndef NDEBUG
void ResourceState::dump() const {
  dbgs() << "MASK=" << formatResourceMask(ResourceMask)
         << ", SZMASK=" << formatResourceMask(ResourceSizeMask)
         << ", RDYMASK=" << formatResourceMask(ReadyMask)
         << ", BufferSize=" << BufferSize
         << ", AvailableSlots=" << AvailableSlots
         << ", Reserved=" << Unavailable << '\n';
}
#endif

static std::unique_ptr<ResourceStrategy>
getStrategyFor(const ResourceState &RS) {
  if (RS.isAResourceGroup() || RS.getNumUnits() > 1)
    return std::make_unique<DefaultResourceStrategy>(RS.getReadyMask());
  return std::unique_ptr<ResourceStrategy>(nullptr);
}

ResourceManager::ResourceManager(const MCSchedModel &SM,
                                 float ReservationStationScaleFactor)
    : Resources(SM.getNumProcResourceKinds() - 1),
      Strategies(SM.getNumProcResourceKinds() - 1),
      Resource2Groups(SM.getNumProcResourceKinds() - 1),
      ProcResID2Mask(SM.getNumProcResourceKinds()),
      ResIndex2ProcResID(SM.getNumProcResourceKinds() - 1, 0),
      ProcResUnitMask(APInt::getZero(getProcResourceMaskBitWidth(SM))),
      ReservedResourceGroups(APInt::getZero(getProcResourceMaskBitWidth(SM))),
      AvailableBuffers(APInt::getAllOnes(getProcResourceMaskBitWidth(SM))),
      ReservedBuffers(APInt::getZero(getProcResourceMaskBitWidth(SM))) {
  computeProcResourceMasks(SM, ProcResID2Mask);

  // initialize vector ResIndex2ProcResID.
  for (unsigned I = 1, E = SM.getNumProcResourceKinds(); I < E; ++I) {
    unsigned Index = getResourceStateIndex(ProcResID2Mask[I]);
    ResIndex2ProcResID[Index] = I;
  }

  for (unsigned I = 1, E = SM.getNumProcResourceKinds(); I < E; ++I) {
    const APInt &Mask = ProcResID2Mask[I];
    unsigned Index = getResourceStateIndex(Mask);
    Resources[Index] = std::make_unique<ResourceState>(
        *SM.getProcResource(I), I, Mask, SM, ReservationStationScaleFactor);
    Strategies[Index] = getStrategyFor(*Resources[Index]);
  }

  // Print static resource information on debug mode
  LLVM_DEBUG({
    dbgs() << "\nProcessor resources:\n";
    // Print InvalidUnit first to be consistent with scheduling model indexing
    // schema
    const MCProcResourceDesc &InvalidUnit = *SM.getProcResource(0);
    dbgs() << "[ 0]  - " << formatResourceMask(ProcResID2Mask[0]) << " - "
           << InvalidUnit.Name << "\n";
    for (unsigned I = 0, E = Resources.size(); I < E; ++I) {
      const ResourceState &RS = *Resources[I];
      const unsigned ProcResID = RS.getProcResourceID();
      const MCProcResourceDesc &Desc = *SM.getProcResource(ProcResID);
      dbgs() << '[' << format_decimal(ProcResID, 2) << "] "
             << " - " << formatResourceMask(RS.getResourceMask()) << " - "
             << Desc.Name << " (BufferSize=" << RS.getBufferSize() << ")\n";
    }
  });

  for (unsigned I = 1, E = SM.getNumProcResourceKinds(); I < E; ++I) {
    const APInt &Mask = ProcResID2Mask[I];
    unsigned Index = getResourceStateIndex(Mask);
    const ResourceState &RS = *Resources[Index];
    if (!RS.isAResourceGroup()) {
      ProcResUnitMask |= Mask;
      continue;
    }

    APInt Units = Mask;
    Units.clearBit(Index);
    while (!Units.isZero()) {
      // Extract lowest set isolated bit.
      unsigned IndexUnit = Units.countr_zero();
      Resource2Groups[IndexUnit].push_back(Index);
      Units.clearBit(IndexUnit);
    }
  }

  // Groups are notified in order of index.
  for (SmallVector<unsigned, 4> &Groups : Resource2Groups)
    llvm::sort(Groups);

  AvailableProcResUnits = ProcResUnitMask;
}

void ResourceManager::setCustomStrategyImpl(std::unique_ptr<ResourceStrategy> S,
                                            const APInt &ResourceMask) {
  unsigned Index = getResourceStateIndex(ResourceMask);
  assert(Index < Resources.size() && "Invalid processor resource index!");
  assert(S && "Unexpected null strategy in input!");
  Strategies[Index] = std::move(S);
}

unsigned ResourceManager::resolveResourceMask(const APInt &Mask) const {
  return ResIndex2ProcResID[getResourceStateIndex(Mask)];
}

unsigned ResourceManager::getNumUnits(const APInt &ResourceMask) const {
  return Resources[getResourceStateIndex(ResourceMask)]->getNumUnits();
}

// Returns the actual resource consumed by this Use.
// First, is the index of the resource in vector `Resources`.
// Second, is the specific sub-resource ID.
ResourceManager::ResourceUnit
ResourceManager::selectPipe(const APInt &ResourceMask) {
  unsigned Index = getResourceStateIndex(ResourceMask);
  assert(Index < Resources.size() && "Invalid resource use!");
  ResourceState &RS = *Resources[Index];
  assert(RS.isReady() && "No available units to select!");

  // Special case where RS is not a group, and it only declares a single
  // resource unit.
  if (!RS.isAResourceGroup() && RS.getNumUnits() == 1)
    return ResourceUnit(Index, RS.getReadyMask());

  APInt SubResourceID = Strategies[Index]->select(RS.getReadyMask());
  if (RS.isAResourceGroup())
    return selectPipe(SubResourceID);
  return ResourceUnit(Index, std::move(SubResourceID));
}

void ResourceManager::use(const ResourceUnit &RU) {
  // Mark the sub-resource referenced by RU as used.
  unsigned RSID = RU.first;
  ResourceState &RS = *Resources[RSID];
  RS.markSubResourceAsUsed(RU.second);
  // Remember to update the resource strategy for non-group resources with
  // multiple units.
  if (RS.getNumUnits() > 1)
    Strategies[RSID]->used(RU.second);

  // If there are still available units in RS, then we are done.
  if (RS.isReady())
    return;

  const APInt &ResourceMask = RS.getResourceMask();
  AvailableProcResUnits ^= ResourceMask;

  // Notify groups that RS is no longer available.
  for (unsigned GroupIndex : Resource2Groups[RSID]) {
    ResourceState &CurrentUser = *Resources[GroupIndex];
    CurrentUser.markSubResourceAsUsed(ResourceMask);
    Strategies[GroupIndex]->used(ResourceMask);
  }
}

void ResourceManager::release(const ResourceUnit &RU) {
  unsigned RSID = RU.first;
  ResourceState &RS = *Resources[RSID];
  bool WasFullyUsed = !RS.isReady();
  RS.releaseSubResource(RU.second);
  if (!WasFullyUsed)
    return;

  const APInt &ResourceMask = RS.getResourceMask();
  AvailableProcResUnits ^= ResourceMask;

  // Notify groups that RS is now available again.
  for (unsigned GroupIndex : Resource2Groups[RSID])
    Resources[GroupIndex]->releaseSubResource(ResourceMask);
}

ResourceStateEvent
ResourceManager::canBeDispatched(const APInt &ConsumedBuffers) const {
  if (ConsumedBuffers.intersects(ReservedBuffers))
    return ResourceStateEvent::RS_RESERVED;
  if (!ConsumedBuffers.isSubsetOf(AvailableBuffers))
    return ResourceStateEvent::RS_BUFFER_UNAVAILABLE;
  return ResourceStateEvent::RS_BUFFER_AVAILABLE;
}

void ResourceManager::reserveBuffers(const APInt &ConsumedBuffers) {
  APInt Buffers = ConsumedBuffers;
  while (!Buffers.isZero()) {
    unsigned Index = Buffers.countr_zero();
    ResourceState &RS = *Resources[Index];
    Buffers.clearBit(Index);
    assert(RS.isBufferAvailable() == ResourceStateEvent::RS_BUFFER_AVAILABLE);
    if (!RS.reserveBuffer())
      toggleBit(AvailableBuffers, Index);
    if (RS.isADispatchHazard()) {
      // Reserve this buffer now, and release it once pipeline resources
      // consumed by the instruction become available again.
      // We do this to simulate an in-order dispatch/issue of instructions.
      toggleBit(ReservedBuffers, Index);
    }
  }
}

void ResourceManager::releaseBuffers(const APInt &ConsumedBuffers) {
  AvailableBuffers |= ConsumedBuffers;
  APInt Buffers = ConsumedBuffers;
  while (!Buffers.isZero()) {
    unsigned Index = Buffers.countr_zero();
    ResourceState &RS = *Resources[Index];
    Buffers.clearBit(Index);
    RS.releaseBuffer();
    // Do not unreserve dispatch hazard resource buffers. Wait until all
    // pipeline resources have been freed too.
  }
}

APInt ResourceManager::checkAvailability(const InstrDesc &Desc) const {
  if (Desc.HasPartiallyOverlappingGroups)
    return checkAvailabilityOfOverlappingGroups(Desc);

  APInt BusyResourceMask = APInt::getZero(getResourceMaskBitWidth());
  for (const std::pair<APInt, ResourceUsage> &E : Desc.Resources) {
    unsigned NumUnits = E.second.isReserved() ? 0U : E.second.NumUnits;
    const ResourceState &RS = *Resources[getResourceStateIndex(E.first)];
    if (!RS.isReady(NumUnits))
      BusyResourceMask |= E.first;
  }

  BusyResourceMask &= ProcResUnitMask;
  if (BusyResourceMask.isZero()) {
    BusyResourceMask = Desc.UsedProcResGroups;
    BusyResourceMask &= ReservedResourceGroups;
  }
  return BusyResourceMask;
}

APInt ResourceManager::checkAvailabilityOfOverlappingGroups(
    const InstrDesc &Desc) const {
  assert(Desc.HasPartiallyOverlappingGroups && "Unexpected instruction!");
  APInt BusyResourceMask = APInt::getZero(getResourceMaskBitWidth());
  APInt ConsumedResourceMask = APInt::getZero(getResourceMaskBitWidth());
  // Maps the index of a processor resource unit in vector `Resources` to its
  // number of available units.
  DenseMap<unsigned, unsigned> AvailableUnits;

  for (const std::pair<APInt, ResourceUsage> &E : Desc.Resources) {
    unsigned NumUnits = E.second.isReserved() ? 0U : E.second.NumUnits;
    unsigned Index = getResourceStateIndex(E.first);
    const ResourceState &RS = *Resources[Index];
    if (!RS.isReady(NumUnits)) {
      BusyResourceMask |= E.first;
      continue;
    }

    if (!RS.isAResourceGroup()) {
      unsigned NumAvailableUnits = RS.getNumReadyUnits();
      NumAvailableUnits -= NumUnits;
      AvailableUnits[Index] = NumAvailableUnits;
      if (!NumAvailableUnits)
        ConsumedResourceMask |= E.first;
    }
  }

  BusyResourceMask &= ProcResUnitMask;
  if (!BusyResourceMask.isZero())
    return BusyResourceMask;

  BusyResourceMask = Desc.UsedProcResGroups & ReservedResourceGroups;
  if (!BusyResourceMask.isZero())
    return BusyResourceMask;

  // If this instruction has overlapping groups, make sure that we can
  // select at least one unit per group.
  for (const std::pair<APInt, ResourceUsage> &E : Desc.Resources) {
    const ResourceState &RS = *Resources[getResourceStateIndex(E.first)];
    if (!E.second.isReserved() && RS.isAResourceGroup()) {
      APInt ReadyMask = RS.getReadyMask() & ~ConsumedResourceMask;
      if (ReadyMask.isZero()) {
        BusyResourceMask |= RS.getReadyMask();
        continue;
      }

      unsigned ResourceIndex = getResourceStateIndex(ReadyMask);

      auto [it, Inserted] = AvailableUnits.try_emplace(ResourceIndex);
      if (Inserted)
        it->second = Resources[ResourceIndex]->getNumReadyUnits();

      if (!it->second) {
        BusyResourceMask.setBit(ResourceIndex);
        continue;
      }

      it->second--;
      if (!it->second)
        ConsumedResourceMask.setBit(ResourceIndex);
    }
  }

  return BusyResourceMask;
}

void ResourceManager::issueResource(
    const APInt &ResourceMask, unsigned Cycles,
    SmallVectorImpl<ResourceWithCycles> &Pipes) {
  ResourceUnit RU = selectPipe(ResourceMask);
  use(RU);
  ResourceRef Pipe(ResIndex2ProcResID[RU.first], RU.second.getZExtValue());
  BusyResources[Pipe] += Cycles;
  Pipes.emplace_back(Pipe, ReleaseAtCycles(Cycles));
}

void ResourceManager::reserveGroup(const APInt &ResourceMask, unsigned Cycles) {
  assert(ResourceMask.popcount() > 1 && "Expected a group!");
  // Mark this group as reserved.
  reserveResource(ResourceMask);
  BusyResources[ResourceRef(resolveResourceMask(ResourceMask), 0)] += Cycles;
}

void ResourceManager::issueInstructionImpl(
    const InstrDesc &Desc, SmallVectorImpl<ResourceWithCycles> &Pipes) {

  // Step 1.
  // - Issue writes to non-group resources.
  // - Issue writes to groups with only a single resource unit available.
  // - Update reserved groups (if any)
  // - Add any remaining resource usage requests to a Worklist.
  SmallVector<std::pair<APInt, ResourceUsage>, 4> Worklist;

  using ResourceWithUsage = std::pair<APInt, ResourceUsage>;

  for (const ResourceWithUsage &R : Desc.Resources) {
    const CycleSegment &CS = R.second.CS;
    if (!CS.size()) {
      releaseResource(R.first);
      continue;
    }

    assert(CS.begin() == 0 && "Invalid {Start, End} cycles!");
    if (R.second.isReserved()) {
      reserveGroup(R.first, CS.size());
      continue;
    }

    const ResourceState &RS = *Resources[getResourceStateIndex(R.first)];
    if (RS.isAResourceGroup() && RS.getNumReadyUnits() > 1) {
      Worklist.push_back(R);
      continue;
    }

    issueResource(R.first, CS.size(), Pipes);
  }

  // Step 2.
  // Prioritize writes to groups with less available resources.
  // NOTE: this algorithm has quadratic complexity in the worst case scenario.
  // On average, this algorithm is expected to perform quite well and always
  // converge in very few iterations. That is mainly because instructions rarely
  // consume more than two or three resource groups.

  while (!Worklist.empty()) {
    sort(Worklist, [&](const ResourceWithUsage &Lhs,
                       const ResourceWithUsage &Rhs) {
      const ResourceState &LhsRS = *Resources[getResourceStateIndex(Lhs.first)];
      const ResourceState &RhsRS = *Resources[getResourceStateIndex(Rhs.first)];
      unsigned LhsReadyUnits = LhsRS.getNumReadyUnits();
      unsigned RhsReadyUnits = RhsRS.getNumReadyUnits();
      if (LhsReadyUnits == RhsReadyUnits)
        return Lhs.first.ult(Rhs.first);
      return LhsReadyUnits < RhsReadyUnits;
    });

    SmallVector<ResourceWithUsage, 4> NewWorklist;

    for (unsigned I = 0, E = Worklist.size(); I < E; ++I) {
      const auto &Elt = Worklist[I];
      const ResourceState &RS = *Resources[getResourceStateIndex(Elt.first)];

      if (I == 0 || RS.getNumReadyUnits() == 1) {
        issueResource(Elt.first, Elt.second.CS.size(), Pipes);
        continue;
      }

      NewWorklist.push_back(Elt);
    }

    swap(NewWorklist, Worklist);
  };
}

void ResourceManager::fastIssueInstruction(
    const InstrDesc &Desc, SmallVectorImpl<ResourceWithCycles> &Pipes) {
  for (const std::pair<APInt, ResourceUsage> &R : Desc.Resources) {
    const CycleSegment &CS = R.second.CS;
    if (!CS.size()) {
      releaseResource(R.first);
      continue;
    }

    assert(CS.begin() == 0 && "Invalid {Start, End} cycles!");
    if (!R.second.isReserved())
      issueResource(R.first, CS.size(), Pipes);
    else
      reserveGroup(R.first, CS.size());
  }
}

void ResourceManager::cycleEvent(SmallVectorImpl<ResourceRef> &ResourcesFreed) {
  for (auto &BR : BusyResources) {
    if (BR.second)
      BR.second--;
    if (!BR.second) {
      // Release this resource.
      const ResourceRef &RR = BR.first;
      const APInt &ResourceMask = ProcResID2Mask[RR.first];
      unsigned Index = getResourceStateIndex(ResourceMask);

      if (!Resources[Index]->isAResourceGroup())
        release(
            ResourceUnit(Index, APInt(ResourceMask.getBitWidth(), RR.second)));
      releaseResource(ResourceMask);
      ResourcesFreed.push_back(RR);
    }
  }

  for (const ResourceRef &RF : ResourcesFreed)
    BusyResources.erase(RF);
}

void ResourceManager::reserveResource(const APInt &ResourceMask) {
  const unsigned Index = getResourceStateIndex(ResourceMask);
  ResourceState &Resource = *Resources[Index];
  assert(Resource.isAResourceGroup() && !Resource.isReserved() &&
         "Unexpected resource state found!");
  Resource.setReserved();
  toggleBit(ReservedResourceGroups, Index);
}

void ResourceManager::releaseResource(const APInt &ResourceMask) {
  const unsigned Index = getResourceStateIndex(ResourceMask);
  ResourceState &Resource = *Resources[Index];
  Resource.clearReserved();
  if (Resource.isAResourceGroup())
    toggleBit(ReservedResourceGroups, Index);
  // Now it is safe to release dispatch/issue resources.
  if (Resource.isADispatchHazard())
    toggleBit(ReservedBuffers, Index);
}

} // namespace mca
} // namespace llvm
