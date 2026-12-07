//===- ConcatOutputSection.cpp --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ConcatOutputSection.h"
#include "Config.h"
#include "OutputSegment.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "Target.h"
#include "lld/Common/CommonLinkerContext.h"
#include "llvm/BinaryFormat/MachO.h"
#include "llvm/Support/Parallel.h"

using namespace llvm;
using namespace llvm::MachO;
using namespace lld;
using namespace lld::macho;

MapVector<NamePair, ConcatOutputSection *> macho::concatOutputSections;

void ConcatOutputSection::addInput(ConcatInputSection *input) {
  assert(input->parent == this);
  if (inputs.empty()) {
    align = input->align;
    flags = input->getFlags();
  } else {
    align = std::max(align, input->align);
    finalizeFlags(input);
  }
  inputs.push_back(input);
}

// Branch-range extension can be implemented in two ways, either through ...
//
// (1) Branch islands: Single branch instructions (also of limited range),
//     that might be chained in multiple hops to reach the desired
//     destination. On ARM64, as 16 branch islands are needed to hop between
//     opposite ends of a 2 GiB program. LD64 uses branch islands exclusively,
//     even when it needs excessive hops.
//
// (2) Thunks: Instruction(s) to load the destination address into a scratch
//     register, followed by a register-indirect branch. Thunks are
//     constructed to reach any arbitrary address, so need not be
//     chained. Although thunks need not be chained, a program might need
//     multiple thunks to the same destination distributed throughout a large
//     program so that all call sites can have one within range.
//
// The optimal approach is to mix islands for destinations within two hops,
// and use thunks for destinations at greater distance. For now, we only
// implement thunks. TODO: Adding support for branch islands!

DenseMap<ThunkKey, ThunkInfo, ThunkMapKeyInfo> lld::macho::thunkMap;

// Determine whether we need thunks, which depends on the target arch -- RISC
// (i.e., ARM) generally does because it has limited-range branch/call
// instructions, whereas CISC (i.e., x86) generally doesn't. RISC only needs
// thunks for programs so large that branch source & destination addresses
// might differ more than the range of branch instruction(s).
bool TextOutputSection::needsThunks() const {
  if (!target->usesThunks())
    return false;
  // FIXME: It is not enough to just estimate the size of this section. We
  // should compute parent->needsThunks by estimating the size of all __text
  // sections. See https://github.com/llvm/llvm-project/issues/195387
  uint64_t isecAddr = addr;
  for (ConcatInputSection *isec : inputs)
    isecAddr = alignToPowerOf2(isecAddr, isec->align) + isec->getSize();
  // Other sections besides __text might be small enough to pass this
  // test but nevertheless need thunks for calling into other sections.
  // An imperfect heuristic to use in this case is that if a section
  // we've already processed in this segment needs thunks, so do the
  // rest.
  bool needsThunks = parent && parent->needsThunks;

  // Calculate the total size of all branch target sections
  uint64_t branchTargetsSize = in.stubs->getSize();

  // Add the size of __objc_stubs section if it exists
  if (in.objcStubs && in.objcStubs->isNeeded())
    branchTargetsSize += in.objcStubs->getSize();

  if (!needsThunks &&
      isecAddr - addr + branchTargetsSize <=
          std::min(target->backwardBranchRange, target->forwardBranchRange))
    return false;
  // Yes, this program is large enough to need thunks.
  if (parent)
    parent->needsThunks = true;
  return true;
}

void ConcatOutputSection::finalizeOne(ConcatInputSection *isec) {
  size = alignToPowerOf2(size, isec->align);
  fileSize = alignToPowerOf2(fileSize, isec->align);
  isec->outSecOff = size;
  isec->isFinal = true;
  size += isec->getSize();
  fileSize += isec->getFileSize();
}

void ConcatOutputSection::finalizeContents() {
  for (ConcatInputSection *isec : inputs)
    finalizeOne(isec);
}

bool TextOutputSection::isTargetKnownInRange(const ConcatInputSection &isec,
                                             const Relocation &r) const {
  uint64_t callVA = isec.getVA() + r.offset;
  uint64_t lowVA = target->backwardBranchRange < callVA
                       ? callVA - target->backwardBranchRange
                       : 0;
  uint64_t highVA = callVA + target->forwardBranchRange;
  auto *funcSym = cast<Symbol *>(r.referent);
  uint64_t funcVA = resolveSymbolOffsetVA(funcSym, r.type, r.getAddend());
  // Check if the referent is reachable with a simple call instruction.
  return lowVA <= funcVA && funcVA <= highVA;
}
Defined *TextOutputSection::findThunkInRange(const ConcatInputSection &isec,
                                             const Relocation &r) const {
  auto it = thunkMap.find(ThunkKey(r));
  if (it == thunkMap.end())
    return nullptr;
  return getThunkInRange(isec, r, it->second);
}

Defined *TextOutputSection::getThunkInRange(const ConcatInputSection &isec,
                                            const Relocation &r,
                                            const ThunkInfo &thunkInfo) const {
  assert(!isTargetKnownInRange(isec, r));
  if (!thunkInfo.sym)
    return nullptr;
  uint64_t callVA = isec.getVA() + r.offset;
  uint64_t lowVA = target->backwardBranchRange < callVA
                       ? callVA - target->backwardBranchRange
                       : 0;
  uint64_t highVA = callVA + target->forwardBranchRange;
  uint64_t thunkVA = thunkInfo.isec->getVA();
  if (lowVA <= thunkVA && thunkVA <= highVA)
    return thunkInfo.sym;
  return nullptr;
}

static void redirectBranchToThunk(Relocation &r, Defined *thunk) {
  r.referent = thunk;
  // The thunk itself bakes in the addend, so the call-site reloc must
  // branch to the thunk start with no extra offset.
  r.setAddend(0);
}

void TextOutputSection::updateBranchTargetToThunk(Relocation &r,
                                                  Defined *thunk) {
  redirectBranchToThunk(r, thunk);
  ++thunkCallCount;
}

void TextOutputSection::createThunk(const ConcatInputSection &isec,
                                    Relocation &r) {
  auto &thunkInfo = thunkMap[r];
  assert(getThunkInRange(isec, r, thunkInfo) == nullptr);
  assert(isec.isFinal);
  uint64_t highVA = isec.getVA() + r.offset + target->forwardBranchRange;
  if (addr + size > highVA) {
    // There were too many consecutive branch instructions for `slop`
    // below. If you hit this: For the current algorithm, just bumping up
    // slop below and trying again is probably simplest. (See also PR51578
    // comment 5).
    fatal(Twine(__FUNCTION__) +
          ": FIXME: thunk range overrun. Consider increasing the "
          "slop-scale with `--slop-scale=<unsigned_int>`.");
  }
  thunkInfo.isec = makeSyntheticInputSection(isec.getSegName(), isec.getName());
  thunkInfo.isec->parent = this;
  assert(thunkInfo.isec->live);

  std::string addendSuffix;
  if (r.getAddend() != 0)
    addendSuffix = "+" + std::to_string(r.getAddend());
  size_t thunkSize = target->thunkSize;
  auto *funcSym = cast<Symbol *>(r.referent);
  StringRef thunkName =
      saver().save(funcSym->getName() + addendSuffix + ".thunk." +
                   std::to_string(thunkInfo.sequence++));
  thunkInfo.sym = make<Defined>(
      thunkName, /*file=*/nullptr, thunkInfo.isec, /*value=*/0, thunkSize,
      /*isWeakDef=*/false, /*isExternal=*/false, /*isPrivateExtern=*/false,
      /*includeInSymtab=*/!isPrivateLabel(funcSym->getName()),
      /*isReferencedDynamically=*/false, /*noDeadStrip=*/false,
      /*isWeakDefCanBeHidden=*/false);
  thunkInfo.sym->used = true;
  thunkInfo.sym->branchExtensionThunk = true;
  target->populateThunk(thunkInfo.isec, funcSym, r.getAddend());
  updateBranchTargetToThunk(r, thunkInfo.sym);
  finalizeOne(thunkInfo.isec);
  thunks.push_back(thunkInfo.isec);
}

std::optional<uint64_t>
TextOutputSection::estimateStubsEndVA(unsigned numPotentialThunks) const {
  if (!parent)
    return std::nullopt;

  auto sections =
      ArrayRef(parent->getSections())
          .drop_until([&](const OutputSection *osec) { return osec == this; });

  // Walk backwards to find the last stubs section
  while (!sections.empty()) {
    auto *osec = sections.back();
    if (osec->isNeeded() && (osec == in.stubs || osec == in.objcStubs))
      break;
    sections.consume_back();
  }
  if (sections.empty())
    return std::nullopt;

  assert(inputs.empty() || inputs.back()->isFinal);
  uint64_t estimatedStubsEnd =
      addr + size + numPotentialThunks * target->thunkSize;
  for (auto *osec : sections) {
    if (osec == this)
      continue;
    if (!osec->isNeeded())
      continue;
    // Check if we will emit any more sections before the last stubs section
    if (osec != in.stubs && osec != in.stubHelper && osec != in.objcStubs)
      return std::nullopt;
    estimatedStubsEnd =
        alignToPowerOf2(estimatedStubsEnd, osec->align) + osec->getSize();
  }
  return estimatedStubsEnd;
}

static bool isStubSymbol(Symbol *sym) {
  return sym->isInStubs() || (in.objcStubs && in.objcStubs->isNeeded() &&
                              ObjCStubsSection::isObjCStubSymbol(sym));
}

static bool isTargetFinalized(const Relocation &r) {
  auto *sym = cast<Symbol *>(r.referent);
  // Stub targets wait until estimatedStubsEnd is known on isFinalBatch.
  if (isStubSymbol(sym))
    return false;
  if (auto *d = dyn_cast<Defined>(sym))
    return d->isAbsolute() || d->isec()->isFinal;
  return true;
}

bool TextOutputSection::isTargetStubsAndInRange(
    const ConcatInputSection &isec, const Relocation &r,
    std::optional<uint64_t> estimatedStubsEnd) const {
  if (!estimatedStubsEnd.has_value())
    return false;
  auto *funcSym = cast<Symbol *>(r.referent);
  if (!isStubSymbol(funcSym))
    return false;
  if (r.getAddend())
    return false;
  uint64_t highVA = isec.getVA() + r.offset + target->forwardBranchRange;
  return *estimatedStubsEnd <= highVA;
}

void TextOutputSection::scanChunk(size_t begin, size_t end,
                                  ChunkResult &res) const {
  size_t localRedirects = 0;
  DenseSet<ThunkKey, ThunkMapKeyInfo> seenKeys;
  for (size_t i = begin; i < end; ++i) {
    ConcatInputSection *isec = inputs[i];
    // Process relocs by ascending address, i.e., ascending offset within
    // isec. parseRelocations() ensures they are in ascending order.
    assert(is_sorted(isec->relocs, [](Relocation &a, Relocation &b) {
      return a.offset < b.offset;
    }));
    for (Relocation &r : isec->relocs) {
      if (!target->hasAttr(r.type, RelocAttrBits::BRANCH))
        continue;
      if (isTargetKnownInRange(*isec, r))
        continue;
      if (auto *thunk = findThunkInRange(*isec, r)) {
        if (isTargetFinalized(r)) {
          redirectBranchToThunk(r, thunk);
          ++localRedirects;
        } else {
          res.deferred.emplace_back(isec, &r, thunk);
        }
        continue;
      }
      res.needsThunk.emplace_back(isec, &r);
      if (seenKeys.insert(ThunkKey(r)).second)
        res.uniqueCallers.emplace_back(isec, &r);
    }
  }
  res.redirected = localRedirects;
}

size_t TextOutputSection::resolveDeferredBranches(
    ArrayRef<DeferredBranch> deferred,
    std::optional<uint64_t> estimatedStubsEnd) const {
  size_t redirected = 0;
  for (auto [isec, r, thunk] : deferred) {
    if (isTargetKnownInRange(*isec, *r))
      continue;
    if (isTargetStubsAndInRange(*isec, *r, estimatedStubsEnd))
      continue;
    redirectBranchToThunk(*r, thunk);
    ++redirected;
  }
  return redirected;
}

size_t TextOutputSection::redirectChunk(
    ArrayRef<BranchSite> needsThunk, bool isFinalBatch,
    std::optional<uint64_t> estimatedStubsEnd,
    SmallVectorImpl<DeferredBranch> *deferred) const {
  size_t localRedirects = 0;
  for (auto [callerIsec, r] : needsThunk) {
    // Skip caller already redirected by createThunk() in Phase 2.
    if (isTargetKnownInRange(*callerIsec, *r))
      continue;
    if (isFinalBatch &&
        isTargetStubsAndInRange(*callerIsec, *r, estimatedStubsEnd))
      continue;
    Defined *thunk = findThunkInRange(*callerIsec, *r);
    assert(thunk && "thunk should have been created in Phase 2");
    if (!isFinalBatch && !isTargetFinalized(*r)) {
      deferred->emplace_back(callerIsec, r, thunk);
    } else {
      redirectBranchToThunk(*r, thunk);
      ++localRedirects;
    }
  }
  return localRedirects;
}

void TextOutputSection::finalize() {
  if (!needsThunks()) {
    for (ConcatInputSection *isec : inputs)
      finalizeOne(isec);
    return;
  }

  // Lay out __text in sliding batches, pre-finalizing sections as far ahead as
  // forwardBranchRange - slop allows. Because nearly all forward targets are
  // already finalized when a batch is scanned, branch range checks can run in
  // parallel with only genuinely out-of-range calls needing serial thunk
  // creation at the current frontier. A batch's thunks are created in caller
  // order, so `slop` only has to cover a run of consecutive branches that each
  // need a new thunk.
  const uint64_t slop = config->slopScale * target->thunkSize;
  // A caller at offset x in its batch sees finalized targets only up to
  // forwardBranchRange - slop - x ahead, and a call past that gets a thunk
  // even if its target ends up in range. Keep batches small relative to the
  // branch range so that this is rare.
  const uint64_t batchSize = target->forwardBranchRange / 32;

  // Branches whose targets are not yet finalized, but an existing thunk is in
  // range. Stored as moved per-chunk vectors to avoid serial copies; resolved
  // in parallel once all inputs are finalized.
  std::vector<SmallVector<DeferredBranch, 0>> deferredChunks;

  size_t batchBegin = 0;
  size_t finalizedEnd = 0;
  const size_t n = inputs.size();
  auto finalizeAhead = [&](uint64_t limitVA) {
    while (finalizedEnd < n) {
      ConcatInputSection *isec = inputs[finalizedEnd];
      uint64_t nextEnd =
          alignToPowerOf2(addr + size, isec->align) + isec->getSize();
      if (nextEnd + slop > limitVA)
        break;
      finalizeOne(isec);
      ++finalizedEnd;
    }
  };
  while (batchBegin < n) {
    // Pre-finalize inputs ahead of `batchBegin` while leaving `slop` bytes of
    // headroom so any thunks emitted at the frontier remain reachable from
    // `inputs[batchBegin]`.
    if (finalizedEnd == batchBegin)
      finalizeOne(inputs[finalizedEnd++]);
    finalizeAhead(inputs[batchBegin]->getVA() + target->forwardBranchRange);

    const bool isFinalBatch = (finalizedEnd == n);
    // If all inputs are finalized, scan the entire remaining tail in one pass
    // so stub reachability estimation sees all remaining out-of-range targets.
    size_t batchEnd = finalizedEnd;
    if (!isFinalBatch) {
      uint64_t batchLimit = inputs[batchBegin]->outSecOff + batchSize;
      batchEnd = batchBegin + 1;
      while (batchEnd < finalizedEnd &&
             inputs[batchEnd]->outSecOff < batchLimit)
        ++batchEnd;
    }

    // Phase 1 (parallel): scan branch relocations in [batchBegin, batchEnd).
    // Redirect calls that already have an in-range thunk and a finalized
    // target immediately; collect only calls that still need a new thunk (plus
    // earliest caller per unique target in each chunk) or deferral.
    // Group 256 sections per chunk to amortize parallelFor scheduling overhead
    // while preserving load balance across threads.
    constexpr size_t chunkSize = 256;
    size_t numChunks = (batchEnd - batchBegin + chunkSize - 1) / chunkSize;
    std::vector<ChunkResult> chunks(numChunks);
    parallelFor(0, numChunks, [&](size_t chunkIdx) {
      size_t start = batchBegin + chunkIdx * chunkSize;
      scanChunk(start, std::min(start + chunkSize, batchEnd), chunks[chunkIdx]);
    });
    for (ChunkResult &res : chunks) {
      thunkCallCount += res.redirected;
      if (!res.deferred.empty())
        deferredChunks.push_back(std::move(res.deferred));
    }

    // Phase 2 (serial, only over unique out-of-range targets): create thunks.
    std::optional<uint64_t> estimatedStubsEnd;
    if (isFinalBatch) {
      DenseSet<ThunkKey, ThunkMapKeyInfo> branchTargets;
      for (const ChunkResult &res : chunks)
        for (auto [callerIsec, r] : res.uniqueCallers)
          branchTargets.insert(ThunkKey(*r));
      estimatedStubsEnd = estimateStubsEndVA(branchTargets.size());

      SmallVector<size_t, 0> deferredRedirects(deferredChunks.size(), 0);
      parallelFor(0, deferredChunks.size(), [&](size_t ci) {
        deferredRedirects[ci] =
            resolveDeferredBranches(deferredChunks[ci], estimatedStubsEnd);
      });
      for (size_t count : deferredRedirects)
        thunkCallCount += count;
      deferredChunks.clear();
    }

    bool createdAny = false;
    for (const ChunkResult &res : chunks) {
      for (auto [callerIsec, r] : res.uniqueCallers) {
        if (isFinalBatch &&
            isTargetStubsAndInRange(*callerIsec, *r, estimatedStubsEnd))
          continue;
        if (isTargetKnownInRange(*callerIsec, *r))
          continue;
        if (findThunkInRange(*callerIsec, *r))
          continue;
        finalizeAhead(callerIsec->getVA() + r->offset +
                      target->forwardBranchRange);
        if (isTargetKnownInRange(*callerIsec, *r))
          continue;
        createThunk(*callerIsec, *r);
        createdAny = true;
      }
    }

    // Phase 3 (parallel): redirect all remaining call sites in
    // [batchBegin, batchEnd) to the thunks created in Phase 2 (thunkMap is
    // read-only here). If no thunks were created, every entry in needsThunk was
    // an in-range stub on isFinalBatch and needs no redirection.
    if (createdAny) {
      std::vector<SmallVector<DeferredBranch, 0>> phase3Deferred(
          isFinalBatch ? 0 : numChunks);
      parallelFor(0, numChunks, [&](size_t chunkIdx) {
        chunks[chunkIdx].redirected = redirectChunk(
            chunks[chunkIdx].needsThunk, isFinalBatch, estimatedStubsEnd,
            isFinalBatch ? nullptr : &phase3Deferred[chunkIdx]);
      });
      for (size_t chunkIdx = 0; chunkIdx < numChunks; ++chunkIdx) {
        thunkCallCount += chunks[chunkIdx].redirected;
        if (!isFinalBatch && !phase3Deferred[chunkIdx].empty())
          deferredChunks.push_back(std::move(phase3Deferred[chunkIdx]));
      }
    }

    batchBegin = batchEnd;
  }

  if (!thunks.empty())
    log(name + ": Created " + Twine(thunks.size()) + " (" +
        Twine(thunks.size() * target->thunkSize / 1024) +
        " KB) thunks and updated " + Twine(thunkCallCount) + " branch targets");
}

void ConcatOutputSection::writeTo(uint8_t *buf) const {
  parallelForEach(inputs, [buf](ConcatInputSection *isec) {
    isec->writeTo(buf + isec->outSecOff);
  });
}

void TextOutputSection::writeTo(uint8_t *buf) const {
  // Inputs and thunks all write to their own range of the output buffer, so
  // there is no need to interleave the two sorted vectors here.
  parallelForEach(inputs, [buf](ConcatInputSection *isec) {
    isec->writeTo(buf + isec->outSecOff);
  });
  parallelForEach(thunks, [buf](ConcatInputSection *thunk) {
    thunk->writeTo(buf + thunk->outSecOff);
  });
}

void ConcatOutputSection::finalizeFlags(InputSection *input) {
  switch (sectionType(input->getFlags())) {
  default /*type-unspec'ed*/:
    // FIXME: Add additional logic here when supporting emitting obj files.
    break;
  case S_4BYTE_LITERALS:
  case S_8BYTE_LITERALS:
  case S_16BYTE_LITERALS:
  case S_CSTRING_LITERALS:
  case S_ZEROFILL:
  case S_LAZY_SYMBOL_POINTERS:
  case S_MOD_TERM_FUNC_POINTERS:
  case S_THREAD_LOCAL_REGULAR:
  case S_THREAD_LOCAL_ZEROFILL:
  case S_THREAD_LOCAL_VARIABLES:
  case S_THREAD_LOCAL_INIT_FUNCTION_POINTERS:
  case S_THREAD_LOCAL_VARIABLE_POINTERS:
  case S_NON_LAZY_SYMBOL_POINTERS:
  case S_SYMBOL_STUBS:
    flags |= input->getFlags();
    break;
  }
}

ConcatOutputSection *
ConcatOutputSection::getOrCreateForInput(const InputSection *isec) {
  NamePair names = maybeRenameSection({isec->getSegName(), isec->getName()});
  ConcatOutputSection *&osec = concatOutputSections[names];
  if (!osec) {
    if (isec->getSegName() == segment_names::text &&
        isec->getName() != section_names::gccExceptTab &&
        isec->getName() != section_names::ehFrame)
      osec = make<TextOutputSection>(names.second);
    else
      osec = make<ConcatOutputSection>(names.second);
  }
  return osec;
}

NamePair macho::maybeRenameSection(NamePair key) {
  auto newNames = config->sectionRenameMap.find(key);
  if (newNames != config->sectionRenameMap.end())
    return newNames->second;
  return key;
}
