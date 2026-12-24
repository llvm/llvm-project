//===- ICF.cpp ------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ICF.h"
#include "Config.h"
#include "EhFrame.h"
#include "InputSection.h"
#include "SymbolTable.h"
#include "Symbols.h"

#include "lld/Common/CommonLinkerContext.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/TimeProfiler.h"
#include "llvm/Support/xxhash.h"

#include <atomic>

using namespace llvm;
using namespace lld;
using namespace lld::macho;

static constexpr bool verboseDiagnostics = false;
// This counter is used to generate unique thunk names.
static uint64_t icfThunkCounter = 0;

// Propagation mixes a self-referencing section's hash with itself, so mix(h, h)
// must not be a constant.
static uint64_t mix(uint64_t h, uint64_t v) {
  return (h + v) * 0x9e3779b97f4a7c15;
}

class ICF {
public:
  ICF(std::vector<ConcatInputSection *> &inputs, uint32_t eqClassBase);
  void run();

  using EqualsFn = bool (ICF::*)(const ConcatInputSection *,
                                 const ConcatInputSection *);
  void segregate(size_t begin, size_t end, EqualsFn);
  size_t findBoundary(size_t begin, size_t end);
  void forEachClassRange(size_t begin, size_t end,
                         llvm::function_ref<void(size_t, size_t)> func);
  void forEachClass(llvm::function_ref<void(size_t, size_t)> func);

  bool equalsConstant(const ConcatInputSection *ia,
                      const ConcatInputSection *ib);
  bool equalsVariable(const ConcatInputSection *ia,
                      const ConcatInputSection *ib);
  void hashRelocs(const ConcatInputSection &isec, uint64_t &h,
                  SmallVectorImpl<uint32_t> &edges);
  void applySafeThunksToRange(size_t begin, size_t end);

  // ICF needs a copy of the inputs vector because its equivalence-class
  // segregation algorithm destroys the proper sequence.
  std::vector<ConcatInputSection *> icfInputs;

  const uint32_t eqClassBase;
  unsigned icfPass = 0;
  std::atomic<bool> icfRepeat{false};
  std::atomic<uint64_t> equalsConstantCount{0};
  std::atomic<uint64_t> equalsVariableCount{0};
};

ICF::ICF(std::vector<ConcatInputSection *> &inputs, uint32_t eqClassBase)
    : eqClassBase(eqClassBase) {
  icfInputs.assign(inputs.begin(), inputs.end());
}

// ICF = Identical Code Folding
//
// We only fold __TEXT,__text, so this is really "code" folding, and not
// "COMDAT" folding. String and scalar constant literals are deduplicated
// elsewhere.
//
// Summary of segments & sections:
//
// The __TEXT segment is readonly at the MMU. Some sections are already
// deduplicated elsewhere (__TEXT,__cstring & __TEXT,__literal*) and some are
// synthetic and inherently free of duplicates (__TEXT,__stubs &
// __TEXT,__unwind_info). Note that we don't yet run ICF on __TEXT,__const,
// because doing so induces many test failures.
//
// The __LINKEDIT segment is readonly at the MMU, yet entirely synthetic, and
// thus ineligible for ICF.
//
// The __DATA_CONST segment is read/write at the MMU, but is logically const to
// the application after dyld applies fixups to pointer data. We currently
// fold only the __DATA_CONST,__cfstring section.
//
// The __DATA segment is read/write at the MMU, and as application-writeable
// data, none of its sections are eligible for ICF.
//
// Please see the large block comment in lld/ELF/ICF.cpp for an explanation
// of the segregation algorithm.
//
// FIXME(gkm): implement keep-unique attributes
// FIXME(gkm): implement address-significance tables for MachO object files

static bool isFoldableIgnoringRelocatedBytes(SectionView sec) {
  return isCfStringSection(sec) || isClassRefsSection(sec) ||
         isSelRefsSection(sec) || isEhFrameSection(sec) ||
         isGccExceptTabSection(sec);
}

// Make a normalized copy of a section's bytes by zeroing out the embedded
// relocs. Return it in the given &buf
static void getNormalizedData(const ConcatInputSection *isec,
                              SmallVectorImpl<uint8_t> &buf) {
  buf.assign(isec->data.begin(), isec->data.end());
  for (size_t i = 0; i < isec->relocs.size(); ++i) {
    const Relocation &r = isec->relocs[i];
    size_t size = 1ULL << r.length;
    if (r.offset + size <= buf.size())
      memset(buf.data() + r.offset, 0, size);
    if (target->hasAttr(r.type, RelocAttrBits::SUBTRAHEND))
      ++i; // Skip the paired minuend relocation
  }
  // MC pads each FDE so that it ends at a multiple of its address size, so the
  // padding of otherwise identical FDEs depends on where they start in
  // __eh_frame. Ignore the length field and the trailing DW_CFA_nop padding.
  if (isEhFrameSection(*isec)) {
    EhReader reader(cast<ObjFile>(isec->getFile()), isec->data,
                    /*dataOff=*/0);
    size_t off = 0;
    reader.readLength(&off);
    memset(buf.data(), 0, off);
    while (!buf.empty() && buf.back() == dwarf::DW_CFA_nop)
      buf.pop_back();
  }
}

static bool compareData(const ConcatInputSection *ia,
                        const ConcatInputSection *ib) {
  if (ia->data.size() != ib->data.size() && !isEhFrameSection(*ia))
    return false;
  if (ia->data == ib->data)
    return true;
  if (!isFoldableIgnoringRelocatedBytes(*ia))
    return false;
  assert(isFoldableIgnoringRelocatedBytes(*ib));

  SmallVector<uint8_t, 64> bufA, bufB;
  getNormalizedData(ia, bufA);
  getNormalizedData(ib, bufB);
  return bufA == bufB;
}

static Defined *getDirectCallTarget(const Relocation &r) {
  if (r.getAddend() || !target->hasAttr(r.type, RelocAttrBits::BRANCH))
    return nullptr;
  if (auto *sym = dyn_cast<Symbol *>(r.referent))
    if (auto *d = dyn_cast<Defined>(sym))
      if (!d->value && !needsBinding(sym))
        return d;
  return nullptr;
}

// Compare "non-moving" parts of two ConcatInputSections, namely everything
// except references to other ConcatInputSections.
bool ICF::equalsConstant(const ConcatInputSection *ia,
                         const ConcatInputSection *ib) {
  if (verboseDiagnostics)
    ++equalsConstantCount;
  // We can only fold within the same OutputSection.
  if (ia->parent != ib->parent)
    return false;
  if (!compareData(ia, ib))
    return false;
  auto f = [](const Relocation &ra, const Relocation &rb) {
    if (ra.type != rb.type)
      return false;
    if (ra.pcrel != rb.pcrel)
      return false;
    if (ra.length != rb.length)
      return false;
    if (ra.offset != rb.offset)
      return false;
    // hasAuth follows from the type.
    if (ra.hasAuth && *ra.getAuthInfo() != *rb.getAuthInfo())
      return false;
    if (isa<Symbol *>(ra.referent) != isa<Symbol *>(rb.referent))
      return false;

    InputSection *isecA, *isecB;

    uint64_t valueA = 0;
    uint64_t valueB = 0;
    if (isa<Symbol *>(ra.referent)) {
      const auto *sa = cast<Symbol *>(ra.referent);
      const auto *sb = cast<Symbol *>(rb.referent);
      if (sa->kind() != sb->kind())
        return false;
      // ICF runs before Undefineds are treated (and potentially converted into
      // DylibSymbols).
      if (isa<DylibSymbol>(sa) || isa<Undefined>(sa))
        return sa == sb && ra.getAddend() == rb.getAddend();
      assert(isa<Defined>(sa));
      const auto *da = cast<Defined>(sa);
      const auto *db = cast<Defined>(sb);
      if (!da->isec() || !db->isec()) {
        assert(da->isAbsolute() && db->isAbsolute());
        return da->value + ra.getAddend() == db->value + rb.getAddend();
      }
      isecA = da->isec();
      valueA = da->value;
      isecB = db->isec();
      valueB = db->value;
    } else {
      isecA = cast<InputSection *>(ra.referent);
      isecB = cast<InputSection *>(rb.referent);
    }

    // Typically, we should not encounter sections marked with `keepUnique` at
    // this point as they would have resulted in different hashes and therefore
    // no need for a full comparison.
    // However, in thunk modes, two different relocations can reference
    // identical `keepUnique` functions that will be distinguished later via
    // thunks, so we need to handle this case explicitly.
    if (isecA != isecB && ((isecA->keepUnique && isCodeSection(*isecA)) ||
                           (isecB->keepUnique && isCodeSection(*isecB)))) {
      // In `relaxed_thunks` mode, we can fold functions with direct calls to
      // equivalent functions.
      if (config->icfLevel != ICFLevel::relaxed_thunks ||
          !getDirectCallTarget(ra) || !getDirectCallTarget(rb))
        return false;
    }

    if (isecA->parent != isecB->parent)
      return false;
    // Sections with identical parents should be of the same kind.
    assert(isecA->kind() == isecB->kind());
    // We will compare ConcatInputSection contents in equalsVariable.
    if (isa<ConcatInputSection>(isecA))
      return valueA + ra.getAddend() == valueB + rb.getAddend();
    // Else we have two literal sections. References to them are equal iff their
    // offsets in the output section are equal.
    if (isa<Symbol *>(ra.referent))
      // For symbol relocs, we compare the contents at the symbol address. We
      // don't do `getOffset(value + addend)` because value + addend may not be
      // a valid offset in the literal section.
      return isecA->getOffset(valueA) == isecB->getOffset(valueB) &&
             ra.getAddend() == rb.getAddend();
    assert(valueA == 0 && valueB == 0);
    // For section relocs, we compare the content at the section offset.
    return isecA->getOffset(ra.getAddend()) == isecB->getOffset(rb.getAddend());
  };
  if (!llvm::equal(ia->relocs, ib->relocs, f))
    return false;

  // Check unwind info structural compatibility: if there are symbols with
  // associated unwind info, check that both sections have compatible symbol
  // layouts. For simplicity, we only attempt folding when all symbols are at
  // offset zero within the section (which is typically the case with
  // .subsections_via_symbols.)
  auto hasUnwind = [](Defined *d) { return d->unwindEntry() != nullptr; };
  const auto *itA = llvm::find_if(ia->symbols, hasUnwind);
  const auto *itB = llvm::find_if(ib->symbols, hasUnwind);
  if (itA == ia->symbols.end())
    return itB == ib->symbols.end();
  if (itB == ib->symbols.end())
    return false;
  const Defined *da = *itA;
  const Defined *db = *itB;
  if (da->value != 0 || db->value != 0)
    return false;
  auto isZero = [](Defined *d) { return d->value == 0; };
  // Since symbols are stored in order of value, and since we have already
  // checked that da/db have value zero, we just need to do the isZero check on
  // the subsequent symbols.
  return std::find_if_not(std::next(itA), ia->symbols.end(), isZero) ==
             ia->symbols.end() &&
         std::find_if_not(std::next(itB), ib->symbols.end(), isZero) ==
             ib->symbols.end();
}

// Compare the "moving" parts of two ConcatInputSections -- i.e. everything not
// handled by equalsConstant().
bool ICF::equalsVariable(const ConcatInputSection *ia,
                         const ConcatInputSection *ib) {
  if (verboseDiagnostics)
    ++equalsVariableCount;
  assert(ia->relocs.size() == ib->relocs.size());
  auto f = [this](const Relocation &ra, const Relocation &rb) {
    // We already filtered out mismatching values/addends in equalsConstant.
    if (ra.referent == rb.referent)
      return true;
    const ConcatInputSection *isecA, *isecB;
    if (isa<Symbol *>(ra.referent)) {
      // Matching DylibSymbols are already filtered out by the
      // identical-referent check above. Non-matching DylibSymbols were filtered
      // out in equalsConstant(). So we can safely cast to Defined here.
      const auto *da = cast<Defined>(cast<Symbol *>(ra.referent));
      const auto *db = cast<Defined>(cast<Symbol *>(rb.referent));
      if (da->isAbsolute())
        return true;
      isecA = dyn_cast<ConcatInputSection>(da->isec());
      if (!isecA)
        return true; // literal sections were checked in equalsConstant.
      isecB = cast<ConcatInputSection>(db->isec());
    } else {
      const auto *sa = cast<InputSection *>(ra.referent);
      const auto *sb = cast<InputSection *>(rb.referent);
      isecA = dyn_cast<ConcatInputSection>(sa);
      if (!isecA)
        return true;
      isecB = cast<ConcatInputSection>(sb);
    }
    return isecA->icfEqClass[icfPass % 2] == isecB->icfEqClass[icfPass % 2];
  };
  if (!llvm::equal(ia->relocs, ib->relocs, f))
    return false;

  // Compare unwind info equivalence classes.
  auto hasUnwind = [](Defined *d) { return d->unwindEntry() != nullptr; };
  const auto *itA = llvm::find_if(ia->symbols, hasUnwind);
  if (itA == ia->symbols.end())
    return true;
  const Defined *da = *itA;
  // equalsConstant() guarantees that both sections have unwind info.
  const Defined *db = *llvm::find_if(ib->symbols, hasUnwind);
  return da->unwindEntry()->icfEqClass[icfPass % 2] ==
         db->unwindEntry()->icfEqClass[icfPass % 2];
}

// Hash the relocations and the unwind entry of isec.
//
// A reference to a foldable section is recorded as an edge: that section's
// hash is not final yet, and run() propagates it over the edges. A reference
// to any other ConcatInputSection contributes its icfEqClass[0], which never
// changes.
//
// Sections that fold must get the same hash, but sections with the same hash
// are still compared by equalsConstant(), so this need not hash everything
// that it compares. `parent` is left out: sections with the same contents and
// relocations are rarely in different output sections. The hash decides the
// order of the safe_thunks thunks, so it must not depend on pointer values.
void ICF::hashRelocs(const ConcatInputSection &isec, uint64_t &h,
                     SmallVectorImpl<uint32_t> &edges) {
  auto hashSec = [&](const ConcatInputSection *sec) {
    if (sec->icfEqClass[0] & (1u << 31))
      edges.push_back(sec->icfEqClass[0] & ~(1u << 31));
    else
      h = mix(h, sec->icfEqClass[0]);
  };
  for (const Relocation &r : isec.relocs) {
    h = mix(h, r.type | (r.pcrel << 8) | (r.length << 9));
    h = mix(h, r.offset);
    if (const AuthInfo *auth = r.getAuthInfo())
      h = mix(h, auth->diversity | (auth->key << 16) | (auth->addrDiv << 18));
    uint64_t addend = r.getAddend();

    // Like equalsConstant(), find the section that the relocation refers to
    // and the offset within it.
    auto *sym = dyn_cast_if_present<Symbol *>(r.referent);
    auto *referent = dyn_cast_if_present<InputSection *>(r.referent);
    uint64_t value = 0;
    if (sym) {
      h = mix(h, sym->kind());
      auto *d = dyn_cast<Defined>(sym);
      if (!d) {
        // ICF runs before Undefined diags
        assert(isa<Undefined>(sym) || isa<DylibSymbol>(sym));
        h = mix(h, xxh3_64bits(sym->getName()));
        h = mix(h, addend);
        continue;
      }
      if (d->isAbsolute()) {
        h = mix(h, d->value + addend);
        continue;
      }
      referent = d->isec();
      value = d->value;
    }

    if (auto *cisec = dyn_cast_if_present<ConcatInputSection>(referent)) {
      h = mix(h, value + addend);
      hashSec(cisec);
    } else if (referent) {
      // A literal section: hash the offset in the output section. For a
      // symbol, value + addend may not be a valid offset in the section, so
      // the addend is hashed separately.
      h = mix(h, referent->kind());
      if (sym) {
        h = mix(h, addend);
        h = mix(h, referent->getOffset(value));
      } else {
        h = mix(h, referent->getOffset(addend));
      }
    }
  }
  auto hasUnwind = [](Defined *d) { return d->unwindEntry() != nullptr; };
  const auto *it = llvm::find_if(isec.symbols, hasUnwind);
  if (it != isec.symbols.end())
    hashSec((*it)->unwindEntry());
}

// Find the first InputSection after BEGIN whose equivalence class differs
size_t ICF::findBoundary(size_t begin, size_t end) {
  uint64_t beginHash = icfInputs[begin]->icfEqClass[icfPass % 2];
  for (size_t i = begin + 1; i < end; ++i)
    if (beginHash != icfInputs[i]->icfEqClass[icfPass % 2])
      return i;
  return end;
}

// Invoke FUNC on subranges with matching equivalence class
void ICF::forEachClassRange(size_t begin, size_t end,
                            llvm::function_ref<void(size_t, size_t)> func) {
  while (begin < end) {
    size_t mid = findBoundary(begin, end);
    func(begin, mid);
    begin = mid;
  }
}

// Find or create a symbol at offset 0 in the given section
static Symbol *getThunkTargetSymbol(ConcatInputSection *isec) {
  for (Symbol *sym : isec->symbols)
    if (auto *d = dyn_cast<Defined>(sym))
      if (d->value == 0)
        return sym;

  std::string thunkName;
  if (isec->symbols.size() == 0)
    thunkName = isec->getName().str() + ".icf.0";
  else
    thunkName = isec->getName().str() + "icf.thunk.target" +
                std::to_string(icfThunkCounter++);

  // If no symbol found at offset 0, create one
  auto *sym = make<Defined>(thunkName, /*file=*/nullptr, isec,
                            /*value=*/0, /*size=*/isec->getSize(),
                            /*isWeakDef=*/false, /*isExternal=*/false,
                            /*isPrivateExtern=*/false, /*isThumb=*/false,
                            /*isReferencedDynamically=*/false,
                            /*noDeadStrip=*/false);
  isec->symbols.push_back(sym);
  return sym;
}

// Given a range of identical icfInputs, replace address significant functions
// with a thunk that is just a direct branch to the first function in the
// series. This way we keep only one main body of the function but we still
// retain the address uniqueness of relevant functions by having them be a
// direct branch thunk rather than containing a full copy of the actual function
// body.
void ICF::applySafeThunksToRange(size_t begin, size_t end) {
  // When creating a unique ICF thunk, use the first section as the section that
  // all thunks will branch to.
  ConcatInputSection *masterIsec = icfInputs[begin];

  // If the first section is not address significant, sorting guarantees that
  // there are no address significant functions. So we can skip this range.
  if (!masterIsec->keepUnique)
    return;

  // Skip anything that is not a code section.
  if (!isCodeSection(*masterIsec))
    return;

  // If the functions we're dealing with are smaller than the thunk size, then
  // just leave them all as-is - creating thunks would be a net loss.
  uint32_t thunkSize = target->getICFSafeThunkSize();
  if (masterIsec->data.size() <= thunkSize)
    return;

  // Get the symbol that all thunks will branch to.
  Symbol *masterSym = getThunkTargetSymbol(masterIsec);

  for (size_t i = begin + 1; i < end; ++i) {
    ConcatInputSection *isec = icfInputs[i];
    // When we're done processing keepUnique entries, we can stop. Sorting
    // guaratees that all keepUnique will be at the front.
    if (!isec->keepUnique)
      break;

    ConcatInputSection *thunk =
        makeSyntheticInputSection(isec->getSegName(), isec->getName());
    // A thunk-folded cold function has a cold thunk.
    thunk->isCold = isec->isCold;
    addInputSection(thunk);

    target->initICFSafeThunkBody(thunk, masterSym);
    thunk->foldIdentical(isec, Symbol::ICFFoldKind::Thunk);

    // Since we're folding the target function into a thunk, we need to adjust
    // the symbols that now got relocated from the target function to the thunk.
    // Since the thunk is only one branch, we move all symbols to offset 0 and
    // make sure that the size of all non-zero-size symbols is equal to the size
    // of the branch.
    for (auto *sym : thunk->symbols) {
      sym->value = 0;
      if (sym->size != 0)
        sym->size = thunkSize;
    }
  }
}

// Split icfInputs into shards, then parallelize invocation of FUNC on subranges
// with matching equivalence class
void ICF::forEachClass(llvm::function_ref<void(size_t, size_t)> func) {
  // Only use threads when the benefits outweigh the overhead.
  const size_t threadingThreshold = 1024;
  if (icfInputs.size() < threadingThreshold) {
    forEachClassRange(0, icfInputs.size(), func);
    ++icfPass;
    return;
  }

  // Shard into non-overlapping intervals, and call FUNC in parallel.  The
  // sharding must be completed before any calls to FUNC are made so that FUNC
  // can modify the InputSection in its shard without causing data races.
  const size_t shards = 256;
  size_t step = icfInputs.size() / shards;
  size_t boundaries[shards + 1];
  boundaries[0] = 0;
  boundaries[shards] = icfInputs.size();
  parallelFor(1, shards, [&](size_t i) {
    boundaries[i] = findBoundary((i - 1) * step, icfInputs.size());
  });
  parallelFor(1, shards + 1, [&](size_t i) {
    if (boundaries[i - 1] < boundaries[i]) {
      forEachClassRange(boundaries[i - 1], boundaries[i], func);
    }
  });
  ++icfPass;
}

void ICF::run() {
  // Until its hash is known, a foldable section's icfEqClass[0] holds its index
  // in icfInputs with the MSB set. hashRelocs() uses this to tell a reference
  // to a foldable section, which becomes an edge to that index, from a
  // reference to any other section.
  size_t numInputs = icfInputs.size();
  assert(numInputs <= (1u << 31));
  parallelFor(0, numInputs, [&](size_t i) {
    assert(icfInputs[i]->icfEqClass[0] == 0); // don't overwrite a unique ID!
    icfInputs[i]->icfEqClass[0] = i | (1u << 31);
  });

  // Hash sections in blocks. An edge is a relocation or unwind entry
  // referencing a foldable section, recorded as the target's index. Each block
  // appends its sections' edges to its own buffer; edgeEnd[i] is where
  // section i's edges end within that buffer.
  constexpr size_t blockSize = 1024;
  size_t numBlocks = divideCeil(numInputs, blockSize);
  SmallVector<uint64_t, 0> hashes(numInputs, llvm::for_overwrite);
  SmallVector<uint32_t, 0> edgeEnd(numInputs, llvm::for_overwrite);
  SmallVector<SmallVector<uint32_t, 0>, 0> blockEdges(numBlocks);
  parallelFor(0, numBlocks, [&](size_t b) {
    SmallVectorImpl<uint32_t> &edges = blockEdges[b];
    SmallVector<uint8_t, 64> stackBuf;
    size_t begin = b * blockSize, end = std::min(begin + blockSize, numInputs);
    for (size_t i = begin; i != end; ++i) {
      const ConcatInputSection *isec = icfInputs[i];
      uint64_t h;
      if (isFoldableIgnoringRelocatedBytes(*isec)) {
        getNormalizedData(isec, stackBuf);
        h = xxh3_64bits(stackBuf);
      } else {
        h = xxh3_64bits(isec->data);
      }
      hashRelocs(*isec, h, edges);
      hashes[i] = h;
      edgeEnd[i] = edges.size();
    }
  });

  // Propagate hashes over edges for 7 rounds. Each round saves up to one
  // segregate() pass. With 7 rounds, Chromium needs three passes.
  SmallVector<uint64_t, 0> nextHashes(numInputs, llvm::for_overwrite);
  for (int round = 7; round--;) {
    parallelFor(0, numBlocks, [&](size_t b) {
      ArrayRef<uint32_t> edges = blockEdges[b];
      size_t begin = b * blockSize,
             end = std::min(begin + blockSize, numInputs), j = 0;
      for (size_t i = begin; i != end; ++i) {
        uint64_t h = hashes[i];
        for (size_t e = edgeEnd[i]; j != e; ++j)
          h = mix(h, hashes[edges[j]]);
        nextHashes[i] = h;
      }
    });
    std::swap(hashes, nextHashes);
  }
  const bool useThunks = config->icfLevel == ICFLevel::safe_thunks ||
                         config->icfLevel == ICFLevel::relaxed_thunks;
  // Sort by icfEqClass so that inputs in the same equivalence class are
  // consecutive. When using thunks, also sort by keepUnique (descending)
  // within a class. This guarantees that within an equivalence class, the
  // keepUnique inputs are always first. The index in the low bits keeps the
  // order stable.
  SmallVector<uint64_t, 0> keys(numInputs, llvm::for_overwrite);
  parallelFor(0, numInputs, [&](size_t i) {
    // mix()'s low bits depend only on the inputs' low bits. Fold the high half,
    // and set MSB to 1 to avoid collisions with non-hash classes.
    uint32_t h = (hashes[i] ^ hashes[i] >> 32) | (1u << 31);
    icfInputs[i]->icfEqClass[0] = h;
    uint64_t key = uint64_t(h) << 32 | i;
    if (useThunks && !icfInputs[i]->keepUnique)
      key |= 1u << 31;
    keys[i] = key;
  });
  parallelSort(keys.begin(), keys.end());
  std::vector<ConcatInputSection *> sorted(numInputs);
  parallelFor(0, numInputs, [&](size_t i) {
    sorted[i] = icfInputs[keys[i] & ((1u << 31) - 1)];
  });
  icfInputs = std::move(sorted);
  forEachClass([&](size_t begin, size_t end) {
    segregate(begin, end, &ICF::equalsConstant);
  });

  // Split equivalence groups by comparing relocations until convergence
  do {
    icfRepeat = false;
    forEachClass([&](size_t begin, size_t end) {
      segregate(begin, end, &ICF::equalsVariable);
    });
  } while (icfRepeat);
  log("ICF needed " + Twine(icfPass) + " iterations");
  if (verboseDiagnostics) {
    log("equalsConstant() called " + Twine(equalsConstantCount) + " times");
    log("equalsVariable() called " + Twine(equalsVariableCount) + " times");
  }

  // When using thunks, we need to create thunks for all keepUnique
  // functions that can be deduplicated. Since we're creating / adding new
  // InputSections, we can't parallelize this.
  if (useThunks)
    forEachClassRange(0, icfInputs.size(), [&](size_t begin, size_t end) {
      applySafeThunksToRange(begin, end);
    });

  // Replace direct calls to thunks with their function bodies.
  if (config->icfLevel == ICFLevel::relaxed_thunks)
    parallelForEach(inputSections, [](ConcatInputSection *isec) {
      if (!isCodeSection(*isec) || isec->shouldOmitFromOutput())
        return;
      for (auto &r : isec->relocs)
        if (auto *defined = getDirectCallTarget(r))
          if (defined->identicalCodeFoldingKind == Symbol::ICFFoldKind::Thunk)
            r.referent = getBodyForThunkFoldedSym(defined);
    });

  // Fold sections within equivalence classes
  forEachClass([&](size_t begin, size_t end) {
    if (end - begin < 2)
      return;
    // In thunk modes, replace keepUnique function bodies with thunks.
    // For all other ICF levels, directly merge the functions.

    ConcatInputSection *beginIsec = icfInputs[begin];
    for (size_t i = begin + 1; i < end; ++i) {
      // Skip keepUnique inputs when using safe_thunks (already handled above)
      if (useThunks && isCodeSection(*beginIsec) && icfInputs[i]->keepUnique) {
        // Assert keepUnique sections are either small or replaced with thunks.
        assert(!icfInputs[i]->live ||
               icfInputs[i]->data.size() <= target->getICFSafeThunkSize());
        assert(!icfInputs[i]->replacement ||
               icfInputs[i]->replacement->data.size() ==
                   target->getICFSafeThunkSize());
        continue;
      }
      beginIsec->foldIdentical(icfInputs[i]);
      // Make sure we don't fold hot code into cold regions.
      if (!icfInputs[i]->isCold)
        beginIsec->isCold = false;
    }
  });
}

// Split an equivalence class into smaller classes.
void ICF::segregate(size_t begin, size_t end, EqualsFn equals) {
  while (begin < end) {
    // Divide [begin, end) into two. Let mid be the start index of the
    // second group.
    auto bound = std::stable_partition(
        icfInputs.begin() + begin + 1, icfInputs.begin() + end,
        [&](ConcatInputSection *isec) {
          return (this->*equals)(icfInputs[begin], isec);
        });
    size_t mid = bound - icfInputs.begin();

    // Split [begin, end) into [begin, mid) and [mid, end). We use mid as an
    // equivalence class ID because every group ends with a unique index. We
    // offset by eqClassBase to avoid colliding with ineligible sections.
    for (size_t i = begin; i < mid; ++i)
      icfInputs[i]->icfEqClass[(icfPass + 1) % 2] = eqClassBase + mid;

    // If we created a group, we need to iterate the main loop again.
    if (mid != end)
      icfRepeat = true;

    begin = mid;
  }
}

void macho::markSymAsAddrSig(Symbol *s) {
  if (auto *d = dyn_cast_or_null<Defined>(s))
    if (d->isec())
      d->isec()->keepUnique = true;
}

void macho::markAddrSigSymbols() {
  TimeTraceScope timeScope("Mark addrsig symbols");
  for (InputFile *file : inputFiles) {
    ObjFile *obj = dyn_cast<ObjFile>(file);
    if (!obj)
      continue;

    Section *addrSigSection = obj->addrSigSection;
    if (!addrSigSection) {
      for (Symbol *sym : obj->symbols)
        markSymAsAddrSig(sym);
      continue;
    }
    assert(addrSigSection->subsections.size() == 1);

    const InputSection *isec = addrSigSection->subsections[0].isec;

    for (const Relocation &r : isec->relocs) {
      if (auto *sym = dyn_cast_if_present<Symbol *>(r.referent))
        markSymAsAddrSig(sym);
      else
        error(toString(isec) + ": unexpected section relocation");
    }
  }
}

// Given a symbol that was folded into a thunk, return the symbol pointing to
// the actual body of the function. We use this approach rather than storing the
// needed info in the Defined itself in order to minimize memory usage.
Defined *macho::getBodyForThunkFoldedSym(Defined *foldedSym) {
  assert(isa<ConcatInputSection>(foldedSym->originalIsec) &&
         "thunk-folded ICF symbol expected to be on a ConcatInputSection");
  // foldedSec is the InputSection that was marked as deleted upon fold
  ConcatInputSection *foldedSec =
      cast<ConcatInputSection>(foldedSym->originalIsec);

  // thunkBody is the actual live thunk, containing the code that branches to
  // the actual body of the function.
  InputSection *thunkBody = foldedSec->replacement;

  // The symbol of the merged body of the function that the thunk jumps to. This
  // will end up in the final binary.
  Defined *bodySym = cast<Defined>(target->getThunkBranchTarget(thunkBody));
  if (bodySym->branchExtensionThunk) {
    // For branch extension thunks, follow relocations to get the original body
    InputSection *thunk = bodySym->isec();
    assert(thunk && !thunk->relocs.empty());
    const Relocation &r = thunk->relocs[0];
    assert(r.getAddend() == 0);
    bodySym = cast<Defined>(cast<Symbol *>(r.referent));
    assert(!bodySym->branchExtensionThunk);
  }

  return bodySym;
}
void macho::foldIdenticalSections(bool onlyCfStrings) {
  TimeTraceScope timeScope("Fold Identical Code Sections");
  // The ICF equivalence-class segregation algorithm relies on pre-computed
  // hashes of InputSection::data for the ConcatOutputSection::inputs and all
  // sections referenced by their relocs. We could recursively traverse the
  // relocs to find every referenced InputSection, but that precludes easy
  // parallelization. Therefore, we collect every foldable InputSection here
  // where we have them all accessible as simple vectors, and ICF::run() hashes
  // them.

  // Give each ineligible section a unique ID in both slots. The final ID is
  // the base for the equivalence classes assigned during refinement.
  std::vector<ConcatInputSection *> foldable;
  uint32_t icfUniqueID = 0;
  // Reset the thunk counter for each run of ICF.
  icfThunkCounter = 0;
  for (ConcatInputSection *isec : inputSections) {
    bool isUnconditionallyCoalescedData = isCfStringSection(*isec) ||
                                          isClassRefsSection(*isec) ||
                                          isSelRefsSection(*isec);
    // NOTE: __objc_selrefs is typically marked as no_dead_strip by MC, but we
    // can still fold it.
    bool hasFoldableFlags = (isSelRefsSection(*isec) ||
                             sectionType(isec->getFlags()) == MachO::S_REGULAR);

    bool isCodeSec = isCodeSection(*isec);

    // Determine whether keepUnique forbids folding this section.
    //   - __cfstring / __objc_classrefs / __objc_selrefs always fold
    //     regardless of keepUnique. Compilers currently emit over-broad
    //     __llvm_addrsig entries that can cover non-address-significant data
    //     symbols in these sections; ld64 coalesces them unconditionally, and
    //     we match that behavior.
    //   - In thunk modes, keepUnique code sections still fold; the
    //     thunk logic is applied later at merge time based on the
    //     keepUnique flag.
    //   - Otherwise, keepUnique sections are not foldable.
    bool isThunkCode = (config->icfLevel == ICFLevel::safe_thunks ||
                        config->icfLevel == ICFLevel::relaxed_thunks) &&
                       isCodeSec;
    bool keepUniqueAllowsFolding =
        !isec->keepUnique || isUnconditionallyCoalescedData || isThunkCode;

    // FIXME: consider non-code __text sections as foldable?
    bool isFoldable = (!onlyCfStrings || isCfStringSection(*isec)) &&
                      (isCodeSec || isFoldableIgnoringRelocatedBytes(*isec)) &&
                      keepUniqueAllowsFolding && !isec->hasAltEntry &&
                      !isec->shouldOmitFromOutput() && hasFoldableFlags;
    // Check __eh_frame before isFoldable: `ld -r` output marks it S_REGULAR
    // instead of S_COALESCED, so it can pass hasFoldableFlags, which would
    // collect its FDEs a second time.
    if (isEhFrameSection(*isec)) {
      // __eh_frame contains two types of records: FDEs and CIEs.
      // Functions point to FDEs, which are collected below via unwindEntry().
      // CIEs are shared headers and are not attached to individual functions.
      // Collect only CIEs here so they can also be hashed and deduplicated.
      auto *obj = dyn_cast_or_null<ObjFile>(isec->getFile());
      if (!onlyCfStrings && obj && !obj->fdes.contains(isec) &&
          !isec->shouldOmitFromOutput())
        foldable.push_back(isec);
    } else if (isFoldable) {
      foldable.push_back(isec);
      for (Defined *d : isec->symbols)
        if (d->unwindEntry())
          foldable.push_back(d->unwindEntry());
    } else {
      // Give a unique ID to everything else.
      isec->icfEqClass[0] = isec->icfEqClass[1] = ++icfUniqueID;
      assert(icfUniqueID && "icfEqClass overflow");
    }
  }
  // ICF::run() sets the MSB of a foldable section's icfEqClass[0] to keep it
  // apart from the unique IDs.
  assert(icfUniqueID < (1u << 31));
  // Now that every input section is either in foldable or marked as unique,
  // hash the foldable ones and run the segregation algorithm to detect foldable
  // subsections.
  assert(foldable.size() <= UINT32_MAX - icfUniqueID);
  ICF(foldable, icfUniqueID).run();
}
