//===- MarkLive.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "MarkLive.h"
#include "Config.h"
#include "OutputSegment.h"
#include "SymbolTable.h"
#include "Symbols.h"
#include "SyntheticSections.h"
#include "UnwindInfoSection.h"

#include "lld/Common/ErrorHandler.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/TimeProfiler.h"

namespace lld::macho {

using namespace llvm;
using namespace llvm::MachO;

struct WhyLiveEntry {
  InputSection *isec;
  // Keep track of the entry that caused us to mark `isec` as live.
  const WhyLiveEntry *prev;

  WhyLiveEntry(InputSection *isec, const WhyLiveEntry *prev)
      : isec(isec), prev(prev) {}
};

// Pad each shard to its own cache line to avoid false sharing on SmallVector's
// header. 128 bytes covers Apple Silicon as well as 64-byte cache lines on x86.
template <class T> struct alignas(128) Shard : SmallVector<T, 0> {
  using SmallVector<T, 0>::operator=;
};

// Type-erased interface to MarkLiveImpl, for code that does not need to concern
// itself with recording why-live chains. For example, roots of the liveness
// graph never need to set WhyLiveEntry::prev, so we add them via this
// interface.
class MarkLive {
public:
  // These add roots to worklist `shard`. We have one shard per thread.
  virtual void enqueue(InputSection *isec, uint64_t off, size_t shard = 0) = 0;
  virtual void addSym(Symbol *s, size_t shard = 0) = 0;
  // Live-support sections are also collected per thread.
  void addLiveSupport(ConcatInputSection *isec, size_t shard) {
    liveSupport[shard].push_back(isec);
  }
  virtual void markTransitively() = 0;
  virtual ~MarkLive() = default;

protected:
  const size_t numThreads = parallel::getThreadCount();
  std::vector<Shard<ConcatInputSection *>> liveSupport{numThreads};
};

// Sets `flag` and returns true if no other thread set it first.
static bool tryClaim(bool &flag) {
  std::atomic<bool> &atomicFlag = utils::atomicRef(flag);
  // Most claims find the flag already set, and the load lets those skip the
  // more expensive atomic exchange.
  return !atomicFlag.load(std::memory_order_relaxed) &&
         !atomicFlag.exchange(true, std::memory_order_relaxed);
}

// Splits `items` into chunks of `chunkSize` and calls fn(worker, chunk) for
// each chunk on all threads. `worker` is below parallel::getThreadCount() and
// no two threads use the same one at once, so fn can use it to index
// per-thread state. Chunks are claimed in increasing order.
template <class T, class Fn>
static void parallelForChunks(ArrayRef<T> items, size_t chunkSize, Fn fn) {
  const size_t numThreads = parallel::getThreadCount();
  // Each worker starts with the chunk at its own index and then claims the
  // chunks after the first numThreads.
  std::atomic<size_t> next{numThreads * chunkSize};
  parallelFor(0, numThreads, [&](size_t worker) {
    for (size_t begin = worker * chunkSize; begin < items.size();
         begin = next.fetch_add(chunkSize, std::memory_order_relaxed))
      fn(worker, items.drop_front(begin).take_front(chunkSize));
  });
}

// Splits each of `shards` into chunks of at most `chunkSize` items.
template <class T>
static void splitIntoChunks(const std::vector<Shard<T>> &shards,
                            size_t chunkSize,
                            SmallVectorImpl<ArrayRef<T>> &chunks) {
  chunks.clear();
  for (ArrayRef<T> shard : shards)
    for (size_t begin = 0; begin < shard.size(); begin += chunkSize)
      chunks.push_back(shard.drop_front(begin).take_front(chunkSize));
}

// Marks liveness on as many threads as are available. -why_live output is
// deterministic only with --threads=1.
template <bool RecordWhyLive> class MarkLiveImpl : public MarkLive {
public:
  // -why_live is a rarely used option, so we don't want support for that flag
  // to slow down the main -dead_strip code path. As such, we employ templates
  // to avoid the usage of WhyLiveEntry in the main code path. This saves us
  // from needless allocations and pointer indirections.
  using WorklistEntry =
      std::conditional_t<RecordWhyLive, WhyLiveEntry, InputSection>;
  using Worklist = SmallVector<WorklistEntry *, 0>;

  void enqueue(InputSection *isec, uint64_t off, size_t shard) override {
    enqueue(isec, off, nullptr, nextLevel[shard]);
  }
  void addSym(Symbol *s, size_t shard) override {
    addSym(s, nullptr, nextLevel[shard]);
  }
  void markTransitively() override;

private:
  // Several threads call these at once, each passing its own worklist to
  // receive the sections it claims.
  void enqueue(InputSection *isec, uint64_t off, const WorklistEntry *prev,
               Worklist &worklist) const;
  // Most calls find `s` already claimed, so keep that check out from behind a
  // call.
  LLVM_ATTRIBUTE_ALWAYS_INLINE void addSym(Symbol *s, const WorklistEntry *prev,
                                           Worklist &worklist) const;
  void visitSymbol(Symbol *s, const WorklistEntry *prev,
                   Worklist &worklist) const;
  void visit(WorklistEntry *entry, Worklist &worklist) const;
  void drain();
  void markLiveSupport(ArrayRef<ArrayRef<ConcatInputSection *>> chunks);
  const InputSection *getInputSection(const WorklistEntry *) const;
  WorklistEntry *makeEntry(InputSection *, const WorklistEntry *prev) const;

  // Sections that have been marked live and that the next level of drain() will
  // visit. Literal sections cannot contain references to other sections, so we
  // only store ConcatInputSections here. Each thread appends to its own shard,
  // so adding to the next level needs no synchronization.
  std::vector<Shard<WorklistEntry *>> nextLevel{numThreads};
  size_t nextLevelSize() const {
    size_t size = 0;
    for (const Worklist &shard : nextLevel)
      size += shard.size();
    return size;
  }
};

// Marks `isec` (at `off`) live. Only the thread whose claim succeeds queues a
// section.
template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::enqueue(InputSection *isec, uint64_t off,
                                          const WorklistEntry *prev,
                                          Worklist &worklist) const {
  if (auto *s = dyn_cast<ConcatInputSection>(isec)) {
    if (!tryClaim(s->live))
      return;
    assert(!s->isCoalescedWeak());
    worklist.push_back(makeEntry(s, prev));
  } else {
    isec->markLive(off);
  }
}

static void printWhyLive(const Symbol *s, const WhyLiveEntry *prev) {
  std::string out = toString(*s) + " from " + toString(s->getFile());
  int indent = 2;
  for (const WhyLiveEntry *entry = prev; entry;
       entry = entry->prev, indent += 2) {
    const TinyPtrVector<Defined *> &symbols = entry->isec->symbols;
    // With .subsections_with_symbols set, most isecs will have exactly one
    // entry in their symbols vector, so we just print the first one.
    if (!symbols.empty())
      out += "\n" + std::string(indent, ' ') + toString(*symbols.front()) +
             " from " + toString(symbols.front()->getFile());
  }
  message(out);
}

template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::addSym(Symbol *s, const WorklistEntry *prev,
                                         Worklist &worklist) const {
  if (tryClaim(s->used))
    visitSymbol(s, prev, worklist);
}

// Marks what `s` keeps alive. Called by the thread that claimed `s`. This is
// separate from addSym() because the class-stub edge makes it recursive, and
// GCC won't always-inline a function that calls itself.
template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::visitSymbol(Symbol *s,
                                              const WorklistEntry *prev,
                                              Worklist &worklist) const {
  if constexpr (RecordWhyLive)
    if (!config->whyLive.empty() && config->whyLive.match(s->getName()))
      printWhyLive(s, prev);
  if (auto *classSym = in.objcStubs->lookupClassSymbol(s))
    addSym(classSym, prev, worklist);
  if (auto *d = dyn_cast<Defined>(s)) {
    if (d->isec())
      enqueue(d->isec(), d->value, prev, worklist);
    if (d->unwindEntry())
      enqueue(d->unwindEntry(), 0, prev, worklist);
  }
}

template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::visit(WorklistEntry *entry,
                                        Worklist &worklist) const {
  // Entries that get placed onto the worklist always contain
  // ConcatInputSections. `WhyLiveEntry::prev` may point to entries that
  // contain other types of InputSections (due to S_ATTR_LIVE_SUPPORT), but
  // those entries should never be pushed onto the worklist.
  auto *isec = cast<ConcatInputSection>(getInputSection(entry));
  assert(isec->isLive(0) && "We mark as live when pushing onto the worklist!");

  // Mark all symbols listed in the relocation table for this section.
  for (const Relocation &r : isec->relocs) {
    if (auto *s = dyn_cast<Symbol *>(r.referent))
      addSym(s, entry, worklist);
    else
      enqueue(cast<InputSection *>(r.referent), r.getAddend(), entry, worklist);
  }
  for (Defined *d : isec->symbols)
    addSym(d, entry, worklist);
}

// Level-synchronous marking with depth-first workers and work sharing on idle.
// Each level is a parallelFor round: workers claim chunks of the level and walk
// depth-first for cache locality. Once one runs out of chunks, the others move
// their stacks to the next level.
template <bool RecordWhyLive> void MarkLiveImpl<RecordWhyLive>::drain() {
  // The minimum number of visits a worker makes in a level before it may hand
  // back its stack. This keeps levels with fewer sections than workers from
  // ending after a visit or two, which would result in a lot of fork-join
  // overhead.
  constexpr size_t minVisitsPerLevel = 256;
  std::vector<Shard<WorklistEntry *>> level(numThreads);
  SmallVector<ArrayRef<WorklistEntry *>, 0> chunks;
  while (size_t levelSize = nextLevelSize()) {
    std::swap(level, nextLevel);
    for (Worklist &shard : nextLevel)
      shard.clear();
    size_t chunkSize = std::clamp<size_t>(levelSize / (4 * numThreads), 1, 64);
    splitIntoChunks(level, chunkSize, chunks);
    std::atomic<bool> anyWorkerIdle{false};
    // Each worker starts with the chunk at its own index and then claims the
    // chunks after the first numThreads.
    std::atomic<size_t> next{numThreads};
    parallelFor(0, numThreads, [&](size_t shard) {
      Worklist stack;
      size_t visited = 0;
      for (size_t c = shard; c < chunks.size();
           c = next.fetch_add(1, std::memory_order_relaxed)) {
        stack.append(chunks[c].begin(), chunks[c].end());
        while (!stack.empty()) {
          visit(stack.pop_back_val(), stack);
          if (++visited >= minVisitsPerLevel && !stack.empty() &&
              anyWorkerIdle.load(std::memory_order_relaxed)) {
            assert(nextLevel[shard].empty());
            nextLevel[shard] = std::move(stack);
            return;
          }
        }
      }
      anyWorkerIdle.store(true, std::memory_order_relaxed);
    });
  }
}

template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::markLiveSupport(
    ArrayRef<ArrayRef<ConcatInputSection *>> chunks) {
  parallelForChunks(chunks, 1, [&](size_t shard, auto batch) {
    for (ArrayRef<ConcatInputSection *> chunk : batch) {
      for (ConcatInputSection *isec : chunk) {
        if (isec->isLive(0))
          continue;

        for (const Relocation &r : isec->relocs) {
          InputSection *referentIsec = nullptr;
          if (auto *s = dyn_cast<Symbol *>(r.referent)) {
            if (!s->isLive())
              continue;
            if (auto *d = dyn_cast<Defined>(s))
              referentIsec = d->isec();
          } else {
            referentIsec = cast<InputSection *>(r.referent);
            if (!referentIsec->isLive(r.getAddend()))
              continue;
          }
          enqueue(isec, 0, makeEntry(referentIsec, nullptr), nextLevel[shard]);
          break;
        }
      }
    }
  });
}

template <bool RecordWhyLive>
const InputSection *MarkLiveImpl<RecordWhyLive>::getInputSection(
    const MarkLiveImpl<RecordWhyLive>::WorklistEntry *entry) const {
  if constexpr (RecordWhyLive)
    return entry->isec;
  else
    return entry;
}

template <bool RecordWhyLive>
typename MarkLiveImpl<RecordWhyLive>::WorklistEntry *
MarkLiveImpl<RecordWhyLive>::makeEntry(
    InputSection *isec,
    const MarkLiveImpl<RecordWhyLive>::WorklistEntry *prev) const {
  if constexpr (RecordWhyLive) {
    if (!isec) {
      assert(!prev);
      return nullptr;
    }
    return makeThreadLocal<WhyLiveEntry>(isec, prev);
  } else {
    return isec;
  }
}

template <bool RecordWhyLive>
void MarkLiveImpl<RecordWhyLive>::markTransitively() {
  SmallVector<ArrayRef<ConcatInputSection *>, 0> liveSupportChunks;
  splitIntoChunks(liveSupport, 256, liveSupportChunks);
  do {
    // Mark things reachable from GC roots as live.
    drain();

    // S_ATTR_LIVE_SUPPORT sections are live if they point _to_ a live
    // section. Process them in a second pass.
    markLiveSupport(liveSupportChunks);

    // S_ATTR_LIVE_SUPPORT could have marked additional sections live,
    // which in turn could mark additional S_ATTR_LIVE_SUPPORT sections live.
  } while (nextLevelSize() != 0);
}

// Set live bit on for each reachable chunk. Unmarked (unreachable)
// InputSections will be ignored by Writer, so they will be excluded
// from the final output.
void markLive() {
  TimeTraceScope timeScope("markLive");
  MarkLive *marker;
  if (config->whyLive.empty())
    marker = make<MarkLiveImpl<false>>();
  else
    marker = make<MarkLiveImpl<true>>();
  // Add GC roots.
  if (config->entry)
    marker->addSym(config->entry);
  parallelForChunks(
      symtab->getSymbols(), 256, [&](size_t shard, ArrayRef<Symbol *> chunk) {
        for (Symbol *sym : chunk) {
          auto *defined = dyn_cast<Defined>(sym);
          if (!defined)
            continue;
          // -exported_symbol(s_list)
          if (!config->exportedSymbols.empty() &&
              config->exportedSymbols.match(defined->getName())) {
            // NOTE: Even though exporting private externs is an ill-defined
            // operation, we are purposely not checking for privateExtern in
            // order to follow ld64's behavior of treating all exported private
            // extern symbols as live, irrespective of whether they are
            // autohide.
            marker->addSym(defined, shard);
            continue;
          }

          // public symbols explicitly marked .no_dead_strip
          if (defined->referencedDynamically || defined->noDeadStrip) {
            marker->addSym(defined, shard);
            continue;
          }

          // FIXME: When we implement these flags, make symbols from them GC
          // roots:
          // * -reexported_symbol(s_list)
          // * -alias_list
          // * -init

          // In dylibs and bundles and in executables with -export_dynamic,
          // all external functions are GC roots.
          bool externsAreRoots =
              config->outputType != MH_EXECUTE || config->exportDynamic;
          if (externsAreRoots && !defined->privateExtern)
            marker->addSym(defined, shard);
        }
      });
  // -u symbols
  for (Symbol *sym : config->explicitUndefineds)
    marker->addSym(sym);
  // local symbols explicitly marked .no_dead_strip
  ArrayRef<InputFile *> files = inputFiles.getArrayRef();
  parallelForChunks(files, 1, [&](size_t shard, ArrayRef<InputFile *> chunk) {
    for (InputFile *file : chunk)
      if (auto *objFile = dyn_cast<ObjFile>(file))
        for (Symbol *sym : objFile->symbols)
          if (auto *defined = dyn_cast_or_null<Defined>(sym))
            if (!defined->isExternal() && defined->noDeadStrip)
              marker->addSym(defined, shard);
  });
  if (auto *stubBinder =
          dyn_cast_or_null<DylibSymbol>(symtab->find("dyld_stub_binder")))
    marker->addSym(stubBinder);
  parallelForChunks(
      ArrayRef(inputSections), 256,
      [&](size_t shard, ArrayRef<ConcatInputSection *> chunk) {
        for (ConcatInputSection *isec : chunk) {
          if (isec->getFlags() & S_ATTR_LIVE_SUPPORT)
            marker->addLiveSupport(isec, shard);

          // Sections marked no_dead_strip
          if (isec->getFlags() & S_ATTR_NO_DEAD_STRIP) {
            marker->enqueue(isec, 0, shard);
            continue;
          }

          // mod_init_funcs, mod_term_funcs sections
          if (sectionType(isec->getFlags()) == S_MOD_INIT_FUNC_POINTERS ||
              sectionType(isec->getFlags()) == S_MOD_TERM_FUNC_POINTERS) {
            assert(!config->emitInitOffsets ||
                   sectionType(isec->getFlags()) != S_MOD_INIT_FUNC_POINTERS);
            marker->enqueue(isec, 0, shard);
          }
        }
      });

  for (ConcatInputSection *isec : in.initOffsets->inputs())
    marker->enqueue(isec, 0);

  marker->markTransitively();
}

} // namespace lld::macho
