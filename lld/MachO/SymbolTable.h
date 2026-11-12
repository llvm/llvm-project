//===- SymbolTable.h --------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_MACHO_SYMBOL_TABLE_H
#define LLD_MACHO_SYMBOL_TABLE_H

#include "Symbols.h"

#include "lld/Common/LLVM.h"
#include "llvm/ADT/CachedHashString.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Object/Archive.h"

#include <array>

namespace lld::macho {

class ArchiveFile;
class DylibFile;
class InputFile;
class ObjFile;
class InputSection;
class MachHeaderSection;
class Symbol;
class Defined;
class Undefined;

/*
 * Note that the SymbolTable handles name collisions by calling
 * replaceSymbol(), which does an in-place update of the Symbol via `placement
 * new`. Therefore, there is no need to update any relocations that hold
 * pointers the "old" Symbol -- they will automatically point to the new one.
 */
class SymbolTable {
public:
  Defined *addDefined(llvm::CachedHashStringRef name, InputFile *,
                      InputSection *, uint64_t value, uint64_t size,
                      bool isWeakDef, bool isPrivateExtern,
                      bool isReferencedDynamically, bool noDeadStrip,
                      bool isWeakDefCanBeHidden, bool isCold = false);
  Defined *addDefined(StringRef name, InputFile *file, InputSection *isec,
                      uint64_t value, uint64_t size, bool isWeakDef,
                      bool isPrivateExtern, bool isReferencedDynamically,
                      bool noDeadStrip, bool isWeakDefCanBeHidden,
                      bool isCold = false) {
    return addDefined(llvm::CachedHashStringRef(name), file, isec, value, size,
                      isWeakDef, isPrivateExtern, isReferencedDynamically,
                      noDeadStrip, isWeakDefCanBeHidden, isCold);
  }

  Defined *aliasDefined(Defined *src, StringRef target, InputFile *newFile,
                        bool makePrivateExtern = false);

  Symbol *addUndefined(llvm::CachedHashStringRef name, InputFile *,
                       bool isWeakRef);
  Symbol *addUndefined(StringRef name, InputFile *file, bool isWeakRef) {
    return addUndefined(llvm::CachedHashStringRef(name), file, isWeakRef);
  }

  Symbol *addCommon(llvm::CachedHashStringRef name, InputFile *, uint64_t size,
                    uint32_t align, bool isPrivateExtern);
  Symbol *addCommon(StringRef name, InputFile *file, uint64_t size,
                    uint32_t align, bool isPrivateExtern) {
    return addCommon(llvm::CachedHashStringRef(name), file, size, align,
                     isPrivateExtern);
  }

  Symbol *addDylib(StringRef name, DylibFile *file, bool isWeakDef, bool isTlv);
  Symbol *addDynamicLookup(StringRef name);

  Symbol *addLazyArchive(StringRef name, ArchiveFile *file,
                         const llvm::object::Archive::Symbol &sym);
  Symbol *addLazyObject(llvm::CachedHashStringRef name, InputFile &file);
  Symbol *addLazyObject(StringRef name, InputFile &file) {
    return addLazyObject(llvm::CachedHashStringRef(name), file);
  }

  Defined *addSynthetic(StringRef name, InputSection *, uint64_t value,
                        bool isPrivateExtern, bool includeInSymtab,
                        bool referencedDynamically);

  // All symbols, in the order they were added. See EventKey for how that
  // order is defined. Only complete outside a batch, see endBatch().
  ArrayRef<Symbol *> getSymbols() const { return symVector; }
  Symbol *find(llvm::CachedHashStringRef name);
  Symbol *find(StringRef name) { return find(llvm::CachedHashStringRef(name)); }

  // Symbols are added from batches of input files, see parseLater(), and by
  // the driver in between. Each addition is tagged with a key that says where
  // it happened: the batch, the file and the position within the file, or a
  // running counter for additions from the driver. Lists that have to come out
  // in the order things happened (the symbols themselves, duplicate symbol
  // diagnostics) are sorted by this key, so they no longer depend on the order
  // in which the additions were actually performed.
  using EventKey = uint64_t;
  static EventKey makeEventKey(uint32_t batch, uint32_t file, uint32_t event) {
    return (EventKey(batch) << 48) | (EventKey(file) << 24) | event;
  }
  // Mark the start and end of a batch. Symbols added by a batch are collected
  // per shard and only merged into getSymbols() by endBatch(), in key order;
  // the driver's additions before and after a batch get keys that sort before
  // and after the batch's, and go straight onto the list.
  void beginBatch() { ++batch; }
  void endBatch();
  // The key for additions from the current file event, per shard: the code
  // that replays a file's symbols into a shard sets it before each event, and
  // resets it to 0, "from the driver", when done.
  void setCurrentEvent(size_t shard, EventKey key);
  static size_t shardIndex(llvm::CachedHashStringRef name) {
    return name.hash() >> (32 - shardBits);
  }
  uint32_t currentBatch() const { return batch; }
  static constexpr unsigned shardBits = 6;
  static constexpr size_t numShards = 1 << shardBits;

  // Reports all duplicate symbols recorded by addDefined(), in key order.
  void reportDuplicateSymbols();

  struct DuplicateSymbolDiag {
    EventKey key;
    const InputFile *file1;
    const InputSection *isec1;
    uint64_t value1;
    const InputFile *file2;
    const InputSection *isec2;
    uint64_t value2;
    const Symbol *sym;
  };

private:
  std::pair<Symbol *, bool> insert(llvm::CachedHashStringRef name,
                                   const InputFile *);
  std::pair<Symbol *, bool> insert(StringRef name, const InputFile *file) {
    return insert(llvm::CachedHashStringRef(name), file);
  }

  // The table is split into shards by name hash. Each shard is only ever
  // touched by one thread at a time, which is what lets the symbols of many
  // files be added in parallel: every name lands in exactly one shard.
  struct Shard {
    // Maps a name to its symbol. Note this holds the Symbol * directly rather
    // than an index into a list, so that the list order can be defined
    // independently of the map.
    llvm::DenseMap<llvm::CachedHashStringRef, Symbol *> map;
    EventKey currentEvent = 0;
    // Symbols added by the current batch, see endBatch().
    std::vector<std::pair<EventKey, Symbol *>> pending;
    std::vector<DuplicateSymbolDiag> dupSymDiags;
  };
  EventKey nextKey(Shard &shard);
  std::array<Shard, numShards> shards;
  // Shard by the high bits of the hash: DenseMap picks buckets by the low
  // bits, so those have to stay evenly distributed within each shard.
  Shard &shardFor(llvm::CachedHashStringRef name) {
    return shards[shardIndex(name)];
  }

  uint32_t batch = 0;
  uint32_t driverCounter = 0;
  // getSymbols()'s result, and the keys it is sorted by.
  std::vector<Symbol *> symVector;
  std::vector<EventKey> symVectorKeys;
};

void reportPendingUndefinedSymbols();
void reportPendingDuplicateSymbols();

// Call reportPendingUndefinedSymbols() to emit diagnostics.
void treatUndefinedSymbol(const Undefined &, StringRef source);
void treatUndefinedSymbol(const Undefined &, const InputSection *,
                          uint64_t offset);

extern std::unique_ptr<SymbolTable> symtab;

} // namespace lld::macho

#endif
