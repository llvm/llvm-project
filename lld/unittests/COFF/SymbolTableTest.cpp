//===- SymbolTableTest.cpp ------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "SymbolTable.h"
#include "COFFLinkerContext.h"
#include "Symbols.h"
#include "lld/Common/CommonLinkerContext.h"
#include "llvm/ADT/CachedHashString.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Parallel.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/thread.h"
#include "gtest/gtest.h"
#include <atomic>
#include <string>
#include <vector>

using namespace llvm;
using namespace lld;
using namespace lld::coff;

// SymbolTable::intern() returns one symbol per name, whichever thread asks,
// and that symbol is not in the symbol table until an add*() call for the name
// replaces it.
TEST(COFFSymbolTable, InternOnThreads) {
  // The symbol table does not copy names, so they have to outlive it. There
  // are enough names per shard for the shards' maps to grow while other
  // threads use them.
  const size_t numEarly = 300, numNames = 1 << 18, numRefs = 16;
  std::vector<std::string> earlyNames, names;
  for (size_t i = 0; i != numEarly; ++i)
    earlyNames.push_back("early" + std::to_string(i));
  for (size_t i = 0; i != numNames; ++i)
    names.push_back("sym" + std::to_string(i));

  auto *ctx = new COFFLinkerContext;
  scope_exit cleanup([] { CommonLinkerContext::destroy(); });
  ctx->e.initialize(nulls(), nulls(), /*exitEarly=*/false,
                    /*disableOutput=*/true);
  SymbolTable &symtab = ctx->symtab;

  // Symbols that are in the symbol table before the name map is split.
  std::vector<Symbol *> inserted;
  for (const std::string &name : earlyNames)
    inserted.push_back(symtab.addUndefined(name));

  // Every task interns all names, so that threads meet on the same names.
  // parallelFor() runs one of the tasks on the calling thread.
  std::vector<Symbol *> syms(numNames * numRefs);
  std::atomic<size_t> earlyMismatches = 0;
  symtab.setConcurrent(true);
  parallelFor(0, numRefs, [&](size_t r) {
    for (size_t i = 0; i != numNames; ++i)
      syms[r * numNames + i] = symtab.intern(CachedHashStringRef(names[i]));
    for (size_t i = 0; i != numEarly; ++i)
      if (symtab.intern(CachedHashStringRef(earlyNames[i])) != inserted[i])
        ++earlyMismatches;
  });
  symtab.setConcurrent(false);

  // Every task got the same symbol for a name, different names got different
  // symbols, and none of them is in the symbol table.
  DenseSet<Symbol *> distinct;
  for (size_t i = 0; i != numNames; ++i) {
    ASSERT_NE(syms[i], nullptr);
    ASSERT_TRUE(syms[i]->isPlaceholder());
    ASSERT_EQ(syms[i]->getRawName(), names[i]);
    ASSERT_EQ(symtab.find(names[i]), nullptr);
    distinct.insert(syms[i]);
  }
  EXPECT_EQ(distinct.size(), numNames);
  for (size_t i = 0; i != syms.size(); ++i)
    ASSERT_EQ(syms[i], syms[i % numNames]);

  // The symbols that were in the table are still found, on every thread.
  EXPECT_EQ(earlyMismatches.load(), 0u);
  for (size_t i = 0; i != numEarly; ++i)
    ASSERT_EQ(symtab.find(earlyNames[i]), inserted[i]);

  // Add every other interned name, the last one first, and a name that was
  // not interned.
  for (size_t i = numNames; i-- != 0;) {
    if (i % 2)
      continue;
    ASSERT_EQ(symtab.addUndefined(names[i]), syms[i]);
    ASSERT_TRUE(isa<Undefined>(syms[i]));
    inserted.push_back(syms[i]);
  }
  inserted.push_back(symtab.addUndefined("late"));
  EXPECT_EQ(symtab.find("late"), inserted.back());
  for (size_t i = 0; i != numNames; ++i)
    ASSERT_EQ(symtab.find(names[i]), i % 2 ? nullptr : syms[i]);

  // The symbol table lists the added symbols, in the order they were added.
  std::vector<Symbol *> listed;
  symtab.forEachSymbol([&](Symbol *s) { listed.push_back(s); });
  EXPECT_TRUE(listed == inserted);
}

// A symbol that intern() creates on another thread belongs to the symbol
// table, not to that thread: it is still there when the thread has ended.
TEST(COFFSymbolTable, InternOnThreadThatEnds) {
  const size_t numNames = 1 << 12;
  std::vector<std::string> names;
  for (size_t i = 0; i != numNames; ++i)
    names.push_back("sym" + std::to_string(i));

  auto *ctx = new COFFLinkerContext;
  scope_exit cleanup([] { CommonLinkerContext::destroy(); });
  ctx->e.initialize(nulls(), nulls(), /*exitEarly=*/false,
                    /*disableOutput=*/true);
  SymbolTable &symtab = ctx->symtab;

  std::vector<Symbol *> syms(numNames);
  symtab.setConcurrent(true);
  llvm::thread worker([&] {
    for (size_t i = 0; i != numNames; ++i)
      syms[i] = symtab.intern(CachedHashStringRef(names[i]));
  });
  worker.join();
  symtab.setConcurrent(false);

  for (size_t i = 0; i != numNames; ++i) {
    ASSERT_TRUE(syms[i]->isPlaceholder());
    ASSERT_EQ(syms[i]->getRawName(), names[i]);
    ASSERT_EQ(symtab.addUndefined(names[i]), syms[i]);
    ASSERT_EQ(symtab.find(names[i]), syms[i]);
  }
}
