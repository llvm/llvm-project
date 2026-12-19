//===- MarkLive.cpp -------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "COFFLinkerContext.h"
#include "Chunks.h"
#include "Symbols.h"
#include "lld/Common/Timer.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/DebugInfo/DWARF/LowLevel/DWARFDataExtractorSimple.h"
#include "llvm/Support/TimeProfiler.h"

namespace lld::coff {

// A CIE can reference a personality routine and an FDE can reference a
// language-specific data area. Follow these relocations, but skip the FDE's
// initial location: describing a function must not keep it alive.
static void markEhFrame(SectionChunk &sc,
                        llvm::function_ref<void(Symbol *)> addSym) {
  sc.sortRelocations();
  ArrayRef<coff_relocation> rels = sc.getRelocs();
  llvm::DWARFDataExtractorSimple data(sc.getContents(), /*IsLittleEndian=*/true,
                                      /*AddressSize=*/0);
  uint64_t off = 0;
  while (!rels.empty()) {
    uint64_t length = data.getInitialLength(&off).first;
    // Stop at a zero terminator or an incomplete record. The CIE ID or
    // pointer is always four bytes in .eh_frame, even for DWARF64.
    if (length < 4 || !data.isValidOffsetForDataOfSize(off, length))
      return;
    uint64_t end = off + length;
    bool isFDE = data.getU32(&off) != 0;
    while (!rels.empty() && rels.front().VirtualAddress < end) {
      const coff_relocation &rel = rels.front();
      rels = rels.drop_front();
      if (rel.VirtualAddress < off || (isFDE && rel.VirtualAddress == off))
        continue;
      if (Symbol *sym = sc.file->getSymbol(rel.SymbolTableIndex))
        addSym(sym);
    }
    off = end;
  }
}

// Set live bit on for each reachable chunk. Unmarked (unreachable)
// COMDAT chunks will be ignored by Writer, so they will be excluded
// from the final output.
void markLive(COFFLinkerContext &ctx) {
  llvm::TimeTraceScope timeScope("Mark live");
  ScopedTimer t(ctx.gcTimer);

  // We build up a worklist of sections which have been marked as live. We only
  // push into the worklist when we discover an unmarked section, and we mark
  // as we push, so sections never appear twice in the list.
  SmallVector<SectionChunk *, 256> worklist;

  // Start with non-COMDAT chunks. DWARF debug information is live but
  // should not keep other sections alive.
  for (Chunk *c : ctx.driver.getChunks())
    if (auto *sc = dyn_cast<SectionChunk>(c))
      if (sc->live && !sc->getSectionName().starts_with(".debug_"))
        worklist.push_back(sc);

  auto enqueue = [&](SectionChunk *c) {
    if (c->live)
      return;
    c->live = true;
    worklist.push_back(c);
  };

  std::function<void(Symbol *)> addSym;

  auto addImportFile = [&](ImportFile *file) {
    file->live = true;
    if (file->impchkThunk && file->impchkThunk->exitThunk)
      addSym(file->impchkThunk->exitThunk);
  };

  addSym = [&](Symbol *s) {
    Defined *b = s->getDefined();
    if (!b)
      return;
    if (auto *sym = dyn_cast<DefinedRegular>(b)) {
      enqueue(sym->getChunk());
    } else if (auto *sym = dyn_cast<DefinedImportData>(b)) {
      addImportFile(sym->file);
    } else if (auto *sym = dyn_cast<DefinedImportThunk>(b)) {
      addImportFile(sym->wrappedSym->file);
      sym->getChunk()->live = true;
    }
  };

  // Add GC root chunks.
  for (Symbol *b : ctx.config.gcroot)
    addSym(b);

  while (!worklist.empty()) {
    SectionChunk *sc = worklist.pop_back_val();
    assert(sc->live && "We mark as live when pushing onto the worklist!");

    if (sc->getSectionName() == ".eh_frame") {
      markEhFrame(*sc, addSym);
    } else {
      for (Symbol *b : sc->symbols())
        if (b)
          addSym(b);
    }

    // Mark associative sections if any.
    for (SectionChunk &c : sc->children())
      enqueue(&c);

    // Mark EC entry thunks.
    if (Defined *entryThunk = sc->getEntryThunk())
      addSym(entryThunk);
  }
}
}
