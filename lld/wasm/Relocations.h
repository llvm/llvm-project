//===- Relocations.h -------------------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLD_WASM_RELOCATIONS_H
#define LLD_WASM_RELOCATIONS_H

namespace lld::wasm {

class InputChunk;
class ObjFile;
class Symbol;

void scanRelocations(InputChunk *chunk);

// Normally undefined symbols are reported only for relocation entries, but we
// also need to report those that are part of .init_array / WASM_INIT_FUNCS.
void reportUndefined(ObjFile *file, Symbol *sym);
} // namespace lld::wasm

#endif
