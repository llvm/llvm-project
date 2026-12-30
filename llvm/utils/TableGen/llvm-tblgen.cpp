//===- llvm-tblgen.cpp ----------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the main function for LLVM's TableGen.
//
//===----------------------------------------------------------------------===//

#include "Basic/SearchableTableEmitter.h"
#include "Basic/TableGen.h"
#include "Common/CodeGenTarget.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <optional>

using namespace llvm;

static void emitTables(const RecordKeeper &Records, raw_ostream &OS) {
  std::optional<CodeGenTarget> Target;
  emitSearchableTables(Records, OS, [&](const Record *Inst) {
    if (!Target)
      Target.emplace(Records);
    return Target->getInstrIntValue(Inst);
  });
}

static TableGen::Emitter::Opt X("gen-searchable-tables", emitTables,
                                "Generate generic binary-searchable table");

/// Command line parameters are shared between llvm-tblgen and llvm-min-tblgen.
/// The indirection to tblgen_main exists to ensure that the static variables
/// for the llvm::cl:: mechanism are linked into both executables.
int main(int argc, char **argv) { return tblgen_main(argc, argv); }
