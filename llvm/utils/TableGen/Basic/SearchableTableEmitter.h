//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_UTILS_TABLEGEN_BASIC_SEARCHABLETABLEEMITTER_H
#define LLVM_UTILS_TABLEGEN_BASIC_SEARCHABLETABLEEMITTER_H

#include "llvm/ADT/STLFunctionalExtras.h"

namespace llvm {

class raw_ostream;
class Record;
class RecordKeeper;

/// Implements -gen-searchable-tables. GetInstrValue returns the enum value of
/// an Instruction record. It needs CodeGenTarget, which only llvm-tblgen has.
/// If it is null, tables that are searched by instruction are rejected.
void emitSearchableTables(const RecordKeeper &Records, raw_ostream &OS,
                          function_ref<unsigned(const Record *)> GetInstrValue);

} // namespace llvm

#endif // LLVM_UTILS_TABLEGEN_BASIC_SEARCHABLETABLEEMITTER_H
