//===-- PdbFPOProgramToDWARFExpression.h ------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_PDBFPOPROGRAMTODWARFEXPRESSION_H
#define LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_PDBFPOPROGRAMTODWARFEXPRESSION_H

#include "lldb/lldb-enumerations.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/TargetParser/Triple.h"

namespace lldb_private {
class Stream;

namespace npdb {

// Translates program into a DWARF expression for register_name, writing it
// to stream. On success, register_kind reports which RegisterKind the
// expression's embedded register numbers were resolved under (DWARF-kind
// when possible, LLDB-kind as a fallback for architectures
// GetDWARFRegisterNumber() has no table for) -- the caller must tag the
// resulting DWARFExpression with it, since mixing kinds within one
// expression evaluates incorrectly.
bool TranslateFPOProgramToDWARFExpression(llvm::StringRef program,
                                          llvm::StringRef register_name,
                                          llvm::Triple::ArchType arch_type,
                                          lldb_private::Stream &stream,
                                          lldb::RegisterKind &register_kind);

} // namespace npdb
} // namespace lldb_private

#endif
