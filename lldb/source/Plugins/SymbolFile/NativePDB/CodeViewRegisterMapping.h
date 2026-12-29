//===-- CodeViewRegisterMapping.h -------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_CODEVIEWREGISTERMAPPING_H
#define LLDB_SOURCE_PLUGINS_SYMBOLFILE_NATIVEPDB_CODEVIEWREGISTERMAPPING_H

#include "lldb/lldb-enumerations.h"
#include "llvm/DebugInfo/CodeView/CodeView.h"
#include "llvm/TargetParser/Triple.h"

namespace lldb_private {
namespace npdb {

uint32_t GetLLDBRegisterNumber(llvm::Triple::ArchType arch_type,
                               llvm::codeview::RegisterId register_id);

/// Maps CodeView's synthetic, architecture-independent registers (currently
/// just RegisterId::VFRAME) to their eRegisterKindGeneric number. Returns
/// LLDB_INVALID_REGNUM for every other register.
uint32_t GetGenericRegisterNumber(llvm::codeview::RegisterId register_id);

/// Maps a CodeView register id to the architecture-standard DWARF register
/// number (eRegisterKindDWARF), when one is defined for that register.
/// Unlike GetLLDBRegisterNumber(), a DWARF register number is independent of
/// any particular RegisterContext's own internal numbering, so it can be
/// correctly translated at evaluation time regardless of how the live
/// process's register list happens to be ordered (e.g. a raw gdb-remote
/// connection to a stub with no target description, which assigns its own
/// eRegisterKindLLDB numbering that need not match lldb-server's). Returns
/// LLDB_INVALID_REGNUM if no DWARF register number is known for this
/// register/architecture; callers should fall back to
/// GetLLDBRegisterNumber() in that case.
uint32_t GetDWARFRegisterNumber(llvm::Triple::ArchType arch_type,
                                llvm::codeview::RegisterId register_id);

/// Maps an x86/x86_64 8/16-bit register that occupies the low bits of a GPR
/// (e.g. DL, DX, R8B) to the 32-bit register containing it, which has a DWARF
/// register number. Returns every other register unchanged, including
/// AH/BH/CH/DH, which don't start at bit 0. Only use this where the size of the
/// access is explicit, i.e. for a register followed by DW_OP_piece.
llvm::codeview::RegisterId
GetContainingRegister(llvm::Triple::ArchType arch_type,
                      llvm::codeview::RegisterId register_id);

/// Resolves register_id's raw number under register_kind, dispatching to
/// GetDWARFRegisterNumber(), GetLLDBRegisterNumber() or
/// GetGenericRegisterNumber() as register_kind says, and returning
/// LLDB_INVALID_REGNUM for any other kind. Callers that reference
/// more than one register in a single DWARFExpression must decide
/// register_kind once for the whole expression rather than call this
/// per-register with whatever kind happens to resolve each one: a
/// DWARFExpression carries a single RegisterKind for its entire byte
/// stream, so mixing kinds between registers in the same expression means
/// some of its raw numbers get misinterpreted at evaluation time.
uint32_t GetRegisterNumber(llvm::Triple::ArchType arch_type,
                           llvm::codeview::RegisterId register_id,
                           lldb::RegisterKind register_kind);

uint32_t GetRegisterSize(llvm::codeview::RegisterId register_id);

} // namespace npdb
} // namespace lldb_private

#endif
