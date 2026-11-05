//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// EH-frame register numbers for x86_64.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_X86_64_EHFRAME_H
#define LLDB_REGISTER_X86_64_EHFRAME_H

#include "lldb/Register/X86_64/DWARF.h"

namespace lldb_private::registers::x86_64 {

// EH-frame register numbers (eRegisterKindEHFrame)
// x86_64 uses the same DWARF and EH-frame register numbers.
namespace ehframe = dwarf;

} // namespace lldb_private::registers::x86_64

#endif // LLDB_REGISTER_X86_64_EHFRAME_H
