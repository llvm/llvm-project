//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// EH-frame register numbers for mips.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_MIPS_EHFRAME_H
#define LLDB_REGISTER_MIPS_EHFRAME_H

#include "lldb/Register/MIPS/DWARF.h"

namespace lldb_private::registers::mips {

// EH-frame register numbers (eRegisterKindEHFrame)
// mips uses the same DWARF and EH-frame register numbers.
namespace ehframe = dwarf;

} // namespace lldb_private::registers::mips

#endif // LLDB_REGISTER_MIPS_EHFRAME_H
