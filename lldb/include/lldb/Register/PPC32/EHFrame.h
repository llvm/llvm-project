//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// EH-frame register numbers for ppc32.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC32_EHFRAME_H
#define LLDB_REGISTER_PPC32_EHFRAME_H

#include "lldb/Register/PPC32/DWARF.h"

namespace lldb_private::registers::ppc32 {

// EH-frame register numbers (eRegisterKindEHFrame)
// ppc32 uses the same DWARF and EH-frame register numbers.
namespace ehframe = dwarf;

} // namespace lldb_private::registers::ppc32

#endif // LLDB_REGISTER_PPC32_EHFRAME_H
