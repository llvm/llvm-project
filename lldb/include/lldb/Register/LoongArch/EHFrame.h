//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// EH-frame register numbers for loongarch.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_LOONGARCH_EHFRAME_H
#define LLDB_REGISTER_LOONGARCH_EHFRAME_H

#include "lldb/Register/LoongArch/DWARF.h"

namespace lldb_private::registers::loongarch {

// EH-frame register numbers (eRegisterKindEHFrame)
// loongarch uses the same DWARF and EH-frame register numbers.
namespace ehframe = dwarf;

} // namespace lldb_private::registers::loongarch

#endif // LLDB_REGISTER_LOONGARCH_EHFRAME_H
