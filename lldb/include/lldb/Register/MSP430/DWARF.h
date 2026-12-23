//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_MSP430_DWARF_H
#define LLDB_REGISTER_MSP430_DWARF_H

#include <cstdint>

namespace lldb_private::registers::msp430 {

namespace dwarf {
enum : uint32_t { pc = 0, sp = 1, fp = 4, r15 = 15 };
} // namespace dwarf

} // namespace lldb_private::registers::msp430

#endif // LLDB_REGISTER_MSP430_DWARF_H
