//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARC_DWARF_H
#define LLDB_REGISTER_ARC_DWARF_H

#include <cstdint>

namespace lldb_private::registers::arc {

namespace dwarf {
enum : uint32_t {
  r0 = 0,
  gp = 26,
  fp,
  sp,
  ilink,
  r30,
  blink,
  r32,
  accl = 58,
  acch,
  lp_count,
  pcl = 63,
  pc = 70,
  status32 = 74
};
} // namespace dwarf

} // namespace lldb_private::registers::arc

#endif // LLDB_REGISTER_ARC_DWARF_H
