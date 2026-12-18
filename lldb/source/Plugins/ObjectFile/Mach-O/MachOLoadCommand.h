//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_OBJECTFILE_MACH_O_MACHOLOADCOMMAND_H
#define LLDB_SOURCE_PLUGINS_OBJECTFILE_MACH_O_MACHOLOADCOMMAND_H

#include "lldb/Host/SafeMachO.h"
#include "lldb/Utility/DataExtractor.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace lldb_private {

/// Read a load command's cmd and cmdsize, failing if cmdsize cannot cover them.
template <typename T>
bool ReadMachOCommand(const DataExtractor &data, lldb::offset_t &offset,
                      T &cmd) {
  static_assert(offsetof(T, cmd) == 0, "T::cmd must be the first field");
  static_assert(offsetof(T, cmdsize) == sizeof(uint32_t),
                "T::cmdsize must immediately follow T::cmd");
  static_assert(std::is_same<decltype(T::cmd), uint32_t>::value,
                "T::cmd must be uint32_t");
  static_assert(std::is_same<decltype(T::cmdsize), uint32_t>::value,
                "T::cmdsize must be uint32_t");
  if (data.GetU32(&offset, &cmd, 2) == nullptr)
    return false;
  if (cmd.cmdsize < sizeof(llvm::MachO::load_command))
    return false;
  return true;
}

} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_OBJECTFILE_MACH_O_MACHOLOADCOMMAND_H
