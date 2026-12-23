//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM32_LINUX_H
#define LLDB_REGISTER_ARM32_LINUX_H

#include "lldb/Register/ARM32/Buffers.h"

namespace lldb_private::registers::arm32::linux_ {
namespace buffer = registers::arm32::buffer;
constexpr uint32_t GPRSize = 18 * 4;
// The saved VFP array and FPSCR include four bytes of tail padding.
constexpr uint32_t FPRSize = 32 * 8 + 8;
constexpr uint32_t TLSSize = 4;
struct Config {
  lldb::ByteOrder order;
  bool tls = false;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config);
} // namespace lldb_private::registers::arm32::linux_

#endif
