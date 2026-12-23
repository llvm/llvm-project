//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC32_FREEBSD_H
#define LLDB_REGISTER_PPC32_FREEBSD_H

#include "lldb/Register/PPC/Buffers.h"

namespace lldb_private::registers::ppc32::freebsd {
namespace buffer = registers::ppc::buffer;

enum class Presentation { Core, Native };
struct Config {
  lldb::ByteOrder order;
  // A 64-bit tracer supplies 8-byte slots even for a 32-bit inferior.
  uint32_t slot_size = 4;
  Presentation presentation = Presentation::Core;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config);
} // namespace lldb_private::registers::ppc32::freebsd

#endif
