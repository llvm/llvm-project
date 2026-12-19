//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM64_FREEBSD_H
#define LLDB_REGISTER_ARM64_FREEBSD_H

#include "lldb/Register/ARM64/Schema.h"
#include "lldb/Register/ARM64/Buffers.h"

namespace lldb_private::registers::arm64::freebsd {
registers::arm64::TypeFeatures DecodeRegisterFeatures(uint64_t hwcap,
                                                      uint64_t hwcap2);

namespace buffer = registers::arm64::buffer;
constexpr uint32_t GPRSize = 34 * 8;
constexpr uint32_t FPRSize = 528;
struct Config {
  lldb::ByteOrder order;
  uint64_t hwcap = 0;
  uint64_t hwcap2 = 0;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config);
} // namespace lldb_private::registers::arm64::freebsd

#endif
