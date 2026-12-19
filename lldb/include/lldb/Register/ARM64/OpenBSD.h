//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM64_OPENBSD_H
#define LLDB_REGISTER_ARM64_OPENBSD_H
#include "lldb/Register/ARM64/Schema.h"
#include "lldb/Register/ARM64/Buffers.h"
namespace lldb_private::registers::arm64::openbsd {
namespace buffer = registers::arm64::buffer;
constexpr uint32_t GPRSize = 35 * 8;
constexpr uint32_t FPRSize = 528;
struct Config {
  bool tls = false;
  bool pac = false;
  const registers::arm64::TypeFeatures *types = nullptr;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config);
} // namespace lldb_private::registers::arm64::openbsd

#endif
