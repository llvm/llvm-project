//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC64_FREEBSD_H
#define LLDB_REGISTER_PPC64_FREEBSD_H

#include "lldb/Register/PPC64/Schema.h"
#include "lldb/Register/PPC/Buffers.h"

namespace lldb_private::registers::ppc64::freebsd {
namespace buffer = registers::ppc::buffer;

constexpr uint32_t GPRSize = 37 * 8;
constexpr uint32_t FPRSize = 33 * 8;
constexpr uint32_t VMXSize = 528;
constexpr uint32_t VSXSize = 32 * 8;

struct CoreConfig {
  lldb::ByteOrder order;
  bool vsx = false;
};
llvm::Expected<RegisterLayout> CreateLayout(const CoreConfig &config);
struct Config {
  lldb::ByteOrder order;
  VectorState vectors;
  Presentation presentation = Presentation::PPC64;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config);
} // namespace lldb_private::registers::ppc64::freebsd

#endif
