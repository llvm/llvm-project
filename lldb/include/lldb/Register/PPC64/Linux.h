//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC64_LINUX_H
#define LLDB_REGISTER_PPC64_LINUX_H

#include "lldb/Register/PPC/Buffers.h"

namespace lldb_private::registers::ppc64::linux_ {
namespace buffer = registers::ppc::buffer;

constexpr uint32_t GPRSize = 44 * 8;
constexpr uint32_t FPRSize = 33 * 8;
constexpr uint32_t VMXSize = 33 * 16 + 4;
constexpr uint32_t VSXSize = 32 * 8;

llvm::Expected<RegisterLayout> CreateLayout();
} // namespace lldb_private::registers::ppc64::linux_

#endif
