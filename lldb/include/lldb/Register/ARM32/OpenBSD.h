//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM32_OPENBSD_H
#define LLDB_REGISTER_ARM32_OPENBSD_H
#include "lldb/Register/ARM32/Buffers.h"

namespace lldb_private::registers::arm32::openbsd {
namespace buffer = registers::arm32::buffer;
constexpr uint32_t GPRSize = 17 * 4;
constexpr uint32_t FPRSize = 32 * 8 + 4;
llvm::Expected<RegisterLayout> CreateLayout();
} // namespace lldb_private::registers::arm32::openbsd

#endif
