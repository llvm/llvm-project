//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_RISCV_OPENBSD_H
#define LLDB_REGISTER_RISCV_OPENBSD_H

#include "lldb/Register/RISCV/Buffers.h"

namespace lldb_private::registers::riscv::openbsd {
constexpr uint32_t GPRSize = 33 * 8;
constexpr uint32_t FPRSize = 32 * 8 + 8;
llvm::Expected<RegisterLayout> CreateLayout(RegisterSchema::SP schema);
} // namespace lldb_private::registers::riscv::openbsd

#endif
