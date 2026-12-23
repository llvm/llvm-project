//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_RISCV_LINUX_H
#define LLDB_REGISTER_RISCV_LINUX_H

#include "lldb/Register/RISCV/Buffers.h"

namespace lldb_private::registers::riscv::linux_ {
constexpr uint32_t GPRSize = 32 * 8;
constexpr uint32_t FPRSize = 32 * 8 + 8; // FCSR followed by ABI padding.
llvm::Expected<RegisterLayout> CreateLayout(RegisterSchema::SP schema);
} // namespace lldb_private::registers::riscv::linux_

#endif
