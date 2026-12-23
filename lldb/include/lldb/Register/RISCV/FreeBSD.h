//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_RISCV_FREEBSD_H
#define LLDB_REGISTER_RISCV_FREEBSD_H

#include "lldb/Register/RISCV/Buffers.h"

namespace lldb_private::registers::riscv::freebsd {
constexpr uint32_t GPRSize = 33 * 8;
// Both PT_GETFPREGS and NT_FPREGSET store 32 quadword slots and fp_fcsr.
constexpr uint32_t FPSlotSize = 16;
constexpr uint32_t FCSROffset = 32 * FPSlotSize;
constexpr uint32_t FPRSize = FCSROffset + 8;

llvm::Expected<RegisterLayout> CreateLayout(RegisterSchema::SP schema);
} // namespace lldb_private::registers::riscv::freebsd

#endif
