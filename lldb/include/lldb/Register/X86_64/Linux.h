//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_X86_64_LINUX_H
#define LLDB_REGISTER_X86_64_LINUX_H

#include "lldb/Register/X86/XState.h"
namespace lldb_private::registers::x86_64::linux_ {
namespace buffer = registers::x86::buffer;
constexpr uint32_t GPRSize = 216;

struct Config {
  registers::x86::TagWordView tag_word = registers::x86::TagWordView::Full;
  std::optional<registers::x86::NativeFeatures> native = std::nullopt;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config = {});

/// Native fields also used by the 32-bit compatibility format.
std::optional<RegisterByteMapping> GetGPRField(RegisterID id);

/// Offset of the original syscall number in the saved GPR buffer.
uint32_t GetOriginalSyscallNumberOffset();
} // namespace lldb_private::registers::x86_64::linux_

#endif
