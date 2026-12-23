//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_X86_32_LINUX_H
#define LLDB_REGISTER_X86_32_LINUX_H

#include "lldb/Register/X86/XState.h"
namespace lldb_private::registers::x86_32::linux_ {
namespace buffer = registers::x86::buffer;
constexpr uint32_t GPRSize = 68;

namespace id {
constexpr RegisterID GS_BASE{0x10010};
} // namespace id
struct Config {
  registers::x86::TagWordView tag_word = registers::x86::TagWordView::Full;
  registers::x86::GPRMode mode = registers::x86::GPRMode::Native;
  std::optional<registers::x86::NativeFeatures> native = std::nullopt;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config = {});

/// Offset of the original syscall number in the saved GPR buffer.
uint32_t GetOriginalSyscallNumberOffset();
} // namespace lldb_private::registers::x86_32::linux_

#endif
