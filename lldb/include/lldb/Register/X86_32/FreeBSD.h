//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_X86_32_FREEBSD_H
#define LLDB_REGISTER_X86_32_FREEBSD_H

#include "lldb/Register/X86/XState.h"
namespace lldb_private::registers::x86_32::freebsd {
namespace buffer = registers::x86::buffer;
constexpr uint32_t GPRSize = 76;

struct Config {
  registers::x86::TagWordView tag_word = registers::x86::TagWordView::Full;
  registers::x86::GPRMode mode = registers::x86::GPRMode::Native;
  registers::x86::Presentation presentation =
      registers::x86::Presentation::Core;
};
llvm::Expected<RegisterLayout> CreateLayout(const Config &config = {});
} // namespace lldb_private::registers::x86_32::freebsd

#endif
