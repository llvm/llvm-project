//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_UNIXBUFFERS_H
#define LLDB_REGISTER_UNIXBUFFERS_H

#include "lldb/Register/RegisterLayout.h"

namespace lldb_private::registers::unix_buffers {
/// Shared by formats whose adapters transfer separate general and
/// floating-point register sets. The IDs are local to each layout.
constexpr RegisterBufferID GPR{0};
constexpr RegisterBufferID FPR{1};
} // namespace lldb_private::registers::unix_buffers
#endif
