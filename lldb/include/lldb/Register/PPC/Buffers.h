//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC_BUFFERS_H
#define LLDB_REGISTER_PPC_BUFFERS_H

#include "lldb/Register/UnixBuffers.h"

namespace lldb_private::registers::ppc {
namespace buffer {
using unix_buffers::FPR;
using unix_buffers::GPR;
constexpr RegisterBufferID VMX{2};
constexpr RegisterBufferID VSX{3};
} // namespace buffer
} // namespace lldb_private::registers::ppc

#endif
