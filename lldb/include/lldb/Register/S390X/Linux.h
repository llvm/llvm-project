//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_S390X_LINUX_H
#define LLDB_REGISTER_S390X_LINUX_H

#include "lldb/Register/S390X/ID.h"
#include "lldb/Register/UnixBuffers.h"

namespace lldb_private::registers::s390x::linux_ {
namespace buffer {
using unix_buffers::FPR;
using unix_buffers::GPR;
constexpr RegisterBufferID LastBreak{2};
constexpr RegisterBufferID SystemCall{3};
} // namespace buffer

constexpr uint32_t GPRSize = 216;
constexpr uint32_t FPRSize = 136;
constexpr uint32_t LastBreakSize = 8;
constexpr uint32_t SystemCallSize = 4;

namespace id {
constexpr RegisterID ORIG_R2{registers::s390x::id::k_last_fpr + 1};
constexpr RegisterID LAST_BREAK{registers::s390x::id::k_last_fpr + 2};
constexpr RegisterID SYSTEM_CALL{registers::s390x::id::k_last_fpr + 3};
} // namespace id

llvm::Expected<RegisterLayout> CreateLayout();
} // namespace lldb_private::registers::s390x::linux_

#endif
