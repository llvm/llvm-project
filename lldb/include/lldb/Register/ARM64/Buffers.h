//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_ARM64_BUFFERS_H
#define LLDB_REGISTER_ARM64_BUFFERS_H

#include "lldb/Register/UnixBuffers.h"

namespace lldb_private::registers::arm64 {
namespace buffer {
using unix_buffers::FPR;
using unix_buffers::GPR;
constexpr RegisterBufferID SVE{2};
constexpr RegisterBufferID PAC{3};
constexpr RegisterBufferID MTE{4};
constexpr RegisterBufferID TLS{5};
constexpr RegisterBufferID SMEControl{6};
constexpr RegisterBufferID ZA{7};
constexpr RegisterBufferID ZT{8};
constexpr RegisterBufferID FPMR{9};
constexpr RegisterBufferID GCS{10};
constexpr RegisterBufferID POE{11};
} // namespace buffer

// Linux and OpenBSD expose the same pointer authentication masks.
namespace pauth {
constexpr RegisterID DataMask{0x10000};
constexpr RegisterID CodeMask{0x10001};
} // namespace pauth
} // namespace lldb_private::registers::arm64

#endif
