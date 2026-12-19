//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_LOONGARCH_LINUX_H
#define LLDB_REGISTER_LOONGARCH_LINUX_H

#include "lldb/Register/UnixBuffers.h"

#include <cassert>
#include <cstdint>

namespace lldb_private::registers::loongarch::linux_ {
namespace buffer {
using unix_buffers::FPR;
using unix_buffers::GPR;
constexpr RegisterBufferID LSX{2};
constexpr RegisterBufferID LASX{3};
} // namespace buffer

constexpr uint32_t GPRSize = 360;
constexpr uint32_t FPRSize = 272;
constexpr uint32_t LSXSize = 512;
constexpr uint32_t LASXSize = 1024;

namespace id {
constexpr RegisterID ORIG_A0{32};
constexpr RegisterID Reserved(unsigned index) {
  assert(index < 10);
  return RegisterID{35 + index};
}
} // namespace id

llvm::Expected<RegisterLayout> CreateLayout(const ArchSpec &arch);
} // namespace lldb_private::registers::loongarch::linux_

#endif
