//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_PPC64_OPENBSD_H
#define LLDB_REGISTER_PPC64_OPENBSD_H
#include "lldb/Register/PPC/Buffers.h"

namespace lldb_private::registers::ppc64::openbsd {
namespace buffer = registers::ppc::buffer;
llvm::Expected<RegisterLayout> CreateLayout(bool is_64);
}
#endif
