//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// EH-frame register numbers for s390x.
///
//===----------------------------------------------------------------------===//

#ifndef LLDB_REGISTER_S390X_EHFRAME_H
#define LLDB_REGISTER_S390X_EHFRAME_H

#include "lldb/Register/S390X/DWARF.h"

namespace lldb_private::registers::s390x {

// EH-frame register numbers (eRegisterKindEHFrame)
// s390x uses the same DWARF and EH-frame register numbers.
namespace ehframe = dwarf;

} // namespace lldb_private::registers::s390x

#endif // LLDB_REGISTER_S390X_EHFRAME_H
