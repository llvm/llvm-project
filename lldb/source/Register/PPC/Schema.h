//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_PPC_SCHEMA_H
#define LLDB_SOURCE_REGISTER_PPC_SCHEMA_H

#include "lldb/Register/RegisterSchema.h"
#include "lldb/Utility/Flags.h"

namespace lldb_private::registers::ppc {

llvm::Expected<RegisterSchema::SP>
BuildSchema(llvm::ArrayRef<RegisterDescriptor> definitions,
            llvm::ArrayRef<RegisterID> gpr, llvm::ArrayRef<RegisterID> fpr,
            llvm::ArrayRef<RegisterID> vmx,
            llvm::ArrayRef<RegisterID> vsx = {});

} // namespace lldb_private::registers::ppc

#endif
