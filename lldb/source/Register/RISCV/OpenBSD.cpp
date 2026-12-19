//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/OpenBSD.h"
#include "Mapping.h"

using namespace lldb_private;
using namespace lldb_private::registers::riscv;

llvm::Expected<RegisterLayout>
registers::riscv::openbsd::CreateLayout(RegisterSchema::SP schema) {
  if (!IsRV64(schema))
    return llvm::createStringError("OpenBSD register layout requires RV64");
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  MapBSDGPR(builder, GPRSize);
  if (schema->Find(id::FCSR))
    MapDState(builder, FPRSize);
  return std::move(builder).Build();
}
