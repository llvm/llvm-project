//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/Linux.h"
#include "Mapping.h"

using namespace lldb_private;
using namespace lldb_private::registers::riscv;

llvm::Expected<RegisterLayout>
registers::riscv::linux_::CreateLayout(RegisterSchema::SP schema) {
  if (!IsRV64(schema))
    return llvm::createStringError("Linux register layout requires RV64");
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.Map(id::PC, buffer::GPR, 0);
  for (unsigned i = 1; i < 32; ++i)
    builder.Map(id::X(i), buffer::GPR, i * 8);
  if (schema->Find(id::FCSR))
    MapDState(builder, FPRSize);
  return std::move(builder).Build();
}
