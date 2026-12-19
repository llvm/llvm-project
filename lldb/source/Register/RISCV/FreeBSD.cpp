//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/FreeBSD.h"
#include "Mapping.h"

using namespace lldb_private;
using namespace lldb_private::registers::riscv;

llvm::Expected<RegisterLayout>
registers::riscv::freebsd::CreateLayout(RegisterSchema::SP schema) {
  if (!IsRV64(schema))
    return llvm::createStringError("FreeBSD register layout requires RV64");
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  MapBSDGPR(builder, GPRSize);
  if (schema->Find(id::FCSR)) {
    // D values and the architectural fcsr occupy the low 64 and 32 bits.
    builder.AddBuffer(buffer::FPR, FPRSize);
    for (unsigned i = 0; i < 32; ++i)
      builder.Map(id::F(i), buffer::FPR, i * FPSlotSize);
    builder.Map(id::FCSR, buffer::FPR, FCSROffset);
  }
  return std::move(builder).Build();
}
