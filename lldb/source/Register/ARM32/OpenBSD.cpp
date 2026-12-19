//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Mapping.h"
#include "lldb/Register/ARM32/OpenBSD.h"
#include "lldb/Register/ARM32/ID.h"
#include "lldb/Register/ARM32/Schema.h"

using namespace lldb_private;

llvm::Expected<RegisterLayout> registers::arm32::openbsd::CreateLayout() {
  auto schema_or_error = registers::arm32::CreateSchema();
  if (!schema_or_error)
    return schema_or_error.takeError();
  auto &schema = *schema_or_error;
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  MapGeneralRegisters(builder);
  for (unsigned i = 0; i < 16; ++i)
    builder.Map(id::Q(i), buffer::FPR, i * 16);
  builder.Map(id::FPSCR, buffer::FPR, 32 * 8);
  return std::move(builder).Build();
}
