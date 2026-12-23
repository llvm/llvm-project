//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/FreeBSD.h"
#include "Mapping.h"
#include "lldb/Register/ARM32/Schema.h"

using namespace lldb_private;

llvm::Expected<RegisterLayout>
registers::arm32::freebsd::CreateLayout(const Config &config) {
  auto schema = CreateSchema(config.tls);
  if (!schema)
    return schema.takeError();
  RegisterLayoutBuilder builder(*schema, config.order);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  MapGeneralRegisters(builder);
  MapVFPRegisters(builder, config.order);
  if (config.tls) {
    builder.AddBuffer(buffer::TLS, TLSSize);
    builder.Map(id::TPIDRURO, buffer::TLS, 0);
  }
  return std::move(builder).Build();
}
