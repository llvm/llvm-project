//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC32/FreeBSD.h"
#include "../PPC/FreeBSD.h"
#include "lldb/Register/PPC32/Schema.h"

using namespace lldb_private;
llvm::Expected<RegisterLayout>
registers::ppc32::freebsd::CreateLayout(const Config &config) {
  const auto slot_size = config.slot_size;
  if (slot_size != 4 && slot_size != 8)
    return llvm::createStringError("unsupported PowerPC GPR slot width");
  auto schema = registers::ppc32::CreateSchema();
  if (!schema)
    return schema.takeError();
  return registers::ppc::freebsd::MapPowerPC<4>(*schema, config.order,
                                                slot_size, true, false);
}
