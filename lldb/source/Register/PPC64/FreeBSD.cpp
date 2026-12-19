//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/PPC64/FreeBSD.h"
#include "../PPC/FreeBSD.h"
#include "lldb/Register/PPC64/Schema.h"

using namespace lldb_private;
llvm::Expected<RegisterLayout>
registers::ppc64::freebsd::CreateLayout(const CoreConfig &config) {
  const auto order = config.order;
  const bool has_vsx = config.vsx;
  auto schema = registers::ppc64::CreateSchema({order});
  if (!schema)
    return schema.takeError();
  // The big-endian core reader historically displays v0 with vr0 as an alias.
  if (order == lldb::eByteOrderBig) {
    auto regs = (*schema)->GetRegisters().vec();
    for (auto &reg : regs)
      if (reg.id >= id::VR(0) && reg.id <= id::VR(31)) {
        reg.alt_name = reg.name;
        reg.name.erase(1, 1);
      }
    schema =
        RegisterSchema::Create(std::move(regs), (*schema)->GetGroups().vec());
    if (!schema)
      return schema.takeError();
  }
  return registers::ppc::freebsd::MapPowerPC<8>(*schema, order, 8, true,
                                                has_vsx);
}

llvm::Expected<RegisterLayout>
registers::ppc64::freebsd::CreateLayout(const Config &config) {
  const auto order = config.order;
  const auto vectors = config.vectors;
  const auto presentation = config.presentation;
  using namespace registers::ppc64;
  auto schema = CreateSchema({order, Numbering::ELF, vectors, presentation});
  if (!schema)
    return schema.takeError();
  return registers::ppc::freebsd::MapPowerPC<8>(
      *schema, order, 8, (*schema)->FindGroup("vmx") != nullptr,
      (*schema)->FindGroup("vsx") != nullptr);
}
