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
  if (config.presentation == Presentation::Native) {
    // Native ptrace exposes only the GPR and FPR groups. Retain the full
    // descriptor catalog for explicit lookups, as the core layout does.
    auto groups = (*schema)->GetGroups().vec();
    llvm::erase_if(groups,
                   [](const auto &group) { return group.short_name == "vmx"; });
    auto visible = (*schema)->GetUserRegisters().vec();
    llvm::erase_if(visible, [&](RegisterID id) {
      return (*schema)->IsInGroup(id, "vmx");
    });
    auto native = RegisterSchema::Build((*schema)->GetRegisters().vec(),
                                        std::move(groups));
    if (!native)
      return native.takeError();
    auto view = native->WithUserRegisters(visible);
    if (!view)
      return view.takeError();
    *schema = std::make_shared<const RegisterSchema>(std::move(*view));
  }
  return registers::ppc::freebsd::MapPowerPC<4>(*schema, config.order,
                                                slot_size, true, false);
}
