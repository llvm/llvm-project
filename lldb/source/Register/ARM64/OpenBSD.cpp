//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM64/OpenBSD.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
using namespace lldb_private;

llvm::Expected<RegisterLayout>
registers::arm64::openbsd::CreateLayout(const Config &config) {
  namespace CPU = registers::arm64;
  auto cpu = CPU::CreateSchema(
      CPU::Config{config.tls ? CPU::eRegsetMaskTLS : CPU::eRegsetMaskDefault, 0,
                  0, config.types});
  if (!cpu)
    return cpu.takeError();
  auto regs = (*cpu)->GetRegisters().vec();
  auto groups = (*cpu)->GetGroups().vec();
  if (config.pac) {
    groups.push_back({"Pointer Authentication Registers",
                      "pauth",
                      {pauth::DataMask, pauth::CodeMask}});
    for (RegisterID mask : {pauth::DataMask, pauth::CodeMask}) {
      auto reg = DefineRegister(
          mask, mask == pauth::DataMask ? "data_mask" : "code_mask", nullptr, 8,
          LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM);
      reg.numbers[lldb::eRegisterKindLLDB] = regs.size();
      regs.push_back(std::move(reg));
    }
  }
  auto schema_or_error = RegisterSchema::Create(
      std::move(regs), std::move(groups), (*cpu)->GetOwnedTypes().vec());
  if (!schema_or_error)
    return schema_or_error.takeError();
  auto &schema = *schema_or_error;
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  for (unsigned i = 0; i < 31; ++i)
    builder.Map(id::X(i), buffer::GPR, i * 8);
  builder.Map(id::SP, buffer::GPR, 31 * 8);
  builder.Map(id::PC, buffer::GPR, 32 * 8);

  builder.Map(id::CPSR, buffer::GPR, 33 * 8);
  if (config.tls)
    builder.Map(id::TPIDR, buffer::GPR, 34 * 8);
  for (unsigned i = 0; i < 32; ++i)
    builder.Map(id::V(i), buffer::FPR, i * 16);
  if (config.pac) {
    builder.AddBuffer(buffer::PAC, 16);
    builder.Map(pauth::DataMask, buffer::PAC, 0);
    builder.Map(pauth::CodeMask, buffer::PAC, 8);
  }

  builder.Map(id::FPSR, buffer::FPR, 512);
  builder.Map(id::FPCR, buffer::FPR, 516);
  return std::move(builder).Build();
}
