//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/S390X/Linux.h"
#include "lldb/Register/S390X/ID.h"
#include "lldb/Register/S390X/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

namespace lldb_private::registers::s390x::linux_ {
namespace cpu = registers::s390x::id;

static llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto schema = CreateSchema();
  if (!schema)
    return schema.takeError();
  auto definitions = (*schema)->GetRegisters();
  auto groups = (*schema)->GetGroups();
  std::vector<RegisterDescriptor> regs(definitions.begin(), definitions.end());
  std::vector<RegisterGroup> sets(groups.begin(), groups.end());

  RegisterGroup linux_group{"Linux Operating System Data", "linux", {}};
  auto add = [&](RegisterID reg, llvm::StringRef name, uint32_t size) {
    regs.push_back(DefineRegister(reg, name, nullptr, size, LLDB_INVALID_REGNUM,
                                  LLDB_INVALID_REGNUM));
    linux_group.registers.push_back(reg);
  };
  add(id::ORIG_R2, "orig_r2", 8);
  add(id::LAST_BREAK, "last_break", LastBreakSize);
  add(id::SYSTEM_CALL, "system_call", SystemCallSize);
  sets.push_back(std::move(linux_group));

  return RegisterSchema::Create(std::move(regs), std::move(sets));
}
llvm::Expected<RegisterLayout> CreateLayout() {
  static const auto schema = llvm::cantFail(BuildSchema());
  RegisterLayoutBuilder builder(schema, lldb::eByteOrderBig);
  builder.AddBuffer(buffer::GPR, GPRSize);
  builder.AddBuffer(buffer::FPR, FPRSize);
  builder.AddBuffer(buffer::LastBreak, LastBreakSize);
  builder.AddBuffer(buffer::SystemCall, SystemCallSize);

  builder.Map(cpu::PSWM, buffer::GPR, 0);
  builder.Map(cpu::PSWA, buffer::GPR, 8);
  for (unsigned i = 0; i < 16; ++i) {
    builder.Map(cpu::R(i), buffer::GPR, 16 + i * 8);
    builder.Map(cpu::ACR(i), buffer::GPR, 144 + i * 4);
    builder.Map(cpu::F(i), buffer::FPR, 8 + i * 8);
  }
  builder.Map(cpu::FPC, buffer::FPR, 0);
  builder.Map(id::ORIG_R2, buffer::GPR, 208);
  builder.Map(id::LAST_BREAK, buffer::LastBreak, 0);
  builder.Map(id::SYSTEM_CALL, buffer::SystemCall, 0);

  return std::move(builder).Build();
}
} // namespace lldb_private::registers::s390x::linux_
