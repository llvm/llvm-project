//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/Hexagon/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

llvm::Expected<RegisterSchema::SP> registers::hexagon::CreateSchema() {
  std::vector<RegisterDescriptor> regs;
  auto add = [&](uint32_t number, llvm::StringRef name,
                 const char *alias = nullptr,
                 uint32_t generic = LLDB_INVALID_REGNUM) {
    auto reg = DefineRegister(RegisterID{static_cast<uint32_t>(regs.size())},
                              name, alias, 4, number, number, generic,
                              lldb::eEncodingUint, lldb::eFormatAddressInfo);
    reg.numbers[lldb::eRegisterKindProcessPlugin] = number;
    regs.push_back(std::move(reg));
  };
  for (uint32_t i = 0; i < 29; ++i)
    add(i, (i < 10 ? "r0" : "r") + std::to_string(i));
  add(29, "sp", "r29", LLDB_REGNUM_GENERIC_SP);
  add(30, "fp", "r30", LLDB_REGNUM_GENERIC_FP);
  add(31, "lr", "r31", LLDB_REGNUM_GENERIC_RA);

  // Reserved slots have names and numbers in the remote ABI as well.
  static constexpr const char *names[] = {
      "sa0",   "lc0",   "sa1",   "lc1",   "p3_0",   nullptr,  "m0",    "m1",
      "usr",   "pc",    "ugp",   "gp",    "cs0",    "cs1",    nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr,  nullptr,  nullptr, nullptr,
      nullptr, nullptr, nullptr, nullptr, nullptr,  nullptr,  nullptr, nullptr,
      "sgp0",  nullptr, "stid",  "elr",   "badva0", "badva1", "ssr",   "ccr",
      "htid",  nullptr, "imask", nullptr, nullptr,  nullptr,  nullptr, nullptr,
      "g0",    "g1",    "g2",    "g3"};
  uint32_t number = 32;
  unsigned reserved = 0;
  for (const char *name : names) {
    if (name) {
      add(number, name, nullptr,
          number == 41 ? LLDB_REGNUM_GENERIC_PC : LLDB_INVALID_REGNUM);
    } else {
      add(number, (reserved < 10 ? "p0" : "p") + std::to_string(reserved));
      ++reserved;
      regs.back().encoding = lldb::eEncodingInvalid;
      regs.back().format = lldb::eFormatInvalid;
    }
    ++number;
  }
  return RegisterSchema::Create(std::move(regs));
}
