//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/MIPS/Schema.h"
#include "lldb/Register/MIPS/DWARF.h"
#include "lldb/Register/MIPS/ID.h"
#include "lldb/Register/RegisterSchemaBuilder.h"

using namespace lldb_private;

llvm::Expected<RegisterSchema::SP> registers::mips::CreateSchema(ABI abi) {
  std::vector<RegisterDescriptor> regs;
  const bool n64 = abi == ABI::N64;
  const uint32_t width = n64 ? 8 : 4;
  auto add =
      [&](uint32_t id, llvm::StringRef name, uint32_t size,
          uint32_t number = LLDB_INVALID_REGNUM, const char *alias = nullptr,
          uint32_t generic = LLDB_INVALID_REGNUM) -> RegisterDescriptor & {
    auto reg = DefineRegister(RegisterID{id}, name, alias, size, number, number,
                              generic);
    reg.numbers[lldb::eRegisterKindLLDB] = LLDB_INVALID_REGNUM;
    return regs.emplace_back(std::move(reg));
  };

  // O32 supplies aliases for r8-r11 where N64 uses four more argument
  // registers.
  static constexpr const char *aliases[] = {"arg5", "arg6", "arg7", "arg8"};
  add(id::zero, "r0", width, dwarf::zero, "zero");
  add(id::r1, "r1", width, dwarf::r1, "AT");
  add(id::r2, "r2", width, dwarf::r2, "v0");
  add(id::r3, "r3", width, dwarf::r3, "v1");
  for (uint32_t i = 4; i <= 27; ++i) {
    const char *alias = nullptr;
    uint32_t generic = LLDB_INVALID_REGNUM;
    if (i <= (n64 ? 11 : 7))
      generic = LLDB_REGNUM_GENERIC_ARG1 + i - 4;
    else if (i <= 11)
      alias = aliases[i - 8];
    add(id::zero + i, "r" + std::to_string(i), width, dwarf::zero + i, alias,
        generic);
  }
  add(id::gp, "r28", width, dwarf::gp, "gp");
  add(id::sp, "r29", width, dwarf::sp, "sp", LLDB_REGNUM_GENERIC_SP);
  add(id::r30, "r30", width, dwarf::r30, "fp", LLDB_REGNUM_GENERIC_FP);
  add(id::ra, "r31", width, dwarf::ra, "ra", LLDB_REGNUM_GENERIC_RA);
  add(id::sr, "sr", 4, LLDB_INVALID_REGNUM, nullptr, LLDB_REGNUM_GENERIC_FLAGS);
  add(id::lo, "lo", width, dwarf::lo);
  add(id::hi, "hi", width, dwarf::hi);
  add(id::bad, "bad", width);
  add(id::cause, "cause", width);
  add(id::pc, "pc", width, LLDB_INVALID_REGNUM, nullptr,
      LLDB_REGNUM_GENERIC_PC);

  // Numeric lookup selects the scalar view. MSA instructions request the
  // full vector by logical ID, independently of the ABI's FPR width.
  for (uint32_t i = 0; i < 32; ++i) {
    auto &fp = add(id::f0 + i, "f" + std::to_string(i), width, dwarf::f0 + i);
    fp.invalidate_registers.push_back(RegisterID{id::w0 + i});
  }
  add(id::fcsr, "fcsr", 4);
  add(id::fir, "fir", 4);
  for (uint32_t i = 0; i < 32; ++i) {
    auto &vec = add(id::w0 + i, "w" + std::to_string(i), 16, dwarf::w0 + i);
    vec.encoding = lldb::eEncodingVector;
    vec.format = lldb::eFormatVectorOfUInt8;
    vec.invalidate_registers.push_back(RegisterID{id::f0 + i});
  }
  add(id::mcsr, "mcsr", 4);
  add(id::mir, "mir", 4);
  add(id::config5, "config5", 4);
  return RegisterSchema::Create(std::move(regs));
}
