//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM32/Darwin.h"
#include "lldb/Register/ARM32/ID.h"
#include "lldb/Register/ARM32/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include <cstddef>

using namespace lldb;
using namespace lldb_private;

namespace {
namespace Layout = registers::arm32::darwin;

namespace reg_ids = lldb_private::registers::arm32::id;

constexpr RegisterID GPRRegisters[] = {
    RegisterID{reg_ids::gpr_r0},  RegisterID{reg_ids::gpr_r1},
    RegisterID{reg_ids::gpr_r2},  RegisterID{reg_ids::gpr_r3},
    RegisterID{reg_ids::gpr_r4},  RegisterID{reg_ids::gpr_r5},
    RegisterID{reg_ids::gpr_r6},  RegisterID{reg_ids::gpr_r7},
    RegisterID{reg_ids::gpr_r8},  RegisterID{reg_ids::gpr_r9},
    RegisterID{reg_ids::gpr_r10}, RegisterID{reg_ids::gpr_r11},
    RegisterID{reg_ids::gpr_r12}, RegisterID{reg_ids::gpr_sp},
    RegisterID{reg_ids::gpr_lr},  RegisterID{reg_ids::gpr_pc},
    RegisterID{reg_ids::gpr_cpsr}};

constexpr RegisterID FPRRegisters[] = {
    RegisterID{reg_ids::fpu_s0},   RegisterID{reg_ids::fpu_s1},
    RegisterID{reg_ids::fpu_s2},   RegisterID{reg_ids::fpu_s3},
    RegisterID{reg_ids::fpu_s4},   RegisterID{reg_ids::fpu_s5},
    RegisterID{reg_ids::fpu_s6},   RegisterID{reg_ids::fpu_s7},
    RegisterID{reg_ids::fpu_s8},   RegisterID{reg_ids::fpu_s9},
    RegisterID{reg_ids::fpu_s10},  RegisterID{reg_ids::fpu_s11},
    RegisterID{reg_ids::fpu_s12},  RegisterID{reg_ids::fpu_s13},
    RegisterID{reg_ids::fpu_s14},  RegisterID{reg_ids::fpu_s15},
    RegisterID{reg_ids::fpu_s16},  RegisterID{reg_ids::fpu_s17},
    RegisterID{reg_ids::fpu_s18},  RegisterID{reg_ids::fpu_s19},
    RegisterID{reg_ids::fpu_s20},  RegisterID{reg_ids::fpu_s21},
    RegisterID{reg_ids::fpu_s22},  RegisterID{reg_ids::fpu_s23},
    RegisterID{reg_ids::fpu_s24},  RegisterID{reg_ids::fpu_s25},
    RegisterID{reg_ids::fpu_s26},  RegisterID{reg_ids::fpu_s27},
    RegisterID{reg_ids::fpu_s28},  RegisterID{reg_ids::fpu_s29},
    RegisterID{reg_ids::fpu_s30},  RegisterID{reg_ids::fpu_s31},
    RegisterID{reg_ids::fpu_fpscr}};

constexpr RegisterID ExceptionRegisters[] = {RegisterID{reg_ids::exc_exception},
                                             RegisterID{reg_ids::exc_fsr},
                                             RegisterID{reg_ids::exc_far}};

llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto cpu_or_error = registers::arm32::CreateSchema();
  if (!cpu_or_error)
    return cpu_or_error.takeError();
  auto &cpu = *cpu_or_error;
  std::vector<RegisterDescriptor> registers;

  // Keep the CPU IDs while assigning the register numbers used by Mach.
  auto append = [&](RegisterID id) -> RegisterDescriptor & {
    auto reg = *cpu->Find(id);
    reg.numbers[eRegisterKindLLDB] = registers.size();
    reg.numbers[eRegisterKindProcessPlugin] = LLDB_INVALID_REGNUM;
    reg.value_registers.clear();
    reg.invalidate_registers.clear();
    reg.value_byte_offset = 0;
    reg.zero_extend_parent = RegisterID::Invalid;
    registers.push_back(std::move(reg));
    return registers.back();
  };

  for (RegisterID id : GPRRegisters) {
    auto &reg = append(id);
    // Mach uses r7 as its frame pointer and does not expose argument roles.
    switch (static_cast<uint32_t>(id)) {
    case reg_ids::gpr_r7:
      reg.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_FP;
      break;
    case reg_ids::gpr_sp:
      reg.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_SP;
      break;
    case reg_ids::gpr_lr:
      reg.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_RA;
      break;
    case reg_ids::gpr_pc:
      reg.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_PC;
      break;
    case reg_ids::gpr_cpsr:
      reg.numbers[eRegisterKindGeneric] = LLDB_REGNUM_GENERIC_FLAGS;
      break;
    default:
      reg.numbers[eRegisterKindGeneric] = LLDB_INVALID_REGNUM;
      break;
    }
  }

  for (RegisterID id : FPRRegisters)
    append(id);

  for (auto entry : {std::make_pair(reg_ids::exc_exception, "exception"),
                     std::make_pair(reg_ids::exc_fsr, "fsr"),
                     std::make_pair(reg_ids::exc_far, "far")})
    registers.emplace_back(
        RegisterID{entry.first}, entry.second, nullptr, 4, eEncodingUint,
        eFormatHex,
        RegisterDescriptor::Numbering{LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      static_cast<uint32_t>(registers.size())});

  for (auto entry : {std::make_pair(reg_ids::dbg_bvr0, "bvr"),
                     std::make_pair(reg_ids::dbg_bcr0, "bcr"),
                     std::make_pair(reg_ids::dbg_wvr0, "wvr"),
                     std::make_pair(reg_ids::dbg_wcr0, "wcr")})
    for (uint32_t i = 0; i < 16; ++i)
      registers.emplace_back(RegisterID{entry.first + i}, entry.second, nullptr,
                             4, eEncodingUint, eFormatHex,
                             RegisterDescriptor::Numbering{
                                 LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                 LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                 LLDB_INVALID_REGNUM});

  return RegisterSchema::Create(
      std::move(registers),
      {MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters),
       MakeRegisterGroup("Floating Point Registers", "fpu", FPRRegisters),
       MakeRegisterGroup("Exception State Registers", "exc",
                         ExceptionRegisters)},
      {cpu->GetOwnedTypes().begin(), cpu->GetOwnedTypes().end()});
}

std::optional<RegisterLocation>
GetRegisterLocation(const RegisterDescriptor &reg) {
  const auto id = reg.id;
  if (id <= RegisterID{reg_ids::gpr_pc})
    return RegisterLocation::InBuffer(
        Layout::buffer::GPR,
        offsetof(Layout::GPR, r) +
            (static_cast<uint32_t>(id) - reg_ids::gpr_r0) * sizeof(uint32_t),
        reg.byte_size);
  if (id == RegisterID{reg_ids::gpr_cpsr})
    return RegisterLocation::InBuffer(
        Layout::buffer::GPR, offsetof(Layout::GPR, cpsr), reg.byte_size);
  if (id >= RegisterID{reg_ids::fpu_s0} && id <= RegisterID{reg_ids::fpu_s31})
    return RegisterLocation::InBuffer(
        Layout::buffer::FPR,
        offsetof(Layout::FPU, floats.s) +
            (static_cast<uint32_t>(id) - reg_ids::fpu_s0) * sizeof(uint32_t),
        reg.byte_size);
  if (id == RegisterID{reg_ids::fpu_fpscr})
    return RegisterLocation::InBuffer(
        Layout::buffer::FPR, offsetof(Layout::FPU, fpscr), reg.byte_size);
  switch (static_cast<uint32_t>(id)) {
  case reg_ids::exc_exception:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, exception), reg.byte_size);
  case reg_ids::exc_fsr:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, fsr), reg.byte_size);
  case reg_ids::exc_far:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, far), reg.byte_size);
  default:
    return std::nullopt;
  }
}

} // namespace

llvm::Expected<RegisterLayout> registers::arm32::darwin::CreateLayout() {
  auto description_or_error = BuildSchema();
  if (!description_or_error)
    return description_or_error.takeError();
  auto &description = *description_or_error;
  RegisterLayoutBuilder builder(description, eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, sizeof(GPR));
  builder.AddBuffer(buffer::FPR, sizeof(FPU));
  builder.AddBuffer(buffer::EXC, sizeof(EXC));
  builder.AddBuffer(buffer::DBG, sizeof(DBG));

  builder.AddRegisterLocations(GetRegisterLocation);
  return std::move(builder).Build();
}
