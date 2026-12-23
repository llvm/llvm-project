//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/X86_64/Darwin.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include "lldb/Register/X86_64/ID.h"
#include "lldb/Register/X86_64/Schema.h"
#include <cstddef>

using namespace lldb;
using namespace lldb_private;

namespace {
namespace Layout = registers::x86_64::darwin;

namespace reg_ids = lldb_private::registers::x86_64::id;

constexpr RegisterID GPRRegisters[] = {
    RegisterID{reg_ids::rax}, RegisterID{reg_ids::rbx},
    RegisterID{reg_ids::rcx}, RegisterID{reg_ids::rdx},
    RegisterID{reg_ids::rdi}, RegisterID{reg_ids::rsi},
    RegisterID{reg_ids::rbp}, RegisterID{reg_ids::rsp},
    RegisterID{reg_ids::r8},  RegisterID{reg_ids::r9},
    RegisterID{reg_ids::r10}, RegisterID{reg_ids::r11},
    RegisterID{reg_ids::r12}, RegisterID{reg_ids::r13},
    RegisterID{reg_ids::r14}, RegisterID{reg_ids::r15},
    RegisterID{reg_ids::rip}, RegisterID{reg_ids::rflags},
    RegisterID{reg_ids::cs},  RegisterID{reg_ids::fs},
    RegisterID{reg_ids::gs}};

constexpr RegisterID FPRRegisters[] = {
    RegisterID{reg_ids::fctrl}, RegisterID{reg_ids::fstat},
    RegisterID{reg_ids::ftag},  RegisterID{reg_ids::fop},
    RegisterID{reg_ids::fioff}, RegisterID{reg_ids::fiseg},
    RegisterID{reg_ids::fooff}, RegisterID{reg_ids::foseg},
    RegisterID{reg_ids::mxcsr}, RegisterID{reg_ids::mxcsrmask},
    RegisterID{reg_ids::st0},   RegisterID{reg_ids::st1},
    RegisterID{reg_ids::st2},   RegisterID{reg_ids::st3},
    RegisterID{reg_ids::st4},   RegisterID{reg_ids::st5},
    RegisterID{reg_ids::st6},   RegisterID{reg_ids::st7},
    RegisterID{reg_ids::xmm0},  RegisterID{reg_ids::xmm1},
    RegisterID{reg_ids::xmm2},  RegisterID{reg_ids::xmm3},
    RegisterID{reg_ids::xmm4},  RegisterID{reg_ids::xmm5},
    RegisterID{reg_ids::xmm6},  RegisterID{reg_ids::xmm7},
    RegisterID{reg_ids::xmm8},  RegisterID{reg_ids::xmm9},
    RegisterID{reg_ids::xmm10}, RegisterID{reg_ids::xmm11},
    RegisterID{reg_ids::xmm12}, RegisterID{reg_ids::xmm13},
    RegisterID{reg_ids::xmm14}, RegisterID{reg_ids::xmm15}};

constexpr RegisterID ExceptionRegisters[] = {
    RegisterID{Layout::exc_trapno}, RegisterID{Layout::exc_err},
    RegisterID{Layout::exc_faultvaddr}};

llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto cpu_or_error =
      registers::x86_64::CreateSchema(registers::x86_64::Config{});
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
    if (id == RegisterID{reg_ids::rbp})
      reg.alt_name = "fp";
    else if (id == RegisterID{reg_ids::rsp})
      reg.alt_name = "sp";
    else if (id == RegisterID{reg_ids::rip})
      reg.alt_name = "pc";
    else if (id == RegisterID{reg_ids::rflags})
      reg.alt_name = "flags";

    auto &generic = reg.numbers[eRegisterKindGeneric];
    if (generic >= LLDB_REGNUM_GENERIC_ARG1 &&
        generic <= LLDB_REGNUM_GENERIC_ARG8)
      generic = LLDB_INVALID_REGNUM;

    if (id >= RegisterID{reg_ids::rflags}) {
      reg.numbers[eRegisterKindEHFrame] = LLDB_INVALID_REGNUM;
      reg.numbers[eRegisterKindDWARF] = LLDB_INVALID_REGNUM;
    }
  }

  // Mach names these saved fields differently from the CPU catalog.
  for (RegisterID id : FPRRegisters) {
    auto &reg = append(id);
    switch (static_cast<uint32_t>(id)) {
    case reg_ids::fctrl:
      reg.name = "fcw";
      break;
    case reg_ids::fstat:
      reg.name = "fsw";
      break;
    case reg_ids::ftag:
      reg.name = "ftw";
      reg.byte_size = sizeof(Layout::FPU::ftw);
      break;
    case reg_ids::fioff:
      reg.name = "ip";
      break;
    case reg_ids::fiseg:
      reg.name = "cs";
      reg.byte_size = sizeof(Layout::FPU::cs);
      break;
    case reg_ids::fooff:
      reg.name = "dp";
      break;
    case reg_ids::foseg:
      reg.name = "ds";
      reg.byte_size = sizeof(Layout::FPU::ds);
      break;
    default:
      if (id >= RegisterID{reg_ids::st0} && id <= RegisterID{reg_ids::st7})
        reg.name =
            "stmm" + std::to_string(static_cast<uint32_t>(id) - reg_ids::st0);
      break;
    }
    if (id < RegisterID{reg_ids::st0}) {
      reg.numbers[eRegisterKindEHFrame] = LLDB_INVALID_REGNUM;
      reg.numbers[eRegisterKindDWARF] = LLDB_INVALID_REGNUM;
    }
  }

  for (auto entry : {std::make_pair(Layout::exc_trapno, "trapno"),
                     std::make_pair(Layout::exc_err, "err"),
                     std::make_pair(Layout::exc_faultvaddr, "faultvaddr")})
    registers.emplace_back(
        RegisterID{entry.first}, entry.second, nullptr,
        entry.first == Layout::exc_faultvaddr ? 8 : 4, eEncodingUint,
        eFormatHex,
        RegisterDescriptor::Numbering{LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      static_cast<uint32_t>(registers.size())});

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
  const auto stored = [&](RegisterBufferID buffer, uint64_t offset) {
    return RegisterLocation::InBuffer(buffer, offset, reg.byte_size);
  };

  if (id >= RegisterID{reg_ids::rax} && id <= RegisterID{reg_ids::gs})
    return stored(Layout::buffer::GPR,
                  offsetof(Layout::GPR, rax) +
                      (static_cast<uint32_t>(id) - reg_ids::rax) *
                          sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::st0} && id <= RegisterID{reg_ids::st7})
    return stored(Layout::buffer::FPR,
                  offsetof(Layout::FPU, stmm) +
                      (static_cast<uint32_t>(id) - reg_ids::st0) *
                          sizeof(Layout::MMSReg));
  if (id >= RegisterID{reg_ids::xmm0} && id <= RegisterID{reg_ids::xmm15})
    return stored(Layout::buffer::FPR,
                  offsetof(Layout::FPU, xmm) +
                      (static_cast<uint32_t>(id) - reg_ids::xmm0) *
                          sizeof(Layout::XMMReg));
  switch (static_cast<uint32_t>(id)) {
  case reg_ids::fctrl:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, fcw));
  case reg_ids::fstat:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, fsw));
  case reg_ids::ftag:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, ftw));
  case reg_ids::fop:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, fop));
  case reg_ids::fioff:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, ip));
  case reg_ids::fiseg:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, cs));
  case reg_ids::fooff:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, dp));
  case reg_ids::foseg:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, ds));
  case reg_ids::mxcsr:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, mxcsr));
  case reg_ids::mxcsrmask:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, mxcsrmask));
  case Layout::exc_trapno:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, trapno));
  case Layout::exc_err:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, err));
  case Layout::exc_faultvaddr:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, faultvaddr));
  default:
    return std::nullopt;
  }
}

} // namespace

llvm::Expected<RegisterLayout> registers::x86_64::darwin::CreateLayout() {
  auto description_or_error = BuildSchema();
  if (!description_or_error)
    return description_or_error.takeError();
  auto &description = *description_or_error;
  RegisterLayoutBuilder builder(description, eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, sizeof(GPR));
  builder.AddBuffer(buffer::FPR, sizeof(FPU));
  builder.AddBuffer(buffer::EXC, sizeof(EXC));

  builder.AddRegisterLocations(GetRegisterLocation);
  return std::move(builder).Build();
}

bool registers::x86_64::darwin::IsXMM(RegisterID id) {
  return id >= RegisterID{reg_ids::xmm0} && id <= RegisterID{reg_ids::xmm15};
}
