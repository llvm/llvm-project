//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/RISCV/Darwin.h"
#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/RISCV/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include <cstddef>

using namespace lldb;
using namespace lldb_private;

namespace {
namespace Layout = registers::riscv::darwin;

namespace reg_ids = lldb_private::registers::riscv::id;

constexpr RegisterID GPRRegisters[] = {
    RegisterID{reg_ids::gpr_x0},  RegisterID{reg_ids::gpr_x1},
    RegisterID{reg_ids::gpr_x2},  RegisterID{reg_ids::gpr_x3},
    RegisterID{reg_ids::gpr_x4},  RegisterID{reg_ids::gpr_x5},
    RegisterID{reg_ids::gpr_x6},  RegisterID{reg_ids::gpr_x7},
    RegisterID{reg_ids::gpr_x8},  RegisterID{reg_ids::gpr_x9},
    RegisterID{reg_ids::gpr_x10}, RegisterID{reg_ids::gpr_x11},
    RegisterID{reg_ids::gpr_x12}, RegisterID{reg_ids::gpr_x13},
    RegisterID{reg_ids::gpr_x14}, RegisterID{reg_ids::gpr_x15},
    RegisterID{reg_ids::gpr_x16}, RegisterID{reg_ids::gpr_x17},
    RegisterID{reg_ids::gpr_x18}, RegisterID{reg_ids::gpr_x19},
    RegisterID{reg_ids::gpr_x20}, RegisterID{reg_ids::gpr_x21},
    RegisterID{reg_ids::gpr_x22}, RegisterID{reg_ids::gpr_x23},
    RegisterID{reg_ids::gpr_x24}, RegisterID{reg_ids::gpr_x25},
    RegisterID{reg_ids::gpr_x26}, RegisterID{reg_ids::gpr_x27},
    RegisterID{reg_ids::gpr_x28}, RegisterID{reg_ids::gpr_x29},
    RegisterID{reg_ids::gpr_x30}, RegisterID{reg_ids::gpr_x31},
    RegisterID{reg_ids::gpr_pc}};

constexpr RegisterID FPRRegisters[] = {
    RegisterID{reg_ids::fpr_f0},  RegisterID{reg_ids::fpr_f1},
    RegisterID{reg_ids::fpr_f2},  RegisterID{reg_ids::fpr_f3},
    RegisterID{reg_ids::fpr_f4},  RegisterID{reg_ids::fpr_f5},
    RegisterID{reg_ids::fpr_f6},  RegisterID{reg_ids::fpr_f7},
    RegisterID{reg_ids::fpr_f8},  RegisterID{reg_ids::fpr_f9},
    RegisterID{reg_ids::fpr_f10}, RegisterID{reg_ids::fpr_f11},
    RegisterID{reg_ids::fpr_f12}, RegisterID{reg_ids::fpr_f13},
    RegisterID{reg_ids::fpr_f14}, RegisterID{reg_ids::fpr_f15},
    RegisterID{reg_ids::fpr_f16}, RegisterID{reg_ids::fpr_f17},
    RegisterID{reg_ids::fpr_f18}, RegisterID{reg_ids::fpr_f19},
    RegisterID{reg_ids::fpr_f20}, RegisterID{reg_ids::fpr_f21},
    RegisterID{reg_ids::fpr_f22}, RegisterID{reg_ids::fpr_f23},
    RegisterID{reg_ids::fpr_f24}, RegisterID{reg_ids::fpr_f25},
    RegisterID{reg_ids::fpr_f26}, RegisterID{reg_ids::fpr_f27},
    RegisterID{reg_ids::fpr_f28}, RegisterID{reg_ids::fpr_f29},
    RegisterID{reg_ids::fpr_f30}, RegisterID{reg_ids::fpr_f31},
    RegisterID{reg_ids::fpr_fcsr}};

constexpr RegisterID ExceptionRegisters[] = {RegisterID{Layout::exc_exception},
                                             RegisterID{Layout::exc_fsr},
                                             RegisterID{Layout::exc_far}};

constexpr RegisterID CSRRegisters[] = {RegisterID{Layout::csr_bank}};

llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto cpu_or_error =
      registers::riscv::CreateSchema({registers::riscv::XLEN::RV32});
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

  for (RegisterID id : GPRRegisters)
    append(id);

  // Mach thread state carries an explicit x0 slot.
  registers.front().constant_value.clear();
  registers.back().alt_name.clear(); // pc has no alternate name in Mach.

  for (RegisterID id : FPRRegisters) {
    auto &reg = append(id);
    // This Mach flavor carries 32-bit integer-encoded FP words.
    reg.byte_size = sizeof(Layout::FPU::f0);
    reg.encoding = eEncodingUint;
    if (id == RegisterID{reg_ids::fpr_fcsr}) {
      reg.alt_name.clear();
      reg.numbers[eRegisterKindEHFrame] = LLDB_INVALID_REGNUM;
      reg.numbers[eRegisterKindDWARF] = LLDB_INVALID_REGNUM;
    }
  }

  for (auto entry : {std::make_pair(Layout::exc_exception, "exception"),
                     std::make_pair(Layout::exc_fsr, "fsr"),
                     std::make_pair(Layout::exc_far, "far")})
    registers.emplace_back(
        RegisterID{entry.first}, entry.second, nullptr, 4, eEncodingUint,
        eFormatHex,
        RegisterDescriptor::Numbering{LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                      static_cast<uint32_t>(registers.size())});

  registers.emplace_back(
      RegisterID{Layout::csr_bank}, "csr", nullptr,
      sizeof(registers::riscv::darwin::CSR), eEncodingVector,
      eFormatVectorOfUInt32,
      RegisterDescriptor::Numbering{LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                    LLDB_INVALID_REGNUM, LLDB_INVALID_REGNUM,
                                    static_cast<uint32_t>(registers.size())});

  return RegisterSchema::Create(
      std::move(registers),
      {MakeRegisterGroup("General Purpose Registers", "gpr", GPRRegisters),
       MakeRegisterGroup("Floating Point Registers", "fpr", FPRRegisters),
       MakeRegisterGroup("Exception State Registers", "exc",
                         ExceptionRegisters),
       MakeRegisterGroup("CSR register buffer", "csr", CSRRegisters)},
      {cpu->GetOwnedTypes().begin(), cpu->GetOwnedTypes().end()});
}

std::optional<RegisterLocation>
GetRegisterLocation(const RegisterDescriptor &reg) {
  const auto id = reg.id;
  if (id == RegisterID{reg_ids::gpr_x0})
    return RegisterLocation::InBuffer(Layout::buffer::GPR,
                                      offsetof(Layout::GPR, x0), reg.byte_size);
  if (id >= RegisterID{reg_ids::gpr_x1} && id <= RegisterID{reg_ids::gpr_x31})
    return RegisterLocation::InBuffer(
        Layout::buffer::GPR,
        offsetof(Layout::GPR, x1) +
            (static_cast<uint32_t>(id) - reg_ids::gpr_x1) * sizeof(uint32_t),
        reg.byte_size);
  if (id == RegisterID{reg_ids::gpr_pc})
    return RegisterLocation::InBuffer(Layout::buffer::GPR,
                                      offsetof(Layout::GPR, pc), reg.byte_size);
  if (id >= RegisterID{reg_ids::fpr_f0} && id <= RegisterID{reg_ids::fpr_fcsr})
    return RegisterLocation::InBuffer(
        Layout::buffer::FPR,
        offsetof(Layout::FPU, f0) +
            (static_cast<uint32_t>(id) - reg_ids::fpr_f0) * sizeof(uint32_t),
        reg.byte_size);

  switch (static_cast<uint32_t>(id)) {
  case Layout::exc_exception:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, exception), reg.byte_size);
  case Layout::exc_fsr:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, fsr), reg.byte_size);
  case Layout::exc_far:
    return RegisterLocation::InBuffer(
        Layout::buffer::EXC, offsetof(Layout::EXC, far), reg.byte_size);
  default:
    // The aggregate CSR state is available through the checkpoint path only.
    return std::nullopt;
  }
}

} // namespace

llvm::Expected<RegisterLayout> registers::riscv::darwin::CreateLayout() {
  auto description_or_error = BuildSchema();
  if (!description_or_error)
    return description_or_error.takeError();
  auto &description = *description_or_error;
  RegisterLayoutBuilder builder(description, eByteOrderLittle);
  builder.AddBuffer(buffer::GPR, sizeof(GPR));
  builder.AddBuffer(buffer::FPR, sizeof(FPU));
  builder.AddBuffer(buffer::EXC, sizeof(EXC));
  builder.AddBuffer(buffer::CSR, sizeof(CSR));

  builder.AddRegisterLocations(GetRegisterLocation);
  return std::move(builder).Build();
}
