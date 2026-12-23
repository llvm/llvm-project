//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "lldb/Register/ARM64/Darwin.h"
#include "lldb/Register/ARM64/ID.h"
#include "lldb/Register/ARM64/Schema.h"
#include "lldb/Register/RegisterSchemaBuilder.h"
#include <cstddef>

using namespace lldb;
using namespace lldb_private;

namespace {
namespace Layout = registers::arm64::darwin;

namespace reg_ids = lldb_private::registers::arm64::id;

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
    RegisterID{reg_ids::gpr_x28}, RegisterID{reg_ids::gpr_fp},
    RegisterID{reg_ids::gpr_lr},  RegisterID{reg_ids::gpr_sp},
    RegisterID{reg_ids::gpr_pc},  RegisterID{reg_ids::gpr_cpsr}};

constexpr RegisterID FPRRegisters[] = {
    RegisterID{reg_ids::fpu_v0},   RegisterID{reg_ids::fpu_v1},
    RegisterID{reg_ids::fpu_v2},   RegisterID{reg_ids::fpu_v3},
    RegisterID{reg_ids::fpu_v4},   RegisterID{reg_ids::fpu_v5},
    RegisterID{reg_ids::fpu_v6},   RegisterID{reg_ids::fpu_v7},
    RegisterID{reg_ids::fpu_v8},   RegisterID{reg_ids::fpu_v9},
    RegisterID{reg_ids::fpu_v10},  RegisterID{reg_ids::fpu_v11},
    RegisterID{reg_ids::fpu_v12},  RegisterID{reg_ids::fpu_v13},
    RegisterID{reg_ids::fpu_v14},  RegisterID{reg_ids::fpu_v15},
    RegisterID{reg_ids::fpu_v16},  RegisterID{reg_ids::fpu_v17},
    RegisterID{reg_ids::fpu_v18},  RegisterID{reg_ids::fpu_v19},
    RegisterID{reg_ids::fpu_v20},  RegisterID{reg_ids::fpu_v21},
    RegisterID{reg_ids::fpu_v22},  RegisterID{reg_ids::fpu_v23},
    RegisterID{reg_ids::fpu_v24},  RegisterID{reg_ids::fpu_v25},
    RegisterID{reg_ids::fpu_v26},  RegisterID{reg_ids::fpu_v27},
    RegisterID{reg_ids::fpu_v28},  RegisterID{reg_ids::fpu_v29},
    RegisterID{reg_ids::fpu_v30},  RegisterID{reg_ids::fpu_v31},
    RegisterID{reg_ids::fpu_fpsr}, RegisterID{reg_ids::fpu_fpcr}};

constexpr RegisterID ExceptionRegisters[] = {
    RegisterID{reg_ids::exc_far}, RegisterID{reg_ids::exc_esr},
    RegisterID{reg_ids::exc_exception}};

llvm::Expected<RegisterSchema::SP> BuildSchema() {
  auto cpu_or_error =
      registers::arm64::CreateSchema(registers::arm64::Config{0});
  if (!cpu_or_error)
    return cpu_or_error.takeError();
  auto &cpu = *cpu_or_error;
  std::vector<RegisterDescriptor> regs(cpu->GetRegisters().begin(),
                                       cpu->GetRegisters().end());
  auto extra = [&](std::string name, RegisterID id, uint32_t size) {
    RegisterDescriptor reg;
    reg.id = id;
    reg.name = std::move(name);
    reg.byte_size = size;
    reg.numbers[eRegisterKindLLDB] = static_cast<uint32_t>(id);
    regs.push_back(std::move(reg));
  };

  extra("far", RegisterID{reg_ids::exc_far}, 8);
  extra("esr", RegisterID{reg_ids::exc_esr}, 4);
  extra("exception", RegisterID{reg_ids::exc_exception}, 4);
  for (auto entry : {std::make_pair("bvr", reg_ids::dbg_bvr0),
                     std::make_pair("bcr", reg_ids::dbg_bcr0),
                     std::make_pair("wvr", reg_ids::dbg_wvr0),
                     std::make_pair("wcr", reg_ids::dbg_wcr0)})
    for (uint32_t i = 0; i < 16; ++i)
      extra(entry.first + std::to_string(i), RegisterID{entry.second + i}, 8);

  return RegisterSchema::Create(
      std::move(regs),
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

  if (id <= RegisterID{reg_ids::gpr_cpsr})
    return stored(Layout::buffer::GPR,
                  static_cast<uint32_t>(id) * sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::gpr_w0} && id <= RegisterID{reg_ids::gpr_w28})
    return stored(Layout::buffer::GPR,
                  (static_cast<uint32_t>(id) - reg_ids::gpr_w0) *
                      sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::fpu_v0} && id <= RegisterID{reg_ids::fpu_v31})
    return stored(Layout::buffer::FPR,
                  (static_cast<uint32_t>(id) - reg_ids::fpu_v0) *
                      sizeof(Layout::VReg));
  if (id >= RegisterID{reg_ids::fpu_s0} && id <= RegisterID{reg_ids::fpu_s31})
    return stored(Layout::buffer::FPR,
                  (static_cast<uint32_t>(id) - reg_ids::fpu_s0) *
                      sizeof(Layout::VReg));
  if (id >= RegisterID{reg_ids::fpu_d0} && id <= RegisterID{reg_ids::fpu_d31})
    return stored(Layout::buffer::FPR,
                  (static_cast<uint32_t>(id) - reg_ids::fpu_d0) *
                      sizeof(Layout::VReg));
  if (id >= RegisterID{reg_ids::dbg_bvr0} &&
      id < RegisterID{reg_ids::dbg_bvr0 + 16})
    return stored(Layout::buffer::DBG,
                  offsetof(Layout::DBG, bvr) +
                      (static_cast<uint32_t>(id) - reg_ids::dbg_bvr0) *
                          sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::dbg_bcr0} &&
      id < RegisterID{reg_ids::dbg_bcr0 + 16})
    return stored(Layout::buffer::DBG,
                  offsetof(Layout::DBG, bcr) +
                      (static_cast<uint32_t>(id) - reg_ids::dbg_bcr0) *
                          sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::dbg_wvr0} &&
      id < RegisterID{reg_ids::dbg_wvr0 + 16})
    return stored(Layout::buffer::DBG,
                  offsetof(Layout::DBG, wvr) +
                      (static_cast<uint32_t>(id) - reg_ids::dbg_wvr0) *
                          sizeof(uint64_t));
  if (id >= RegisterID{reg_ids::dbg_wcr0} &&
      id < RegisterID{reg_ids::dbg_wcr0 + 16})
    return stored(Layout::buffer::DBG,
                  offsetof(Layout::DBG, wcr) +
                      (static_cast<uint32_t>(id) - reg_ids::dbg_wcr0) *
                          sizeof(uint64_t));

  switch (static_cast<uint32_t>(id)) {
  case reg_ids::fpu_fpsr:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, fpsr));
  case reg_ids::fpu_fpcr:
    return stored(Layout::buffer::FPR, offsetof(Layout::FPU, fpcr));
  case reg_ids::exc_far:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, far));
  case reg_ids::exc_esr:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, esr));
  case reg_ids::exc_exception:
    return stored(Layout::buffer::EXC, offsetof(Layout::EXC, exception));
  default:
    return std::nullopt;
  }
}

} // namespace

llvm::Expected<RegisterLayout> registers::arm64::darwin::CreateLayout() {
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
