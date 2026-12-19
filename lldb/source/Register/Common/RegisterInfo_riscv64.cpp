//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterInfo_riscv64.h"
#include "lldb/Register/RISCV/ID.h"
#include "lldb/Register/RISCV/Schema.h"

using namespace lldb_private;
namespace reg_ids = lldb_private::registers::riscv::id;

static LegacyRegisterTable CreateTable(bool has_fp) {
  // The emulator copies individual records out of a temporary provider.
  // Keep the strings alive for those copies. Both schemas are fixed tables.
  using namespace registers::riscv;
  static const auto integer = llvm::cantFail(
      CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskDefault}));
  static const auto with_fp = llvm::cantFail(
      CreateSchema({XLEN::RV64, registers::riscv::eRegsetMaskFP}));
  const auto &schema = has_fp ? with_fp : integer;

  // Preserve the offsets expected by existing native and emulation users.
  // In particular, the historical offset of x0 is a placeholder.
  std::vector<uint32_t> offsets;
  for (const auto &reg : schema->GetRegisters()) {
    uint32_t number = reg.numbers[lldb::eRegisterKindLLDB];
    if (number < reg_ids::fpr_first)
      offsets.push_back(8 * (number - reg_ids::gpr_first));
    else
      offsets.push_back(sizeof(RegisterInfo_riscv64::GPR) +
                        8 * (number - reg_ids::fpr_first));
  }
  return llvm::cantFail(LegacyRegisterTable::Create(schema, offsets));
}

RegisterInfo_riscv64::RegisterInfo_riscv64(const ArchSpec &target_arch,
                                           Flags opt_regsets)
    : RegisterInfoAndSetInterface(target_arch),
      m_table(CreateTable(opt_regsets.AnySet(eRegsetMaskFP))) {
  assert(target_arch.GetMachine() == llvm::Triple::riscv64);
}

uint32_t RegisterInfo_riscv64::GetRegisterCount() const {
  return m_table.GetRegisters().size();
}

size_t RegisterInfo_riscv64::GetGPRSize() const { return sizeof(GPR); }

size_t RegisterInfo_riscv64::GetFPRSize() const { return sizeof(FPR); }

const RegisterInfo *RegisterInfo_riscv64::GetRegisterInfo() const {
  return m_table.GetRegisters().data();
}

size_t RegisterInfo_riscv64::GetRegisterSetCount() const {
  return m_table.GetSets().size();
}

size_t
RegisterInfo_riscv64::GetRegisterSetFromRegisterIndex(uint32_t index) const {
  if (index >= GetRegisterCount())
    return LLDB_INVALID_REGNUM;
  return index < reg_ids::fpr_first ? GPRegSet : 1;
}

bool RegisterInfo_riscv64::IsFPReg(unsigned reg) const {
  return reg >= reg_ids::fpr_first && reg < GetRegisterCount();
}

const RegisterSet *RegisterInfo_riscv64::GetRegisterSet(size_t index) const {
  return index < GetRegisterSetCount() ? &m_table.GetSets()[index] : nullptr;
}
