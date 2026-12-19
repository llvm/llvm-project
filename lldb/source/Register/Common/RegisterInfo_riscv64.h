//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_REGISTER_COMMON_REGISTERINFO_RISCV64_H
#define LLDB_SOURCE_REGISTER_COMMON_REGISTERINFO_RISCV64_H

#include "Register/RegisterInfoAndSetInterface.h"
#include "lldb/Register/LegacyRegisterTable.h"
#include "lldb/Utility/Flags.h"

class RegisterInfo_riscv64 : public lldb_private::RegisterInfoAndSetInterface {
public:
  enum { GPRegSet = 0 };

  // RISC-V64 register set mask value
  enum {
    eRegsetMaskDefault = 0,
    eRegsetMaskFP = 1,
    eRegsetMaskAll = -1,
  };

  struct GPR {
    // note: gpr[0] is pc, not x0
    uint64_t gpr[32];
  };

  struct FPR {
    uint64_t fpr[32];
    uint32_t fcsr;
  };

  struct VPR {
    // The size should be VLEN*32 in bits, but we don't have VLEN here.
    void *vpr;
  };

  RegisterInfo_riscv64(const lldb_private::ArchSpec &target_arch,
                       lldb_private::Flags opt_regsets);

  lldb_private::RegisterSchema::SP GetSchema() const {
    return m_table.GetSchema();
  }

  size_t GetGPRSize() const override;

  size_t GetFPRSize() const override;

  const lldb_private::RegisterInfo *GetRegisterInfo() const override;

  uint32_t GetRegisterCount() const override;

  const lldb_private::RegisterSet *
  GetRegisterSet(size_t reg_set) const override;

  size_t GetRegisterSetCount() const override;

  size_t GetRegisterSetFromRegisterIndex(uint32_t reg_index) const override;

  bool IsFPPresent() const { return GetRegisterSetCount() == 2; }

  bool IsFPReg(unsigned reg) const;

private:
  lldb_private::LegacyRegisterTable m_table;
};

#endif
