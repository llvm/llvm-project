//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTOPENBSDCORE_POWERPC_H
#define LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTOPENBSDCORE_POWERPC_H

#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "Register/RegisterInfoInterface.h"
#include "lldb/Target/ThreadRegisterContext.h"
#include "lldb/Utility/DataExtractor.h"

#include <memory>
#include <optional>

/// The registers of an OpenBSD/powerpc or OpenBSD/powerpc64 core file thread,
/// read from the struct reg and struct fpreg notes as the kernel writes them.
/// The register numbering is the same as the native process plugin's.
class RegisterContextOpenBSDCore_powerpc
    : public lldb_private::ThreadRegisterContext {
public:
  RegisterContextOpenBSDCore_powerpc(
      lldb_private::Thread &thread,
      lldb_private::RegisterInfoInterface *register_info,
      const lldb_private::DataExtractor &gpregset,
      llvm::ArrayRef<lldb_private::CoreNote> notes);

  void InvalidateAllRegisters() override {}

  size_t GetRegisterCount() override;

  const lldb_private::RegisterInfo *GetRegisterInfoAtIndex(size_t reg) override;

  size_t GetRegisterSetCount() override;

  const lldb_private::RegisterSet *GetRegisterSet(size_t set) override;

  bool ReadRegister(const lldb_private::RegisterInfo *reg_info,
                    lldb_private::RegisterValue &value) override;

  bool WriteRegister(const lldb_private::RegisterInfo *reg_info,
                     const lldb_private::RegisterValue &value) override {
    return false;
  }

private:
  bool Is64Bit() const;

  std::unique_ptr<lldb_private::RegisterInfoInterface> m_register_info_up;
  lldb_private::DataExtractor m_gpr;
  lldb_private::DataExtractor m_fpr;
};

#endif // LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTOPENBSDCORE_POWERPC_H
