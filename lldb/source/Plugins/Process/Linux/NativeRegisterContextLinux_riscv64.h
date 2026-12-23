//===-- NativeRegisterContextLinux_riscv64.h -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__riscv) && __riscv_xlen == 64

#ifndef lldb_NativeRegisterContextLinux_riscv64_h
#define lldb_NativeRegisterContextLinux_riscv64_h

#include "Plugins/Process/Linux/NativeRegisterContextLinux.h"
#include "lldb/Register/RISCV/Schema.h"

#include "lldb/Register/RISCV/Linux.h"

#include <array>

namespace lldb_private {
namespace process_linux {

class NativeProcessLinux;

class NativeRegisterContextLinux_riscv64 : public NativeRegisterContextLinux {
public:
  NativeRegisterContextLinux_riscv64(const ArchSpec &target_arch,
                                     NativeThreadProtocol &native_thread,
                                     RegisterLayout layout);

  std::vector<uint32_t> GetRegisterPacketOffsets() const override;

  llvm::Expected<RegisterValue> ReadRegister(RegisterID id) override;
  llvm::Error WriteRegister(RegisterID id, const RegisterValue &value) override;

  Status ReadAllRegisterValues(lldb::WritableDataBufferSP &data_sp) override;

  Status WriteAllRegisterValues(const lldb::DataBufferSP &data_sp) override;

  void InvalidateAllRegisters() override;

  bool RegisterOffsetIsDynamic() const override { return true; }

protected:
  Status ReadGPR() override;

  Status WriteGPR() override;

  Status ReadFPR() override;

  Status WriteFPR() override;

  void *GetGPRBuffer() override { return m_gpr.data(); }

  void *GetFPRBuffer() override { return m_fpr.data(); }

  size_t GetGPRSize() const override { return m_gpr.size(); }

  size_t GetFPRSize() override { return m_fpr.size(); }

private:
  bool m_gpr_is_valid;
  bool m_fpu_is_valid;

  std::array<uint8_t, registers::riscv::linux_::GPRSize> m_gpr{};

  std::array<uint8_t, registers::riscv::linux_::FPRSize> m_fpr{};

  size_t GetRegContextSize();
};

} // namespace process_linux
} // namespace lldb_private

#endif // #ifndef lldb_NativeRegisterContextLinux_riscv64_h

#endif // defined(__riscv) && __riscv_xlen == 64
