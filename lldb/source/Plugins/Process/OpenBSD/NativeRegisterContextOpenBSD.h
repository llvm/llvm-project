//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_OPENBSD_NATIVEREGISTERCONTEXTOPENBSD_H
#define LLDB_SOURCE_PLUGINS_PROCESS_OPENBSD_NATIVEREGISTERCONTEXTOPENBSD_H

#include "lldb/Host/common/NativeThreadProtocol.h"

#include "Plugins/Process/OpenBSD/NativeProcessOpenBSD.h"
#include "lldb/Host/common/NativeRegisterContext.h"

namespace lldb_private::process_openbsd {

/// PT_GETREGS and PT_GETFPREGS use the same transport on each host.
/// Only the two native structures are included in bulk saves.
class NativeRegisterContextOpenBSD final : public NativeRegisterContext {
public:
  NativeRegisterContextOpenBSD(NativeThreadProtocol &thread,
                               const ArchSpec &arch, RegisterLayout layout,
                               size_t gp_size, size_t fp_size);
  static std::unique_ptr<NativeRegisterContextOpenBSD>
  CreateHostNativeRegisterContextOpenBSD(const ArchSpec &target_arch,
                                         NativeThreadProtocol &native_thread);
  llvm::Expected<RegisterValue> ReadRegister(RegisterID id) override;
  llvm::Error WriteRegister(RegisterID id, const RegisterValue &value) override;
  Status ReadAllRegisterValues(lldb::WritableDataBufferSP &data) override;
  Status WriteAllRegisterValues(const lldb::DataBufferSP &data) override;

private:
  llvm::Error Transfer(RegisterBufferID buffer, bool write);
  llvm::Expected<std::vector<MutableRegisterBuffer>>
  Fetch(RegisterID id, RegisterLayout::Access access);
  std::vector<uint8_t> m_gp, m_fp, m_xsave;
  uint32_t m_ymm_offset = 0;
  uint64_t m_pac[2]{};
};
} // namespace lldb_private::process_openbsd
#endif
