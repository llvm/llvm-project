//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__riscv) && __riscv_xlen == 64

#ifndef LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_RISCV64_H
#define LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_RISCV64_H

#include "NativeRegisterContextFreeBSD.h"

// clang-format off
#include <sys/types.h>
#include <machine/reg.h>
// clang-format on

namespace lldb_private::process_freebsd {

class NativeRegisterContextFreeBSD_riscv64 final
    : public NativeRegisterContextFreeBSD {
public:
  NativeRegisterContextFreeBSD_riscv64(const ArchSpec &arch,
                                       NativeThreadFreeBSD &thread);

  llvm::Expected<RegisterValue> ReadRegister(RegisterID id) override;
  llvm::Error WriteRegister(RegisterID id, const RegisterValue &value) override;
  Status ReadAllRegisterValues(lldb::WritableDataBufferSP &data) override;
  Status WriteAllRegisterValues(const lldb::DataBufferSP &data) override;
  llvm::Error
  CopyHardwareWatchpointsFrom(NativeRegisterContextFreeBSD &) override {
    return llvm::Error::success();
  }

private:
  llvm::Expected<MutableRegisterBuffer> ReadRegisterSet(RegisterBufferID set);
  Status WriteRegisterSet(RegisterBufferID set);

  reg m_gpr{};
  fpreg m_fpr{};
};

} // namespace lldb_private::process_freebsd

#endif
#endif // defined(__riscv) && __riscv_xlen == 64
