//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc64__)

#ifndef LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_PPC64_H
#define LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_PPC64_H

#include "NativeRegisterContextFreeBSD.h"
#include "llvm/ADT/SmallVector.h"

// clang-format off
#include <sys/types.h>
#include <machine/reg.h>
// clang-format on

namespace lldb_private::process_freebsd {

class NativeRegisterContextFreeBSD_ppc64 final
    : public NativeRegisterContextFreeBSD {
public:
  NativeRegisterContextFreeBSD_ppc64(const ArchSpec &arch,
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
  llvm::SmallVector<MutableRegisterBuffer, 4> GetRegisterBuffers();
  Status Transfer(RegisterBufferID set, bool write);

  reg m_gpr{};
  fpreg m_fpr{};
  vmxreg m_vmx{};
  uint64_t m_vsx[32]{};
};

} // namespace lldb_private::process_freebsd

#endif
#endif // defined(__powerpc64__)
