//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc__)

#ifndef LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_PPC32BE_H
#define LLDB_PLUGINS_PROCESS_FREEBSD_NATIVEREGISTERCONTEXTFREEBSD_PPC32BE_H

#include "NativeRegisterContextFreeBSD.h"
#include <array>
#include <machine/reg.h>
#include <sys/types.h>

namespace lldb_private::process_freebsd {

class NativeRegisterContextFreeBSD_ppc32be final
    : public NativeRegisterContextFreeBSD {
public:
  NativeRegisterContextFreeBSD_ppc32be(const ArchSpec &arch,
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
  reg m_gpr{};
  fpreg m_fpr{};
  std::array<MutableRegisterBuffer, 2> GetRegisterBuffers();
  Status Transfer(RegisterBufferID buffer, bool write);
};

} // namespace lldb_private::process_freebsd
#endif
#endif // defined(__powerpc__)
