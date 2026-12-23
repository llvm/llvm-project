//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__aarch64__)

#include "NativeRegisterContextOpenBSD.h"
#include "Plugins/Process/Utility/AuxVector.h"
#include "lldb/Register/ARM64/FreeBSD.h"
#include "lldb/Register/ARM64/OpenBSD.h"
#include <machine/reg.h>
#include <sys/types.h>
static_assert(offsetof(struct reg, r_tpidr) == 34 * 8);
static_assert(offsetof(struct fpreg, fp_sr) == 512);

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  auto &process =
      static_cast<NativeProcessOpenBSD &>(native_thread.GetProcess());
  auto hwcap =
      process.GetAuxValue(AuxVector::AUXV_FREEBSD_AT_HWCAP).value_or(0);
  auto hwcap2 = process.GetAuxValue(AuxVector::AUXV_AT_HWCAP2).value_or(0);
  auto types = registers::arm64::freebsd::DecodeRegisterFeatures(hwcap, hwcap2);
  RegisterLayout layout =
      llvm::cantFail(registers::arm64::openbsd::CreateLayout(
          {true, (hwcap & (1ULL << 30)) != 0, &types}));
  return std::make_unique<NativeRegisterContextOpenBSD>(
      native_thread, target_arch, std::move(layout), sizeof(struct reg),
      sizeof(struct fpreg));
}
#endif
