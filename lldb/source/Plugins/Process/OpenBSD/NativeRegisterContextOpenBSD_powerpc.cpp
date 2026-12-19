//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__powerpc__) && !defined(__powerpc64__)

#include "NativeRegisterContextOpenBSD.h"
#include "lldb/Register/PPC64/OpenBSD.h"
#include <machine/reg.h>
#include <sys/types.h>

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  RegisterLayout layout =
      llvm::cantFail(registers::ppc64::openbsd::CreateLayout(false));
  return std::make_unique<NativeRegisterContextOpenBSD>(
      native_thread, target_arch, std::move(layout), sizeof(struct reg),
      sizeof(struct fpreg));
}
#endif
