//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__arm__)

#include "NativeRegisterContextOpenBSD.h"
#include "lldb/Register/ARM32/OpenBSD.h"
#include <machine/reg.h>
#include <sys/types.h>
static_assert(offsetof(struct reg, r_pc) == 15 * 4);
static_assert(offsetof(struct fpreg, fp_scr) == 32 * 8);

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  RegisterLayout layout =
      llvm::cantFail(registers::arm32::openbsd::CreateLayout());
  return std::make_unique<NativeRegisterContextOpenBSD>(
      native_thread, target_arch, std::move(layout), sizeof(struct reg),
      sizeof(struct fpreg));
}
#endif
