//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__riscv) && __riscv_xlen == 64

#include "NativeRegisterContextOpenBSD.h"
#include "lldb/Register/RISCV/OpenBSD.h"
#include "lldb/Register/RISCV/Schema.h"
#include <machine/reg.h>
#include <sys/types.h>
static_assert(offsetof(struct reg, r_sepc) == 31 * 8);

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  RegisterLayout layout =
      llvm::cantFail(registers::riscv::openbsd::CreateLayout(llvm::cantFail(
          registers::riscv::CreateSchema({registers::riscv::XLEN::RV64,
                                          registers::riscv::eRegsetMaskFP}))));
  return std::make_unique<NativeRegisterContextOpenBSD>(
      native_thread, target_arch, std::move(layout), sizeof(struct reg),
      sizeof(struct fpreg));
}
#endif
