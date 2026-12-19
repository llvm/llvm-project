//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#if defined(__i386__) || defined(__x86_64__)

#include "NativeRegisterContextOpenBSD.h"
#include "lldb/Register/X86_32/OpenBSD.h"
#include "lldb/Register/X86_64/OpenBSD.h"
#include <machine/reg.h>
#include <sys/types.h>
#ifdef __x86_64__
namespace HostLayout = lldb_private::registers::x86_64::openbsd;
using HostFP = struct fpreg;
#else
namespace HostLayout = lldb_private::registers::x86_32::openbsd;
using HostFP = struct xmmregs;
#endif

using namespace lldb_private;
using namespace lldb_private::process_openbsd;

std::unique_ptr<NativeRegisterContextOpenBSD>
NativeRegisterContextOpenBSD::CreateHostNativeRegisterContextOpenBSD(
    const ArchSpec &target_arch, NativeThreadProtocol &native_thread) {
  RegisterLayout layout = llvm::cantFail(
      HostLayout::CreateLayout({registers::x86::TagWordView::Full,
                                registers::x86::Presentation::Native}));
  return std::make_unique<NativeRegisterContextOpenBSD>(
      native_thread, target_arch, std::move(layout), sizeof(struct reg),
      sizeof(HostFP));
}
#endif
