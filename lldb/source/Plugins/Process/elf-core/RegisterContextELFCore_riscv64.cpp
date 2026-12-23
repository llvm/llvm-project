//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "RegisterContextELFCore_riscv64.h"

#include "ELFCoreRegisterContext.h"
#include "Plugins/Register/Core/ThreadRegisterContextCore.h"
#include "lldb/Register/RISCV/FreeBSD.h"
#include "lldb/Register/RISCV/Linux.h"
#include "lldb/Register/RISCV/OpenBSD.h"
#include "lldb/Register/RISCV/Schema.h"

using namespace lldb_private;

llvm::Expected<std::unique_ptr<ThreadRegisterContext>>
lldb_private::CreateRISCV64CoreContext(Thread &thread, const ArchSpec &arch,
                                       const DataExtractor &gpregset,
                                       llvm::ArrayRef<CoreNote> notes) {
  if (!arch.GetTriple().isOSLinux() && !arch.GetTriple().isOSOpenBSD() &&
      !arch.GetTriple().isOSFreeBSD())
    return llvm::createStringError("unsupported OS for RISC-V64 ELF registers");
  DataExtractor fpregset = getRegset(notes, arch.GetTriple(), FPR_Desc);
  using namespace registers::riscv;
  // FreeBSD saves a complete struct fpreg. Linux and OpenBSD can expose
  // a prefix of complete registers in a shorter note.
  const size_t min_fp_size = arch.GetTriple().isOSFreeBSD()
                                 ? registers::riscv::freebsd::FPRSize
                                 : sizeof(uint64_t);
  auto schema =
      CreateSchema({XLEN::RV64, fpregset.GetByteSize() >= min_fp_size
                                    ? registers::riscv::eRegsetMaskFP
                                    : registers::riscv::eRegsetMaskDefault});
  if (!schema)
    return schema.takeError();
  auto create_layout =
      arch.GetTriple().isOSFreeBSD()   ? registers::riscv::freebsd::CreateLayout
      : arch.GetTriple().isOSOpenBSD() ? registers::riscv::openbsd::CreateLayout
                                       : registers::riscv::linux_::CreateLayout;
  auto layout = create_layout(*schema);
  if (!layout)
    return layout.takeError();
  ELFCoreRegisterContext::Buffer buffers[] = {
      {registers::riscv::buffer::GPR, gpregset},
      {registers::riscv::buffer::FPR, fpregset}};
  // A partial FP note can hold a prefix of complete registers. Keep
  // the note bounds so reads crossing its end still report unavailable.
  auto active =
      llvm::ArrayRef(buffers).take_front((*schema)->Find(id::FCSR) ? 2 : 1);
  auto values =
      std::make_unique<ELFCoreRegisterContext>(std::move(*layout), active);
  return std::make_unique<ThreadRegisterContextCore>(thread, std::move(values));
}
