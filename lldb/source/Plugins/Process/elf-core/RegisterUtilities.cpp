//===-- RegisterUtilities.cpp ---------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "lldb/Register/X86_32/Linux.h"
#include "lldb/Register/ARM32/Linux.h"
#include "lldb/Register/ARM64/Linux.h"
#include "lldb/Register/LoongArch/Linux.h"
#include "lldb/Register/PPC64/Linux.h"
#include "lldb/Register/RISCV/Linux.h"
#include "lldb/Register/RegisterValue.h"
#include "lldb/Register/S390X/Linux.h"
#include "lldb/Register/X86_64/Linux.h"
#include "lldb/Utility/Status.h"
#include "llvm/ADT/STLExtras.h"
#include <optional>

using namespace lldb_private;

llvm::Expected<DataExtractor>
lldb_private::ExtractLinuxGPR(const DataExtractor &status, size_t header_size,
                              llvm::Triple::ArchType machine) {
  using namespace registers;
  size_t size;
  switch (machine) {
  case llvm::Triple::x86:
    // ELF i386 cores have 17 32-bit slots even on an x86-64 host.
    size = x86_32::linux_::GPRSize;
    break;
  case llvm::Triple::x86_64:
    size = x86_64::linux_::GPRSize;
    break;
  case llvm::Triple::arm:
  case llvm::Triple::armeb:
    size = arm32::linux_::GPRSize;
    break;
  case llvm::Triple::aarch64:
  case llvm::Triple::aarch64_be:
    size = arm64::linux_::GPRSize;
    break;
  case llvm::Triple::loongarch64:
    size = loongarch::linux_::GPRSize;
    break;
  case llvm::Triple::ppc64le:
    size = ppc64::linux_::GPRSize;
    break;
  case llvm::Triple::riscv32:
    // Bare-metal RV32 uses a Linux-style status prefix followed by PC
    // and x1 through x31. The architectural zero has no saved bytes.
    size = 32 * 4;
    break;
  case llvm::Triple::riscv64:
    size = riscv::linux_::GPRSize;
    break;
  case llvm::Triple::systemz:
    size = s390x::linux_::GPRSize;
    break;
  default:
    // Keep thread discovery working for targets without a register decoder.
    // There is no known pr_reg format to expose for these machines.
    return DataExtractor();
  }
  // RISC-V cores can contain just a prefix of pr_reg. DataExtractor clips
  // the view to the note, and the reader checks each register's full range.
  const bool allow_partial =
      machine == llvm::Triple::riscv32 || machine == llvm::Triple::riscv64;
  if (status.GetByteSize() < header_size ||
      (!allow_partial && status.GetByteSize() - header_size < size))
    return llvm::createStringError("truncated Linux NT_PRSTATUS register set");
  return DataExtractor(status, header_size, size);
}

DataExtractor lldb_private::getRegset(llvm::ArrayRef<CoreNote> notes,
                                      const llvm::Triple &triple,
                                      llvm::ArrayRef<RegsetDesc> rules) {
  const RegsetDesc *rule = nullptr;
  for (const auto &candidate : rules) {
    if (candidate.OS != triple.getOS())
      continue;
    if (candidate.Arch == triple.getArch()) {
      rule = &candidate;
      break;
    }
    if (!rule && candidate.Arch == llvm::Triple::UnknownArch)
      rule = &candidate;
  }
  if (!rule)
    return {};

  auto find = [&](uint32_t type) -> const CoreNote * {
    auto it = llvm::find_if(
        notes, [=](const CoreNote &note) { return note.info.n_type == type; });
    return it == notes.end() ? nullptr : &*it;
  };
  if (const auto *note = find(rule->Note))
    return DataExtractor(note->data);
  if (rule->CompatibleNote)
    if (const auto *note = find(*rule->CompatibleNote))
      return DataExtractor(note->data);
  return {};
}

bool lldb_private::ReadRegisterFromNote(const DataExtractor &note,
                                        lldb::offset_t offset, uint32_t size,
                                        const RegisterInfo &reg_info,
                                        RegisterValue &value) {
  const uint8_t *src = note.PeekData(offset, size);
  if (!src)
    return false;
  Status error;
  value.SetFromMemoryData(reg_info, src, size, lldb::eByteOrderLittle, error);
  return error.Success();
}
