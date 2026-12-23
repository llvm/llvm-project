//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTELFCORE_RISCV32_H
#define LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTELFCORE_RISCV32_H

#include "Plugins/Process/elf-core/RegisterUtilities.h"
#include "lldb/Target/ThreadRegisterContext.h"

namespace lldb_private {
llvm::Expected<std::unique_ptr<ThreadRegisterContext>>
CreateRISCV32CoreContext(Thread &thread, const ArchSpec &arch,
                         const DataExtractor &gpregset,
                         llvm::ArrayRef<CoreNote> notes);
} // namespace lldb_private

#endif // LLDB_SOURCE_PLUGINS_PROCESS_ELF_CORE_REGISTERCONTEXTELFCORE_RISCV32_H
