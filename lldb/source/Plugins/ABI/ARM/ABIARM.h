//===-- ARM.h -------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef LLDB_SOURCE_PLUGINS_ABI_ARM_ABIARM_H
#define LLDB_SOURCE_PLUGINS_ABI_ARM_ABIARM_H

#include "lldb/Target/ABI.h"

class ABIARM : public lldb_private::ABI {
public:
  static void Initialize();
  static void Terminate();

  void
  AugmentRegisterInfo(std::vector<lldb_private::ParsedRegister> &regs) override;

protected:
  using ABI::ABI;
};
#endif
