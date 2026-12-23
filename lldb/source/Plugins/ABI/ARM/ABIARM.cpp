//===-- ARM.h -------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "ABIARM.h"
#include "ABIMacOSX_arm.h"
#include "ABISysV_arm.h"
#include "lldb/Core/PluginManager.h"
#include "lldb/Register/ARM32/DWARF.h"
#include "lldb/Register/ARM32/Schema.h"
#include "lldb/Register/ParsedRegister.h"
#include "llvm/ADT/StringSwitch.h"

using namespace lldb_private;

LLDB_PLUGIN_DEFINE(ABIARM)

void ABIARM::Initialize() {
  ABISysV_arm::Initialize();
  ABIMacOSX_arm::Initialize();
}

void ABIARM::Terminate() {
  ABISysV_arm::Terminate();
  ABIMacOSX_arm::Terminate();
}

// Banked registers can be named by bare-metal stubs, but are not part of
// the ordinary user-mode schema. They have DWARF numbers only.
static uint32_t BankedRegisterNumber(llvm::StringRef name) {
  namespace dwarf = registers::arm32::dwarf;
  return llvm::StringSwitch<uint32_t>(name)
      .Case("r8_usr", dwarf::r8_usr)
      .Case("r9_usr", dwarf::r9_usr)
      .Case("r10_usr", dwarf::r10_usr)
      .Case("r11_usr", dwarf::r11_usr)
      .Case("r12_usr", dwarf::r12_usr)
      .Cases({"r13_usr", "sp_usr"}, dwarf::r13_usr)
      .Cases({"r14_usr", "lr_usr"}, dwarf::r14_usr)
      .Case("r8_fiq", dwarf::r8_fiq)
      .Case("r9_fiq", dwarf::r9_fiq)
      .Case("r10_fiq", dwarf::r10_fiq)
      .Case("r11_fiq", dwarf::r11_fiq)
      .Case("r12_fiq", dwarf::r12_fiq)
      .Cases({"r13_fiq", "sp_fiq"}, dwarf::r13_fiq)
      .Cases({"r14_fiq", "lr_fiq"}, dwarf::r14_fiq)
      .Cases({"r13_irq", "sp_irq"}, dwarf::r13_irq)
      .Cases({"r14_irq", "lr_irq"}, dwarf::r14_irq)
      .Cases({"r13_abt", "sp_abt"}, dwarf::r13_abt)
      .Cases({"r14_abt", "lr_abt"}, dwarf::r14_abt)
      .Cases({"r13_und", "sp_und"}, dwarf::r13_und)
      .Cases({"r14_und", "lr_und"}, dwarf::r14_und)
      .Cases({"r13_svc", "sp_svc"}, dwarf::r13_svc)
      .Cases({"r14_svc", "lr_svc"}, dwarf::r14_svc)
      .Default(LLDB_INVALID_REGNUM);
}

void ABIARM::AugmentRegisterInfo(std::vector<ParsedRegister> &regs) {
  static const auto schema = llvm::cantFail(registers::arm32::CreateSchema());
  for (auto &info : regs) {
    if (info.regnum_ehframe != LLDB_INVALID_REGNUM &&
        info.regnum_dwarf != LLDB_INVALID_REGNUM)
      continue;
    const auto *reg = schema->Find(info.name);
    if (!reg) {
      if (info.regnum_dwarf == LLDB_INVALID_REGNUM)
        info.regnum_dwarf = BankedRegisterNumber(info.name);
      continue;
    }
    // Both ARM ABI plugins have historically augmented remote descriptions
    // with r7 as the frame pointer. The user-mode schema defaults to r11.
    const bool needs_role = info.regnum_generic == LLDB_INVALID_REGNUM;
    info.FillMissingNumbers(*reg);
    if (needs_role && reg->name == "r7")
      info.regnum_generic = LLDB_REGNUM_GENERIC_FP;
    else if (needs_role && reg->name == "r11")
      info.regnum_generic = LLDB_INVALID_REGNUM;
  }
}
