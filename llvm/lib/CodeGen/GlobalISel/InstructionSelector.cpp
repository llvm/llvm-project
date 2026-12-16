//===- llvm/CodeGen/GlobalISel/InstructionSelector.cpp --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/GlobalISel/InstructionSelector.h"
#include "llvm/CodeGen/GlobalISel/MachineIRBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/RegisterBankInfo.h"
#include "llvm/CodeGen/TargetOpcodes.h"
#include <iterator>

namespace llvm {

// vtable anchor
InstructionSelector::~InstructionSelector() = default;

void InstructionSelector::renderFrameIndex(MachineInstrBuilder &MIB,
                                           const MachineInstr &MI,
                                           int OpIdx) const {
  assert(MI.getOpcode() == TargetOpcode::G_FRAME_INDEX && OpIdx == -1 &&
         "Expected G_FRAME_INDEX");
  MIB.add(MI.getOperand(1));
}

bool InstructionSelector::constrainToRegisterBank(
    MachineInstr &I, const RegisterBankInfo &RBI, const RegisterBank &RB,
    function_ref<bool(MachineInstr &)> SelectDefCopy) {
  MachineRegisterInfo &MRI = I.getMF()->getRegInfo();
  const TargetRegisterInfo &TRI = *MRI.getTargetRegisterInfo();
  MachineIRBuilder Builder(I);

  for (MachineOperand &Op : I.explicit_operands()) {
    if (!Op.isReg())
      continue;
    Register Reg = Op.getReg();
    LLT Ty = MRI.getType(Reg);
    if (!Ty.isValid() || RBI.getRegBank(Reg, MRI, TRI) == &RB)
      continue;

    Register Tmp = MRI.createGenericVirtualRegister(Ty);
    MRI.setRegBank(Tmp, RB);
    Op.setReg(Tmp);
    if (Op.isUse()) {
      Builder.buildCopy(Tmp, Reg);
      continue;
    }

    // The reverse selection walk has already passed the insertion point.
    Builder.setInsertPt(*I.getParent(), std::next(I.getIterator()));
    auto Copy = Builder.buildCopy(Reg, Tmp);
    Builder.setInstr(I);
    if (!SelectDefCopy(*Copy))
      return false;
  }
  return true;
}

} // namespace llvm
