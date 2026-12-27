//===-- RISCVCallingConv.h - RISC-V Custom CC Routines ----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the custom routines for the RISC-V Calling Convention.
//
//===----------------------------------------------------------------------===//

#include "MCTargetDesc/RISCVBaseInfo.h"
#include "llvm/CodeGen/CallingConvLower.h"
#include "llvm/IR/Function.h"

namespace llvm {

/// This is used for assigining arguments to locations when making calls.
CCAssignFn CC_RISCV;

/// This is used for assigning return values to locations when making calls.
CCAssignFn RetCC_RISCV;

/// Return the call preserved mask of a preserve_mostcc callee, which does
/// not preserve the registers it uses to return a value (\p RetLocs).
const uint32_t *getPreserveMostCallPreservedMask(MachineFunction &MF,
                                                 ArrayRef<CCValAssign> RetLocs);

class RISCVSubtarget;

namespace RISCV {

ArrayRef<MCPhysReg> getArgGPRs(const RISCVSubtarget &STI);
/// The GPRs used for passing the arguments of a function with calling
/// convention \p CC, in allocation order.
ArrayRef<MCPhysReg> getArgGPRs(const RISCVSubtarget &STI, CallingConv::ID CC,
                               bool IsVarArg);
ArrayRef<MCPhysReg> getArgFPRs(const RISCVSubtarget &STI);
ArrayRef<MCPhysReg> getArgVRs(const RISCVSubtarget &STI);

} // end namespace RISCV

void checkRISCVStateCall(const Function &Caller, const GlobalValue *Callee);
void checkRISCVStateCall(const Function &Caller, StringRef CalleeName);

} // end namespace llvm
