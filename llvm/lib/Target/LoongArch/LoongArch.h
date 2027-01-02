//===-- LoongArch.h - Top-level interface for LoongArch ---------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains the entry points for global functions defined in the LLVM
// LoongArch back-end.
//
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_LOONGARCH_LOONGARCH_H
#define LLVM_LIB_TARGET_LOONGARCH_LOONGARCH_H

#include "MCTargetDesc/LoongArchBaseInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineFunctionAnalysisManager.h"
#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/SelectionDAGISel.h"
#include "llvm/IR/Analysis.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Target/TargetMachine.h"

namespace llvm {
class AsmPrinter;
class FunctionPass;
class LoongArchTargetMachine;
class MCInst;
class MCOperand;
class MachineInstr;
class MachineOperand;
class PassRegistry;

bool lowerLoongArchMachineInstrToMCInst(const MachineInstr *MI, MCInst &OutMI,
                                        AsmPrinter &AP);
bool lowerLoongArchMachineOperandToMCOperand(const MachineOperand &MO,
                                             MCOperand &MCOp,
                                             const AsmPrinter &AP);

class LoongArchAvoidStoreForwardingBlocksPass
    : public OptionalPassInfoMixin<LoongArchAvoidStoreForwardingBlocksPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchAvoidStoreForwardingBlocksLegacyPass();

class LoongArchDeadRegisterDefinitionsPass
    : public OptionalPassInfoMixin<LoongArchDeadRegisterDefinitionsPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

FunctionPass *createLoongArchDeadRegisterDefinitionsLegacyPass();

class LoongArchFoldMemOffsetPass
    : public OptionalPassInfoMixin<LoongArchFoldMemOffsetPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchFoldMemOffsetLegacyPass();

class LoongArchExpandAtomicPseudoPass
    : public RequiredPassInfoMixin<LoongArchExpandAtomicPseudoPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setNoVRegs();
  }
};

FunctionPass *createLoongArchExpandAtomicPseudoLegacyPass();

class LoongArchISelDAGToDAGPass : public SelectionDAGISelPass {
public:
  LoongArchISelDAGToDAGPass(LoongArchTargetMachine &TM,
                            CodeGenOptLevel OptLevel);
};

FunctionPass *createLoongArchISelDagLegacyPass(LoongArchTargetMachine &TM,
                                               CodeGenOptLevel OptLevel);

class LoongArchMemoryBarrierOptPass
    : public OptionalPassInfoMixin<LoongArchMemoryBarrierOptPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

FunctionPass *createLoongArchMemoryBarrierOptLegacyPass();

class LoongArchMergeBaseOffsetPass
    : public OptionalPassInfoMixin<LoongArchMergeBaseOffsetPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchMergeBaseOffsetLegacyPass();

class LoongArchOptWInstrsPass
    : public OptionalPassInfoMixin<LoongArchOptWInstrsPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchOptWInstrsLegacyPass();

class LoongArchPreRAExpandPseudoPass
    : public RequiredPassInfoMixin<LoongArchPreRAExpandPseudoPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchPreRAExpandPseudoLegacyPass();

class LoongArchExpandPseudoPass
    : public RequiredPassInfoMixin<LoongArchExpandPseudoPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setNoVRegs();
  }
};

FunctionPass *createLoongArchExpandPseudoLegacyPass();

class LoongArchLateBranchOptPass
    : public OptionalPassInfoMixin<LoongArchLateBranchOptPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

FunctionPass *createLoongArchLateBranchOptLegacyPass();

class LoongArchPostRAFoldLoadOffsetPass
    : public OptionalPassInfoMixin<LoongArchPostRAFoldLoadOffsetPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setNoVRegs();
  }
};

FunctionPass *createLoongArchPostRAFoldLoadOffsetLegacyPass();

class LoongArchEliminateShamtMaskPass
    : public OptionalPassInfoMixin<LoongArchEliminateShamtMaskPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createLoongArchEliminateShamtMaskLegacyPass();

void initializeLoongArchAsmPrinterPass(PassRegistry &);
void initializeLoongArchAvoidSFBLegacyPass(PassRegistry &);
void initializeLoongArchDAGToDAGISelLegacyPass(PassRegistry &);
void initializeLoongArchDeadRegisterDefinitionsLegacyPass(PassRegistry &);
void initializeLoongArchFoldMemOffsetLegacyPass(PassRegistry &);
void initializeLoongArchExpandAtomicPseudoLegacyPass(PassRegistry &);
void initializeLoongArchMemoryBarrierOptLegacyPass(PassRegistry &);
void initializeLoongArchMergeBaseOffsetLegacyPass(PassRegistry &);
void initializeLoongArchOptWInstrsLegacyPass(PassRegistry &);
void initializeLoongArchPreRAExpandPseudoLegacyPass(PassRegistry &);
void initializeLoongArchExpandPseudoLegacyPass(PassRegistry &);
void initializeLoongArchLateBranchOptLegacyPass(PassRegistry &);
void initializeLoongArchPostRAFoldLoadOffsetLegacyPass(PassRegistry &);
void initializeLoongArchEliminateShamtMaskLegacyPass(PassRegistry &);
} // end namespace llvm

#endif // LLVM_LIB_TARGET_LOONGARCH_LOONGARCH_H
