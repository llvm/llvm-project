//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file declares the top-level interfaces for the PISA target.
///
//===----------------------------------------------------------------------===//

#ifndef LLVM_LIB_TARGET_PISA_PISA_H
#define LLVM_LIB_TARGET_PISA_PISA_H

#include "MCTargetDesc/PISAMCTargetDesc.h"
#include "PISADefines.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineFunctionProperties.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/IR/PassManager.h"
#include "llvm/Target/TargetMachine.h"

namespace llvm {
class ImmutablePass;
class InstructionSelector;
class RegisterBankInfo;
class PISASubtarget;
class PISATargetMachine;

class PISALegalizeCallsPass
    : public RequiredPassInfoMixin<PISALegalizeCallsPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &);
};

ModulePass *createPISALegalizeCallsLegacyPass();

class PISAVerifierPass : public RequiredPassInfoMixin<PISAVerifierPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &);
};

ModulePass *createPISAVerifierLegacyPass();

class PISAKernelByValArgsLoweringPass
    : public RequiredPassInfoMixin<PISAKernelByValArgsLoweringPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &);
};

ModulePass *createPISAKernelByValArgsLoweringLegacyPass();

class PISAPropagateNullPointersPass
    : public RequiredPassInfoMixin<PISAPropagateNullPointersPass> {
public:
  PreservedAnalyses run(Module &M, ModuleAnalysisManager &);
};

ModulePass *createPISAPropagateNullPointersLegacyPass();

class PISAExpandIntrinsicsPass
    : public RequiredPassInfoMixin<PISAExpandIntrinsicsPass> {
  const PISATargetMachine &TM;

public:
  PISAExpandIntrinsicsPass(const PISATargetMachine &TM) : TM(TM) {}
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);
};

FunctionPass *createPISAExpandIntrinsicsLegacyPass();

class PISAEmitIntrinsicsPass
    : public RequiredPassInfoMixin<PISAEmitIntrinsicsPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &);
};

FunctionPass *createPISAEmitIntrinsicsLegacyPass();

class PISALegalizeSubregAccessPass
    : public RequiredPassInfoMixin<PISALegalizeSubregAccessPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

FunctionPass *createPISALegalizeSubregAccessLegacyPass();

class PISAOptimizeSubregAccessPass
    : public OptionalPassInfoMixin<PISAOptimizeSubregAccessPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

FunctionPass *createPISAOptimizeSubregAccessLegacyPass();

class PISAOptimizeRedundantCopiesPass
    : public OptionalPassInfoMixin<PISAOptimizeRedundantCopiesPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

FunctionPass *createPISAOptimizeRedundantCopiesLegacyPass();

class PISAInsertLifetimeStartPass
    : public OptionalPassInfoMixin<PISAInsertLifetimeStartPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);
};

FunctionPass *createPISAInsertLifetimeStartLegacyPass();

class PISAMarkConvergentNoMergePass
    : public RequiredPassInfoMixin<PISAMarkConvergentNoMergePass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

FunctionPass *createPISAMarkConvergentNoMergeLegacyPass();

class PISAPreLegalizerCombinerPass
    : public RequiredPassInfoMixin<PISAPreLegalizerCombinerPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

FunctionPass *createPISAPreLegalizerCombinerLegacyPass();

class PISAPostLegalizerCombinerPass
    : public RequiredPassInfoMixin<PISAPostLegalizerCombinerPass> {
public:
  PreservedAnalyses run(MachineFunction &MF,
                        MachineFunctionAnalysisManager &MFAM);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA().setLegalized();
  }
};

FunctionPass *createPISAPostLegalizerCombinerLegacyPass();

class PISAReplaceIntrinsicsPass
    : public RequiredPassInfoMixin<PISAReplaceIntrinsicsPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

FunctionPass *createPISAReplaceIntrinsicsLegacyPass();

class PISALegalizePredicatesPass
    : public OptionalPassInfoMixin<PISALegalizePredicatesPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);

  MachineFunctionProperties getRequiredProperties() const {
    return MachineFunctionProperties().setIsSSA();
  }
};

MachineFunctionPass *createPISALegalizePredicatesLegacyPass();

class PISACacheHintSelectorPass
    : public RequiredPassInfoMixin<PISACacheHintSelectorPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

MachineFunctionPass *createPISACacheHintSelectorLegacyPass();

class PISAScopeSelectorPass
    : public RequiredPassInfoMixin<PISAScopeSelectorPass> {
public:
  PreservedAnalyses run(MachineFunction &MF, MachineFunctionAnalysisManager &);
};

MachineFunctionPass *createPISAScopeSelectorLegacyPass();

InstructionSelector *
createPISAInstructionSelector(const PISATargetMachine &TM,
                              const PISASubtarget &Subtarget,
                              const RegisterBankInfo &RBI);

class PISALayoutPass : public RequiredPassInfoMixin<PISALayoutPass> {
public:
  PreservedAnalyses run(Function &F, FunctionAnalysisManager &FAM);
};

FunctionPass *createPISALayoutLegacyPass();

void initializePISACacheHintSelectorLegacyPass(PassRegistry &);
void initializePISAEmitIntrinsicsLegacyPass(PassRegistry &);
void initializePISAExpandIntrinsicsLegacyPass(PassRegistry &);
void initializePISAInsertLifetimeStartLegacyPass(PassRegistry &);
void initializePISAKernelByValArgsLoweringLegacyPass(PassRegistry &);
void initializePISALegalizeCallsLegacyPass(PassRegistry &);
void initializePISALegalizeSubregAccessLegacyPass(PassRegistry &);
void initializePISAMarkConvergentNoMergeLegacyPass(PassRegistry &);
void initializePISAOptimizeRedundantCopiesLegacyPass(PassRegistry &);
void initializePISAOptimizeSubregAccessLegacyPass(PassRegistry &);
void initializePISALegalizePredicatesLegacyPass(PassRegistry &);
void initializePISAPostLegalizerCombinerLegacyPass(PassRegistry &);
void initializePISAPreLegalizerCombinerLegacyPass(PassRegistry &);
void initializePISAPropagateNullPointersLegacyPass(PassRegistry &);
void initializePISAReplaceIntrinsicsLegacyPass(PassRegistry &);
void initializePISAScopeSelectorLegacyPass(PassRegistry &);
void initializePISAVerifierLegacyPass(PassRegistry &);
void initializePISALayoutLegacyPass(PassRegistry &);

namespace PISA {
LLVM_READONLY int16_t getNamedOperandIdx(uint16_t Opcode, uint16_t NamedIdx);
} // namespace PISA
} // namespace llvm

#endif // LLVM_LIB_TARGET_PISA_PISA_H
