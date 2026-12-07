//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PISA.h"
#include "PISAAsmPrinter.h"
#include "PISATargetMachine.h"
#include "llvm/CodeGen/AtomicExpand.h"
#include "llvm/CodeGen/GCMetadata.h"
#include "llvm/CodeGen/GlobalISel/IRTranslator.h"
#include "llvm/CodeGen/GlobalISel/InstructionSelect.h"
#include "llvm/CodeGen/GlobalISel/Legalizer.h"
#include "llvm/CodeGen/GlobalISel/RegBankSelect.h"
#include "llvm/CodeGen/LiveDebugValuesPass.h"
#include "llvm/CodeGen/LiveRangeShrink.h"
#include "llvm/CodeGen/MachineBlockPlacement.h"
#include "llvm/CodeGen/MachineCSE.h"
#include "llvm/CodeGen/PEI.h"
#include "llvm/CodeGen/ProcessImplicitDefs.h"
#include "llvm/CodeGen/ShadowStackGCLowering.h"
#include "llvm/CodeGen/TailDuplication.h"
#include "llvm/CodeGen/XRayInstrumentation.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/Passes/CodeGenPassBuilder.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Target/CGPassBuilderOption.h"
#include "llvm/Transforms/Vectorize/LoadStoreVectorizer.h"

using namespace llvm;

extern cl::opt<bool> EnableLoadStoreVectorizer;

namespace {

class PISACodeGenPassBuilder : public CodeGenPassBuilder {
  using Base = CodeGenPassBuilder;

  PISATargetMachine &getTM() const {
    return static_cast<PISATargetMachine &>(TM);
  }

public:
  explicit PISACodeGenPassBuilder(PISATargetMachine &TM,
                                  const CGPassBuilderOption &Opts,
                                  PassInstrumentationCallbacks *PIC)
      : CodeGenPassBuilder(TM, Opts, PIC) {
    disablePass<GCLoweringPass, ShadowStackGCLoweringPass,
                XRayInstrumentationPass>();
  }

protected:
  void addIRPasses(PassManagerWrapper &PMW) override;
  void addISelPrepare(PassManagerWrapper &PMW) override;
  Error addIRTranslator(PassManagerWrapper &PMW) override;
  void addPreLegalizeMachineIR(PassManagerWrapper &PMW) override;
  Error addLegalizeMachineIR(PassManagerWrapper &PMW) override;
  void addPreRegBankSelect(PassManagerWrapper &PMW) override;
  Error addRegBankSelect(PassManagerWrapper &PMW) override;
  Error addGlobalInstructionSelect(PassManagerWrapper &PMW) override;
  void addPreRegAlloc(PassManagerWrapper &PMW) override;
  void addPostRegAlloc(PassManagerWrapper &PMW) override;
  void addPreEmitPass(PassManagerWrapper &PMW) override;
  void addAsmPrinterBegin(PassManagerWrapper &PMW) override;
  void addAsmPrinter(PassManagerWrapper &PMW) override;
  void addAsmPrinterEnd(PassManagerWrapper &PMW) override;
};

} // namespace

void PISACodeGenPassBuilder::addIRPasses(PassManagerWrapper &PMW) {
  flushFPMsToMPM(PMW);
  addModulePass(PISAVerifierPass(), PMW);

  // Legalize atomics with LLVM's AtomicExpandPass, driven by the
  // PISATargetLowering atomic hooks, before the standard IR transformation
  // passes.
  addFunctionPass(AtomicExpandPass(getTM()), PMW);

  Base::addIRPasses(PMW);

  flushFPMsToMPM(PMW);
  addModulePass(PISAPropagateNullPointersPass(), PMW);
  addModulePass(PISAKernelByValArgsLoweringPass(), PMW);
  addFunctionPass(PISAExpandIntrinsicsPass(getTM()), PMW);
  flushFPMsToMPM(PMW);
  addModulePass(PISALegalizeCallsPass(), PMW);

  if ((getOptLevel() != CodeGenOptLevel::None) && EnableLoadStoreVectorizer)
    addFunctionPass(LoadStoreVectorizerPass(), PMW);

  // A temporary solution to prevent divergent barrier calls.
  addFunctionPass(PISALayoutPass(), PMW);

  // Disable post-RA passes not desired by PISA.
  disablePass<PrologEpilogInserterPass, TailDuplicatePass,
              LiveDebugValuesPass>();
}

void PISACodeGenPassBuilder::addISelPrepare(PassManagerWrapper &PMW) {
  addFunctionPass(PISAEmitIntrinsicsPass(), PMW);
  Base::addISelPrepare(PMW);
}

Error PISACodeGenPassBuilder::addIRTranslator(PassManagerWrapper &PMW) {
  addMachineFunctionPass(IRTranslatorPass(getOptLevel()), PMW);
  addMachineFunctionPass(PISAReplaceIntrinsicsPass(), PMW);
  return Error::success();
}

void PISACodeGenPassBuilder::addPreLegalizeMachineIR(PassManagerWrapper &PMW) {
  if (getOptLevel() != CodeGenOptLevel::None) {
    addMachineFunctionPass(PISALegalizePredicatesPass(), PMW);
    addMachineFunctionPass(PISAPreLegalizerCombinerPass(), PMW);
  }
}

Error PISACodeGenPassBuilder::addLegalizeMachineIR(PassManagerWrapper &PMW) {
  addMachineFunctionPass(LegalizerPass(), PMW);
  return Error::success();
}

void PISACodeGenPassBuilder::addPreRegBankSelect(PassManagerWrapper &PMW) {
  if (getOptLevel() != CodeGenOptLevel::None) {
    addMachineFunctionPass(MachineCSEPass(), PMW);
    addMachineFunctionPass(PISAPostLegalizerCombinerPass(), PMW);
  }
}

Error PISACodeGenPassBuilder::addRegBankSelect(PassManagerWrapper &PMW) {
  addMachineFunctionPass(RegBankSelectPass(), PMW);
  return Error::success();
}

Error PISACodeGenPassBuilder::addGlobalInstructionSelect(
    PassManagerWrapper &PMW) {
  // The MachineCSE pass doesn't detect common subexpressions on instructions
  // using IMPLICIT_DEF instructions. These are sometimes inserted by
  // InstructionSelect, so we run MachineCSE before that to ensure good CSE.
  if (getOptLevel() != CodeGenOptLevel::None)
    addMachineFunctionPass(MachineCSEPass(), PMW);

  addMachineFunctionPass(InstructionSelectPass(getOptLevel()), PMW);
  addMachineFunctionPass(PISAScopeSelectorPass(), PMW);
  addMachineFunctionPass(PISACacheHintSelectorPass(), PMW);
  // G_BUILD_VECTOR will produce IMPLICIT_DEFS that must be removed.
  if (getOptLevel() == CodeGenOptLevel::None)
    addMachineFunctionPass(ProcessImplicitDefsPass(), PMW);

  return Error::success();
}

void PISACodeGenPassBuilder::addPreRegAlloc(PassManagerWrapper &PMW) {
  if (getOptLevel() != CodeGenOptLevel::None)
    addMachineFunctionPass(LiveRangeShrinkPass(), PMW);
}

void PISACodeGenPassBuilder::addPostRegAlloc(PassManagerWrapper &PMW) {
  addMachineFunctionPass(PISALegalizeSubregAccessPass(), PMW);
  if (getOptLevel() != CodeGenOptLevel::None) {
    addMachineFunctionPass(PISAOptimizeSubregAccessPass(), PMW);
    addMachineFunctionPass(PISAOptimizeRedundantCopiesPass(), PMW);
  }
  addMachineFunctionPass(PISAMarkConvergentNoMergePass(), PMW);
  // The machine block placement pass is able to rearrange blocks in a way that
  // breaks control flow for kernels with disabled IFP.
  disablePass<MachineBlockPlacementPass>();
}

void PISACodeGenPassBuilder::addPreEmitPass(PassManagerWrapper &PMW) {
  // The lifetime.start marker names a *post-coalescing* virtual register, so it
  // must run after Register Coalescer and PISAOptimizeRedundantCopies.
  if (getOptLevel() != CodeGenOptLevel::None)
    addMachineFunctionPass(PISAInsertLifetimeStartPass(), PMW);
}

void PISACodeGenPassBuilder::addAsmPrinterBegin(PassManagerWrapper &PMW) {
  addModulePass(PISAAsmPrinterBeginPass(), PMW, /*Force=*/true);
}

void PISACodeGenPassBuilder::addAsmPrinter(PassManagerWrapper &PMW) {
  addMachineFunctionPass(PISAAsmPrinterPass(), PMW);
}

void PISACodeGenPassBuilder::addAsmPrinterEnd(PassManagerWrapper &PMW) {
  addModulePass(PISAAsmPrinterEndPass(), PMW, /*Force=*/true);
}

void PISATargetMachine::registerPassBuilderCallbacks(PassBuilder &PB){
#define GET_PASS_REGISTRY "PISAPassRegistry.def"
#include "llvm/Passes/TargetPassRegistry.inc"
}

Error PISATargetMachine::buildCodeGenPipeline(
    ModulePassManager &MPM, ModuleAnalysisManager &MAM, raw_pwrite_stream &Out,
    raw_pwrite_stream *DwoOut, CodeGenFileType FileType,
    const CGPassBuilderOption &Opt, MCContext &Ctx,
    PassInstrumentationCallbacks *PIC) {
  auto CGPB = PISACodeGenPassBuilder(*this, Opt, PIC);
  return CGPB.buildPipeline(MPM, MAM, Out, DwoOut, FileType, Ctx);
}
