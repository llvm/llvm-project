//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "PPC.h"
#include "PPCAsmPrinter.h"
#include "PPCTargetMachine.h"
#include "llvm/ADT/BoolOrDefault.h"
#include "llvm/CodeGen/AtomicExpand.h"
#include "llvm/CodeGen/DeadMachineInstructionElim.h"
#include "llvm/CodeGen/EarlyIfConversion.h"
#include "llvm/CodeGen/GlobalISel/IRTranslator.h"
#include "llvm/CodeGen/GlobalISel/InstructionSelect.h"
#include "llvm/CodeGen/GlobalISel/Legalizer.h"
#include "llvm/CodeGen/GlobalISel/RegBankSelect.h"
#include "llvm/CodeGen/GlobalMerge.h"
#include "llvm/CodeGen/HardwareLoops.h"
#include "llvm/CodeGen/IfConversion.h"
#include "llvm/CodeGen/MachineCombiner.h"
#include "llvm/IR/PassInstrumentation.h"
#include "llvm/Passes/CodeGenPassBuilder.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Target/CGPassBuilderOption.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/LICM.h"
#include "llvm/Transforms/Scalar/LoopDataPrefetch.h"
#include "llvm/Transforms/Scalar/LoopPassManager.h"
#include "llvm/Transforms/Scalar/SeparateConstOffsetFromGEP.h"

using namespace llvm;

namespace {

class PPCCodeGenPassBuilder : public CodeGenPassBuilder {
  using Base = CodeGenPassBuilder;

  PPCTargetMachine &getTM() const {
    return static_cast<PPCTargetMachine &>(TM);
  }

public:
  explicit PPCCodeGenPassBuilder(PPCTargetMachine &TM,
                                 const CGPassBuilderOption &Opts,
                                 PassInstrumentationCallbacks *PIC)
      : CodeGenPassBuilder(TM, Opts, PIC) {}

protected:
  void addIRPasses(PassManagerWrapper &PMW) override;
  void addPreISel(PassManagerWrapper &PMW) override;
  Error addInstSelector(PassManagerWrapper &PMW) override;

  Error addIRTranslator(PassManagerWrapper &PMW) override;
  Error addLegalizeMachineIR(PassManagerWrapper &PMW) override;
  Error addRegBankSelect(PassManagerWrapper &PMW) override;
  Error addGlobalInstructionSelect(PassManagerWrapper &PMW) override;

  void addILPOpts(PassManagerWrapper &PMW) override;
  void addMachineSSAOptimization(PassManagerWrapper &PMW) override;
  void addPreRegAlloc(PassManagerWrapper &PMW) override;
  void addPreSched2(PassManagerWrapper &PMW) override;
  void addPreEmitPass(PassManagerWrapper &PMW) override;
  void addPreEmitPass2(PassManagerWrapper &PMW) override;
  void addAsmPrinterBegin(PassManagerWrapper &PMW) override;
  void addAsmPrinter(PassManagerWrapper &PMW) override;
  void addAsmPrinterEnd(PassManagerWrapper &PMW) override;
};

void PPCCodeGenPassBuilder::addIRPasses(PassManagerWrapper &PMW) {
  const PPCOptions &CLOpts = getTM().getCLOpts();

  if (getOptLevel() != CodeGenOptLevel::None)
    addFunctionPass(PPCBoolRetToIntPass(getTM()), PMW);

  addFunctionPass(AtomicExpandPass(getTM()), PMW);

  // Lower generic MASSV routines to PowerPC subtarget-specific entries.
  flushFPMsToMPM(PMW);
  addModulePass(PPCLowerMASSVEntriesPass(getTM()), PMW);

  // Generate PowerPC target-specific entries for scalar math functions
  // that are available in IBM MASS (scalar) library.
  if (getOptLevel() == CodeGenOptLevel::Aggressive && CLOpts.scalar_mass) {
    flushFPMsToMPM(PMW);
    addModulePass(PPCGenScalarMASSEntriesPass(), PMW);
  }

  // If explicitly requested, add explicit data prefetch intrinsics.
  if (CLOpts.prefetching != BoolOrDefault::Default)
    addFunctionPass(LoopDataPrefetchPass(), PMW);

  if (getOptLevel() >= CodeGenOptLevel::Default && CLOpts.gep_opt) {
    // Call SeparateConstOffsetFromGEP pass to extract constants within indices
    // and lower a GEP with multiple indices to either arithmetic operations or
    // multiple GEPs with single index.
    addFunctionPass(SeparateConstOffsetFromGEPPass(/*LowerGEP=*/true), PMW);
    // Call EarlyCSE pass to find and remove subexpressions in the lowered
    // result.
    addFunctionPass(EarlyCSEPass(), PMW);
    // Do loop invariant code motion in case part of the lowered result is
    // invariant.
    addFunctionPass(createFunctionToLoopPassAdaptor(LICMPass(LICMOptions()),
                                                    /*UseMemorySSA=*/true),
                    PMW);
  }

  if (getTM().getTargetTriple().isOSAIX()) {
    flushFPMsToMPM(PMW);
    addModulePass(PPCPrepareIFuncsOnAIXPass(), PMW);
  }

  Base::addIRPasses(PMW);
}

void PPCCodeGenPassBuilder::addPreISel(PassManagerWrapper &PMW) {
  const PPCOptions &CLOpts = getTM().getCLOpts();

  // The GlobalMerge pass is intended to be on by default on AIX.
  // Specifying the command line option overrides the AIX default.
  if (valueOr(CLOpts.global_merge, getOptLevel() != CodeGenOptLevel::None)) {
    flushFPMsToMPM(PMW);
    GlobalMergeOptions GMOptions;
    GMOptions.MaxOffset = CLOpts.global_merge_max_offset;
    GMOptions.SizeOnly = false;
    GMOptions.MergeExternal = false;
    GMOptions.MergeConstantGlobals = true;
    GMOptions.MergeConstAggressive = true;
    addModulePass(GlobalMergePass(&getTM(), GMOptions), PMW);
  }

  if (CLOpts.instr_form_prep && getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Add PPCLoopInstrFormPrepPass
  }

  if (CLOpts.enable_ctr_loops && getOptLevel() != CodeGenOptLevel::None)
    addFunctionPass(HardwareLoopsPass(), PMW);
}

Error PPCCodeGenPassBuilder::addInstSelector(PassManagerWrapper &PMW) {
  addMachineFunctionPass(PPCISelDAGToDAGPass(getTM(), getOptLevel()), PMW);

#ifndef NDEBUG
  if (getTM().getCLOpts().enable_ctr_loops &&
      getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Add PPCCTRLoopsVerifyPass
  }
#endif

  addMachineFunctionPass(PPCVSXWACCCopyPass(), PMW);
  return Error::success();
}

Error PPCCodeGenPassBuilder::addIRTranslator(PassManagerWrapper &PMW) {
  addMachineFunctionPass(IRTranslatorPass(getOptLevel()), PMW);
  return Error::success();
}

Error PPCCodeGenPassBuilder::addLegalizeMachineIR(PassManagerWrapper &PMW) {
  addMachineFunctionPass(LegalizerPass(), PMW);
  return Error::success();
}

Error PPCCodeGenPassBuilder::addRegBankSelect(PassManagerWrapper &PMW) {
  addMachineFunctionPass(RegBankSelectPass(), PMW);
  return Error::success();
}

Error PPCCodeGenPassBuilder::addGlobalInstructionSelect(
    PassManagerWrapper &PMW) {
  addMachineFunctionPass(InstructionSelectPass(getOptLevel()), PMW);
  return Error::success();
}

void PPCCodeGenPassBuilder::addILPOpts(PassManagerWrapper &PMW) {
  addMachineFunctionPass(EarlyIfConverterPass(), PMW);

  if (getTM().getCLOpts().machine_combiner)
    addMachineFunctionPass(MachineCombinerPass(), PMW);
}

void PPCCodeGenPassBuilder::addMachineSSAOptimization(PassManagerWrapper &PMW) {
  const PPCOptions &CLOpts = getTM().getCLOpts();

  // Run CTR loops pass before any cfg modification pass to prevent the
  // canonical form of hardware loop from being destroyed.
  if (CLOpts.enable_ctr_loops && getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Add PPCCTRLoopsPass
  }

  // PPCBranchCoalescingPass need to be done before machine sinking
  // since it merges empty blocks.
  if (CLOpts.branch_coalesce && getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Add PPCBranchCoalescingPass
  }
  Base::addMachineSSAOptimization(PMW);
  // For little endian, remove where possible the vector swap instructions
  // introduced at code generation to normalize vector element order.
  if (getTM().getTargetTriple().getArch() == Triple::ppc64le &&
      CLOpts.vsx_swap_removal)
    addMachineFunctionPass(PPCVSXSwapRemovalPass(), PMW);
  // Reduce the number of cr-logical ops.
  if (CLOpts.reduce_cr_logicals && getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Add PPCReduceCRLogicalsPass
  }
  // Target-specific peephole cleanups performed after instruction
  // selection.
  if (CLOpts.peephole) {
    // TODO(XFabian): Add PPCMIPeepholePass
    addMachineFunctionPass(DeadMachineInstructionElimPass(), PMW);
  }
}

void PPCCodeGenPassBuilder::addPreRegAlloc(PassManagerWrapper &PMW) {
  if (getOptLevel() != CodeGenOptLevel::None) {
    // TODO(XFabian): Use insertPass to schedule PPCVSXFMAMutatePass after
    // MachineScheduler (or after TwoAddressInstruction with
    // -ppc-schedule-vsx-fma-mutation-early), as PPCPassConfig does. It cannot
    // just be added here.
  }

  // FIXME: We probably don't need to run these for -fPIE.
  if (getTM().isPositionIndependent())
    addMachineFunctionPass(PPCTLSDynamicCallPass(), PMW);
  if (getTM().getCLOpts().extra_toc_reg_deps)
    addMachineFunctionPass(PPCTOCRegDepsPass(), PMW);
}

void PPCCodeGenPassBuilder::addPreSched2(PassManagerWrapper &PMW) {
  if (getOptLevel() != CodeGenOptLevel::None)
    addMachineFunctionPass(IfConverterPass(), PMW);
}

void PPCCodeGenPassBuilder::addPreEmitPass(PassManagerWrapper &PMW) {
  // TODO(XFabian): Add PPCPreEmitPeepholePass

  if (getOptLevel() != CodeGenOptLevel::None)
    addMachineFunctionPass(PPCEarlyReturnPass(), PMW);
}

void PPCCodeGenPassBuilder::addPreEmitPass2(PassManagerWrapper &PMW) {
  // Schedule the expansion of AMOs at the last possible moment, avoiding the
  // possibility for other passes to break the requirements for forward
  // progress in the LL/SC block.
  addMachineFunctionPass(PPCExpandAtomicPseudoPass(), PMW);
  // Must run branch selection immediately preceding the asm printer.
  addMachineFunctionPass(PPCBranchSelectorPass(), PMW);
}

void PPCCodeGenPassBuilder::addAsmPrinterBegin(PassManagerWrapper &PMW) {
  addModulePass(PPCAsmPrinterBeginPass(), PMW, /*Force=*/true);
}

void PPCCodeGenPassBuilder::addAsmPrinter(PassManagerWrapper &PMW) {
  addMachineFunctionPass(PPCAsmPrinterPass(), PMW);
}

void PPCCodeGenPassBuilder::addAsmPrinterEnd(PassManagerWrapper &PMW) {
  addModulePass(PPCAsmPrinterEndPass(), PMW, /*Force=*/true);
}

} // namespace

void PPCTargetMachine::registerPassBuilderCallbacks(PassBuilder &PB){
#define GET_PASS_REGISTRY "PPCPassRegistry.def"
#include "llvm/Passes/TargetPassRegistry.inc"
}

Error PPCTargetMachine::buildCodeGenPipeline(
    ModulePassManager &MPM, ModuleAnalysisManager &MAM, raw_pwrite_stream &Out,
    raw_pwrite_stream *DwoOut, CodeGenFileType FileType,
    const CGPassBuilderOption &Opt, MCContext &Ctx,
    PassInstrumentationCallbacks *PIC) {
  auto CGPB = PPCCodeGenPassBuilder(*this, Opt, PIC);
  return CGPB.buildPipeline(MPM, MAM, Out, DwoOut, FileType, Ctx);
}
