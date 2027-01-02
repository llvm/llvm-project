//===-- LoongArchTargetMachine.cpp - Define TargetMachine for LoongArch ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the info about LoongArch target spec.
//
//===----------------------------------------------------------------------===//

#include "LoongArchTargetMachine.h"
#include "LoongArch.h"
#include "LoongArchMachineFunctionInfo.h"
#include "LoongArchTargetObjectFile.h"
#include "LoongArchTargetTransformInfo.h"
#include "TargetInfo/LoongArchTargetInfo.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Option/LibraryOptions.h"
#include "llvm/Support/CodeGen.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Transforms/Scalar.h"
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "loongarch"

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeLoongArchTarget() {
  // Register the target.
  RegisterTargetMachine<LoongArchTargetMachine> X(getTheLoongArch32Target());
  RegisterTargetMachine<LoongArchTargetMachine> Y(getTheLoongArch64Target());
  static opt::RegisterLibraryOptions<LoongArchOptions> O;
  auto *PR = PassRegistry::getPassRegistry();
  initializeLoongArchAvoidSFBLegacyPass(*PR);
  initializeLoongArchDeadRegisterDefinitionsLegacyPass(*PR);
  initializeLoongArchMemoryBarrierOptLegacyPass(*PR);
  initializeLoongArchMergeBaseOffsetLegacyPass(*PR);
  initializeLoongArchOptWInstrsLegacyPass(*PR);
  initializeLoongArchPreRAExpandPseudoLegacyPass(*PR);
  initializeLoongArchExpandPseudoLegacyPass(*PR);
  initializeLoongArchDAGToDAGISelLegacyPass(*PR);
  initializeLoongArchExpandAtomicPseudoLegacyPass(*PR);
  initializeLoongArchLateBranchOptLegacyPass(*PR);
  initializeLoongArchFoldMemOffsetLegacyPass(*PR);
  initializeLoongArchPostRAFoldLoadOffsetLegacyPass(*PR);
  initializeLoongArchEliminateShamtMaskLegacyPass(*PR);
}

static Reloc::Model getEffectiveRelocModel(const Triple &TT,
                                           std::optional<Reloc::Model> RM) {
  return RM ? *RM : TT.getDefaultRelocModel();
}

static CodeModel::Model
getEffectiveLoongArchCodeModel(const Triple &TT,
                               std::optional<CodeModel::Model> CM) {
  if (!CM)
    return TT.isArch64Bit() ? CodeModel::Medium : CodeModel::Small;

  switch (*CM) {
  case CodeModel::Small:
  case CodeModel::Medium:
    return *CM;
  case CodeModel::Large:
    if (!TT.isArch64Bit())
      report_fatal_error("Large code model requires LA64");
    return *CM;
  default:
    report_fatal_error(
        "Only small, medium and large code models are allowed on LoongArch");
  }
}

LoongArchTargetMachine::LoongArchTargetMachine(
    const Target &T, const Triple &TT, StringRef CPU, StringRef FS,
    const TargetOptions &Options, std::optional<Reloc::Model> RM,
    std::optional<CodeModel::Model> CM, CodeGenOptLevel OL, bool JIT)
    : CodeGenTargetMachineImpl(T, TT, CPU, FS, Options,
                               getEffectiveRelocModel(TT, RM),
                               getEffectiveLoongArchCodeModel(TT, CM), OL),
      CLOpts(cl::LibraryOptionsContext::get<LoongArchOptions>(
          Options.MCOptions.LibraryOptions)),
      TLOF(std::make_unique<LoongArchELFTargetObjectFile>()) {
  initAsmInfo();
}

LoongArchTargetMachine::~LoongArchTargetMachine() = default;

void LoongArchTargetMachine::reset() {
  SubtargetMap.clear();
  LastSubtarget.clear();
}

const LoongArchSubtarget *
LoongArchTargetMachine::getSubtargetImpl(const Function &F) const {
  AttributeSet FnAttrs = F.getAttributes().getFnAttrs();
  const Module *M = F.getParent();
  if (const LoongArchSubtarget *ST = LastSubtarget.lookup(FnAttrs, M))
    return ST;

  SubtargetAttrs Attrs;
  Attrs.TargetCPU = FnAttrs.getAttribute("target-cpu");
  Attrs.TuneCPU = FnAttrs.getAttribute("tune-cpu");
  Attrs.TargetFeatures = FnAttrs.getAttribute("target-features");
  Attrs.TargetABI = getTargetABIName(*M);

  if (const LoongArchSubtarget *ST = LastSubtarget.lookup(FnAttrs, M, Attrs))
    return ST;

  std::string CPU = Attrs.TargetCPU.isValid()
                        ? Attrs.TargetCPU.getValueAsString().str()
                        : TargetCPU;
  std::string TuneCPU =
      Attrs.TuneCPU.isValid() ? Attrs.TuneCPU.getValueAsString().str() : CPU;
  std::string FS = Attrs.TargetFeatures.isValid()
                       ? Attrs.TargetFeatures.getValueAsString().str()
                       : TargetFS;

  StringRef ABIName = getTargetABIName(*F.getParent());
  std::string Key = CPU + TuneCPU + FS + ABIName.str();
  auto &I = SubtargetMap[Key];
  if (!I) {
    I = std::make_unique<LoongArchSubtarget>(TargetTriple, CPU, TuneCPU, FS,
                                             Attrs.TargetABI, *this);
  }
  LastSubtarget.set(FnAttrs, M, Attrs, I.get());
  return I.get();
}

MachineFunctionInfo *LoongArchTargetMachine::createMachineFunctionInfo(
    BumpPtrAllocator &Allocator, const Function &F,
    const TargetSubtargetInfo *STI) const {
  return LoongArchMachineFunctionInfo::create<LoongArchMachineFunctionInfo>(
      Allocator, F, STI);
}

namespace {
class LoongArchPassConfig : public TargetPassConfig {
  const LoongArchOptions &CLOpts;

public:
  LoongArchPassConfig(LoongArchTargetMachine &TM, PassManagerBase &PM)
      : TargetPassConfig(TM, PM), CLOpts(TM.getCLOpts()) {
    setEnableSinkAndFold(CLOpts.sink_fold);
  }

  LoongArchTargetMachine &getLoongArchTargetMachine() const {
    return getTM<LoongArchTargetMachine>();
  }

  void addIRPasses() override;
  void addCodeGenPrepare() override;
  bool addInstSelector() override;
  void addPreEmitPass() override;
  void addPreEmitPass2() override;
  void addMachineSSAOptimization() override;
  void addPreRegAlloc() override;
  bool addILPOpts() override;
  void addRegAssignAndRewriteFast() override;
  void addRegAssignAndRewriteOptimized() override;
  void addMachineLateOptimization() override;
};
} // end namespace

TargetPassConfig *
LoongArchTargetMachine::createPassConfig(PassManagerBase &PM) {
  return new LoongArchPassConfig(*this, PM);
}

void LoongArchPassConfig::addIRPasses() {
  // Run LoopDataPrefetch
  //
  // Run this before LSR to remove the multiplies involved in computing the
  // pointer values N iterations ahead.
  if (TM->getOptLevel() != CodeGenOptLevel::None && CLOpts.loop_data_prefetch)
    addPass(createLoopDataPrefetchPass());
  addPass(createAtomicExpandLegacyPass());

  TargetPassConfig::addIRPasses();

  if (getOptLevel() == CodeGenOptLevel::Aggressive && CLOpts.select_opt)
    addPass(createSelectOptimizePass());
}

void LoongArchPassConfig::addCodeGenPrepare() {
  if (getOptLevel() != CodeGenOptLevel::None)
    addPass(createTypePromotionLegacyPass());
  TargetPassConfig::addCodeGenPrepare();
}

bool LoongArchPassConfig::addInstSelector() {
  addPass(createLoongArchISelDagLegacyPass(getLoongArchTargetMachine(),
                                           getOptLevel()));

  return false;
}

TargetTransformInfo
LoongArchTargetMachine::getTargetTransformInfo(const Function &F) const {
  return TargetTransformInfo(std::make_unique<LoongArchTTIImpl>(this, F));
}

void LoongArchPassConfig::addPreEmitPass() {
  if (TM->getOptLevel() >= CodeGenOptLevel::Default &&
      CLOpts.enable_copy_propagation)
    addPass(createMachineCopyPropagationPass(true));
  // Machine Block Placement and Machine Copy Propagation might have created new
  // opportunities. Run the branch optimizer once more.
  if (TM->getOptLevel() >= CodeGenOptLevel::Default)
    addPass(createLoongArchLateBranchOptLegacyPass());
  if (TM->getOptLevel() >= CodeGenOptLevel::Default)
    addPass(createLoongArchPostRAFoldLoadOffsetLegacyPass());
  addPass(&BranchRelaxationPassID);
}

void LoongArchPassConfig::addPreEmitPass2() {
  addPass(createLoongArchExpandPseudoLegacyPass());
  // Schedule the expansion of AtomicPseudos at the last possible moment,
  // avoiding the possibility for other passes to break the requirements for
  // forward progress in the LL/SC block.
  addPass(createLoongArchExpandAtomicPseudoLegacyPass());
  if (TM->getOptLevel() != CodeGenOptLevel::None)
    addPass(createLoongArchMemoryBarrierOptLegacyPass());
}

void LoongArchPassConfig::addMachineSSAOptimization() {
  addPass(createLoongArchFoldMemOffsetLegacyPass());
  addPass(createLoongArchEliminateShamtMaskLegacyPass());

  TargetPassConfig::addMachineSSAOptimization();

  if (TM->getTargetTriple().isLoongArch64()) {
    addPass(createLoongArchOptWInstrsLegacyPass());
  }
}

void LoongArchPassConfig::addPreRegAlloc() {
  addPass(createLoongArchPreRAExpandPseudoLegacyPass());
  if (TM->getOptLevel() != CodeGenOptLevel::None && CLOpts.merge_offset)
    addPass(createLoongArchMergeBaseOffsetLegacyPass());
  if (TM->getOptLevel() != CodeGenOptLevel::None)
    addPass(createLoongArchAvoidStoreForwardingBlocksLegacyPass());
}

bool LoongArchPassConfig::addILPOpts() {
  if (CLOpts.machine_combiner)
    addPass(&MachineCombinerID);

  return true;
}

void LoongArchPassConfig::addRegAssignAndRewriteFast() {
  if (TM->getOptLevel() != CodeGenOptLevel::None && CLOpts.dead_defs)
    addPass(createLoongArchDeadRegisterDefinitionsLegacyPass());
  TargetPassConfig::addRegAssignAndRewriteFast();
}

void LoongArchPassConfig::addRegAssignAndRewriteOptimized() {
  if (TM->getOptLevel() != CodeGenOptLevel::None && CLOpts.dead_defs)
    addPass(createLoongArchDeadRegisterDefinitionsLegacyPass());
  TargetPassConfig::addRegAssignAndRewriteOptimized();
}

void LoongArchPassConfig::addMachineLateOptimization() {
  if (TM->getOptLevel() != CodeGenOptLevel::None)
    addPass(createLoongArchLateBranchOptLegacyPass());
  TargetPassConfig::addMachineLateOptimization();
}
