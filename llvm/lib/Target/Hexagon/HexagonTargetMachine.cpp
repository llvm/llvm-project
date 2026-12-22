//===-- HexagonTargetMachine.cpp - Define TargetMachine for Hexagon -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Implements the info about Hexagon target spec.
//
//===----------------------------------------------------------------------===//

#include "HexagonTargetMachine.h"
#include "Hexagon.h"
#include "HexagonAccVariableExpansion.h"
#include "HexagonISelLowering.h"
#include "HexagonLoopIdiomRecognition.h"
#include "HexagonMachineFunctionInfo.h"
#include "HexagonMachineScheduler.h"
#include "HexagonTargetObjectFile.h"
#include "HexagonTargetTransformInfo.h"
#include "HexagonVectorLoopCarriedReuse.h"
#include "TargetInfo/HexagonTargetInfo.h"
#include "llvm/CodeGen/MIRParser/MIParser.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/CodeGen/VLIWMachineScheduler.h"
#include "llvm/InitializePasses.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Option/LibraryOptions.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/LibraryOptionsContext.h"
#include "llvm/Transforms/Scalar.h"
#include <optional>

using namespace llvm;

/// HexagonTargetMachineModule - Note that this is used on hosts that
/// cannot link in a library unless there are references into the
/// library.  In particular, it seems that it is not possible to get
/// things to work on Win32 without this.  Though it is unused, do not
/// remove it.
extern "C" int HexagonTargetMachineModule;
int HexagonTargetMachineModule = 0;

static ScheduleDAGInstrs *createVLIWMachineSched(MachineSchedContext *C) {
  ScheduleDAGMILive *DAG = new VLIWMachineScheduler(
      C, std::make_unique<HexagonConvergingVLIWScheduler>());
  DAG->addMutation(std::make_unique<HexagonSubtarget::UsrOverflowMutation>());
  DAG->addMutation(std::make_unique<HexagonSubtarget::HVXMemLatencyMutation>());
  DAG->addMutation(
      std::make_unique<HexagonSubtarget::HMXActivateWeightMutation>());
  DAG->addMutation(std::make_unique<HexagonSubtarget::CallMutation>());
  DAG->addMutation(createCopyConstrainDAGMutation(DAG->TII));
  DAG->addMutation(std::make_unique<HexagonSubtarget::HLXPseudoMutation>());
  return DAG;
}

static MachineSchedRegistry
    SchedCustomRegistry("hexagon", "Run Hexagon's custom scheduler",
                        createVLIWMachineSched);

static Reloc::Model getEffectiveRelocModel(const Triple &TT,
                                           std::optional<Reloc::Model> RM) {
  return RM ? *RM : TT.getDefaultRelocModel();
}

extern "C" LLVM_ABI LLVM_EXTERNAL_VISIBILITY void
LLVMInitializeHexagonTarget() {
  // Register the target.
  RegisterTargetMachine<HexagonTargetMachine> X(getTheHexagonTarget());
  static opt::RegisterLibraryOptions<HexagonOptions> O;

  PassRegistry &PR = *PassRegistry::getPassRegistry();
  initializeHexagonAccVariableExpansionLegacyPass(PR);
  initializeHexagonAlignGlobalArraysPass(PR);
  initializeHexagonAsmPrinterPass(PR);
  initializeHexagonBitSimplifyPass(PR);
  initializeHexagonConstExtendersPass(PR);
  initializeHexagonConstPropagationPass(PR);
  initializeHexagonCopyToCombinePass(PR);
  initializeHexagonEarlyIfConversionPass(PR);
  initializeHexagonGenMemAbsolutePass(PR);
  initializeHexagonGenMuxPass(PR);
  initializeHexagonGlobalSchedulerPass(PR);
  initializeHexagonGlobalSchedulerV2Pass(PR);
  initializeHLXExpandPseudosPass(PR);
  initializeHexagonLiveVariablesPass(PR);
  initializeHexagonHardwareLoopsPass(PR);
  initializeHexagonHVXSaveRemarkPass(PR);
  initializeHexagonLoopIdiomRecognizeLegacyPassPass(PR);
  initializeHexagonLowerHLXPairAllocasPass(PR);
  initializeHexagonMergeActivateWeightPass(PR);
  initializeHexagonMergeActivateWeight2Pass(PR);
  initializeHexagonNewValueJumpPass(PR);
  initializeHexagonOptAddrModePass(PR);
  initializeHexagonPacketizerPass(PR);
  initializeHexagonRDFOptPass(PR);
  initializeHexagonSplitDoubleRegsPass(PR);
  initializeHexagonVectorCombineLegacyPass(PR);
  initializeHexagonVectorLoopCarriedReuseLegacyPassPass(PR);
  initializeHexagonVExtractPass(PR);
  initializeHexagonDAGToDAGISelLegacyPass(PR);
  initializeHexagonLoopReschedulingPass(PR);
  initializeHexagonBranchRelaxationPass(PR);
  initializeHexagonCFGOptimizerPass(PR);
  initializeHexagonCommonGEPPass(PR);
  initializeHexagonCopyHoistingPass(PR);
  initializeHexagonExpandCondsetsPass(PR);
  initializeHexagonLoopAlignPass(PR);
  initializeHexagonTfrCleanupPass(PR);
  initializeHexagonFixupHwLoopsPass(PR);
  initializeHexagonCallFrameInformationPass(PR);
  initializeHexagonGenExtractPass(PR);
  initializeHexagonGenInsertPass(PR);
  initializeHexagonGenPredicatePass(PR);
  initializeHexagonLoadWideningPass(PR);
  initializeHexagonStoreWideningPass(PR);
  initializeHexagonMaskPass(PR);
  initializeHexagonOptimizeSZextendsPass(PR);
  initializeHexagonPeepholePass(PR);
  initializeHexagonSplitConst32AndConst64Pass(PR);
  initializeHexagonVectorPrintPass(PR);
  initializeHexagonQFPOptimizerPass(PR);
  initializeHexagonXQFloatGeneratorPass(PR);
  initializeHexagonPostRAHandleQFPPass(PR);
  initializeMachineKCFILegacyPass(PR);
}

HexagonTargetMachine::HexagonTargetMachine(const Target &T, const Triple &TT,
                                           StringRef CPU, StringRef FS,
                                           const TargetOptions &Options,
                                           std::optional<Reloc::Model> RM,
                                           std::optional<CodeModel::Model> CM,
                                           CodeGenOptLevel OL, bool JIT)
    : CodeGenTargetMachineImpl(T, TT, CPU, FS, Options,
                               getEffectiveRelocModel(TT, RM),
                               getEffectiveCodeModel(CM, CodeModel::Small),
                               cl::LibraryOptionsContext::get<HexagonOptions>(
                                   Options.MCOptions.LibraryOptions)
                                       .noopt
                                   ? CodeGenOptLevel::None
                                   : OL),
      CLOpts(cl::LibraryOptionsContext::get<HexagonOptions>(
          Options.MCOptions.LibraryOptions)),
      TLOF(std::make_unique<HexagonTargetObjectFile>(CLOpts)),
      Subtarget(Triple(TT), CPU, FS, *this) {
  initAsmInfo();
}

const HexagonSubtarget *
HexagonTargetMachine::getSubtargetImpl(const Function &F) const {
  AttributeSet FnAttrs = F.getAttributes().getFnAttrs();
  const Module *M = F.getParent();
  if (const HexagonSubtarget *ST = LastSubtarget.lookup(FnAttrs, M))
    return ST;

  SubtargetAttrs Attrs;
  Attrs.CPU = FnAttrs.getAttribute("target-cpu");
  Attrs.FS = FnAttrs.getAttribute("target-features");

  if (const HexagonSubtarget *ST = LastSubtarget.lookup(FnAttrs, M, Attrs))
    return ST;

  std::string CPU =
      Attrs.CPU.isValid() ? Attrs.CPU.getValueAsString().str() : TargetCPU;
  std::string FS =
      Attrs.FS.isValid() ? Attrs.FS.getValueAsString().str() : TargetFS;

  auto &I = SubtargetMap[CPU + FS];
  if (!I)
    I = std::make_unique<HexagonSubtarget>(TargetTriple, CPU, FS, *this);
  LastSubtarget.set(FnAttrs, M, Attrs, I.get());
  return I.get();
}

void HexagonTargetMachine::registerPassBuilderCallbacks(PassBuilder &PB) {
#define GET_PASS_REGISTRY "HexagonPassRegistry.def"
#include "llvm/Passes/TargetPassRegistry.inc"

  PB.registerLateLoopOptimizationsEPCallback(
      [=](LoopPassManager &LPM, OptimizationLevel Level) {
        if (Level != OptimizationLevel::O0)
          LPM.addPass(HexagonLoopIdiomRecognitionPass());
      });
  PB.registerLoopOptimizerEndEPCallback(
      [=](LoopPassManager &LPM, OptimizationLevel Level) {
        if (Level != OptimizationLevel::O0)
          LPM.addPass(HexagonVectorLoopCarriedReusePass());
      });
}

TargetTransformInfo
HexagonTargetMachine::getTargetTransformInfo(const Function &F) const {
  return TargetTransformInfo(std::make_unique<HexagonTTIImpl>(this, F));
}

MachineFunctionInfo *HexagonTargetMachine::createMachineFunctionInfo(
    BumpPtrAllocator &Allocator, const Function &F,
    const TargetSubtargetInfo *STI) const {
  return HexagonMachineFunctionInfo::create<HexagonMachineFunctionInfo>(
      Allocator, F, STI);
}

yaml::MachineFunctionInfo *
HexagonTargetMachine::createDefaultFuncInfoYAML() const {
  return new yaml::HexagonFunctionInfo();
}

yaml::MachineFunctionInfo *
HexagonTargetMachine::convertFuncInfoToYAML(const MachineFunction &MF) const {
  const auto *MFI = MF.getInfo<HexagonMachineFunctionInfo>();
  const auto &TRI = *MF.getSubtarget().getRegisterInfo();
  return new yaml::HexagonFunctionInfo(*MFI, TRI);
}

bool HexagonTargetMachine::parseMachineFunctionInfo(
    const yaml::MachineFunctionInfo &MFI_, PerFunctionMIParsingState &PFS,
    SMDiagnostic &Error, SMRange &SourceRange) const {
  const auto &YamlMFI = static_cast<const yaml::HexagonFunctionInfo &>(MFI_);
  MachineFunction &MF = PFS.MF;
  HexagonMachineFunctionInfo *MFI = MF.getInfo<HexagonMachineFunctionInfo>();

  MFI->initializeBaseYamlFields(YamlMFI);

  // Parse StackAlignBaseReg register name
  if (!YamlMFI.StackAlignBaseReg.Value.empty()) {
    Register Reg;
    if (parseNamedRegisterReference(PFS, Reg, YamlMFI.StackAlignBaseReg.Value,
                                    Error)) {
      SourceRange = YamlMFI.StackAlignBaseReg.SourceRange;
      return true;
    }
    MFI->setStackAlignBaseReg(Reg);
  }

  return false;
}

HexagonTargetMachine::~HexagonTargetMachine() = default;

ScheduleDAGInstrs *
HexagonTargetMachine::createMachineScheduler(MachineSchedContext *C) const {
  return createVLIWMachineSched(C);
}

namespace {
/// Hexagon Code Generator Pass Configuration Options.
class HexagonPassConfig : public TargetPassConfig {
  const HexagonOptions &CLOpts;

public:
  HexagonPassConfig(HexagonTargetMachine &TM, PassManagerBase &PM)
      : TargetPassConfig(TM, PM), CLOpts(TM.getCLOpts()) {}

  HexagonTargetMachine &getHexagonTargetMachine() const {
    return getTM<HexagonTargetMachine>();
  }

  void addIRPasses() override;
  bool addPreISel() override;
  bool addInstSelector() override;
  bool addILPOpts() override;
  void addMachineSSAOptimization() override;
  void addPreRegAlloc() override;
  bool isMachinePipelinerEnabled() const override {
    return getOptLevel() >= CodeGenOptLevel::Default;
  }
  void addPostRegAlloc() override;
  void addPreSched2() override;
  void addPreEmitPass() override;
};
} // namespace

TargetPassConfig *HexagonTargetMachine::createPassConfig(PassManagerBase &PM) {
  return new HexagonPassConfig(*this, PM);
}

void HexagonPassConfig::addIRPasses() {
  TargetPassConfig::addIRPasses();
  bool NoOpt = (getOptLevel() == CodeGenOptLevel::None);

  if (!NoOpt) {
    // Raise the alignment of global integer arrays to 8 bytes. At -O1/-O2,
    // reduce .rodata size by keeping byte/half-word arrays at their natural
    // alignment; apply full 8-byte alignment at -O3.
    addPass(createHexagonAlignGlobalArrays(getOptLevel() !=
                                           CodeGenOptLevel::Aggressive));
    if (CLOpts.instsimplify)
      addPass(createInstSimplifyLegacyPass());
    addPass(createDeadCodeEliminationPass());
  }

  addPass(createAtomicExpandLegacyPass());

  if (!NoOpt) {
    if (CLOpts.initial_cfg_cleanup)
      addPass(createCFGSimplificationPass(SimplifyCFGOptions()
                                              .forwardSwitchCondToPhi(true)
                                              .convertSwitchRangeToICmp(true)
                                              .convertSwitchToLookupTable(true)
                                              .needCanonicalLoops(false)
                                              .hoistCommonInsts(true)
                                              .sinkCommonInsts(true)));
    if (CLOpts.loop_prefetch)
      addPass(createLoopDataPrefetchPass());
    if (CLOpts.vector_combine)
      addPass(createHexagonVectorCombineLegacyPass());
    if (CLOpts.commgep)
      addPass(createHexagonCommonGEP());
    // Replace certain combinations of shifts and ands with extracts.
    if (CLOpts.extract)
      addPass(createHexagonGenExtract());
  }
}

bool HexagonPassConfig::addPreISel() {
  // Functions can enable HLX through target-features, so the pass filters
  // individual functions instead of being gated by the default subtarget.
  addPass(createHexagonLowerHLXPairAllocas());
  return false;
}

bool HexagonPassConfig::addInstSelector() {
  HexagonTargetMachine &TM = getHexagonTargetMachine();
  const HexagonSubtarget *HST = TM.getHexagonSubtarget();
  bool NoOpt = (getOptLevel() == CodeGenOptLevel::None);

  if (!NoOpt)
    addPass(createHexagonOptimizeSZextends());

  addPass(createHexagonISelDag(TM, getOptLevel()));
  // Run the QFloat mode code generation pass only if v79 or greater.
  // Do not run this pass, if legacy mode is passed on command line.
  if (HST->useHVXV79Ops() && CLOpts.qfloat_mode != QFloatMode::Legacy)
    addPass(createHexagonXQFloatGenerator());

  if (!NoOpt) {
    if (CLOpts.opt_vextract)
      addPass(createHexagonVExtract());
    // Create logical operations on predicate registers.
    if (CLOpts.gen_pred)
      addPass(createHexagonGenPredicate());
    // Rotate loops to expose bit-simplification opportunities.
    if (CLOpts.loop_resched)
      addPass(createHexagonLoopRescheduling());
    // Split double registers.
    if (CLOpts.hsdr)
      addPass(createHexagonSplitDoubleRegs());
    // Bit simplification.
    if (CLOpts.bit)
      addPass(createHexagonBitSimplify());
    addPass(createHexagonPeephole());
    // Constant propagation.
    if (CLOpts.hcp) {
      addPass(createHexagonConstPropagationPass());
      addPass(&UnreachableMachineBlockElimID);
    }
    if (CLOpts.insert)
      addPass(createHexagonGenInsert());
    if (CLOpts.eif)
      addPass(createHexagonEarlyIfConversion());
    // For v75 or below, or if legacy mode is requested, run QFPOptizer pass
    // to preserve backward compatibility.
    if (!HST->useHVXV79Ops() || CLOpts.qfloat_mode == QFloatMode::Legacy)
      addPass(createHexagonQFPOptimizer());
  }

  return false;
}

bool HexagonPassConfig::addILPOpts() {
  if (CLOpts.mcr)
    addPass(&MachineCombinerID);

  return true;
}

void HexagonPassConfig::addMachineSSAOptimization() {
  TargetPassConfig::addMachineSSAOptimization();

  if (CLOpts.cext)
    addPass(createHexagonConstExtenders());
  if (CLOpts.store_widen)
    addPass(createHexagonStoreWidening());
  if (CLOpts.load_widen)
    addPass(createHexagonLoadWidening());
  if (CLOpts.mem_abs)
    addPass(createHexagonGenMemAbsolute());
  if (CLOpts.hwloops)
    addPass(createHexagonHardwareLoops());
  // Splitting accumulators adds live registers to the loop, so only do it at
  // -O3. It runs before the machine pipeliner, which benefits from the
  // shorter recurrence.
  if (getOptLevel() == CodeGenOptLevel::Aggressive && CLOpts.expand_acc_vars)
    addPass(createHexagonAccVariableExpansionLegacyPass());
}

void HexagonPassConfig::addPreRegAlloc() {
  // HMX activation/weight pairs must be adjacent before register allocation.
  // With optimized register allocation, run after the machine scheduler,
  // which may separate the pairs.
  if (getOptimizeRegAlloc())
    insertPass(&MachineSchedulerID, &HexagonMergeActivateWeightID);
  else
    insertPass(&PHIEliminationID, &HexagonMergeActivateWeightID);

  if (getOptLevel() != CodeGenOptLevel::None) {
    if (CLOpts.expand_condsets)
      insertPass(&RegisterCoalescerID, &HexagonExpandCondsetsID);
    if (CLOpts.copy_hoist)
      insertPass(&RegisterCoalescerID, &HexagonCopyHoistingID);
    if (CLOpts.tfr_cleanup)
      insertPass(&VirtRegRewriterID, &HexagonTfrCleanupID);
  }
  addPass(createHexagonHVXSaveRemark());
}

void HexagonPassConfig::addPostRegAlloc() {
  HexagonTargetMachine &HTM = getHexagonTargetMachine();
  const HexagonSubtarget *HST = HTM.getHexagonSubtarget();
  // Run PostRAQFP on v79 and above.
  if (CLOpts.handle_qfloat && HST->useHVXV79Ops())
    addPass(createHexagonPostRAHandleQFP());

  if (getOptLevel() != CodeGenOptLevel::None) {
    if (CLOpts.rdf_opt)
      addPass(createHexagonRDFOpt());
    if (CLOpts.cfgopt)
      addPass(createHexagonCFGOptimizer());
    if (CLOpts.amodeopt)
      addPass(createHexagonOptAddrMode());
  }
}

void HexagonPassConfig::addPreSched2() {
  bool NoOpt = (getOptLevel() == CodeGenOptLevel::None);
  addPass(createHexagonCopyToCombine());
  if (getOptLevel() != CodeGenOptLevel::None)
    addPass(&IfConverterID);
  addPass(createHexagonSplitConst32AndConst64());
  if (!NoOpt && CLOpts.gen_mask)
    addPass(createHexagonMask());

  if (!NoOpt && CLOpts.hlv) {
    addPass(&HexagonLiveVariablesID);
  }
}

void HexagonPassConfig::addPreEmitPass() {
  bool NoOpt = (getOptLevel() == CodeGenOptLevel::None);

  if (!NoOpt)
    addPass(createHexagonNewValueJump());

  addPass(createHexagonBranchRelaxation());

  if (!NoOpt) {
    if (CLOpts.hwloops)
      addPass(createHexagonFixupHwLoops());
    // Generate MUX from pairs of conditional transfers.
    if (CLOpts.mux)
      addPass(createHexagonGenMux());
    if (CLOpts.hlv)
      addPass(&HexagonLiveVariablesID);
  }

  addPass(createHexagonMergeActivateWeight2());

  // Emit KCFI checks for indirect calls. Must run before packetization so
  // the check and call can be bundled together into a VLIW packet.
  addPass(createKCFIPass());

  // Packetization is mandatory: it handles gather/scatter at all opt levels.
  addPass(createHexagonPacketizer(NoOpt));

  // Expand HLX load/store pseudos into their final bundled form. This must run
  // after packetization so the resulting bundles are not seen by the scheduler.
  addPass(createHLXExpandPseudos());

  if (!NoOpt) {
    // Global pull-up scheduler
    addPass(createHexagonGlobalSchedulerV2());
    addPass(createHexagonGlobalScheduler());

    addPass(createHexagonLoopAlign());
  }

  if (CLOpts.enable_hexagon_vector_print)
    addPass(createHexagonVectorPrint());

  // Add CFI instructions if necessary.
  addPass(createHexagonCallFrameInformation());
}
