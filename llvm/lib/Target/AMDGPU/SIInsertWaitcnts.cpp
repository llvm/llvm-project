//===- SIInsertWaitcnts.cpp - Insert Wait Instructions --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// Insert wait instructions for memory reads and writes.
///
/// Memory reads and writes are issued asynchronously, so we need to insert
/// S_WAITCNT instructions when we want to access any of their results or
/// overwrite any register that's used asynchronously.
///
/// TODO: This pass currently keeps one timeline per hardware counter. A more
/// finely-grained approach that keeps one timeline per event type could
/// sometimes get away with generating weaker s_waitcnt instructions. For
/// example, when both SMEM and LDS are in flight and we need to wait for
/// the i-th-last LDS instruction, then an lgkmcnt(i) is actually sufficient,
/// but the pass will currently generate a conservative lgkmcnt(0) because
/// multiple event types are in flight.
//
//===----------------------------------------------------------------------===//

#include "AMDGPU.h"
#include "AMDGPUHWEvents.h"
#include "AMDGPUWaitcntUtils.h"
#include "GCNSubtarget.h"
#include "SIMachineFunctionInfo.h"
#include "Utils/AMDGPUBaseInfo.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachinePostDominators.h"
#include "llvm/IR/Dominators.h"
#include "llvm/InitializePasses.h"
#include "llvm/Support/AMDGPUAsyncStages.h"
#include "llvm/TargetParser/AMDGPUTargetParser.h"

using namespace llvm;

using HWEvents = AMDGPU::HWEvents;

#define DEBUG_TYPE "si-insert-waitcnts"

STATISTIC(NumHoistLoopsSimulated,
          "Number of loops simulated for the preheader wait analysis");
STATISTIC(NumHoistLoopsWithWaits,
          "Number of loops with wait instructions skipped by the preheader "
          "wait analysis");
STATISTIC(NumHoistLoopsTooLarge,
          "Number of loops too large for the preheader wait analysis");
STATISTIC(NumHoistLoopsNotConverged,
          "Number of loops where the preheader wait analysis did not finish");
STATISTIC(NumHoistPreheaders, "Number of preheaders with a hoisted wait");

namespace {

template <typename EmitWaitcntFn>
static void EmitExpandedWaitcnt(unsigned Outstanding, unsigned Target,
                                EmitWaitcntFn &&EmitWaitcnt) {
  // Emit waitcnts from (Outstanding - 1) down to Target.
  for (unsigned I = Outstanding - 1; I > Target && I != ~0u; --I)
    EmitWaitcnt(I);
  EmitWaitcnt(Target);
}

/// Integer IDs used to track vector memory locations we may have to wait on.
/// Encoded as u16 chunks:
///
///   [0,               REGUNITS_END ): MCRegUnit
///   [LDSDMA_BEGIN,    LDSDMA_END  ) : LDS DMA IDs
///
/// NOTE: The choice of encoding these as "u16 chunks" is arbitrary.
/// It gives (2 << 16) - 1 entries per category which is more than enough
/// for all register units. MCPhysReg is u16 so we don't even support >u16
/// physical register numbers at this time, let alone >u16 register units.
/// In any case, an assertion in "WaitcntBrackets" ensures REGUNITS_END
/// is enough for all register units.
using VMEMID = uint32_t;

enum : VMEMID {
  TRACKINGID_RANGE_LEN = (1 << 16),

  // Important: MCRegUnits must always be tracked starting from 0, as we
  // need to be able to convert between a MCRegUnit and a VMEMID freely.
  REGUNITS_BEGIN = 0,
  REGUNITS_END = REGUNITS_BEGIN + TRACKINGID_RANGE_LEN,

  // Note for LDSDMA: LDSDMA_BEGIN corresponds to the "common"
  // entry, which is updated for all LDS DMA operations encountered.
  // Specific LDS DMA IDs start at LDSDMA_BEGIN + 1.
  NUM_LDSDMA = TRACKINGID_RANGE_LEN,
  LDSDMA_BEGIN = REGUNITS_END,
  LDSDMA_END = LDSDMA_BEGIN + NUM_LDSDMA,
};

/// Convert a MCRegUnit to a VMEMID.
static constexpr VMEMID toVMEMID(MCRegUnit RU) {
  return static_cast<unsigned>(RU);
}

} // namespace

namespace {

// Maps values of InstCounterType to the instruction that waits on that
// counter. Only used if GCNSubtarget::hasExtendedWaitCounts()
// returns true, and does not cover VA_VDST or VM_VSRC.
static const unsigned
    instrsForExtendedCounterTypes[AMDGPU::NUM_EXTENDED_INST_CNTS] = {
        AMDGPU::S_WAIT_LOADCNT,   AMDGPU::S_WAIT_DSCNT,
        AMDGPU::S_WAIT_EXPCNT,    AMDGPU::S_WAIT_STORECNT,
        AMDGPU::S_WAIT_SAMPLECNT, AMDGPU::S_WAIT_BVHCNT,
        AMDGPU::S_WAIT_KMCNT,     AMDGPU::S_WAIT_XCNT,
        AMDGPU::S_WAIT_ASYNCCNT,  AMDGPU::S_WAIT_TENSORCNT};

// ASYNCMARK and WAIT_ASYNCMARK are meta instructions that emit no hardware
// code but still need to be processed by this pass for async vmcnt tracking.
static bool isNonWaitcntMetaInst(const MachineInstr &MI) {
  switch (MI.getOpcode()) {
  case AMDGPU::ASYNCMARK:
  case AMDGPU::WAIT_ASYNCMARK:
    return false;
  default:
    return MI.isMetaInstruction();
  }
}

static bool updateVMCntOnly(const MachineInstr &Inst) {
  return (SIInstrInfo::isVMEM(Inst) && !SIInstrInfo::isFLAT(Inst)) ||
         SIInstrInfo::isFLATGlobal(Inst) || SIInstrInfo::isFLATScratch(Inst);
}

#ifndef NDEBUG
static bool isNormalMode(AMDGPU::InstCounterType MaxCounter) {
  return MaxCounter == AMDGPU::NUM_NORMAL_INST_CNTS;
}
#endif // NDEBUG

class WaitcntBrackets;

// This abstracts the logic for generating and updating S_WAIT* instructions
// away from the analysis that determines where they are needed. This was
// done because the set of counters and instructions for waiting on them
// underwent a major shift with gfx12, sufficiently so that having this
// abstraction allows the main analysis logic to be simpler than it would
// otherwise have had to become.
class WaitcntGenerator {
protected:
  const GCNSubtarget &ST;
  const SIInstrInfo &TII;
  AMDGPU::IsaVersion IV;
  AMDGPU::InstCounterType MaxCounter;
  bool OptNone;
  bool ExpandWaitcntProfiling = false;
  const AMDGPU::HardwareLimits &Limits;

  // Waitcnt erasures postponed until loop-carried dependencies are known.
  DenseSet<MachineInstr *> DeferredErasures;

  // S_WAITCNT_DEPCTR operand updates, postponed for the same reason.
  DenseMap<MachineInstr *, unsigned> DeferredDepctrEncs;

  void deferDepctrUpdate(MachineInstr &MI, unsigned Enc) {
    unsigned DefaultEnc = AMDGPU::DepCtr::getDefaultDepCtrEncoding(ST);
    if (Enc == DefaultEnc) {
      DeferredDepctrEncs.erase(&MI);
      DeferredErasures.insert(&MI);
      return;
    }
    DeferredErasures.erase(&MI);
    DeferredDepctrEncs[&MI] = Enc;
  }

public:
  WaitcntGenerator() = delete;
  WaitcntGenerator(const WaitcntGenerator &) = delete;
  WaitcntGenerator(const MachineFunction &MF,
                   AMDGPU::InstCounterType MaxCounter,
                   const AMDGPU::HardwareLimits &Limits)
      : ST(MF.getSubtarget<GCNSubtarget>()), TII(*ST.getInstrInfo()),
        IV(AMDGPU::getIsaVersion(ST.getCPU())), MaxCounter(MaxCounter),
        OptNone(MF.getFunction().hasOptNone() ||
                MF.getTarget().getOptLevel() == CodeGenOptLevel::None),
        ExpandWaitcntProfiling(
            MF.getFunction().hasFnAttribute("amdgpu-expand-waitcnt-profiling")),
        Limits(Limits) {}

  // Return true if the current function should be compiled with no
  // optimization.
  bool isOptNone() const { return OptNone; }

  unsigned getLimit(AMDGPU::InstCounterType E) const { return Limits.get(E); }

  // Edits an existing sequence of wait count instructions according
  // to an incoming Waitcnt value, which is itself updated to reflect
  // any new wait count instructions which may need to be generated by
  // WaitcntGenerator::createNewWaitcnt(). It will return true if any edits
  // were made.
  //
  // This editing will usually be merely updated operands, but it may also
  // delete instructions if the incoming Wait value indicates they are not
  // needed. It may also remove existing instructions for which a wait
  // is needed if it can be determined that it is better to generate new
  // instructions later, as can happen on gfx12.
  virtual bool
  applyPreexistingWaitcnt(WaitcntBrackets &ScoreBrackets,
                          MachineInstr &OldWaitcntInstr, AMDGPU::Waitcnt &Wait,
                          MachineBasicBlock::instr_iterator It) = 0;

  bool applyDeferredWaitcnts();

  // Transform a soft waitcnt into a normal one.
  bool promoteSoftWaitCnt(MachineInstr *Waitcnt) const;

  // Generates new wait count instructions according to the value of
  // Wait, returning true if any new instructions were created.
  // ScoreBrackets is used for profiling expansion.
  virtual bool createNewWaitcnt(MachineBasicBlock &Block,
                                MachineBasicBlock::instr_iterator It,
                                AMDGPU::Waitcnt Wait,
                                const WaitcntBrackets &ScoreBrackets) = 0;

  // Returns the set of HWEvents that corresponds to counter \p T.
  virtual HWEvents getWaitEvents(AMDGPU::InstCounterType T) const = 0;

  /// \returns the counter that corresponds to event \p E.
  AMDGPU::InstCounterType getCounterFromEvent(HWEvents E) const {
    assert(E.size() == 1 && "Cannot handle a mask of events!");
    for (auto T : AMDGPU::inst_counter_types()) {
      if (getWaitEvents(T) & E)
        return T;
    }
    llvm_unreachable("event type has no associated counter");
  }

  // Returns a new waitcnt with all counters except VScnt set to 0. If
  // IncludeVSCnt is true, VScnt is set to 0, otherwise it is set to ~0u.
  // AsyncCnt and TensorCnt always default to ~0u (don't wait for it). They
  // are only updated when a call to @llvm.amdgcn.wait.asyncmark() is
  // processed.
  virtual AMDGPU::Waitcnt getAllZeroWaitcnt(bool IncludeVSCnt) const = 0;

  virtual ~WaitcntGenerator() = default;
};

class WaitcntGeneratorPreGFX12 final : public WaitcntGenerator {
  static constexpr const HWEvents
      WaitEventMaskForInstWithoutVscnt[AMDGPU::NUM_INST_CNTS] = {
          // LOAD_CNT
          HWEvents::VMEM_READ_ACCESS | HWEvents::VMEM_SAMPLER_READ_ACCESS |
              HWEvents::VMEM_IMAGE_ACCESS | HWEvents::VMEM_FORMAT_ACCESS |
              HWEvents::VMEM_BVH_READ_ACCESS | HWEvents::VMEM_INV_ACCESS |
              HWEvents::VMEM_WRITE_ACCESS | HWEvents::SCRATCH_WRITE_ACCESS,
          // DS_CNT
          HWEvents::SMEM_ACCESS | HWEvents::LDS_ACCESS | HWEvents::GDS_ACCESS |
              HWEvents::SQ_MESSAGE,
          // EXP_CNT
          HWEvents::EXP_GPR_LOCK | HWEvents::GDS_GPR_LOCK |
              HWEvents::VMW_GPR_LOCK | HWEvents::EXP_PARAM_ACCESS |
              HWEvents::EXP_POS_ACCESS | HWEvents::EXP_LDS_ACCESS,
          HWEvents::NONE, HWEvents::NONE, HWEvents::NONE, HWEvents::NONE,
          HWEvents::NONE, HWEvents::NONE, HWEvents::NONE, HWEvents::NONE,
          HWEvents::NONE, HWEvents::NONE};

  // Hardware with VScnt has non-empty STORE_CNT wait events.
  static constexpr const HWEvents
      WaitEventMaskForInstWithVscnt[AMDGPU::NUM_INST_CNTS] = {
          // LOAD_CNT
          HWEvents::VMEM_READ_ACCESS | HWEvents::VMEM_SAMPLER_READ_ACCESS |
              HWEvents::VMEM_IMAGE_ACCESS | HWEvents::VMEM_FORMAT_ACCESS |
              HWEvents::VMEM_BVH_READ_ACCESS | HWEvents::VMEM_INV_ACCESS,
          // DS_CNT
          HWEvents::SMEM_ACCESS | HWEvents::LDS_ACCESS | HWEvents::GDS_ACCESS |
              HWEvents::SQ_MESSAGE,
          // EXP_CNT
          HWEvents::EXP_GPR_LOCK | HWEvents::GDS_GPR_LOCK |
              HWEvents::VMW_GPR_LOCK | HWEvents::EXP_PARAM_ACCESS |
              HWEvents::EXP_POS_ACCESS | HWEvents::EXP_LDS_ACCESS,
          // STORE_CNT
          HWEvents::VMEM_WRITE_ACCESS | HWEvents::SCRATCH_WRITE_ACCESS,
          HWEvents::NONE, HWEvents::NONE, HWEvents::NONE, HWEvents::NONE,
          HWEvents::NONE, HWEvents::NONE, HWEvents::NONE, HWEvents::NONE,
          HWEvents::NONE};

public:
  using WaitcntGenerator::WaitcntGenerator;
  bool applyPreexistingWaitcnt(WaitcntBrackets &ScoreBrackets,
                               MachineInstr &OldWaitcntInstr,
                               AMDGPU::Waitcnt &Wait,
                               MachineBasicBlock::instr_iterator It) override;

  bool createNewWaitcnt(MachineBasicBlock &Block,
                        MachineBasicBlock::instr_iterator It,
                        AMDGPU::Waitcnt Wait,
                        const WaitcntBrackets &ScoreBrackets) override;

  HWEvents getWaitEvents(AMDGPU::InstCounterType T) const override {
    return ST.hasVscnt() ? WaitEventMaskForInstWithVscnt[T]
                         : WaitEventMaskForInstWithoutVscnt[T];
  }

  AMDGPU::Waitcnt getAllZeroWaitcnt(bool IncludeVSCnt) const override;
};

class WaitcntGeneratorGFX12Plus final : public WaitcntGenerator {
protected:
  bool IsExpertMode;
  static constexpr const HWEvents
      WaitEventMaskForInstGFX12Plus[AMDGPU::NUM_INST_CNTS] = {
          HWEvents::VMEM_READ_ACCESS | HWEvents::VMEM_INV_ACCESS |
              HWEvents::VMEM_IMAGE_ACCESS | HWEvents::VMEM_FORMAT_ACCESS,
          HWEvents::LDS_ACCESS | HWEvents::GDS_ACCESS,
          HWEvents::EXP_GPR_LOCK | HWEvents::GDS_GPR_LOCK |
              HWEvents::VMW_GPR_LOCK | HWEvents::EXP_PARAM_ACCESS |
              HWEvents::EXP_POS_ACCESS | HWEvents::EXP_LDS_ACCESS,

          HWEvents::VMEM_WRITE_ACCESS | HWEvents::SCRATCH_WRITE_ACCESS |
              HWEvents::IMAGE_WRITE_ACCESS,
          HWEvents::VMEM_SAMPLER_READ_ACCESS,
          HWEvents::VMEM_BVH_READ_ACCESS,

          HWEvents::SMEM_ACCESS | HWEvents::SQ_MESSAGE | HWEvents::SCC_WRITE,
          HWEvents::VMEM_GROUP | HWEvents::SMEM_GROUP,
          HWEvents::ASYNC_WRITE | HWEvents::ASYNC_READ,
          HWEvents::TENSOR_ACCESS,
          HWEvents::VGPR_CSMACC_READ | HWEvents::VGPR_DPMACC_READ |
              HWEvents::VGPR_TRANS_READ | HWEvents::VGPR_XDL_READ,
          HWEvents::VGPR_CSMACC_WRITE | HWEvents::VGPR_DPMACC_WRITE |
              HWEvents::VGPR_TRANS_WRITE | HWEvents::VGPR_XDL_WRITE,
          HWEvents::VGPR_LDS_READ | HWEvents::VGPR_FLAT_READ |
              HWEvents::VGPR_VMEM_READ};

public:
  WaitcntGeneratorGFX12Plus() = delete;
  WaitcntGeneratorGFX12Plus(const MachineFunction &MF,
                            AMDGPU::InstCounterType MaxCounter,
                            const AMDGPU::HardwareLimits &Limits,
                            bool IsExpertMode)
      : WaitcntGenerator(MF, MaxCounter, Limits), IsExpertMode(IsExpertMode) {}

  bool applyPreexistingWaitcnt(WaitcntBrackets &ScoreBrackets,
                               MachineInstr &OldWaitcntInstr,
                               AMDGPU::Waitcnt &Wait,
                               MachineBasicBlock::instr_iterator It) override;

  bool createNewWaitcnt(MachineBasicBlock &Block,
                        MachineBasicBlock::instr_iterator It,
                        AMDGPU::Waitcnt Wait,
                        const WaitcntBrackets &ScoreBrackets) override;

  HWEvents getWaitEvents(AMDGPU::InstCounterType T) const override {
    return WaitEventMaskForInstGFX12Plus[T];
  }

  AMDGPU::Waitcnt getAllZeroWaitcnt(bool IncludeVSCnt) const override;
};

// Flags indicating which counters should be flushed in a loop preheader.
struct PreheaderFlushFlags {
  bool FlushVmCnt = false;
  bool FlushDsCnt = false;
};

// The counters on which a VGPR waits for a memory read. A register is hoisted
// to the preheader on all of them.
constexpr AMDGPU::InstCounterType HoistCounters[] = {
    AMDGPU::LOAD_CNT, AMDGPU::SAMPLE_CNT, AMDGPU::BVH_CNT, AMDGPU::DS_CNT};

// Waits to insert at the end of a loop preheader.
struct PreheaderInfo {
  PreheaderFlushFlags Flags;
  // VGPR units whose pending loads are waited for at the end of the
  // preheader, as if they were used there.
  SmallVector<VMEMID, 4> HoistIDs;
};

// Called for each register dependency found by determineWaitBefore() on one
// of the VGPR memory counters, with the wait count that it needs.
using RegDepCallback = function_ref<void(
    MCRegister Reg, AMDGPU::InstCounterType T, unsigned Count)>;

// Old values of changed entries in the map of scalar load addresses.
using SLoadLog = SmallVector<std::pair<const Value *, MachineBasicBlock *>, 8>;

class SIInsertWaitcnts {
  DenseMap<const Value *, MachineBasicBlock *> SLoadAddresses;
  // If set, the old value of each entry of SLoadAddresses that changes is
  // appended here, null for a new entry.
  SLoadLog *SLoadUndoLog = nullptr;
  DenseMap<MachineBasicBlock *, PreheaderInfo> PreheadersToFlush;
  MachineLoopInfo &MLI;
  MachinePostDominatorTree &PDT;
  AliasAnalysis *AA = nullptr;
  MachineFunction &MF;

  struct BlockInfo {
    std::unique_ptr<WaitcntBrackets> Incoming;
    bool Dirty = true;
    BlockInfo() = default;
    BlockInfo(BlockInfo &&) = default;
    BlockInfo &operator=(BlockInfo &&) = default;
    ~BlockInfo();
  };

  MapVector<MachineBasicBlock *, BlockInfo> BlockInfos;

  bool ForceEmitWaitcnt[AMDGPU::NUM_INST_CNTS] = {};

  std::unique_ptr<WaitcntGenerator> WCG;

  // Remember call and return instructions in the function.
  DenseSet<MachineInstr *> CallInsts;
  DenseSet<MachineInstr *> ReturnInsts;

  // Remember all S_ENDPGM instructions. The boolean flag is true if there might
  // be outstanding stores but definitely no outstanding scratch stores, to help
  // with insertion of DEALLOC_VGPRS messages.
  DenseMap<MachineInstr *, bool> EndPgmInsts;

  AMDGPU::HardwareLimits Limits;

  // Instructions that the preheader wait analysis can still scan or simulate in
  // this function.
  unsigned HoistSimBudget = 0;

public:
  const GCNSubtarget &ST;
  const SIInstrInfo &TII;
  const SIRegisterInfo &TRI;
  const MachineRegisterInfo &MRI;
  AMDGPU::InstCounterType SmemAccessCounter;
  AMDGPU::InstCounterType MaxCounter;
  bool IsExpertMode = false;
  const bool TgSplit;

  SIInsertWaitcnts(MachineLoopInfo &MLI, MachinePostDominatorTree &PDT,
                   AliasAnalysis *AA, MachineFunction &MF)
      : MLI(MLI), PDT(PDT), AA(AA), MF(MF), ST(MF.getSubtarget<GCNSubtarget>()),
        TII(*ST.getInstrInfo()), TRI(TII.getRegisterInfo()),
        MRI(MF.getRegInfo()),
        TgSplit(ST.hasTgSplitSupport() &&
                AMDGPU::isTgSplitEnabled(MF.getFunction())) {}

  const AMDGPU::HardwareLimits &getLimits() const { return Limits; }

  PreheaderFlushFlags getPreheaderFlushFlags(MachineLoop *ML,
                                             const WaitcntBrackets &Brackets);
  PreheaderInfo isPreheaderToFlush(MachineBasicBlock &MBB,
                                   const WaitcntBrackets &ScoreBrackets,
                                   const MachineInstr *OldWaitcntInstr);
  SmallVector<VMEMID, 4>
  analyzePreheaderHoist(MachineLoop *ML, MachineBasicBlock &Preheader,
                        const WaitcntBrackets &ScoreBrackets,
                        const PreheaderFlushFlags &Flags,
                        const MachineInstr *OldWaitcntInstr);
  void addPreheaderHoistWait(const PreheaderInfo &Info,
                             const WaitcntBrackets &ScoreBrackets,
                             AMDGPU::Waitcnt &Wait) const;
  AMDGPU::Waitcnt
  determinePreheaderWaitAtEnd(const PreheaderInfo &Info,
                              const WaitcntBrackets &ScoreBrackets) const;
  bool isVMEMOrFlatVMEM(const MachineInstr &MI) const;
  bool isDSRead(const MachineInstr &MI) const;
  bool mayStoreIncrementingDSCNT(const MachineInstr &MI) const;
  bool run();

  bool isVmemAccess(const MachineInstr &MI) const;
  void recordSLoadAddresses(MachineInstr &MI);
  void eraseSLoadAddresses(ArrayRef<const Value *> Ptrs);
  void startSLoadUndoLog(SLoadLog &Log);
  void undoSLoadAddresses();
  void recordInstForFixups(MachineInstr &MI,
                           const WaitcntBrackets &ScoreBrackets);
  AMDGPU::Waitcnt
  determineWaitBefore(MachineInstr &MI, WaitcntBrackets &ScoreBrackets,
                      const PreheaderInfo *PH = nullptr,
                      RegDepCallback OnRegDep = nullptr,
                      SmallVectorImpl<const Value *> *SLoadsToErase = nullptr);
  bool generateWaitcntInstBefore(MachineInstr &MI,
                                 WaitcntBrackets &ScoreBrackets,
                                 MachineInstr *OldWaitcntInstr,
                                 const PreheaderInfo *PH);
  bool generateWaitcnt(AMDGPU::Waitcnt Wait,
                       MachineBasicBlock::instr_iterator It,
                       MachineBasicBlock &Block, WaitcntBrackets &ScoreBrackets,
                       MachineInstr *OldWaitcntInstr);
  void updateEventWaitcntAfter(MachineInstr &Inst,
                               WaitcntBrackets *ScoreBrackets);
  bool isNextENDPGM(MachineBasicBlock::instr_iterator It,
                    MachineBasicBlock *Block) const;
  AMDGPU::Waitcnt
  determineForcedWaitAfter(const MachineInstr &Inst,
                           const WaitcntBrackets &ScoreBrackets) const;
  bool insertForcedWaitAfter(MachineInstr &Inst, MachineBasicBlock &Block,
                             WaitcntBrackets &ScoreBrackets);
  bool insertWaitcntInBlock(MachineFunction &MF, MachineBasicBlock &Block,
                            WaitcntBrackets &ScoreBrackets);
  /// Removes redundant Soft Xcnt Waitcnts in \p Block emitted by the Memory
  /// Legalizer. Returns true if block was modified.
  bool removeRedundantSoftXcnts(MachineBasicBlock &Block);
  void setSchedulingMode(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
                         bool ExpertMode) const;
  HWEvents getWaitEvents(AMDGPU::InstCounterType T) const {
    return WCG->getWaitEvents(T);
  }
  AMDGPU::InstCounterType getCounterFromEvent(HWEvents E) const {
    return WCG->getCounterFromEvent(E);
  }
};

// This objects maintains the current score brackets of each wait counter, and
// a per-register scoreboard for each wait counter.
//
// We also maintain the latest score for every event type that can change the
// waitcnt in order to know if there are multiple types of events within
// the brackets. When multiple types of event happen in the bracket,
// wait count may get decreased out of order, therefore we need to put in
// "s_waitcnt 0" before use.
class WaitcntBrackets {
public:
  WaitcntBrackets(const SIInsertWaitcnts *Context) : Context(Context) {
    assert(Context->TRI.getNumRegUnits() < REGUNITS_END);
  }

#ifndef NDEBUG
  ~WaitcntBrackets() {
    unsigned NumUnusedVmem = 0, NumUnusedSGPRs = 0;
    for (auto &[ID, Val] : VMem) {
      if (Val.empty())
        ++NumUnusedVmem;
    }
    for (auto &[ID, Val] : SGPRs) {
      if (Val.empty())
        ++NumUnusedSGPRs;
    }

    if (NumUnusedVmem || NumUnusedSGPRs) {
      errs() << "WaitcntBracket had unused entries at destruction time: "
             << NumUnusedVmem << " VMem and " << NumUnusedSGPRs
             << " SGPR unused entries\n";
      std::abort();
    }
  }
#endif

  bool isSmemCounter(AMDGPU::InstCounterType T) const {
    return T == Context->SmemAccessCounter || T == AMDGPU::X_CNT;
  }

  unsigned getOutstanding(AMDGPU::InstCounterType T) const {
    return ScoreUBs[T] - ScoreLBs[T];
  }

  // The score of the last operation issued on \p T. Two scores in one block
  // differ by the number of operations issued between them.
  unsigned getLastScore(AMDGPU::InstCounterType T) const { return ScoreUBs[T]; }

  bool hasPendingVMEM(VMEMID ID, AMDGPU::InstCounterType T) const {
    return getVMemScore(ID, T) > getScoreLB(T);
  }

  /// \Return true if we have no score entries for counter \p T.
  bool empty(AMDGPU::InstCounterType T) const { return getScoreRange(T) == 0; }

private:
  unsigned getScoreLB(AMDGPU::InstCounterType T) const {
    assert(T < AMDGPU::NUM_INST_CNTS);
    return ScoreLBs[T];
  }

  unsigned getScoreUB(AMDGPU::InstCounterType T) const {
    assert(T < AMDGPU::NUM_INST_CNTS);
    return ScoreUBs[T];
  }

  unsigned getScoreRange(AMDGPU::InstCounterType T) const {
    return getScoreUB(T) - getScoreLB(T);
  }

  unsigned getSGPRScore(MCRegUnit RU, AMDGPU::InstCounterType T) const {
    auto It = SGPRs.find(RU);
    return It != SGPRs.end() ? It->second.get(T) : 0;
  }

  unsigned getVMemScore(VMEMID TID, AMDGPU::InstCounterType T) const {
    auto It = VMem.find(TID);
    return It != VMem.end() ? It->second.Scores[T] : 0;
  }

  // Number of ordered XDL writes issued after the VA_VDST write tracked for
  // TID. Only meaningful while that write is pending.
  unsigned getNumOrderedXDLsAfterWrite(VMEMID TID) const {
    return std::min(OrderedXDLCount - VMem.at(TID).OrderedXDLCountAtWrite,
                    getLimit(AMDGPU::VA_VDST_WR) - 1);
  }

public:
  // Do some internal consistency checks.
  void verify() {
    // These track the same underlying hardware counter so the score ranges
    // should be identical.
    assert(getScoreLB(AMDGPU::VA_VDST_RD) == getScoreLB(AMDGPU::VA_VDST_WR));
    assert(getScoreUB(AMDGPU::VA_VDST_RD) == getScoreUB(AMDGPU::VA_VDST_WR));
  }

  bool merge(const WaitcntBrackets &Other);

  bool counterOutOfOrder(AMDGPU::InstCounterType T) const;
  void simplifyWaitcnt(AMDGPU::Waitcnt &Wait) const {
    simplifyWaitcnt(Wait, Wait);
  }
  void simplifyWaitcnt(const AMDGPU::Waitcnt &CheckWait,
                       AMDGPU::Waitcnt &UpdateWait) const;
  void simplifyWaitcnt(AMDGPU::InstCounterType T, unsigned &Count) const;
  void simplifyWaitcnt(AMDGPU::Waitcnt &Wait, AMDGPU::InstCounterType T) const;
  void simplifyXcnt(const AMDGPU::Waitcnt &CheckWait,
                    AMDGPU::Waitcnt &UpdateWait) const;
  void simplifyVmVsrc(const AMDGPU::Waitcnt &CheckWait,
                      AMDGPU::Waitcnt &UpdateWait) const;
  // GLOBAL_INV/BUFFER_INV increment loadcnt/vmcnt but do not write VGPRs, so
  // waits that only drain these events can be omitted.
  void simplifyVmemInvOnlyWait(AMDGPU::Waitcnt &Wait) const {
    // LOAD_CNT also includes store events on targets without VScnt.
    HWEvents LoadEvents =
        PendingEvents & Context->getWaitEvents(AMDGPU::LOAD_CNT);
    if (LoadEvents == HWEvents::VMEM_INV_ACCESS)
      Wait.clear(AMDGPU::LOAD_CNT);
  }

  void determineWaitForPhysReg(AMDGPU::InstCounterType T, MCRegister Reg,
                               AMDGPU::Waitcnt &Wait,
                               const MachineInstr &MI) const;
  MCRegister determineVGPR16Dependency(const MachineInstr &MI,
                                       AMDGPU::InstCounterType T,
                                       MCRegister Reg) const;
  void determineWaitForLDSDMA(AMDGPU::InstCounterType T, VMEMID TID,
                              AMDGPU::Waitcnt &Wait) const;
  void determineWaitForVMEMID(AMDGPU::InstCounterType T, VMEMID ID,
                              AMDGPU::Waitcnt &Wait) const {
    determineWaitForScore(T, getVMemScore(ID, T), Wait);
  }
  AMDGPU::Waitcnt determineAsyncWait(unsigned N, AMDGPU::AsyncStages Stages);
  void tryClearSCCWriteEvent(MachineInstr *Inst);

  void applyWaitcnt(const AMDGPU::Waitcnt &Wait);
  void applyWaitcnt(AMDGPU::InstCounterType T, unsigned Count);
  void applyWaitcnt(const AMDGPU::Waitcnt &Wait, AMDGPU::InstCounterType T);
  void updateByEvent(HWEvents E, MachineInstr &MI);
  void recordAsyncMark(MachineInstr &MI, AMDGPU::AsyncStages Stages);

  HWEvents getPendingEvents() const { return PendingEvents; }
  bool hasPendingEvent() const { return PendingEvents.any(); }
  bool hasPendingEvent(HWEvents E) const { return PendingEvents.contains(E); }
  bool hasPendingEvent(AMDGPU::InstCounterType T) const {
    bool HasPending = (PendingEvents & Context->getWaitEvents(T)).any();
    assert(HasPending == !empty(T) &&
           "Expected pending events iff scoreboard is not empty");
    return HasPending;
  }

  bool hasMixedPendingEvents(AMDGPU::InstCounterType T) const {
    HWEvents Events = PendingEvents & Context->getWaitEvents(T);
    // Return true if more than one bit is set in Events.
    return Events.size() > 1;
  }

  bool hasPendingFlat() const {
    return ((LastFlatDsCnt > ScoreLBs[AMDGPU::DS_CNT] &&
             LastFlatDsCnt <= ScoreUBs[AMDGPU::DS_CNT]) ||
            (LastFlatLoadCnt > ScoreLBs[AMDGPU::LOAD_CNT] &&
             LastFlatLoadCnt <= ScoreUBs[AMDGPU::LOAD_CNT]));
  }

  void setPendingFlat() {
    LastFlatLoadCnt = ScoreUBs[AMDGPU::LOAD_CNT];
    LastFlatDsCnt = ScoreUBs[AMDGPU::DS_CNT];
  }

  bool hasPendingXcntOnlyVmem() const {
    return LastXcntOnlyVmem > ScoreLBs[AMDGPU::X_CNT] &&
           LastXcntOnlyVmem <= ScoreUBs[AMDGPU::X_CNT];
  }

  void setPendingXcntOnlyVmem() { LastXcntOnlyVmem = ScoreUBs[AMDGPU::X_CNT]; }

  // Return true if an xcnt event not tracked by asynccnt may still be
  // outstanding after \p Wait. Waiting for a counter to reach zero completes
  // its operations, which also drains their xcnt.
  bool hasPendingNonAsyncXcnt(
      const AMDGPU::Waitcnt &Wait = AMDGPU::Waitcnt()) const {
    if (hasPendingXcntOnlyVmem() || (hasPendingEvent(HWEvents::SMEM_GROUP) &&
                                     Wait.get(AMDGPU::KM_CNT) != 0))
      return true;
    for (AMDGPU::InstCounterType T : {AMDGPU::LOAD_CNT, AMDGPU::STORE_CNT,
                                      AMDGPU::SAMPLE_CNT, AMDGPU::BVH_CNT}) {
      if (Wait.get(T) != 0 && hasPendingEvent(T))
        return true;
    }
    return false;
  }

  bool hasPendingGDS() const {
    return LastGDS > ScoreLBs[AMDGPU::DS_CNT] &&
           LastGDS <= ScoreUBs[AMDGPU::DS_CNT];
  }

  unsigned getPendingGDSWait() const {
    return std::min(getScoreUB(AMDGPU::DS_CNT) - LastGDS,
                    getLimit(AMDGPU::DS_CNT) - 1);
  }

  void setPendingGDS() { LastGDS = ScoreUBs[AMDGPU::DS_CNT]; }

  // Return true if there might be pending writes to the vgpr-interval by VMEM
  // instructions where the HWEvents in VGPRContext are not contained in E.
  bool hasDifferentVGPRPendingEvents(MCRegister Reg, HWEvents E) const {
    for (MCRegUnit RU : regunits(Reg)) {
      auto It = VMem.find(toVMEMID(RU));
      if (It != VMem.end() && (It->second.VGPRPendingEvents & ~E).any())
        return true;
    }
    return false;
  }

  void clearVGPRPendingEvents(MCRegister Reg) {
    for (MCRegUnit RU : regunits(Reg)) {
      if (auto It = VMem.find(toVMEMID(RU)); It != VMem.end()) {
        It->second.VGPRPendingEvents = HWEvents::NONE;
        if (It->second.empty())
          VMem.erase(It);
      }
    }
  }

  // Forget that the VGPR \p Reg is a source of a pending X_CNT operation.
  void clearVGPRXcntScore(MCRegister Reg) {
    for (MCRegUnit RU : regunits(Reg)) {
      if (auto It = VMem.find(toVMEMID(RU)); It != VMem.end()) {
        It->second.Scores[AMDGPU::X_CNT] = 0;
        if (It->second.empty())
          VMem.erase(It);
      }
    }
  }

  void setStateOnFunctionEntryOrReturn() {
    setScoreUB(AMDGPU::STORE_CNT,
               getScoreUB(AMDGPU::STORE_CNT) + getLimit(AMDGPU::STORE_CNT));
    PendingEvents |= Context->getWaitEvents(AMDGPU::STORE_CNT);
  }

  ArrayRef<const MachineInstr *> getLDSDMAStores() const {
    return LDSDMAStores;
  }

  bool hasPointSampleAccel(const MachineInstr &MI) const;
  bool hasPointSamplePendingVmemTypes(const MachineInstr &MI,
                                      MCRegister RU) const;

  void print(raw_ostream &) const;
  void dump() const { print(dbgs()); }

  // Free up memory by removing empty entries from the DenseMap that track event
  // scores.
  void purgeEmptyTrackingData();

private:
  unsigned getLimit(AMDGPU::InstCounterType T) const {
    return Context->getLimits().get(T);
  }

  struct MergeInfo {
    unsigned OldLB;
    unsigned OtherLB;
    unsigned MyShift;
    unsigned OtherShift;
  };

  using CounterValueArray = std::array<unsigned, AMDGPU::NUM_INST_CNTS>;

  unsigned getWaitForScore(AMDGPU::InstCounterType T, unsigned Score) const;
  void determineWaitForScore(AMDGPU::InstCounterType T, unsigned Score,
                             AMDGPU::Waitcnt &Wait) const;
  void determineWaitForVAVDSTWrite(VMEMID ID, AMDGPU::Waitcnt &Wait) const;

  static bool mergeScore(const MergeInfo &M, unsigned &Score,
                         unsigned OtherScore);
  bool mergeAsyncMarks(AMDGPU::AsyncStages Stage,
                       ArrayRef<MergeInfo> MergeInfos,
                       ArrayRef<CounterValueArray> OtherMarks);

  iterator_range<MCRegUnitIterator> regunits(MCRegister Reg) const {
    assert(Reg != AMDGPU::SCC && "Shouldn't be used on SCC");
    if (!Context->TRI.isInAllocatableClass(Reg))
      return {{}, {}};
    return Context->TRI.regunits(Reg);
  }

  void setScoreLB(AMDGPU::InstCounterType T, unsigned Val) {
    assert(T < AMDGPU::NUM_INST_CNTS);
    ScoreLBs[T] = Val;
  }

  void setScoreUB(AMDGPU::InstCounterType T, unsigned Val) {
    assert(T < AMDGPU::NUM_INST_CNTS);
    ScoreUBs[T] = Val;

    if (T != AMDGPU::EXP_CNT)
      return;

    if (getScoreRange(AMDGPU::EXP_CNT) > getLimit(AMDGPU::EXP_CNT))
      ScoreLBs[AMDGPU::EXP_CNT] =
          ScoreUBs[AMDGPU::EXP_CNT] - getLimit(AMDGPU::EXP_CNT);
  }

  void setRegScore(MCRegister Reg, AMDGPU::InstCounterType T, unsigned Val) {
    const SIRegisterInfo &TRI = Context->TRI;
    if (Reg == AMDGPU::SCC) {
      SCCScore = Val;
    } else if (TRI.isVectorRegister(Context->MRI, Reg)) {
      for (MCRegUnit RU : regunits(Reg)) {
        auto &Info = VMem[toVMEMID(RU)];
        Info.Scores[T] = Val;
        if (T == AMDGPU::VA_VDST_WR)
          Info.OrderedXDLCountAtWrite = OrderedXDLCount;
      }
    } else if (TRI.isSGPRReg(Context->MRI, Reg)) {
      for (MCRegUnit RU : regunits(Reg))
        SGPRs[RU].get(T) = Val;
    } else {
      llvm_unreachable("Register cannot be tracked/unknown register!");
    }
  }

  void setVMemScore(VMEMID TID, AMDGPU::InstCounterType T, unsigned Val) {
    VMem[TID].Scores[T] = Val;
  }

  void setScoreByOperand(const MachineOperand &Op,
                         AMDGPU::InstCounterType CntTy, unsigned Val);

  const SIInsertWaitcnts *Context;

  unsigned ScoreLBs[AMDGPU::NUM_INST_CNTS] = {0};
  unsigned ScoreUBs[AMDGPU::NUM_INST_CNTS] = {0};
  HWEvents PendingEvents;
  // Remember the last flat memory operation.
  unsigned LastFlatDsCnt = 0;
  unsigned LastFlatLoadCnt = 0;
  // Remember the last VMEM operation that increments xcnt but neither loadcnt
  // nor storecnt, such as a prefetch or an LDS-only FLAT. Async LDS DMA is
  // excluded: it is covered by ASYNC_READ | ASYNC_WRITE instead.
  unsigned LastXcntOnlyVmem = 0;
  // Remember the last GDS operation.
  unsigned LastGDS = 0;
  // Number of VA_VDST ordered XDL writes issued so far. Only differences
  // between values are meaningful, so unsigned wraparound is harmless.
  unsigned OrderedXDLCount = 0;

  // The score tracking logic is fragmented as follows:
  // - VMem: VGPR RegUnits and LDS DMA IDs, see the VMEMID encoding.
  // - SGPRs: SGPR RegUnits
  // - SCC: Non-allocatable and not general purpose: not a SGPR.
  //
  // For the VMem case, if the key is within the range of LDS DMA IDs,
  // then the corresponding index into the `LDSDMAStores` vector below is:
  //   Key - LDSDMA_BEGIN - 1
  // This is because LDSDMA_BEGIN is a generic entry and does not have an
  // associated MachineInstr.
  //
  // TODO: Could we track SCC alongside SGPRs so it's not longer a special case?

  struct VMEMInfo {
    // Scores for all instruction counters. Zero-initialized.
    CounterValueArray Scores{};
    // OrderedXDLCount when the VA_VDST_WR score was set. Every ordered XDL
    // write issued since then remains outstanding while this write is pending.
    unsigned OrderedXDLCountAtWrite = 0;
    // For VGPRs, we need to track an additional fine-grained set of pending
    // events.
    HWEvents VGPRPendingEvents;

    bool empty() const {
      return all_of(Scores, equal_to(0)) && !VGPRPendingEvents;
    }
  };

  /// Wait cnt scores for every sgpr, the DS_CNT (corresponding to LGKMcnt
  /// pre-gfx12) or KM_CNT (gfx12+ only), and X_CNT (gfx1250) are relevant.
  class SGPRInfo {
    /// Either DS_CNT or KM_CNT score.
    unsigned ScoreDsKmCnt = 0;
    unsigned ScoreXCnt = 0;

  public:
    unsigned get(AMDGPU::InstCounterType T) const {
      assert(
          (T == AMDGPU::DS_CNT || T == AMDGPU::KM_CNT || T == AMDGPU::X_CNT) &&
          "Invalid counter");
      return T == AMDGPU::X_CNT ? ScoreXCnt : ScoreDsKmCnt;
    }
    unsigned &get(AMDGPU::InstCounterType T) {
      assert(
          (T == AMDGPU::DS_CNT || T == AMDGPU::KM_CNT || T == AMDGPU::X_CNT) &&
          "Invalid counter");
      return T == AMDGPU::X_CNT ? ScoreXCnt : ScoreDsKmCnt;
    }

    bool empty() const { return !ScoreDsKmCnt && !ScoreXCnt; }
  };

  DenseMap<VMEMID, VMEMInfo> VMem; // VGPR + LDS DMA
  DenseMap<MCRegUnit, SGPRInfo> SGPRs;

  // Reg score for SCC.
  unsigned SCCScore = 0;
  // The unique instruction that has an SCC write pending, if there is one.
  const MachineInstr *PendingSCCWrite = nullptr;

  // Store representative LDS DMA operations. The only useful info here is
  // alias info. One store is kept per unique AAInfo.
  SmallVector<const MachineInstr *> LDSDMAStores;

  // State of all counters at each async mark encountered so far, per stage.
  std::array<SmallVector<CounterValueArray, 0>, AMDGPU::NumAsyncStages>
      AsyncMarks;

  // But in the rare pathological case, a nest of loops that pushes marks
  // without waiting on any mark can cause AsyncMarks to grow very large. We cap
  // it to a reasonable limit. We can tune this later or potentially introduce a
  // user option to control the value.
  static constexpr unsigned MaxAsyncMarks = 16;

  // Track the upper bound score for async operations that are not part of a
  // mark yet, per stage. Initialized to all zeros.
  std::array<CounterValueArray, AMDGPU::NumAsyncStages> AsyncScore{};
};

SIInsertWaitcnts::BlockInfo::~BlockInfo() = default;

// Runs the wait computation of the pass on the blocks of one loop to the same
// fixpoint as the pass, without changing the function. The destructor restores
// the pass state. Only one simulator can exist at a time. A wait computed for
// an instruction on one round is kept on later rounds, as the pass keeps the
// wait instructions that it inserted.
class LoopWaitSimulator {
public:
  using RegDepFn =
      function_ref<void(const MachineInstr &MI, MCRegister Reg,
                        AMDGPU::InstCounterType T, unsigned Count)>;
  using BeforeWaitFn =
      function_ref<void(const MachineInstr &MI, const WaitcntBrackets &Brackets,
                        const AMDGPU::Waitcnt &Wait)>;

  LoopWaitSimulator(SIInsertWaitcnts &Pass,
                    ArrayRef<MachineBasicBlock *> Blocks)
      : Pass(Pass), Blocks(Blocks) {
    Pass.startSLoadUndoLog(UndoLog);
  }
  ~LoopWaitSimulator() { Pass.undoSLoadAddresses(); }
  LoopWaitSimulator(const LoopWaitSimulator &) = delete;
  LoopWaitSimulator &operator=(const LoopWaitSimulator &) = delete;

  // Simulate the loop with \p Entry as the state at the header from outside
  // the loop, or with an empty state if \p Entry is null. \p OnRegDep is
  // called for each register dependency on a VGPR memory counter, \p BeforeWait
  // just before each wait is applied. Return false if the simulation runs out
  // of \p Budget or does not reach the fixpoint.
  bool run(const WaitcntBrackets *Entry, unsigned &Budget, RegDepFn OnRegDep,
           BeforeWaitFn BeforeWait);

  // Walk one more iteration from the fixpoint state at the header and set
  // Growing. Only valid after run() returned true. Return false if the
  // simulation runs out of \p Budget.
  bool computeGrowing(unsigned &Budget);

  // Return true if an iteration that starts from the fixpoint state at the
  // header reaches a back edge with more operations outstanding on \p T than
  // it started with, that is, the operations of the loop on \p T accumulate
  // over the iterations. Only valid after computeGrowing() returned true.
  bool hasGrowingTraffic(AMDGPU::InstCounterType T) const { return Growing[T]; }

private:
  static constexpr unsigned MaxRounds = 8;

  // Walk \p MBB from \p Brackets with the waits of the pass. Return false if
  // the simulation runs out of \p Budget.
  bool walkBlock(MachineBasicBlock &MBB, WaitcntBrackets &Brackets,
                 unsigned &Budget, RegDepFn OnRegDep, BeforeWaitFn BeforeWait);

  SIInsertWaitcnts &Pass;
  ArrayRef<MachineBasicBlock *> Blocks;
  DenseMap<const MachineBasicBlock *, unsigned> Index;
  DenseMap<const MachineInstr *, AMDGPU::Waitcnt> Emitted;
  DenseMap<const MachineBasicBlock *, std::unique_ptr<WaitcntBrackets>> In;
  std::array<bool, AMDGPU::NUM_INST_CNTS> Growing{};
  SLoadLog UndoLog;
};

// Records the state at some instructions of a loop during a simulation: the
// wait there, the outstanding operations, and the later waits in the same block
// within MinDistance instructions.
class LoopUseRecorder {
public:
  struct LaterWait {
    const MachineInstr *MI;
    AMDGPU::InstCounterType T;
    unsigned Wait;
    // The wait count, less the operations issued on T since the use.
    unsigned Count;
  };
  struct UseState {
    AMDGPU::Waitcnt Wait;
    std::array<unsigned, AMDGPU::NUM_INST_CNTS> Outstanding{};
    std::array<unsigned, AMDGPU::NUM_INST_CNTS> LastScore{};
    SmallVector<LaterWait, 4> Later;
  };

  explicit LoopUseRecorder(unsigned MinDistance) : MinDistance(MinDistance) {}
  LoopUseRecorder(const LoopUseRecorder &) = delete;
  LoopUseRecorder &operator=(const LoopUseRecorder &) = delete;

  void addUse(const MachineInstr *MI) { States.try_emplace(MI); }
  const UseState &getUse(const MachineInstr *MI) const {
    return States.find(MI)->second;
  }

  // Called by the simulator just before \p Wait is applied at \p MI.
  void operator()(const MachineInstr &MI, const WaitcntBrackets &Brackets,
                  const AMDGPU::Waitcnt &Wait);

private:
  const unsigned MinDistance;
  DenseMap<const MachineInstr *, UseState> States;
  DenseMap<const MachineBasicBlock *, const MachineInstr *> FirstInst;
  unsigned Pos = 0;
  SmallVector<std::pair<UseState *, unsigned>, 4> Active;
};

void LoopUseRecorder::operator()(const MachineInstr &MI,
                                 const WaitcntBrackets &Brackets,
                                 const AMDGPU::Waitcnt &Wait) {
  // The simulator always walks a block from its first instruction.
  if (FirstInst.try_emplace(MI.getParent(), &MI).first->second == &MI) {
    Pos = 0;
    Active.clear();
  }
  ++Pos;
  llvm::erase_if(Active,
                 [&](const auto &A) { return Pos - A.second >= MinDistance; });
  for (auto [S, Start] : Active) {
    for (AMDGPU::InstCounterType T : HoistCounters) {
      if (Wait.get(T) == ~0u)
        continue;
      unsigned Issued = Brackets.getLastScore(T) - S->LastScore[T];
      S->Later.push_back({&MI, T, Wait.get(T),
                          Wait.get(T) > Issued ? Wait.get(T) - Issued : 0});
    }
  }
  auto It = States.find(&MI);
  if (It == States.end())
    return;
  UseState &S = It->second;
  S.Wait = Wait;
  for (AMDGPU::InstCounterType T : HoistCounters) {
    S.Outstanding[T] = Brackets.getOutstanding(T);
    S.LastScore[T] = Brackets.getLastScore(T);
  }
  S.Later.clear();
  Active.push_back({&S, Pos});
}

bool LoopWaitSimulator::walkBlock(MachineBasicBlock &MBB,
                                  WaitcntBrackets &Brackets, unsigned &Budget,
                                  RegDepFn OnRegDep, BeforeWaitFn BeforeWait) {
  // Charge the block too, it can be empty.
  if (Budget == 0)
    return false;
  --Budget;

  const MachineInstr *CurMI = nullptr;
  auto OnDep = [&](MCRegister Reg, AMDGPU::InstCounterType T, unsigned Count) {
    if (OnRegDep)
      OnRegDep(*CurMI, Reg, T, Count);
  };
  for (MachineInstr &MI : MBB.instrs()) {
    if (isNonWaitcntMetaInst(MI))
      continue;
    if (Budget == 0)
      return false;
    --Budget;

    CurMI = &MI;
    AMDGPU::Waitcnt &Wait = Emitted[&MI];
    SmallVector<const Value *, 2> SLoadsToErase;
    Wait = Wait.combined(
        Pass.determineWaitBefore(MI, Brackets, nullptr, OnDep, &SLoadsToErase));
    Pass.eraseSLoadAddresses(SLoadsToErase);
    if (BeforeWait)
      BeforeWait(MI, Brackets, Wait);
    Brackets.applyWaitcnt(Wait);

    if (MI.getOpcode() == AMDGPU::ASYNCMARK) {
      Brackets.recordAsyncMark(
          MI, AMDGPU::asyncStagesFromMaskOperand(MI.getOperand(0).getImm()));
      continue;
    }
    Pass.recordSLoadAddresses(MI);
    Pass.updateEventWaitcntAfter(MI, &Brackets);
    Brackets.applyWaitcnt(Pass.determineForcedWaitAfter(MI, Brackets));
  }
  return true;
}

bool LoopWaitSimulator::run(const WaitcntBrackets *Entry, unsigned &Budget,
                            RegDepFn OnRegDep, BeforeWaitFn BeforeWait) {
  if (Entry)
    In[Blocks.front()] = std::make_unique<WaitcntBrackets>(*Entry);

  for (auto [I, MBB] : enumerate(Blocks))
    Index[MBB] = I;
  SmallVector<bool> Dirty(Blocks.size(), true);

  for (unsigned Round = 0; Round != MaxRounds; ++Round) {
    bool Repeat = false;
    for (auto [I, MBB] : enumerate(Blocks)) {
      if (!Dirty[I])
        continue;
      Dirty[I] = false;

      auto InIt = In.find(MBB);
      auto Brackets = InIt != In.end()
                          ? std::make_unique<WaitcntBrackets>(*InIt->second)
                          : std::make_unique<WaitcntBrackets>(&Pass);
      if (!walkBlock(*MBB, *Brackets, Budget, OnRegDep, BeforeWait))
        return false;

      if (!Brackets->hasPendingEvent())
        continue;
      for (MachineBasicBlock *Succ : MBB->successors()) {
        auto IndexIt = Index.find(Succ);
        if (IndexIt == Index.end())
          continue;
        std::unique_ptr<WaitcntBrackets> &SuccIn = In[Succ];
        if (!SuccIn)
          SuccIn = std::make_unique<WaitcntBrackets>(*Brackets);
        else if (!SuccIn->merge(*Brackets))
          continue;
        Dirty[IndexIt->second] = true;
        if (IndexIt->second <= I)
          Repeat = true;
      }
    }
    if (!Repeat)
      return true;
  }
  return false;
}

// The fixpoint does not show accumulating operations by itself: merge() grows
// the pending range of a counter without reporting a change when no score or
// event changes, so the blocks are not walked again. Walk the loop once more
// and compare the outstanding operations at the back edges with those at the
// header.
bool LoopWaitSimulator::computeGrowing(unsigned &Budget) {
  MachineBasicBlock *Header = Blocks.front();
  DenseMap<const MachineBasicBlock *, std::unique_ptr<WaitcntBrackets>> Iter;
  auto HeaderIt = In.find(Header);
  Iter[Header] = HeaderIt != In.end()
                     ? std::make_unique<WaitcntBrackets>(*HeaderIt->second)
                     : std::make_unique<WaitcntBrackets>(&Pass);
  std::array<unsigned, AMDGPU::NUM_INST_CNTS> AtHeader{};
  for (AMDGPU::InstCounterType T : AMDGPU::inst_counter_types())
    AtHeader[T] = Iter[Header]->getOutstanding(T);

  for (auto [I, MBB] : enumerate(Blocks)) {
    auto It = Iter.find(MBB);
    if (It == Iter.end())
      continue;
    std::unique_ptr<WaitcntBrackets> Brackets = std::move(It->second);
    if (!walkBlock(*MBB, *Brackets, Budget, nullptr, nullptr))
      return false;
    for (MachineBasicBlock *Succ : MBB->successors()) {
      if (Succ == Header) {
        for (AMDGPU::InstCounterType T : AMDGPU::inst_counter_types())
          Growing[T] |= Brackets->getOutstanding(T) > AtHeader[T];
        continue;
      }
      auto IndexIt = Index.find(Succ);
      if (IndexIt == Index.end() || IndexIt->second <= I)
        continue;
      std::unique_ptr<WaitcntBrackets> &SuccIn = Iter[Succ];
      if (!SuccIn)
        SuccIn = std::make_unique<WaitcntBrackets>(*Brackets);
      else
        SuccIn->merge(*Brackets);
    }
  }
  return true;
}

class SIInsertWaitcntsLegacy : public MachineFunctionPass {
public:
  static char ID;
  SIInsertWaitcntsLegacy() : MachineFunctionPass(ID) {}

  bool runOnMachineFunction(MachineFunction &MF) override;

  StringRef getPassName() const override {
    return "SI insert wait instructions";
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addRequired<MachinePostDominatorTreeWrapperPass>();
    AU.addUsedIfAvailable<AAResultsWrapperPass>();
    AU.addPreserved<AAResultsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end anonymous namespace

void WaitcntBrackets::setScoreByOperand(const MachineOperand &Op,
                                        AMDGPU::InstCounterType CntTy,
                                        unsigned Score) {
  setRegScore(Op.getReg().asMCReg(), CntTy, Score);
}

// Return true if the subtarget is one that enables Point Sample Acceleration
// and the MachineInstr passed in is one to which it might be applied (the
// hardware makes this decision based on several factors, but we can't determine
// this at compile time, so we have to assume it might be applied if the
// instruction supports it).
bool WaitcntBrackets::hasPointSampleAccel(const MachineInstr &MI) const {
  if (!Context->ST.hasPointSampleAccel() || !SIInstrInfo::isMIMG(MI))
    return false;

  const AMDGPU::MIMGInfo *Info = AMDGPU::getMIMGInfo(MI.getOpcode());
  const AMDGPU::MIMGBaseOpcodeInfo *BaseInfo =
      AMDGPU::getMIMGBaseOpcodeInfo(Info->BaseOpcode);
  return BaseInfo->PointSampleAccel;
}

// Return true if the subtarget enables Point Sample Acceleration, the supplied
// MachineInstr is one to which it might be applied and the supplied interval is
// one that has outstanding writes to vmem-types different than VMEM_NOSAMPLER
// (this is the type that a point sample accelerated instruction effectively
// becomes)
bool WaitcntBrackets::hasPointSamplePendingVmemTypes(const MachineInstr &MI,
                                                     MCRegister Reg) const {
  if (!hasPointSampleAccel(MI))
    return false;

  return hasDifferentVGPRPendingEvents(Reg, HWEvents::VMEM_READ_ACCESS);
}

void WaitcntBrackets::updateByEvent(HWEvents E, MachineInstr &Inst) {
  assert(E.size() == 1 && "Expected singular event!");
  AMDGPU::InstCounterType T = Context->getCounterFromEvent(E);
  assert(T < Context->MaxCounter);

  unsigned UB = getScoreUB(T);
  unsigned Increment = 1;
  if ((T == AMDGPU::VA_VDST_RD || T == AMDGPU::VA_VDST_WR) &&
      AMDGPU::getHasMatrixScale(Inst.getOpcode()) &&
      Context->ST.hasVOP3PX2IncrementsVaVdstTwice()) {
    // V_WMMA_SCALE instructions use VOP3PX2 encoding. Hardware treats this as
    // two VOP3P instructions and increments VA_VDST twice.
    Increment = 2;
  }
  unsigned CurrScore = UB + Increment;
  if (CurrScore <= UB)
    report_fatal_error("InsertWaitcnt score wraparound");
  // PendingEvents and ScoreUB need to be update regardless if this event
  // changes the score of a register or not.
  // Examples including vm_cnt when buffer-store or lgkm_cnt when send-message.
  PendingEvents |= E;
  setScoreUB(T, CurrScore);

  // Count this write before recording its own destination, so the
  // destination does not count itself. A VOP3PX2 WMMA counts once even though
  // it increments VA_VDST twice: only its WMMA half is an ordered XDL write.
  if (E == HWEvents::VGPR_XDL_WRITE && Context->TII.isVAVDSTOrderedXDL(Inst))
    ++OrderedXDLCount;

  const SIRegisterInfo &TRI = Context->TRI;
  const MachineRegisterInfo &MRI = Context->MRI;
  const SIInstrInfo &TII = Context->TII;

  if (T == AMDGPU::EXP_CNT) {
    // Put score on the source vgprs. If this is a store, just use those
    // specific register(s).
    if (TII.isDS(Inst) && Inst.mayLoadOrStore()) {
      // All GDS operations must protect their address register (same as
      // export.)
      if (const auto *AddrOp = TII.getNamedOperand(Inst, AMDGPU::OpName::addr))
        setScoreByOperand(*AddrOp, AMDGPU::EXP_CNT, CurrScore);

      if (Inst.mayStore()) {
        if (const auto *Data0 =
                TII.getNamedOperand(Inst, AMDGPU::OpName::data0))
          setScoreByOperand(*Data0, AMDGPU::EXP_CNT, CurrScore);
        if (const auto *Data1 =
                TII.getNamedOperand(Inst, AMDGPU::OpName::data1))
          setScoreByOperand(*Data1, AMDGPU::EXP_CNT, CurrScore);
      } else if (SIInstrInfo::isAtomicRet(Inst) && !SIInstrInfo::isGWS(Inst) &&
                 Inst.getOpcode() != AMDGPU::DS_APPEND &&
                 Inst.getOpcode() != AMDGPU::DS_CONSUME &&
                 Inst.getOpcode() != AMDGPU::DS_ORDERED_COUNT) {
        for (const MachineOperand &Op : Inst.all_uses()) {
          if (TRI.isVectorRegister(MRI, Op.getReg()))
            setScoreByOperand(Op, AMDGPU::EXP_CNT, CurrScore);
        }
      }
    } else if (TII.isFLAT(Inst)) {
      if (Inst.mayStore()) {
        setScoreByOperand(*TII.getNamedOperand(Inst, AMDGPU::OpName::data),
                          AMDGPU::EXP_CNT, CurrScore);
      } else if (SIInstrInfo::isAtomicRet(Inst)) {
        setScoreByOperand(*TII.getNamedOperand(Inst, AMDGPU::OpName::data),
                          AMDGPU::EXP_CNT, CurrScore);
      }
    } else if (TII.isMIMG(Inst)) {
      if (Inst.mayStore()) {
        setScoreByOperand(Inst.getOperand(0), AMDGPU::EXP_CNT, CurrScore);
      } else if (SIInstrInfo::isAtomicRet(Inst)) {
        setScoreByOperand(*TII.getNamedOperand(Inst, AMDGPU::OpName::data),
                          AMDGPU::EXP_CNT, CurrScore);
      }
    } else if (TII.isMTBUF(Inst)) {
      if (Inst.mayStore())
        setScoreByOperand(Inst.getOperand(0), AMDGPU::EXP_CNT, CurrScore);
    } else if (TII.isMUBUF(Inst)) {
      if (Inst.mayStore()) {
        setScoreByOperand(Inst.getOperand(0), AMDGPU::EXP_CNT, CurrScore);
      } else if (SIInstrInfo::isAtomicRet(Inst)) {
        setScoreByOperand(*TII.getNamedOperand(Inst, AMDGPU::OpName::data),
                          AMDGPU::EXP_CNT, CurrScore);
      }
    } else if (TII.isLDSDIR(Inst)) {
      // LDSDIR instructions attach the score to the destination.
      setScoreByOperand(*TII.getNamedOperand(Inst, AMDGPU::OpName::vdst),
                        AMDGPU::EXP_CNT, CurrScore);
    } else {
      if (TII.isEXP(Inst)) {
        // For export the destination registers are really temps that
        // can be used as the actual source after export patching, so
        // we need to treat them like sources and set the EXP_CNT
        // score.
        for (MachineOperand &DefMO : Inst.all_defs()) {
          if (TRI.isVGPR(MRI, DefMO.getReg())) {
            setScoreByOperand(DefMO, AMDGPU::EXP_CNT, CurrScore);
          }
        }
      }
      for (const MachineOperand &Op : Inst.all_uses()) {
        if (TRI.isVectorRegister(MRI, Op.getReg()))
          setScoreByOperand(Op, AMDGPU::EXP_CNT, CurrScore);
      }
    }
  } else if (T == AMDGPU::X_CNT) {
    HWEvents OtherEvent =
        E == HWEvents::SMEM_GROUP ? HWEvents::VMEM_GROUP : HWEvents::SMEM_GROUP;
    if (PendingEvents.contains(OtherEvent)) {
      // Hardware inserts an implicit xcnt between interleaved
      // SMEM and VMEM operations. So there will never be
      // outstanding address translations for both SMEM and
      // VMEM at the same time.
      setScoreLB(T, getScoreUB(T) - 1);
      PendingEvents -= OtherEvent;
    }
    for (const MachineOperand &Op : Inst.all_uses()) {
      // Async ops have an implicit use of ASYNCcnt, which is not a real
      // register.
      if (Op.getReg() == AMDGPU::ASYNCcnt)
        continue;
      setScoreByOperand(Op, T, CurrScore);
    }
  } else if (T == AMDGPU::VA_VDST_RD || T == AMDGPU::VA_VDST_WR ||
             T == AMDGPU::VM_VSRC) {
    // Match the score to the VGPR destination or source registers as
    // appropriate
    for (const MachineOperand &Op : Inst.operands()) {
      if (!Op.isReg())
        continue;

      // Skip based on counter type and operand type
      if (T == AMDGPU::VA_VDST_RD && Op.isDef())
        continue; // RD tracks reads only
      if (T == AMDGPU::VA_VDST_WR && Op.isUse())
        continue; // WR tracks writes only
      if (T == AMDGPU::VM_VSRC && Op.isDef())
        continue;

      if (TRI.isVectorRegister(Context->MRI, Op.getReg()))
        setScoreByOperand(Op, T, CurrScore);
    }
  } else /* LGKM_CNT || EXP_CNT || VS_CNT || NUM_INST_CNTS */ {
    // Match the score to the destination registers.
    //
    // Check only explicit operands. Stores, especially spill stores, include
    // implicit uses and defs of their super registers which would create an
    // artificial dependency, while these are there only for register liveness
    // accounting purposes.
    //
    // Special cases where implicit register defs exists, such as M0 or VCC,
    // but none with memory instructions.
    for (const MachineOperand &Op : Inst.defs()) {
      if (T == AMDGPU::LOAD_CNT || T == AMDGPU::SAMPLE_CNT ||
          T == AMDGPU::BVH_CNT) {
        if (!TRI.isVectorRegister(MRI, Op.getReg())) // TODO: add wrapper
          continue;
        if (updateVMCntOnly(Inst)) {
          // updateVMCntOnly should only leave us with VGPRs
          // MUBUF, MTBUF, MIMG, FlatGlobal, and FlatScratch only have VGPR/AGPR
          // defs.
          assert(TRI.isVectorRegister(MRI, Op.getReg()));
          HWEvents VGPRContext =
              AMDGPU::getSimplifiedVMEMEventsFor(Inst, Context->ST);
          // If instruction can have Point Sample Accel applied, we have to flag
          // this with another potential dependency
          if (hasPointSampleAccel(Inst))
            VGPRContext |= HWEvents::VMEM_READ_ACCESS;
          for (MCRegUnit RU : regunits(Op.getReg().asMCReg()))
            VMem[toVMEMID(RU)].VGPRPendingEvents |= VGPRContext;
        }
      }
      setScoreByOperand(Op, T, CurrScore);
    }
    if (Inst.mayStore() &&
        (TII.isDS(Inst) || TII.isNonAsyncLdsDmaWrite(Inst))) {
      // MUBUF and FLAT LDS DMA operations need a wait on vmcnt before LDS
      // written can be accessed. A load from LDS to VMEM does not need a wait.
      //
      // The "Slot" is the offset from LDSDMA_BEGIN. If it's non-zero, then
      // there is a MachineInstr in LDSDMAStores used to track this LDSDMA
      // store. The "Slot" is the index into LDSDMAStores + 1.
      size_t Slot = 0;
      for (const auto *MemOp : Inst.memoperands()) {
        if (!MemOp->isStore() ||
            MemOp->getAddrSpace() != AMDGPUAS::LOCAL_ADDRESS)
          continue;
        // Comparing just AA info does not guarantee memoperands are equal
        // in general, but this is so for LDS DMA in practice.
        auto AAI = MemOp->getAAInfo();
        // Alias scope information gives a way to definitely identify an
        // original memory object and practically produced in the module LDS
        // lowering pass. If there is no scope available we will not be able
        // to disambiguate LDS aliasing as after the module lowering all LDS
        // is squashed into a single big object.
        if (!AAI || !AAI.Scope)
          break;
        for (size_t I = 0, E = LDSDMAStores.size(); I != E && !Slot; ++I) {
          for (const auto *MemOp : LDSDMAStores[I]->memoperands()) {
            if (MemOp->isStore() && AAI == MemOp->getAAInfo()) {
              Slot = I + 1;
              break;
            }
          }
        }
        if (Slot)
          break;
        // The slot may not be valid because it can be >= NUM_LDSDMA which
        // means the scoreboard cannot track it. We still want to preserve the
        // MI in order to check alias information, though.
        LDSDMAStores.push_back(&Inst);
        Slot = LDSDMAStores.size();
        break;
      }
      setVMemScore(LDSDMA_BEGIN, T, CurrScore);
      if (Slot && Slot < NUM_LDSDMA)
        setVMemScore(LDSDMA_BEGIN + static_cast<VMEMID>(Slot), T, CurrScore);
    }

    AMDGPU::AsyncStages Stage = TII.getAsyncStage(Inst);
    if (any(Stage))
      AsyncScore[AMDGPU::getAsyncStageIndex(Stage)][T] = CurrScore;

    if (SIInstrInfo::isSBarrierSCCWrite(Inst.getOpcode())) {
      setRegScore(AMDGPU::SCC, T, CurrScore);
      PendingSCCWrite = &Inst;
    }
  }
}

void WaitcntBrackets::recordAsyncMark(MachineInstr &Inst,
                                      AMDGPU::AsyncStages Stages) {
  // In the absence of loops, AsyncMarks can grow linearly with the program
  // until we encounter an ASYNCMARK_WAIT. We could drop the oldest mark above a
  // limit every time we push a new mark, but that seems like unnecessary work
  // in practical cases. We do separately truncate the array when processing a
  // loop, which should be sufficient.
  //
  // A mark is inserted in every stage named. Each stage gets a copy of its
  // corresponding score.
  LLVM_DEBUG(dbgs() << "recordAsyncMark(stages=" << Stages << "):\n" << Inst);
  for (AMDGPU::AsyncStages S : AMDGPU::asyncStages(Stages)) {
    unsigned SI = AMDGPU::getAsyncStageIndex(S);
    AsyncMarks[SI].push_back(AsyncScore[SI]);
    LLVM_DEBUG({
      dbgs() << "  stage " << S << ":\n";
      for (const auto &Mark : AsyncMarks[SI]) {
        dbgs() << "    ";
        llvm::interleaveComma(Mark, dbgs());
        dbgs() << '\n';
      }
    });
  }
}

void WaitcntBrackets::print(raw_ostream &OS) const {
  const GCNSubtarget &ST = Context->ST;

  for (auto T : inst_counter_types(Context->MaxCounter)) {
    unsigned SR = getScoreRange(T);
    switch (T) {
    case AMDGPU::LOAD_CNT:
      OS << "    " << (ST.hasExtendedWaitCounts() ? "LOAD" : "VM") << "_CNT("
         << SR << "):";
      break;
    case AMDGPU::DS_CNT:
      OS << "    " << (ST.hasExtendedWaitCounts() ? "DS" : "LGKM") << "_CNT("
         << SR << "):";
      break;
    case AMDGPU::EXP_CNT:
      OS << "    EXP_CNT(" << SR << "):";
      break;
    case AMDGPU::STORE_CNT:
      OS << "    " << (ST.hasExtendedWaitCounts() ? "STORE" : "VS") << "_CNT("
         << SR << "):";
      break;
    case AMDGPU::SAMPLE_CNT:
      OS << "    SAMPLE_CNT(" << SR << "):";
      break;
    case AMDGPU::BVH_CNT:
      OS << "    BVH_CNT(" << SR << "):";
      break;
    case AMDGPU::KM_CNT:
      OS << "    KM_CNT(" << SR << "):";
      break;
    case AMDGPU::X_CNT:
      OS << "    X_CNT(" << SR << "):";
      break;
    case AMDGPU::ASYNC_CNT:
      OS << "    ASYNC_CNT(" << SR << "):";
      break;
    case AMDGPU::VA_VDST_RD:
      OS << "    VA_VDST_RD(" << SR << "): ";
      break;
    case AMDGPU::VA_VDST_WR:
      OS << "    VA_VDST_WR(" << SR << "): ";
      break;
    case AMDGPU::VM_VSRC:
      OS << "    VM_VSRC(" << SR << "): ";
      break;
    default:
      OS << "    UNKNOWN(" << SR << "):";
      break;
    }

    if (SR != 0) {
      // Print vgpr scores.
      unsigned LB = getScoreLB(T);

      SmallVector<VMEMID> SortedVMEMIDs(VMem.keys());
      sort(SortedVMEMIDs);

      for (auto ID : SortedVMEMIDs) {
        unsigned RegScore = VMem.at(ID).Scores[T];
        if (RegScore <= LB)
          continue;
        unsigned RelScore = RegScore - LB - 1;
        if (ID < REGUNITS_END) {
          OS << ' ' << RelScore << ':'
             << printRegUnit(static_cast<MCRegUnit>(ID), &Context->TRI);
        } else {
          assert(ID >= LDSDMA_BEGIN && ID < LDSDMA_END &&
                 "Unhandled/unexpected ID value!");
          OS << ' ' << RelScore << ":LDSDMA" << ID;
        }
      }

      // Also need to print sgpr scores for lgkm_cnt or xcnt.
      if (isSmemCounter(T)) {
        SmallVector<MCRegUnit> SortedSMEMIDs(SGPRs.keys());
        sort(SortedSMEMIDs);
        for (auto ID : SortedSMEMIDs) {
          unsigned RegScore = SGPRs.at(ID).get(T);
          if (RegScore <= LB)
            continue;
          unsigned RelScore = RegScore - LB - 1;
          OS << ' ' << RelScore << ':'
             << printRegUnit(static_cast<MCRegUnit>(ID), &Context->TRI);
        }
      }

      if (T == AMDGPU::KM_CNT && SCCScore > 0)
        OS << ' ' << SCCScore << ":scc";
    }
    OS << '\n';
  }

  OS << "Pending Events: ";
  if (hasPendingEvent()) {
    OS << getPendingEvents();
  } else {
    OS << "none";
  }
  OS << '\n';

  for (AMDGPU::AsyncStages S : AMDGPU::asyncStages(AMDGPU::AsyncStages::ALL)) {
    unsigned SI = AMDGPU::getAsyncStageIndex(S);
    const CounterValueArray &Score = AsyncScore[SI];
    OS << "Async score (stage " << S << "): ";
    if (llvm::all_of(Score, [](unsigned V) { return V == 0; }))
      OS << "none";
    else
      llvm::interleaveComma(Score, OS);
    OS << '\n';

    OS << "Async marks (stage " << S << "): " << AsyncMarks[SI].size() << '\n';

    for (const auto &Mark : AsyncMarks[SI]) {
      for (auto T : AMDGPU::inst_counter_types()) {
        unsigned MarkedScore = Mark[T];
        switch (T) {
        case AMDGPU::LOAD_CNT:
          OS << "  " << (ST.hasExtendedWaitCounts() ? "LOAD" : "VM")
             << "_CNT: " << MarkedScore;
          break;
        case AMDGPU::DS_CNT:
          OS << "  " << (ST.hasExtendedWaitCounts() ? "DS" : "LGKM")
             << "_CNT: " << MarkedScore;
          break;
        case AMDGPU::EXP_CNT:
          OS << "  EXP_CNT: " << MarkedScore;
          break;
        case AMDGPU::STORE_CNT:
          OS << "  " << (ST.hasExtendedWaitCounts() ? "STORE" : "VS")
             << "_CNT: " << MarkedScore;
          break;
        case AMDGPU::SAMPLE_CNT:
          OS << "  SAMPLE_CNT: " << MarkedScore;
          break;
        case AMDGPU::BVH_CNT:
          OS << "  BVH_CNT: " << MarkedScore;
          break;
        case AMDGPU::KM_CNT:
          OS << "  KM_CNT: " << MarkedScore;
          break;
        case AMDGPU::X_CNT:
          OS << "  X_CNT: " << MarkedScore;
          break;
        case AMDGPU::ASYNC_CNT:
          OS << "  ASYNC_CNT: " << MarkedScore;
          break;
        default:
          OS << "  UNKNOWN: " << MarkedScore;
          break;
        }
      }
      OS << '\n';
    }
  }
  OS << '\n';
}

/// Simplify \p UpdateWait by removing waits that are redundant based on the
/// current WaitcntBrackets and any other waits specified in \p CheckWait.
void WaitcntBrackets::simplifyWaitcnt(const AMDGPU::Waitcnt &CheckWait,
                                      AMDGPU::Waitcnt &UpdateWait) const {
  simplifyWaitcnt(UpdateWait, AMDGPU::LOAD_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::EXP_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::DS_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::STORE_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::SAMPLE_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::BVH_CNT);
  simplifyWaitcnt(UpdateWait, AMDGPU::KM_CNT);
  simplifyXcnt(CheckWait, UpdateWait);
  simplifyWaitcnt(UpdateWait, AMDGPU::VA_VDST_RD);
  simplifyWaitcnt(UpdateWait, AMDGPU::VA_VDST_WR);
  simplifyVmVsrc(CheckWait, UpdateWait);
  simplifyWaitcnt(UpdateWait, AMDGPU::ASYNC_CNT);
}

void WaitcntBrackets::simplifyWaitcnt(AMDGPU::InstCounterType T,
                                      unsigned &Count) const {
  // The number of outstanding events for this type, T, can be calculated
  // as (UB - LB). If the current Count is greater than or equal to the number
  // of outstanding events, then the wait for this counter is redundant.
  if (Count >= getScoreRange(T))
    Count = ~0u;
}

void WaitcntBrackets::simplifyWaitcnt(AMDGPU::Waitcnt &Wait,
                                      AMDGPU::InstCounterType T) const {
  unsigned Cnt = Wait.get(T);
  simplifyWaitcnt(T, Cnt);
  Wait.set(T, Cnt);
}

void WaitcntBrackets::simplifyXcnt(const AMDGPU::Waitcnt &CheckWait,
                                   AMDGPU::Waitcnt &UpdateWait) const {
  // Try to simplify xcnt further by checking for joint kmcnt and loadcnt
  // optimizations. On entry to a block with multiple predescessors, there may
  // be pending SMEM and VMEM events active at the same time.
  // In such cases, only clear one active event at a time.
  // TODO: Revisit xcnt optimizations for gfx1250.
  // Wait on XCNT is redundant if we are already waiting for a load to complete.
  // SMEM can return out of order, so only omit XCNT wait if we are waiting till
  // zero.
  if (CheckWait.get(AMDGPU::KM_CNT) == 0 &&
      hasPendingEvent(HWEvents::SMEM_GROUP))
    UpdateWait.set(AMDGPU::X_CNT, ~0u);
  // If we have pending store we cannot optimize XCnt because we do not wait for
  // stores. VMEM loads retun in order, so if we only have loads XCnt is
  // decremented to the same number as LOADCnt. That does not hold while a
  // VMEM operation that LOADCnt does not count is in flight.
  if (CheckWait.get(AMDGPU::LOAD_CNT) != ~0u &&
      hasPendingEvent(HWEvents::VMEM_GROUP) &&
      !hasPendingEvent(AMDGPU::STORE_CNT) && !hasPendingXcntOnlyVmem() &&
      !hasPendingEvent(HWEvents::ASYNC_READ) &&
      !hasPendingEvent(HWEvents::ASYNC_WRITE) &&
      CheckWait.get(AMDGPU::X_CNT) >= CheckWait.get(AMDGPU::LOAD_CNT))
    UpdateWait.set(AMDGPU::X_CNT, ~0u);
  // asynccnt==0 completes every async op, which also drains their xcnt.
  if (CheckWait.get(AMDGPU::ASYNC_CNT) == 0 &&
      (hasPendingEvent(HWEvents::ASYNC_READ) ||
       hasPendingEvent(HWEvents::ASYNC_WRITE)) &&
      !hasPendingNonAsyncXcnt(CheckWait))
    UpdateWait.set(AMDGPU::X_CNT, ~0u);
  simplifyWaitcnt(UpdateWait, AMDGPU::X_CNT);
}

void WaitcntBrackets::simplifyVmVsrc(const AMDGPU::Waitcnt &CheckWait,
                                     AMDGPU::Waitcnt &UpdateWait) const {
  // Waiting for a VMEM counter (like LOAD_CNT) implies an equivalent wait for
  // VM_VSRC, because if the VMEM operation has completed then it must surely
  // have read its VGPR sources, but only if there are no other outstanding VMEM
  // operations that use a different counter (like SAMPLE_CNT).
  static constexpr AMDGPU::InstCounterType VmemCounters[] = {
      AMDGPU::LOAD_CNT, AMDGPU::STORE_CNT, AMDGPU::SAMPLE_CNT, AMDGPU::BVH_CNT,
      AMDGPU::DS_CNT,   AMDGPU::ASYNC_CNT};
  HWEvents VmemEvents = llvm::accumulate(
      VmemCounters, HWEvents(), [&](HWEvents Acc, AMDGPU::InstCounterType T) {
        return Acc | Context->getWaitEvents(T);
      });
  HWEvents PendingVmemEvents = PendingEvents & VmemEvents;
  for (AMDGPU::InstCounterType T : VmemCounters) {
    unsigned CheckCount = CheckWait.get(T);
    if (UpdateWait.get(AMDGPU::VM_VSRC) >= CheckCount &&
        (CheckCount == 0 || !counterOutOfOrder(T)) &&
        (PendingVmemEvents & ~Context->getWaitEvents(T)) == 0)
      UpdateWait.set(AMDGPU::VM_VSRC, ~0u);
  }

  simplifyWaitcnt(UpdateWait, AMDGPU::VM_VSRC);
}

void WaitcntBrackets::purgeEmptyTrackingData() {
  VMem.remove_if([](const auto &P) { return P.second.empty(); });
  SGPRs.remove_if([](const auto &P) { return P.second.empty(); });
}

// Returns the wait needed for \p ScoreToWait, or ~0u if no wait is needed.
unsigned WaitcntBrackets::getWaitForScore(AMDGPU::InstCounterType T,
                                          unsigned ScoreToWait) const {
  const unsigned LB = getScoreLB(T);
  const unsigned UB = getScoreUB(T);

  // If the score falls within the bracket, we need a waitcnt.
  if ((UB >= ScoreToWait) && (ScoreToWait > LB)) {
    if ((T == AMDGPU::LOAD_CNT || T == AMDGPU::DS_CNT) && hasPendingFlat() &&
        !Context->ST.hasFlatLgkmVMemCountInOrder()) {
      // If there is a pending FLAT operation, and this is a VMem or LGKM
      // waitcnt and the target can report early completion, then we need
      // to force a waitcnt 0.
      return 0;
    }
    if (counterOutOfOrder(T)) {
      // Counter can get decremented out-of-order when there
      // are multiple types event in the bracket. Also emit an s_wait counter
      // with a conservative value of 0 for the counter.
      return 0;
    }
    // If a counter has been maxed out avoid overflow by waiting for
    // MAX(CounterType) - 1 instead.
    return std::min(UB - ScoreToWait, getLimit(T) - 1);
  }
  return ~0u;
}

void WaitcntBrackets::determineWaitForScore(AMDGPU::InstCounterType T,
                                            unsigned ScoreToWait,
                                            AMDGPU::Waitcnt &Wait) const {
  Wait.add(T, getWaitForScore(T, ScoreToWait));
}

void WaitcntBrackets::determineWaitForVAVDSTWrite(VMEMID ID,
                                                  AMDGPU::Waitcnt &Wait) const {
  unsigned Count =
      getWaitForScore(AMDGPU::VA_VDST_WR, getVMemScore(ID, AMDGPU::VA_VDST_WR));
  if (Count == ~0u)
    return;

  // The ordered-XDL count is a wait bound independent of exact event-class
  // ordering. Combine the bounds for this register unit before Wait.add()
  // takes the minimum across all required register-unit dependencies.
  Wait.add(AMDGPU::VA_VDST_WR,
           std::max(Count, getNumOrderedXDLsAfterWrite(ID)));
}

AMDGPU::Waitcnt
WaitcntBrackets::determineAsyncWait(unsigned N, AMDGPU::AsyncStages Stages) {
  // Trim each named stage to at most N marks. The dropped marks imply waits
  // that get accumulated into one Waitcnt,
  // so a wait covering several stages is the union of their requirements.
  AMDGPU::Waitcnt Wait;
  for (AMDGPU::AsyncStages S : AMDGPU::asyncStages(Stages)) {
    auto &StageMarks = AsyncMarks[AMDGPU::getAsyncStageIndex(S)];
    LLVM_DEBUG({
      dbgs() << "Need " << N << " async marks in stage " << S << ". Found "
             << StageMarks.size() << ":\n";
      for (const auto &Mark : StageMarks) {
        llvm::interleaveComma(Mark, dbgs());
        dbgs() << '\n';
      }
    });

    unsigned StageN = N;
    if (StageMarks.size() == MaxAsyncMarks) {
      // Enforcing MaxAsyncMarks here is unnecessary work because the size of
      // MaxAsyncMarks is linear when traversing straightline code. But we do
      // need to check if truncation may have occured at a merge, and adjust N
      // to ensure that a wait is generated.
      LLVM_DEBUG(
          dbgs() << "Possible truncation. Ensuring a non-trivial wait.\n");
      StageN = std::min(StageN, (unsigned)MaxAsyncMarks - 1);
    }

    if (StageMarks.size() <= StageN) {
      LLVM_DEBUG(dbgs() << "No additional wait for async mark.\n");
      continue;
    }

    size_t MarkIndex = StageMarks.size() - StageN - 1;
    const auto &RequiredMark = StageMarks[MarkIndex];
    for (AMDGPU::InstCounterType T : AMDGPU::inst_counter_types()) {
      determineWaitForScore(T, RequiredMark[T], Wait);
    }

    // Immediately remove the waited mark and all older ones
    // This happens BEFORE the wait is actually inserted, which is fine
    // because we've already extracted the wait requirements
    LLVM_DEBUG({
      dbgs() << "Removing " << (MarkIndex + 1)
             << " async marks after determining wait\n";
    });
    StageMarks.erase(StageMarks.begin(), StageMarks.begin() + MarkIndex + 1);
  }

  LLVM_DEBUG(dbgs() << "Waits to add: " << Wait);
  return Wait;
}

// With D16Write32BitVgpr, D16 inst might be clobbered by events running on the
// other half 16bit.
//
// Replace VGPR16 to VGPR32 for wait check if:
// 1. MI is a VALU, and there is a wait event on the other half
// 2. MI is a LdSt, and there is a wait event on the other half from different
// order group
MCRegister WaitcntBrackets::determineVGPR16Dependency(const MachineInstr &MI,
                                                      AMDGPU::InstCounterType T,
                                                      MCRegister Reg) const {
  const TargetRegisterClass *RC = Context->TRI.getPhysRegBaseClass(Reg);
  uint64_t Size = Context->TRI.getRegSizeInBits(*RC);

  if (Size != 16 || !Context->ST.hasD16Writes32BitVgpr())
    return Reg;

  // With D16Writes32BitVgpr, D16 Inst might clobber the whole vgpr32
  // check dependency on the other half
  Register Reg32 = Context->TRI.get32BitRegister(Reg);
  Register OtherHalf = Context->TRI.getSubReg(
      Reg32,
      AMDGPU::isHi16Reg(Reg, Context->TRI) ? AMDGPU::lo16 : AMDGPU::hi16);

  AMDGPU::Waitcnt Wait;
  for (MCRegUnit RU : regunits(OtherHalf)) {
    if (T == AMDGPU::VA_VDST_WR)
      determineWaitForVAVDSTWrite(toVMEMID(RU), Wait);
    else
      determineWaitForScore(T, getVMemScore(toVMEMID(RU), T), Wait);
  }

  // No wait on otherhalf
  if (!Wait.hasWait())
    return Reg;

  if (Context->TII.isVALU(MI, /*AllowLDSDMA=*/false))
    return Reg32;

  // If hi/lo16 mixed events
  HWEvents MIEvents = AMDGPU::getEventsFor(
      MI, Context->ST, Context->IsExpertMode, Context->TgSplit);
  HWEvents OtherHalfEvents = Context->getWaitEvents(T);
  HWEvents Events = MIEvents & OtherHalfEvents;
  if (Events.size() > 1)
    return Reg32;
  return Reg;
}

void WaitcntBrackets::determineWaitForPhysReg(AMDGPU::InstCounterType T,
                                              MCRegister Reg,
                                              AMDGPU::Waitcnt &Wait,
                                              const MachineInstr &MI) const {
  if (Reg == AMDGPU::SCC) {
    determineWaitForScore(T, SCCScore, Wait);
  } else {
    bool IsVGPR = Context->TRI.isVectorRegister(Context->MRI, Reg);
    if (IsVGPR)
      Reg = determineVGPR16Dependency(MI, T, Reg);
    for (MCRegUnit RU : regunits(Reg)) {
      if (IsVGPR && T == AMDGPU::VA_VDST_WR) {
        determineWaitForVAVDSTWrite(toVMEMID(RU), Wait);
      } else {
        determineWaitForScore(
            T, IsVGPR ? getVMemScore(toVMEMID(RU), T) : getSGPRScore(RU, T),
            Wait);
      }
    }
  }
}

void WaitcntBrackets::determineWaitForLDSDMA(AMDGPU::InstCounterType T,
                                             VMEMID TID,
                                             AMDGPU::Waitcnt &Wait) const {
  assert(TID >= LDSDMA_BEGIN && TID < LDSDMA_END);
  determineWaitForScore(T, getVMemScore(TID, T), Wait);
}

void WaitcntBrackets::tryClearSCCWriteEvent(MachineInstr *Inst) {
  // S_BARRIER_WAIT on the same barrier guarantees that the pending write to
  // SCC has landed
  if (PendingSCCWrite &&
      PendingSCCWrite->getOpcode() == AMDGPU::S_BARRIER_SIGNAL_ISFIRST_IMM &&
      PendingSCCWrite->getOperand(0).getImm() == Inst->getOperand(0).getImm()) {
    HWEvents SCC_WRITE_PendingEvent = HWEvents::SCC_WRITE;
    // If this SCC_WRITE is the only pending KM_CNT event, clear counter.
    if ((PendingEvents & Context->getWaitEvents(AMDGPU::KM_CNT)) ==
        SCC_WRITE_PendingEvent) {
      setScoreLB(AMDGPU::KM_CNT, getScoreUB(AMDGPU::KM_CNT));
    }

    PendingEvents -= SCC_WRITE_PendingEvent;
    PendingSCCWrite = nullptr;
  }
}

void WaitcntBrackets::applyWaitcnt(const AMDGPU::Waitcnt &Wait) {
  for (AMDGPU::InstCounterType T : AMDGPU::inst_counter_types()) {
    unsigned Cnt;
    if (T == AMDGPU::VA_VDST_RD || T == AMDGPU::VA_VDST_WR) {
      Cnt =
          std::min(Wait.get(AMDGPU::VA_VDST_RD), Wait.get(AMDGPU::VA_VDST_WR));
    } else {
      Cnt = Wait.get(T);
    }
    applyWaitcnt(T, Cnt);
  }
}

void WaitcntBrackets::applyWaitcnt(AMDGPU::InstCounterType T, unsigned Count) {
  const unsigned UB = getScoreUB(T);
  if (Count >= UB)
    return;
  if (Count != 0) {
    if (counterOutOfOrder(T))
      return;
    setScoreLB(T, std::max(getScoreLB(T), UB - Count));
  } else {
    setScoreLB(T, UB);
    PendingEvents -= Context->getWaitEvents(T);
  }

  if (T == AMDGPU::KM_CNT && Count == 0 &&
      hasPendingEvent(HWEvents::SMEM_GROUP)) {
    if (!hasMixedPendingEvents(AMDGPU::X_CNT))
      applyWaitcnt(AMDGPU::X_CNT, 0);
    else
      PendingEvents -= HWEvents::SMEM_GROUP;
  }
  if (T == AMDGPU::LOAD_CNT && hasPendingEvent(HWEvents::VMEM_GROUP) &&
      !hasPendingEvent(AMDGPU::STORE_CNT) && !hasPendingXcntOnlyVmem() &&
      !hasPendingEvent(HWEvents::ASYNC_READ) &&
      !hasPendingEvent(HWEvents::ASYNC_WRITE)) {
    if (!hasMixedPendingEvents(AMDGPU::X_CNT))
      applyWaitcnt(AMDGPU::X_CNT, Count);
    else if (Count == 0)
      PendingEvents -= HWEvents::VMEM_GROUP;
  }
  if (T == AMDGPU::ASYNC_CNT && Count == 0 && !hasPendingNonAsyncXcnt())
    applyWaitcnt(AMDGPU::X_CNT, 0);
}

void WaitcntBrackets::applyWaitcnt(const AMDGPU::Waitcnt &Wait,
                                   AMDGPU::InstCounterType T) {
  unsigned Cnt = Wait.get(T);
  applyWaitcnt(T, Cnt);
}

// Where there are multiple types of event in the bracket of a counter,
// the decrement may go out of order.
bool WaitcntBrackets::counterOutOfOrder(AMDGPU::InstCounterType T) const {
  // Scalar memory read always can go out of order.
  if ((T == Context->SmemAccessCounter &&
       hasPendingEvent(HWEvents::SMEM_ACCESS)) ||
      (T == AMDGPU::X_CNT && hasPendingEvent(HWEvents::SMEM_GROUP)))
    return true;

  if (T == AMDGPU::LOAD_CNT) {

    // On targets without VScnt, LOAD_CNT includes all of STORE_CNT as well.
    // All these events use one counter and do not go out of order with respect
    // to each other.
    if (!Context->ST.hasVscnt())
      return false;

    HWEvents Events = PendingEvents & Context->getWaitEvents(T);

    // If the target does not have extended counters, VMEM_BVH/SAMPLE_READ
    // events are equivalent to VMEM_READ_ACCESS. We do not go out of order in
    // such cases.
    static constexpr HWEvents ExtendedImageEvents =
        HWEvents::VMEM_SAMPLER_READ_ACCESS | HWEvents::VMEM_BVH_READ_ACCESS;
    if (!Context->ST.hasExtendedWaitCounts() &&
        (Events & ExtendedImageEvents).any()) {
      Events -= ExtendedImageEvents;
      Events |= HWEvents::VMEM_READ_ACCESS;
    }

    // GLOBAL_INV/BUFFER_INV complete in-order with VMEM_READ_ACCESS, so treat
    // them as VMEM_READ_ACCESS when checking for a mix of LOAD_CNT events.
    if (Events & HWEvents::VMEM_INV_ACCESS) {
      Events -= HWEvents::VMEM_INV_ACCESS;
      Events |= HWEvents::VMEM_READ_ACCESS;
    }

    return Events.size() > 1;
  }

  return hasMixedPendingEvents(T);
}

INITIALIZE_PASS_BEGIN(SIInsertWaitcntsLegacy, DEBUG_TYPE, "SI Insert Waitcnts",
                      false, false)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachinePostDominatorTreeWrapperPass)
INITIALIZE_PASS_END(SIInsertWaitcntsLegacy, DEBUG_TYPE, "SI Insert Waitcnts",
                    false, false)

char SIInsertWaitcntsLegacy::ID = 0;

char &llvm::SIInsertWaitcntsID = SIInsertWaitcntsLegacy::ID;

FunctionPass *llvm::createSIInsertWaitcntsPass() {
  return new SIInsertWaitcntsLegacy();
}

static bool updateOperandIfDifferent(MachineInstr &MI, AMDGPU::OpName OpName,
                                     unsigned NewEnc) {
  int OpIdx = AMDGPU::getNamedOperandIdx(MI.getOpcode(), OpName);
  assert(OpIdx >= 0);

  MachineOperand &MO = MI.getOperand(OpIdx);

  if (NewEnc == MO.getImm())
    return false;

  MO.setImm(NewEnc);
  return true;
}

bool WaitcntGenerator::applyDeferredWaitcnts() {
  bool Modified = false;
  for (auto [MI, Enc] : DeferredDepctrEncs)
    Modified |= updateOperandIfDifferent(*MI, AMDGPU::OpName::simm16, Enc);
  DeferredDepctrEncs.clear();
  for (MachineInstr *MI : DeferredErasures) {
    MI->eraseFromParent();
    Modified = true;
  }
  DeferredErasures.clear();
  return Modified;
}

bool WaitcntGenerator::promoteSoftWaitCnt(MachineInstr *Waitcnt) const {
  unsigned Opcode = SIInstrInfo::getNonSoftWaitcntOpcode(Waitcnt->getOpcode());
  if (Opcode == Waitcnt->getOpcode())
    return false;

  Waitcnt->setDesc(TII.get(Opcode));
  return true;
}

/// Combine consecutive S_WAITCNT and S_WAITCNT_VSCNT instructions that
/// precede \p It and follow \p OldWaitcntInstr and apply any extra waits
/// from \p Wait that were added by previous passes. Currently this pass
/// conservatively assumes that these preexisting waits are required for
/// correctness.
bool WaitcntGeneratorPreGFX12::applyPreexistingWaitcnt(
    WaitcntBrackets &ScoreBrackets, MachineInstr &OldWaitcntInstr,
    AMDGPU::Waitcnt &Wait, MachineBasicBlock::instr_iterator It) {
  assert(isNormalMode(MaxCounter));

  bool Modified = false;
  MachineInstr *WaitcntInstr = nullptr;
  MachineInstr *WaitcntVsCntInstr = nullptr;

  LLVM_DEBUG({
    dbgs() << "PreGFX12::applyPreexistingWaitcnt at: ";
    if (It.isEnd())
      dbgs() << "end of block\n";
    else
      dbgs() << *It;
  });

  for (auto &II :
       make_early_inc_range(make_range(OldWaitcntInstr.getIterator(), It))) {
    LLVM_DEBUG(dbgs() << "pre-existing iter: " << II);
    if (isNonWaitcntMetaInst(II)) {
      LLVM_DEBUG(dbgs() << "skipped meta instruction\n");
      continue;
    }

    unsigned Opcode = SIInstrInfo::getNonSoftWaitcntOpcode(II.getOpcode());
    bool TrySimplify = Opcode != II.getOpcode() && !OptNone;

    // Update required wait count. If this is a soft waitcnt (= it was added
    // by an earlier pass), it may be entirely removed.
    if (Opcode == AMDGPU::S_WAITCNT) {
      unsigned IEnc = static_cast<unsigned>(II.getOperand(0).getImm());
      AMDGPU::Waitcnt OldWait = AMDGPU::decodeWaitcnt(IV, IEnc);
      if (TrySimplify) {
        ScoreBrackets.simplifyWaitcnt(OldWait);
        ScoreBrackets.simplifyVmemInvOnlyWait(OldWait);
      }
      Wait = Wait.combined(OldWait);

      if (TrySimplify) {
        // What a soft wait needs depends on the incoming state, which can
        // still grow through a loop back edge. Keep it unchanged so later
        // visits see the original request, let a hard wait carry what is
        // needed now, and erase the soft wait once the fixpoint is reached.
        DeferredErasures.insert(&II);
      } else if (WaitcntInstr) {
        // Merge consecutive waitcnt of the same type by erasing multiples.
        DeferredErasures.erase(&II);
        II.eraseFromParent();
        Modified = true;
      } else {
        WaitcntInstr = &II;
        DeferredErasures.erase(&II);
      }
    } else if (Opcode == AMDGPU::S_WAITCNT_lds_direct) {
      assert(ST.hasVMemToLDSLoad());
      LLVM_DEBUG(dbgs() << "Processing S_WAITCNT_lds_direct: " << II
                        << "Before: " << Wait << '\n';);
      ScoreBrackets.determineWaitForLDSDMA(AMDGPU::LOAD_CNT, LDSDMA_BEGIN,
                                           Wait);
      LLVM_DEBUG(dbgs() << "After: " << Wait << '\n';);

      // It is possible (but unlikely) that this is the only wait instruction,
      // in which case, we exit this loop without a WaitcntInstr to consume
      // `Wait`. But that works because `Wait` was passed in by reference, and
      // the callee eventually calls createNewWaitcnt on it. We test this
      // possibility in an articial MIR test since such a situation cannot be
      // recreated by running the memory legalizer.
      DeferredErasures.insert(&II);
    } else if (Opcode == AMDGPU::WAIT_ASYNCMARK) {
      unsigned N = static_cast<unsigned>(II.getOperand(0).getImm());
      LLVM_DEBUG(dbgs() << "Processing WAIT_ASYNCMARK: " << II << '\n';);
      AMDGPU::Waitcnt OldWait = ScoreBrackets.determineAsyncWait(
          N, AMDGPU::asyncStagesFromMaskOperand(II.getOperand(1).getImm()));
      Wait = Wait.combined(OldWait);
    } else {
      assert(Opcode == AMDGPU::S_WAITCNT_VSCNT);
      assert(II.getOperand(0).getReg() == AMDGPU::SGPR_NULL);

      unsigned OldVSCnt = static_cast<unsigned>(
          TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
      if (TrySimplify)
        ScoreBrackets.simplifyWaitcnt(AMDGPU::STORE_CNT, OldVSCnt);
      Wait.set(AMDGPU::STORE_CNT,
               std::min(Wait.get(AMDGPU::STORE_CNT), OldVSCnt));

      if (TrySimplify) {
        // See the S_WAITCNT case above.
        DeferredErasures.insert(&II);
      } else if (WaitcntVsCntInstr) {
        DeferredErasures.erase(&II);
        II.eraseFromParent();
        Modified = true;
      } else {
        WaitcntVsCntInstr = &II;
        DeferredErasures.erase(&II);
      }
    }
  }

  if (WaitcntInstr) {
    Modified |= updateOperandIfDifferent(*WaitcntInstr, AMDGPU::OpName::simm16,
                                         AMDGPU::encodeWaitcnt(IV, Wait));
    Modified |= promoteSoftWaitCnt(WaitcntInstr);

    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::LOAD_CNT);
    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::EXP_CNT);
    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::DS_CNT);
    Wait.set(AMDGPU::LOAD_CNT, ~0u);
    Wait.set(AMDGPU::EXP_CNT, ~0u);
    Wait.set(AMDGPU::DS_CNT, ~0u);

    LLVM_DEBUG(It.isEnd() ? dbgs() << "applied pre-existing waitcnt\n"
                                   << "New Instr at block end: "
                                   << *WaitcntInstr << '\n'
                          : dbgs() << "applied pre-existing waitcnt\n"
                                   << "Old Instr: " << *It
                                   << "New Instr: " << *WaitcntInstr << '\n');
  }

  if (WaitcntVsCntInstr) {
    Modified |=
        updateOperandIfDifferent(*WaitcntVsCntInstr, AMDGPU::OpName::simm16,
                                 Wait.get(AMDGPU::STORE_CNT));
    Modified |= promoteSoftWaitCnt(WaitcntVsCntInstr);

    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::STORE_CNT);
    Wait.set(AMDGPU::STORE_CNT, ~0u);

    LLVM_DEBUG(It.isEnd()
                   ? dbgs() << "applied pre-existing waitcnt\n"
                            << "New Instr at block end: " << *WaitcntVsCntInstr
                            << '\n'
                   : dbgs() << "applied pre-existing waitcnt\n"
                            << "Old Instr: " << *It
                            << "New Instr: " << *WaitcntVsCntInstr << '\n');
  }

  return Modified;
}

/// Generate S_WAITCNT and/or S_WAITCNT_VSCNT instructions for any
/// required counters in \p Wait
bool WaitcntGeneratorPreGFX12::createNewWaitcnt(
    MachineBasicBlock &Block, MachineBasicBlock::instr_iterator It,
    AMDGPU::Waitcnt Wait, const WaitcntBrackets &ScoreBrackets) {
  assert(isNormalMode(MaxCounter));

  bool Modified = false;
  const DebugLoc &DL = Block.findDebugLoc(It);

  // Waits for VMcnt, LKGMcnt and/or EXPcnt are encoded together into a
  // single instruction while VScnt has its own instruction.
  if (Wait.hasWaitExceptStoreCnt()) {
    // If profiling expansion is enabled, emit an expanded sequence
    if (ExpandWaitcntProfiling) {
      // Check if any of the counters to be waited on are out-of-order.
      // If so, fall back to normal (non-expanded) behavior since expansion
      // would provide misleading profiling information.
      bool AnyOutOfOrder = false;
      for (auto CT : {AMDGPU::LOAD_CNT, AMDGPU::DS_CNT, AMDGPU::EXP_CNT}) {
        unsigned WaitCnt = Wait.get(CT);
        if (WaitCnt != ~0u && ScoreBrackets.counterOutOfOrder(CT)) {
          AnyOutOfOrder = true;
          break;
        }
      }

      if (AnyOutOfOrder) {
        // Fall back to non-expanded wait
        unsigned Enc = AMDGPU::encodeWaitcnt(IV, Wait);
        BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT)).addImm(Enc);
        Modified = true;
      } else {
        // All counters are in-order, safe to expand
        for (auto CT : {AMDGPU::LOAD_CNT, AMDGPU::DS_CNT, AMDGPU::EXP_CNT}) {
          unsigned WaitCnt = Wait.get(CT);
          if (WaitCnt == ~0u)
            continue;

          unsigned Outstanding =
              std::min(ScoreBrackets.getOutstanding(CT), getLimit(CT) - 1);
          EmitExpandedWaitcnt(Outstanding, WaitCnt, [&](unsigned Count) {
            AMDGPU::Waitcnt W;
            W.set(CT, Count);
            BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT))
                .addImm(AMDGPU::encodeWaitcnt(IV, W));
          });
          Modified = true;
        }
      }
    } else {
      // Normal behavior: emit single combined waitcnt
      unsigned Enc = AMDGPU::encodeWaitcnt(IV, Wait);
      [[maybe_unused]] auto SWaitInst =
          BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT)).addImm(Enc);
      Modified = true;

      LLVM_DEBUG(dbgs() << "PreGFX12::createNewWaitcnt\n";
                 if (It != Block.instr_end()) dbgs() << "Old Instr: " << *It;
                 dbgs() << "New Instr: " << *SWaitInst << '\n');
    }
  }

  if (Wait.hasWaitStoreCnt()) {
    assert(ST.hasVscnt());

    if (ExpandWaitcntProfiling && Wait.get(AMDGPU::STORE_CNT) != ~0u &&
        !ScoreBrackets.counterOutOfOrder(AMDGPU::STORE_CNT)) {
      // Only expand if counter is not out-of-order
      unsigned Outstanding =
          std::min(ScoreBrackets.getOutstanding(AMDGPU::STORE_CNT),
                   getLimit(AMDGPU::STORE_CNT) - 1);
      EmitExpandedWaitcnt(
          Outstanding, Wait.get(AMDGPU::STORE_CNT), [&](unsigned Count) {
            BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT_VSCNT))
                .addReg(AMDGPU::SGPR_NULL, RegState::Undef)
                .addImm(Count);
          });
      Modified = true;
    } else {
      [[maybe_unused]] auto SWaitInst =
          BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT_VSCNT))
              .addReg(AMDGPU::SGPR_NULL, RegState::Undef)
              .addImm(Wait.get(AMDGPU::STORE_CNT));
      Modified = true;

      LLVM_DEBUG(dbgs() << "PreGFX12::createNewWaitcnt\n";
                 if (It != Block.instr_end()) dbgs() << "Old Instr: " << *It;
                 dbgs() << "New Instr: " << *SWaitInst << '\n');
    }
  }

  return Modified;
}

AMDGPU::Waitcnt
WaitcntGeneratorPreGFX12::getAllZeroWaitcnt(bool IncludeVSCnt) const {
  return AMDGPU::Waitcnt(0, 0, 0, IncludeVSCnt && ST.hasVscnt() ? 0 : ~0u);
}

AMDGPU::Waitcnt
WaitcntGeneratorGFX12Plus::getAllZeroWaitcnt(bool IncludeVSCnt) const {
  unsigned ExpertVal = IsExpertMode ? 0 : ~0u;
  return AMDGPU::Waitcnt(0, 0, 0, IncludeVSCnt ? 0 : ~0u, 0, 0, 0,
                         ~0u /* XCNT */, ~0u /* ASYNC_CNT */,
                         ~0u /* TENSOR_CNT */, ExpertVal, ExpertVal, ExpertVal);
}

/// Combine consecutive S_WAIT_*CNT instructions that precede \p It and
/// follow \p OldWaitcntInstr and apply any extra waits from \p Wait that
/// were added by previous passes. Currently this pass conservatively
/// assumes that these preexisting waits are required for correctness.
bool WaitcntGeneratorGFX12Plus::applyPreexistingWaitcnt(
    WaitcntBrackets &ScoreBrackets, MachineInstr &OldWaitcntInstr,
    AMDGPU::Waitcnt &Wait, MachineBasicBlock::instr_iterator It) {
  assert(!isNormalMode(MaxCounter));

  bool Modified = false;
  MachineInstr *CombinedLoadDsCntInstr = nullptr;
  MachineInstr *CombinedStoreDsCntInstr = nullptr;
  MachineInstr *WaitcntDepctrInstr = nullptr;
  MachineInstr *WaitInstrs[AMDGPU::NUM_EXTENDED_INST_CNTS] = {};

  LLVM_DEBUG({
    dbgs() << "GFX12Plus::applyPreexistingWaitcnt at: ";
    if (It.isEnd())
      dbgs() << "end of block\n";
    else
      dbgs() << *It;
  });

  // Accumulate waits that should not be simplified.
  AMDGPU::Waitcnt RequiredWait;

  for (auto &II :
       make_early_inc_range(make_range(OldWaitcntInstr.getIterator(), It))) {
    LLVM_DEBUG(dbgs() << "pre-existing iter: " << II);
    if (isNonWaitcntMetaInst(II)) {
      LLVM_DEBUG(dbgs() << "skipped meta instruction\n");
      continue;
    }

    // Update required wait count. If this is a soft waitcnt (= it was added
    // by an earlier pass), it may be entirely removed.

    unsigned Opcode = SIInstrInfo::getNonSoftWaitcntOpcode(II.getOpcode());
    bool TrySimplify = Opcode != II.getOpcode() && !OptNone;

    // Don't crash if the programmer used legacy waitcnt intrinsics, but don't
    // attempt to do more than that either.
    if (Opcode == AMDGPU::S_WAITCNT)
      continue;

    if (Opcode == AMDGPU::S_WAIT_LOADCNT_DSCNT) {
      unsigned OldEnc = static_cast<unsigned>(
          TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
      AMDGPU::Waitcnt OldWait = AMDGPU::decodeLoadcntDscnt(IV, OldEnc);
      if (TrySimplify)
        Wait = Wait.combined(OldWait);
      else
        RequiredWait = RequiredWait.combined(OldWait);
      // Keep the first wait_loadcnt, erase the rest.
      if (CombinedLoadDsCntInstr == nullptr) {
        CombinedLoadDsCntInstr = &II;
      } else {
        II.eraseFromParent();
        Modified = true;
      }
    } else if (Opcode == AMDGPU::S_WAIT_STORECNT_DSCNT) {
      unsigned OldEnc = static_cast<unsigned>(
          TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
      AMDGPU::Waitcnt OldWait = AMDGPU::decodeStorecntDscnt(IV, OldEnc);
      if (TrySimplify)
        Wait = Wait.combined(OldWait);
      else
        RequiredWait = RequiredWait.combined(OldWait);
      // Keep the first wait_storecnt, erase the rest.
      if (CombinedStoreDsCntInstr == nullptr) {
        CombinedStoreDsCntInstr = &II;
      } else {
        II.eraseFromParent();
        Modified = true;
      }
    } else if (Opcode == AMDGPU::S_WAITCNT_DEPCTR) {
      unsigned OldEnc = static_cast<unsigned>(
          TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
      AMDGPU::Waitcnt OldWait;
      // Set both counters to the decoded value from the single hardware field
      unsigned VaVdst = AMDGPU::DepCtr::decodeFieldVaVdst(OldEnc);
      OldWait.set(AMDGPU::VA_VDST_RD, VaVdst);
      OldWait.set(AMDGPU::VA_VDST_WR, VaVdst);
      OldWait.set(AMDGPU::VM_VSRC, AMDGPU::DepCtr::decodeFieldVmVsrc(OldEnc));
      if (TrySimplify)
        ScoreBrackets.simplifyWaitcnt(OldWait);
      Wait = Wait.combined(OldWait);
      if (WaitcntDepctrInstr == nullptr) {
        WaitcntDepctrInstr = &II;
      } else {
        // The duplicate's VA_VDST and VM_VSRC waits are now carried by the
        // first S_WAITCNT_DEPCTR, so clear them here. Keep the duplicate if
        // it still waits on other fields.
        unsigned Enc = static_cast<unsigned>(
            TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
        Enc = AMDGPU::DepCtr::encodeFieldVmVsrc(Enc, ~0u);
        Enc = AMDGPU::DepCtr::encodeFieldVaVdst(Enc, ~0u);
        deferDepctrUpdate(II, Enc);
      }
    } else if (Opcode == AMDGPU::S_WAITCNT_lds_direct) {
      // Architectures higher than GFX10 do not have direct loads to
      // LDS, so no work required here yet.
      II.eraseFromParent();
      Modified = true;
    } else if (Opcode == AMDGPU::WAIT_ASYNCMARK) {
      // Update the Waitcnt, but don't erase the wait.asyncmark() itself. It
      // shows up in the assembly as a comment with the original parameter N.
      unsigned N = static_cast<unsigned>(II.getOperand(0).getImm());
      AMDGPU::Waitcnt OldWait = ScoreBrackets.determineAsyncWait(
          N, AMDGPU::asyncStagesFromMaskOperand(II.getOperand(1).getImm()));
      Wait = Wait.combined(OldWait);
    } else {
      std::optional<AMDGPU::InstCounterType> CT =
          AMDGPU::counterTypeForInstr(Opcode);
      assert(CT.has_value());
      unsigned OldCnt = static_cast<unsigned>(
          TII.getNamedOperand(II, AMDGPU::OpName::simm16)->getImm());
      if (TrySimplify)
        Wait.add(CT.value(), OldCnt);
      else
        RequiredWait.add(CT.value(), OldCnt);
      // Keep the first wait of its kind, erase the rest.
      if (WaitInstrs[CT.value()] == nullptr) {
        WaitInstrs[CT.value()] = &II;
      } else {
        II.eraseFromParent();
        Modified = true;
      }
    }
  }

  ScoreBrackets.simplifyWaitcnt(Wait.combined(RequiredWait), Wait);
  Wait = Wait.combined(RequiredWait);

  if (CombinedLoadDsCntInstr) {
    // Only keep an S_WAIT_LOADCNT_DSCNT if both counters actually need
    // to be waited for. Otherwise, let the instruction be deleted so
    // the appropriate single counter wait instruction can be inserted
    // instead, when new S_WAIT_*CNT instructions are inserted by
    // createNewWaitcnt(). As a side effect, resetting the wait counts will
    // cause any redundant S_WAIT_LOADCNT or S_WAIT_DSCNT to be removed by
    // the loop below that deals with single counter instructions.
    //
    // A wait for LOAD_CNT or DS_CNT implies a wait for VM_VSRC, since
    // instructions that have decremented LOAD_CNT or DS_CNT on completion
    // will have needed to wait for their register sources to be available
    // first.
    if (Wait.get(AMDGPU::LOAD_CNT) != ~0u && Wait.get(AMDGPU::DS_CNT) != ~0u) {
      unsigned NewEnc = AMDGPU::encodeLoadcntDscnt(IV, Wait);
      Modified |= updateOperandIfDifferent(*CombinedLoadDsCntInstr,
                                           AMDGPU::OpName::simm16, NewEnc);
      Modified |= promoteSoftWaitCnt(CombinedLoadDsCntInstr);
      ScoreBrackets.applyWaitcnt(Wait, AMDGPU::LOAD_CNT);
      ScoreBrackets.applyWaitcnt(Wait, AMDGPU::DS_CNT);
      Wait.set(AMDGPU::LOAD_CNT, ~0u);
      Wait.set(AMDGPU::DS_CNT, ~0u);

      LLVM_DEBUG(It.isEnd() ? dbgs() << "applied pre-existing waitcnt\n"
                                     << "New Instr at block end: "
                                     << *CombinedLoadDsCntInstr << '\n'
                            : dbgs() << "applied pre-existing waitcnt\n"
                                     << "Old Instr: " << *It << "New Instr: "
                                     << *CombinedLoadDsCntInstr << '\n');
    } else {
      CombinedLoadDsCntInstr->eraseFromParent();
      Modified = true;
    }
  }

  if (CombinedStoreDsCntInstr) {
    // Similarly for S_WAIT_STORECNT_DSCNT.
    if (Wait.get(AMDGPU::STORE_CNT) != ~0u && Wait.get(AMDGPU::DS_CNT) != ~0u) {
      unsigned NewEnc = AMDGPU::encodeStorecntDscnt(IV, Wait);
      Modified |= updateOperandIfDifferent(*CombinedStoreDsCntInstr,
                                           AMDGPU::OpName::simm16, NewEnc);
      Modified |= promoteSoftWaitCnt(CombinedStoreDsCntInstr);
      ScoreBrackets.applyWaitcnt(Wait, AMDGPU::STORE_CNT);
      ScoreBrackets.applyWaitcnt(Wait, AMDGPU::DS_CNT);
      Wait.set(AMDGPU::STORE_CNT, ~0u);
      Wait.set(AMDGPU::DS_CNT, ~0u);

      LLVM_DEBUG(It.isEnd() ? dbgs() << "applied pre-existing waitcnt\n"
                                     << "New Instr at block end: "
                                     << *CombinedStoreDsCntInstr << '\n'
                            : dbgs() << "applied pre-existing waitcnt\n"
                                     << "Old Instr: " << *It << "New Instr: "
                                     << *CombinedStoreDsCntInstr << '\n');
    } else {
      CombinedStoreDsCntInstr->eraseFromParent();
      Modified = true;
    }
  }

  // Look for an opportunity to convert existing S_WAIT_LOADCNT,
  // S_WAIT_STORECNT and S_WAIT_DSCNT into new S_WAIT_LOADCNT_DSCNT
  // or S_WAIT_STORECNT_DSCNT. This is achieved by selectively removing
  // instructions so that createNewWaitcnt() will create new combined
  // instructions to replace them.

  if (Wait.get(AMDGPU::DS_CNT) != ~0u) {
    // This is a vector of addresses in WaitInstrs pointing to instructions
    // that should be removed if they are present.
    SmallVector<MachineInstr **, 2> WaitsToErase;

    // If it's known that both DScnt and either LOADcnt or STOREcnt (but not
    // both) need to be waited for, ensure that there are no existing
    // individual wait count instructions for these.

    if (Wait.get(AMDGPU::LOAD_CNT) != ~0u) {
      WaitsToErase.push_back(&WaitInstrs[AMDGPU::LOAD_CNT]);
      WaitsToErase.push_back(&WaitInstrs[AMDGPU::DS_CNT]);
    } else if (Wait.get(AMDGPU::STORE_CNT) != ~0u) {
      WaitsToErase.push_back(&WaitInstrs[AMDGPU::STORE_CNT]);
      WaitsToErase.push_back(&WaitInstrs[AMDGPU::DS_CNT]);
    }

    for (MachineInstr **WI : WaitsToErase) {
      if (!*WI)
        continue;

      DeferredErasures.erase(*WI);
      (*WI)->eraseFromParent();
      *WI = nullptr;
      Modified = true;
    }
  }

  for (auto CT : inst_counter_types(AMDGPU::NUM_EXTENDED_INST_CNTS)) {
    if (!WaitInstrs[CT])
      continue;

    unsigned NewCnt = Wait.get(CT);
    if (NewCnt != ~0u) {
      Modified |= updateOperandIfDifferent(*WaitInstrs[CT],
                                           AMDGPU::OpName::simm16, NewCnt);
      Modified |= promoteSoftWaitCnt(WaitInstrs[CT]);
      DeferredErasures.erase(WaitInstrs[CT]);

      ScoreBrackets.applyWaitcnt(CT, NewCnt);
      Wait.clear(CT);

      LLVM_DEBUG(It.isEnd()
                     ? dbgs() << "applied pre-existing waitcnt\n"
                              << "New Instr at block end: " << *WaitInstrs[CT]
                              << '\n'
                     : dbgs() << "applied pre-existing waitcnt\n"
                              << "Old Instr: " << *It
                              << "New Instr: " << *WaitInstrs[CT] << '\n');
    } else {
      // Defer erasure in case there's a loop-carried dependency.
      DeferredErasures.insert(WaitInstrs[CT]);
    }
  }

  if (WaitcntDepctrInstr) {
    // Get the encoded Depctr immediate and override the VA_VDST and VM_VSRC
    // subfields with the new required values.
    unsigned Enc = static_cast<unsigned>(
        TII.getNamedOperand(*WaitcntDepctrInstr, AMDGPU::OpName::simm16)
            ->getImm());
    Enc = AMDGPU::DepCtr::encodeFieldVmVsrc(Enc, Wait.get(AMDGPU::VM_VSRC));
    // Encode min(VA_VDST_RD, VA_VDST_WR) into the single hardware field
    unsigned VaVdst =
        std::min(Wait.get(AMDGPU::VA_VDST_RD), Wait.get(AMDGPU::VA_VDST_WR));
    Enc = AMDGPU::DepCtr::encodeFieldVaVdst(Enc, VaVdst);

    ScoreBrackets.applyWaitcnt(AMDGPU::VA_VDST_RD, VaVdst);
    ScoreBrackets.applyWaitcnt(AMDGPU::VA_VDST_WR, VaVdst);
    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::VM_VSRC);
    Wait.set(AMDGPU::VA_VDST_RD, ~0u);
    Wait.set(AMDGPU::VA_VDST_WR, ~0u);
    Wait.set(AMDGPU::VM_VSRC, ~0u);

    // Keep the original operand until the end of the pass: a later visit
    // through a backedge may need the wait this visit found redundant.
    deferDepctrUpdate(*WaitcntDepctrInstr, Enc);
    LLVM_DEBUG(dbgs() << "applyPreexistingWaitcnt: deferred depctr encoding "
                      << Enc << " for " << *WaitcntDepctrInstr);
  }

  return Modified;
}

/// Generate S_WAIT_*CNT instructions for any required counters in \p Wait
bool WaitcntGeneratorGFX12Plus::createNewWaitcnt(
    MachineBasicBlock &Block, MachineBasicBlock::instr_iterator It,
    AMDGPU::Waitcnt Wait, const WaitcntBrackets &ScoreBrackets) {
  assert(!isNormalMode(MaxCounter));

  bool Modified = false;
  const DebugLoc &DL = Block.findDebugLoc(It);

  // For GFX12+, we use separate wait instructions, which makes expansion
  // simpler
  if (ExpandWaitcntProfiling) {
    for (auto CT : inst_counter_types(AMDGPU::NUM_EXTENDED_INST_CNTS)) {
      unsigned Count = Wait.get(CT);
      if (Count == ~0u)
        continue;

      // Skip expansion for out-of-order counters - emit normal wait instead
      if (ScoreBrackets.counterOutOfOrder(CT)) {
        BuildMI(Block, It, DL, TII.get(instrsForExtendedCounterTypes[CT]))
            .addImm(Count);
        Modified = true;
        continue;
      }

      unsigned Outstanding =
          std::min(ScoreBrackets.getOutstanding(CT), getLimit(CT) - 1);
      EmitExpandedWaitcnt(Outstanding, Count, [&](unsigned Val) {
        BuildMI(Block, It, DL, TII.get(instrsForExtendedCounterTypes[CT]))
            .addImm(Val);
      });
      Modified = true;
    }
    return Modified;
  }

  // Normal behavior (no expansion)
  // Check for opportunities to use combined wait instructions.
  if (Wait.get(AMDGPU::DS_CNT) != ~0u) {
    MachineInstr *SWaitInst = nullptr;

    if (Wait.get(AMDGPU::LOAD_CNT) != ~0u) {
      unsigned Enc = AMDGPU::encodeLoadcntDscnt(IV, Wait);

      SWaitInst = BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAIT_LOADCNT_DSCNT))
                      .addImm(Enc);

      Wait.set(AMDGPU::LOAD_CNT, ~0u);
      Wait.set(AMDGPU::DS_CNT, ~0u);
    } else if (Wait.get(AMDGPU::STORE_CNT) != ~0u) {
      unsigned Enc = AMDGPU::encodeStorecntDscnt(IV, Wait);

      SWaitInst = BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAIT_STORECNT_DSCNT))
                      .addImm(Enc);

      Wait.set(AMDGPU::STORE_CNT, ~0u);
      Wait.set(AMDGPU::DS_CNT, ~0u);
    }

    if (SWaitInst) {
      Modified = true;

      LLVM_DEBUG(dbgs() << "GFX12Plus::createNewWaitcnt\n";
                 if (It != Block.instr_end()) dbgs() << "Old Instr: " << *It;
                 dbgs() << "New Instr: " << *SWaitInst << '\n');
    }
  }

  // Generate an instruction for any remaining counter that needs
  // waiting for.

  for (auto CT : inst_counter_types(AMDGPU::NUM_EXTENDED_INST_CNTS)) {
    unsigned Count = Wait.get(CT);
    if (Count == ~0u)
      continue;

    [[maybe_unused]] auto SWaitInst =
        BuildMI(Block, It, DL, TII.get(instrsForExtendedCounterTypes[CT]))
            .addImm(Count);

    Modified = true;

    LLVM_DEBUG(dbgs() << "GFX12Plus::createNewWaitcnt\n";
               if (It != Block.instr_end()) dbgs() << "Old Instr: " << *It;
               dbgs() << "New Instr: " << *SWaitInst << '\n');
  }

  if (Wait.hasWaitDepctr()) {
    assert(IsExpertMode);
    unsigned Enc =
        AMDGPU::DepCtr::encodeFieldVmVsrc(Wait.get(AMDGPU::VM_VSRC), ST);
    // Encode min(VA_VDST_RD, VA_VDST_WR) into the single hardware field
    unsigned VaVdst =
        std::min(Wait.get(AMDGPU::VA_VDST_RD), Wait.get(AMDGPU::VA_VDST_WR));
    Enc = AMDGPU::DepCtr::encodeFieldVaVdst(Enc, VaVdst);

    [[maybe_unused]] auto SWaitInst =
        BuildMI(Block, It, DL, TII.get(AMDGPU::S_WAITCNT_DEPCTR)).addImm(Enc);

    Modified = true;

    LLVM_DEBUG(dbgs() << "generateWaitcnt\n";
               if (It != Block.instr_end()) dbgs() << "Old Instr: " << *It;
               dbgs() << "New Instr: " << *SWaitInst << '\n');
  }

  return Modified;
}

///  Generate s_waitcnt instruction to be placed before cur_Inst.
///  Instructions of a given type are returned in order,
///  but instructions of different types can complete out of order.
///  We rely on this in-order completion
///  and simply assign a score to the memory access instructions.
///  We keep track of the active "score bracket" to determine
///  if an access of a memory read requires an s_waitcnt
///  and if so what the value of each counter is.
///  The "score bracket" is bound by the lower bound and upper bound
///  scores (*_score_LB and *_score_ub respectively).
///  If PH->Flags.FlushVmCnt is true, we want to flush the vmcnt counter here.
///  If PH->Flags.FlushDsCnt is true, we want to flush the dscnt counter here
///  (GFX12+ only, where DS_CNT is a separate counter).
///
///  This only computes the wait. It does not change the function or the pass
///  state, but it updates \p ScoreBrackets for pending events that the
///  instruction resolves. Addresses of scalar loads that no longer need
///  tracking are appended to \p SLoadsToErase.
AMDGPU::Waitcnt SIInsertWaitcnts::determineWaitBefore(
    MachineInstr &MI, WaitcntBrackets &ScoreBrackets, const PreheaderInfo *PH,
    RegDepCallback OnRegDep, SmallVectorImpl<const Value *> *SLoadsToErase) {
  assert(!isNonWaitcntMetaInst(MI));

  AMDGPU::Waitcnt Wait;
  const unsigned Opc = MI.getOpcode();

  switch (Opc) {
  case AMDGPU::BUFFER_WBINVL1:
  case AMDGPU::BUFFER_WBINVL1_SC:
  case AMDGPU::BUFFER_WBINVL1_VOL:
  case AMDGPU::BUFFER_GL0_INV:
  case AMDGPU::BUFFER_GL1_INV: {
    // FIXME: This should have already been handled by the memory legalizer.
    // Removing this currently doesn't affect any lit tests, but we need to
    // verify that nothing was relying on this. The number of buffer invalidates
    // being handled here should not be expanded.
    Wait.set(AMDGPU::LOAD_CNT, 0);
    break;
  }
  case AMDGPU::SI_RETURN_TO_EPILOG:
  case AMDGPU::SI_RETURN:
  case AMDGPU::SI_WHOLE_WAVE_FUNC_RETURN:
  case AMDGPU::S_SETPC_B64_return: {
    // All waits must be resolved at call return.
    // NOTE: this could be improved with knowledge of all call sites or
    //   with knowledge of the called routines.
    AMDGPU::Waitcnt AllZeroWait =
        WCG->getAllZeroWaitcnt(/*IncludeVSCnt=*/false);
    ScoreBrackets.simplifyVmemInvOnlyWait(AllZeroWait);
    Wait = AllZeroWait;
    break;
  }
  case AMDGPU::S_ENDPGM:
  case AMDGPU::S_ENDPGM_SAVED:
    break;
  case AMDGPU::S_SENDMSG:
  case AMDGPU::S_SENDMSGHALT: {
    if (ST.hasLegacyGeometry() &&
        ((MI.getOperand(0).getImm() & AMDGPU::SendMsg::ID_MASK_PreGFX11_) ==
         AMDGPU::SendMsg::ID_GS_DONE_PreGFX11)) {
      // Resolve vm waits before gs-done.
      Wait.set(AMDGPU::LOAD_CNT, 0);
      break;
    }
    [[fallthrough]];
  }
  default: {

    // Export & GDS instructions do not read the EXEC mask until after the
    // export is granted (which can occur well after the instruction is issued).
    // The shader program must flush all EXP operations on the export-count
    // before overwriting the EXEC mask.
    if (MI.modifiesRegister(AMDGPU::EXEC, &TRI)) {
      // Export and GDS are tracked individually, either may trigger a waitcnt
      // for EXEC.
      if (ScoreBrackets.hasPendingEvent(HWEvents::EXP_GPR_LOCK) ||
          ScoreBrackets.hasPendingEvent(HWEvents::EXP_PARAM_ACCESS) ||
          ScoreBrackets.hasPendingEvent(HWEvents::EXP_POS_ACCESS) ||
          ScoreBrackets.hasPendingEvent(HWEvents::GDS_GPR_LOCK)) {
        Wait.set(AMDGPU::EXP_CNT, 0);
      }
    }

    // Wait for any pending GDS instruction to complete before any
    // "Always GDS" instruction.
    if (TII.isAlwaysGDS(Opc) && ScoreBrackets.hasPendingGDS())
      Wait.add(AMDGPU::DS_CNT, ScoreBrackets.getPendingGDSWait());

    if (MI.isCall()) {
      // The function is going to insert a wait on everything in its prolog.
      // This still needs to be careful if the call target is a load (e.g. a GOT
      // load). We also need to check WAW dependency with saved PC.
      Wait = AMDGPU::Waitcnt();

      const MachineOperand &CallAddrOp = TII.getCalleeOperand(MI);
      if (CallAddrOp.isReg()) {
        ScoreBrackets.determineWaitForPhysReg(
            SmemAccessCounter, CallAddrOp.getReg().asMCReg(), Wait, MI);

        if (const auto *RtnAddrOp =
                TII.getNamedOperand(MI, AMDGPU::OpName::dst)) {
          ScoreBrackets.determineWaitForPhysReg(
              SmemAccessCounter, RtnAddrOp->getReg().asMCReg(), Wait, MI);
        }
      }
    } else if (Opc == AMDGPU::S_BARRIER_WAIT) {
      ScoreBrackets.tryClearSCCWriteEvent(&MI);
    } else {
      // FIXME: Should not be relying on memoperands.
      // Look at the source operands of every instruction to see if
      // any of them results from a previous memory operation that affects
      // its current usage. If so, an s_waitcnt instruction needs to be
      // emitted.
      // If the source operand was defined by a load, add the s_waitcnt
      // instruction.
      //
      // Two cases are handled for destination operands:
      // 1) If the destination operand was defined by a load, add the s_waitcnt
      // instruction to guarantee the right WAW order.
      // 2) If a destination operand that was used by a recent export/store ins,
      // add s_waitcnt on exp_cnt to guarantee the WAR order.

      for (const MachineMemOperand *Memop : MI.memoperands()) {
        const Value *Ptr = Memop->getValue();
        if (Memop->isStore()) {
          if (auto It = SLoadAddresses.find(Ptr); It != SLoadAddresses.end()) {
            Wait.add(SmemAccessCounter, 0);
            if (SLoadsToErase && PDT.dominates(MI.getParent(), It->second))
              SLoadsToErase->push_back(Ptr);
          }
        }
        unsigned AS = Memop->getAddrSpace();
        if (AS != AMDGPUAS::LOCAL_ADDRESS && AS != AMDGPUAS::FLAT_ADDRESS)
          continue;
        // No need to wait before load from VMEM to LDS.
        if (TII.mayWriteLDSThroughDMA(MI))
          continue;

        // LOAD_CNT is only relevant to vgpr or LDS.
        VMEMID TID = LDSDMA_BEGIN;
        if (Ptr && Memop->getAAInfo()) {
          const auto &LDSDMAStores = ScoreBrackets.getLDSDMAStores();
          for (size_t I = 0, E = LDSDMAStores.size(); I != E; ++I) {
            if (MI.mayAlias(AA, *LDSDMAStores[I], true)) {
              size_t Slot = I + 1;
              if (Slot >= NUM_LDSDMA) {
                // We didn't have enough slot to track this LDS DMA store, it
                // has been tracked using the common RegNo (FIRST_LDS_VGPR).
                ScoreBrackets.determineWaitForLDSDMA(AMDGPU::LOAD_CNT, TID,
                                                     Wait);
                break;
              }

              ScoreBrackets.determineWaitForLDSDMA(
                  AMDGPU::LOAD_CNT, TID + static_cast<VMEMID>(Slot), Wait);
            }
          }
        } else {
          ScoreBrackets.determineWaitForLDSDMA(AMDGPU::LOAD_CNT, TID, Wait);
        }
        if (Memop->isStore()) {
          ScoreBrackets.determineWaitForLDSDMA(AMDGPU::EXP_CNT, TID, Wait);
        }
      }

      // Loop over use and def operands.
      for (const MachineOperand &Op : MI.operands()) {
        if (!Op.isReg())
          continue;

        // If the instruction does not read tied source, skip the operand.
        if (Op.isTied() && Op.isUse() && TII.doesNotReadTiedSource(MI))
          continue;

        MCRegister Reg = Op.getReg().asMCReg();

        auto DetermineVGPRMemoryWait = [&](AMDGPU::InstCounterType T) {
          AMDGPU::Waitcnt RegWait;
          ScoreBrackets.determineWaitForPhysReg(T, Reg, RegWait, MI);
          unsigned Count = RegWait.get(T);
          if (Count == ~0u)
            return;
          if (OnRegDep)
            OnRegDep(Reg, T, Count);
          Wait.add(T, Count);
        };

        const bool IsVGPR = TRI.isVectorRegister(MRI, Op.getReg());
        if (IsVGPR) {
          // Implicit VGPR defs and uses are never a part of the memory
          // instructions description and usually present to account for
          // super-register liveness.
          // TODO: Most of the other instructions also have implicit uses
          // for the liveness accounting only.
          if (Op.isImplicit() && MI.mayLoadOrStore())
            continue;

          ScoreBrackets.determineWaitForPhysReg(AMDGPU::VA_VDST_WR, Reg, Wait,
                                                MI);
          if (Op.isDef()) {
            ScoreBrackets.determineWaitForPhysReg(AMDGPU::VA_VDST_RD, Reg, Wait,
                                                  MI);
            ScoreBrackets.determineWaitForPhysReg(AMDGPU::VM_VSRC, Reg, Wait,
                                                  MI);
          }

          // RAW always needs an s_waitcnt. WAW needs an s_waitcnt unless the
          // previous write and this write are the same type of VMEM
          // instruction, in which case they are (in some architectures)
          // guaranteed to write their results in order anyway.
          // Additionally check instructions where Point Sample Acceleration
          // might be applied.
          if (Op.isUse() || !updateVMCntOnly(MI) ||
              ScoreBrackets.hasDifferentVGPRPendingEvents(
                  Reg, AMDGPU::getSimplifiedVMEMEventsFor(MI, ST)) ||
              ScoreBrackets.hasPointSamplePendingVmemTypes(MI, Reg) ||
              !ST.hasVmemWriteVgprInOrder()) {
            DetermineVGPRMemoryWait(AMDGPU::LOAD_CNT);
            DetermineVGPRMemoryWait(AMDGPU::SAMPLE_CNT);
            DetermineVGPRMemoryWait(AMDGPU::BVH_CNT);
            ScoreBrackets.clearVGPRPendingEvents(Reg);
          }

          if (Op.isDef() ||
              ScoreBrackets.hasPendingEvent(HWEvents::EXP_LDS_ACCESS)) {
            ScoreBrackets.determineWaitForPhysReg(AMDGPU::EXP_CNT, Reg, Wait,
                                                  MI);
          }
          DetermineVGPRMemoryWait(AMDGPU::DS_CNT);
        } else if (Op.getReg() == AMDGPU::SCC) {
          ScoreBrackets.determineWaitForPhysReg(AMDGPU::KM_CNT, Reg, Wait, MI);
        } else {
          ScoreBrackets.determineWaitForPhysReg(SmemAccessCounter, Reg, Wait,
                                                MI);
        }

        if (ST.hasWaitXcnt() && ST.isXNACKEnabled() && Op.isDef())
          ScoreBrackets.determineWaitForPhysReg(AMDGPU::X_CNT, Reg, Wait, MI);
      }
    }
  }
  }

  // Ensure safety against exceptions from outstanding memory operations while
  // waiting for a barrier:
  //
  //  * Some subtargets safely handle backing off the barrier in hardware
  //    when an exception occurs.
  //  * Some subtargets have an implicit S_WAITCNT 0 before barriers, so that
  //    there can be no outstanding memory operations during the wait.
  //  * Subtargets with split barriers don't need to back off the barrier; it
  //    is up to the trap handler to preserve the user barrier state correctly.
  //
  // In all other cases, ensure safety by ensuring that there are no outstanding
  // memory operations.
  if (Opc == AMDGPU::S_BARRIER && !ST.hasAutoWaitcntBeforeBarrier() &&
      !ST.hasBackOffBarrier()) {
    Wait = Wait.combined(WCG->getAllZeroWaitcnt(/*IncludeVSCnt=*/true));
  }

  // TODO: Remove this work-around, enable the assert for Bug 457939
  //       after fixing the scheduler. Also, the Shader Compiler code is
  //       independent of target.
  if (SIInstrInfo::isCBranchVCCZRead(MI) && ST.hasReadVCCZBug() &&
      ScoreBrackets.hasPendingEvent(HWEvents::SMEM_ACCESS)) {
    Wait.set(AMDGPU::DS_CNT, 0);
  }

  if (PH)
    addPreheaderHoistWait(*PH, ScoreBrackets, Wait);

  // Verify that the wait is actually needed.
  ScoreBrackets.simplifyWaitcnt(Wait);

  // It is only necessary to insert an S_WAITCNT_DEPCTR instruction that
  // waits on VA_VDST if the instruction it would precede is not a VALU
  // instruction, since hardware handles VALU->VGPR->VALU hazards in
  // expert scheduling mode.
  if (TII.isVALU(MI, /*AllowLDSDMA=*/false)) {
    Wait.set(AMDGPU::VA_VDST_RD, ~0u);
    Wait.set(AMDGPU::VA_VDST_WR, ~0u);
  }

  // A VMEM instruction writes its results only after its own address
  // translation, and translation is in order, so it needs no X_CNT wait for
  // its defs and they stop being sources that an older instruction may still
  // replay from. Issuing it does not translate the older instructions, so the
  // rest of the X_CNT bracket stays.
  if (Wait.get(AMDGPU::X_CNT) != ~0u && isVmemAccess(MI)) {
    Wait.set(AMDGPU::X_CNT, ~0u);
    for (const MachineOperand &Op : MI.defs())
      ScoreBrackets.clearVGPRXcntScore(Op.getReg().asMCReg());
  }

  // When forcing emit, we need to skip terminators because that would break the
  // terminators of the MBB if we emit a waitcnt between terminators.
  if (ST.getCLOpts().waitcnt_forcezero && !MI.isTerminator())
    Wait = WCG->getAllZeroWaitcnt(/*IncludeVSCnt=*/false);

  // If we force waitcnt then update Wait accordingly.
  for (AMDGPU::InstCounterType T : AMDGPU::inst_counter_types()) {
    if (!ForceEmitWaitcnt[T])
      continue;
    Wait.set(T, 0);
  }

  if (PH && PH->Flags.FlushVmCnt) {
    for (AMDGPU::InstCounterType T :
         {AMDGPU::LOAD_CNT, AMDGPU::SAMPLE_CNT, AMDGPU::BVH_CNT})
      Wait.set(T, 0);
  }

  if (PH && PH->Flags.FlushDsCnt &&
      ScoreBrackets.hasPendingEvent(AMDGPU::DS_CNT))
    Wait.set(AMDGPU::DS_CNT, 0);

  if (ST.getCLOpts().waitcnt_load_forcezero &&
      Wait.get(AMDGPU::LOAD_CNT) != ~0u)
    Wait.set(AMDGPU::LOAD_CNT, 0);

  return Wait;
}

// Remember the instructions that need fixups after the waits are inserted.
void SIInsertWaitcnts::recordInstForFixups(
    MachineInstr &MI, const WaitcntBrackets &ScoreBrackets) {
  switch (MI.getOpcode()) {
  case AMDGPU::SI_RETURN_TO_EPILOG:
  case AMDGPU::SI_RETURN:
  case AMDGPU::SI_WHOLE_WAVE_FUNC_RETURN:
  case AMDGPU::S_SETPC_B64_return:
    ReturnInsts.insert(&MI);
    break;
  case AMDGPU::S_ENDPGM:
  case AMDGPU::S_ENDPGM_SAVED:
    // In dynamic VGPR mode, we want to release the VGPRs before the wave exits.
    // Technically the hardware will do this on its own if we don't, but that
    // might cost extra cycles compared to doing it explicitly.
    // When not in dynamic VGPR mode, identify S_ENDPGM instructions which may
    // have to wait for outstanding VMEM stores. In this case it can be useful
    // to send a message to explicitly release all VGPRs before the stores have
    // completed, but it is only safe to do this if there are no outstanding
    // scratch stores.
    EndPgmInsts[&MI] =
        !ScoreBrackets.empty(AMDGPU::STORE_CNT) &&
        !ScoreBrackets.hasPendingEvent(HWEvents::SCRATCH_WRITE_ACCESS);
    break;
  default:
    if (MI.isCall())
      CallInsts.insert(&MI);
    break;
  }
}

bool SIInsertWaitcnts::generateWaitcntInstBefore(MachineInstr &MI,
                                                 WaitcntBrackets &ScoreBrackets,
                                                 MachineInstr *OldWaitcntInstr,
                                                 const PreheaderInfo *PH) {
  LLVM_DEBUG(dbgs() << "\n*** GenerateWaitcntInstBefore: "; MI.print(dbgs()););

  recordInstForFixups(MI, ScoreBrackets);
  SmallVector<const Value *, 2> SLoadsToErase;
  AMDGPU::Waitcnt Wait =
      determineWaitBefore(MI, ScoreBrackets, PH, nullptr, &SLoadsToErase);
  eraseSLoadAddresses(SLoadsToErase);

  return generateWaitcnt(Wait, MI.getIterator(), *MI.getParent(), ScoreBrackets,
                         OldWaitcntInstr);
}

bool SIInsertWaitcnts::generateWaitcnt(AMDGPU::Waitcnt Wait,
                                       MachineBasicBlock::instr_iterator It,
                                       MachineBasicBlock &Block,
                                       WaitcntBrackets &ScoreBrackets,
                                       MachineInstr *OldWaitcntInstr) {
  bool Modified = false;

  if (OldWaitcntInstr)
    // Try to merge the required wait with preexisting waitcnt instructions.
    // Also erase redundant waitcnt.
    Modified =
        WCG->applyPreexistingWaitcnt(ScoreBrackets, *OldWaitcntInstr, Wait, It);

  // ExpCnt can be merged into VINTERP.
  if (Wait.get(AMDGPU::EXP_CNT) != ~0u && It != Block.instr_end() &&
      SIInstrInfo::isVINTERP(*It)) {
    MachineOperand *WaitExp = TII.getNamedOperand(*It, AMDGPU::OpName::waitexp);
    if (Wait.get(AMDGPU::EXP_CNT) < WaitExp->getImm()) {
      WaitExp->setImm(Wait.get(AMDGPU::EXP_CNT));
      Modified = true;
    }
    // Apply ExpCnt before resetting it, so applyWaitcnt below sees all counts.
    ScoreBrackets.applyWaitcnt(Wait, AMDGPU::EXP_CNT);
    Wait.set(AMDGPU::EXP_CNT, ~0u);

    LLVM_DEBUG(dbgs() << "generateWaitcnt\n"
                      << "Update Instr: " << *It);
  }

  if (WCG->createNewWaitcnt(Block, It, Wait, ScoreBrackets))
    Modified = true;

  // Any counts that could have been applied to any existing waitcnt
  // instructions will have been done so, now deal with any remaining.
  ScoreBrackets.applyWaitcnt(Wait);

  return Modified;
}

bool SIInsertWaitcnts::isVmemAccess(const MachineInstr &MI) const {
  return (TII.isFLAT(MI) && TII.mayAccessVMEMThroughFlat(MI)) ||
         (TII.isVMEM(MI) && !AMDGPU::getMUBUFIsBufferInv(MI.getOpcode()));
}

void SIInsertWaitcnts::recordSLoadAddresses(MachineInstr &MI) {
  if (!TII.isSMRD(MI))
    return;
  for (const MachineMemOperand *Memop : MI.memoperands()) {
    // No need to handle invariant loads when avoiding WAR conflicts, as
    // there cannot be a vector store to the same memory location.
    if (!Memop->isInvariant()) {
      const Value *Ptr = Memop->getValue();
      bool Inserted = SLoadAddresses.insert({Ptr, MI.getParent()}).second;
      if (Inserted && SLoadUndoLog)
        SLoadUndoLog->push_back({Ptr, nullptr});
    }
  }
}

void SIInsertWaitcnts::eraseSLoadAddresses(ArrayRef<const Value *> Ptrs) {
  for (const Value *Ptr : Ptrs) {
    auto It = SLoadAddresses.find(Ptr);
    if (It == SLoadAddresses.end())
      continue;
    if (SLoadUndoLog)
      SLoadUndoLog->push_back(*It);
    SLoadAddresses.erase(It);
  }
}

// Append the changes of the scalar load addresses to \p Log until
// undoSLoadAddresses() reverts them.
void SIInsertWaitcnts::startSLoadUndoLog(SLoadLog &Log) {
  assert(!SLoadUndoLog && "The undo log is already in use");
  SLoadUndoLog = &Log;
}

void SIInsertWaitcnts::undoSLoadAddresses() {
  for (auto [Ptr, MBB] : reverse(*SLoadUndoLog)) {
    if (MBB)
      SLoadAddresses[Ptr] = MBB;
    else
      SLoadAddresses.erase(Ptr);
  }
  SLoadUndoLog = nullptr;
}

// Return true if the next instruction is S_ENDPGM, following fallthrough
// blocks if necessary.
bool SIInsertWaitcnts::isNextENDPGM(MachineBasicBlock::instr_iterator It,
                                    MachineBasicBlock *Block) const {
  auto BlockEnd = Block->getParent()->end();
  auto BlockIter = Block->getIterator();

  while (true) {
    if (It.isEnd()) {
      if (++BlockIter != BlockEnd) {
        It = BlockIter->instr_begin();
        continue;
      }

      return false;
    }

    if (!It->isMetaInstruction())
      break;

    It++;
  }

  assert(!It.isEnd());

  return It->getOpcode() == AMDGPU::S_ENDPGM;
}

// Return the wait that architecture requirements mandate after an instruction.
AMDGPU::Waitcnt SIInsertWaitcnts::determineForcedWaitAfter(
    const MachineInstr &Inst, const WaitcntBrackets &ScoreBrackets) const {
  AMDGPU::Waitcnt Wait;

  if (ST.isPreciseMemoryEnabled() && Inst.mayLoadOrStore())
    Wait = WCG->getAllZeroWaitcnt(Inst.mayStore() &&
                                  !SIInstrInfo::isAtomicRet(Inst));

  if (TII.isAlwaysGDS(Inst.getOpcode()))
    Wait.set(AMDGPU::DS_CNT, 0);

  ScoreBrackets.simplifyWaitcnt(Wait);
  return Wait;
}

// Add a wait after an instruction if architecture requirements mandate one.
bool SIInsertWaitcnts::insertForcedWaitAfter(MachineInstr &Inst,
                                             MachineBasicBlock &Block,
                                             WaitcntBrackets &ScoreBrackets) {
  AMDGPU::Waitcnt Wait = determineForcedWaitAfter(Inst, ScoreBrackets);
  bool NeedsEndPGMCheck = TII.isAlwaysGDS(Inst.getOpcode());

  auto SuccessorIt = next_nodbg(Inst.getIterator(), Block.instr_end());
  bool Result = generateWaitcnt(Wait, SuccessorIt, Block, ScoreBrackets,
                                /*OldWaitcntInstr=*/nullptr);

  if (Result && NeedsEndPGMCheck && isNextENDPGM(SuccessorIt, &Block)) {
    BuildMI(Block, SuccessorIt, Inst.getDebugLoc(), TII.get(AMDGPU::S_NOP))
        .addImm(0);
  }

  return Result;
}

void SIInsertWaitcnts::updateEventWaitcntAfter(MachineInstr &Inst,
                                               WaitcntBrackets *ScoreBrackets) {

  HWEvents InstEvents = AMDGPU::getEventsFor(Inst, ST, IsExpertMode, TgSplit);
  for (HWEvents E : InstEvents)
    ScoreBrackets->updateByEvent(E, Inst);

  if (TII.isDS(Inst) && TII.usesLGKM_CNT(Inst)) {
    if (TII.isAlwaysGDS(Inst.getOpcode()) ||
        TII.hasModifiersSet(Inst, AMDGPU::OpName::gds)) {
      ScoreBrackets->setPendingGDS();
    }
  } else if (TII.isFLAT(Inst)) {
    if (InstEvents.contains(HWEvents::VMEM_GROUP) &&
        !TII.mayAccessVMEMThroughFlat(Inst) &&
        !InstEvents.contains(HWEvents::ASYNC_READ) &&
        !InstEvents.contains(HWEvents::ASYNC_WRITE))
      ScoreBrackets->setPendingXcntOnlyVmem();

    if (Inst.mayLoadOrStore() && TII.mayAccessVMEMThroughFlat(Inst) &&
        TII.mayAccessLDSThroughFlat(Inst, TgSplit) &&
        !SIInstrInfo::isLDSDMA(Inst)) {
      // Async/LDSDMA operations have FLAT encoding but do not actually use flat
      // pointers. They do have two operands that each access global and LDS,
      // thus making it appear at this point that they are using a flat pointer.
      // Filter them out, and for the rest, generate a dependency on flat
      // pointers so that both VM and LGKM counters are flushed.
      ScoreBrackets->setPendingFlat();
    }
  } else if (Inst.isCall()) {
    // Act as a wait on everything, but AsyncCnt and TensorCnt are never
    // included in such blanket waits.
    ScoreBrackets->applyWaitcnt(WCG->getAllZeroWaitcnt(/*IncludeVSCnt=*/false));
    ScoreBrackets->setStateOnFunctionEntryOrReturn();
  } else if (TII.isVINTERP(Inst)) {
    int64_t Imm = TII.getNamedOperand(Inst, AMDGPU::OpName::waitexp)->getImm();
    ScoreBrackets->applyWaitcnt(AMDGPU::EXP_CNT, static_cast<unsigned>(Imm));
  }

  // Set XCNT to zero in the bracket for instructions that implicitly drain
  // XCNT.
  if (ST.hasWaitXcnt() && ST.isXNACKEnabled() && SIInstrInfo::isXcntDrain(Inst))
    ScoreBrackets->applyWaitcnt(AMDGPU::X_CNT, 0);
}

bool WaitcntBrackets::mergeScore(const MergeInfo &M, unsigned &Score,
                                 unsigned OtherScore) {
  unsigned MyShifted = Score <= M.OldLB ? 0 : Score + M.MyShift;
  unsigned OtherShifted =
      OtherScore <= M.OtherLB ? 0 : OtherScore + M.OtherShift;
  Score = std::max(MyShifted, OtherShifted);
  return OtherShifted > MyShifted;
}

bool WaitcntBrackets::mergeAsyncMarks(AMDGPU::AsyncStages Stage,
                                      ArrayRef<MergeInfo> MergeInfos,
                                      ArrayRef<CounterValueArray> OtherMarks) {
  bool StrictDom = false;
  auto &StageMarks = AsyncMarks[AMDGPU::getAsyncStageIndex(Stage)];

  LLVM_DEBUG(dbgs() << "Merging async marks of stage " << Stage << " ...");
  // Early exit: nothing to merge when both sides are empty.
  if (StageMarks.empty() && OtherMarks.empty()) {
    LLVM_DEBUG(dbgs() << " nothing to merge\n");
    return false;
  }
  LLVM_DEBUG(dbgs() << '\n');

  // Determine maximum length needed after merging
  auto MaxSize = (unsigned)std::max(StageMarks.size(), OtherMarks.size());
  MaxSize = std::min(MaxSize, MaxAsyncMarks);

  // Keep only the most recent marks within our limit.
  if (StageMarks.size() > MaxSize)
    StageMarks.erase(StageMarks.begin(),
                     StageMarks.begin() + (StageMarks.size() - MaxSize));

  // Pad with zero-filled marks if our list is shorter. Zero represents "no
  // pending async operations at this checkpoint" and acts as the identity
  // element for max() during merging. We pad at the beginning since the marks
  // need to be aligned in most-recent order.
  constexpr CounterValueArray ZeroMark{};
  StageMarks.insert(StageMarks.begin(), MaxSize - StageMarks.size(), ZeroMark);

  LLVM_DEBUG({
    dbgs() << "Before merge:\n";
    for (const auto &Mark : StageMarks) {
      llvm::interleaveComma(Mark, dbgs());
      dbgs() << '\n';
    }
    dbgs() << "Other marks:\n";
    for (const auto &Mark : OtherMarks) {
      llvm::interleaveComma(Mark, dbgs());
      dbgs() << '\n';
    }
  });

  // Merge element-wise using the existing mergeScore function and the
  // appropriate MergeInfo for each counter type. Rebase and merge EVERY
  // surviving mark into the new (widened) frame, aligned by recency from the
  // back. A mark with no counterpart on the other side merges against the
  // zero/identity mark: mergeScore still applies MyShift, so the mark is
  // re-expressed in the new frame instead of being left with a stale
  // (pre-merge) score.
  const size_t OtherSize = OtherMarks.size();
  const size_t OurSize = StageMarks.size();
  // After the both-empty early-return above, max(StageMarks, OtherMarks) >= 1,
  // and the erase/pad steps normalize StageMarks to exactly MaxSize. Hence
  // OurSize == MaxSize >= 1 (as long as MaxAsyncMarks != 0), so the
  // seq_inclusive(1, OurSize) below never trips its "Begin <= End" assertion
  // the way seq_inclusive(1, MergeCount) could when OtherSize == 0.
  assert(OurSize >= 1 &&
         "StageMarks padded to MaxSize >= 1 (needs MaxAsyncMarks != 0)");

  for (auto Idx : seq_inclusive<size_t>(1, OurSize)) {
    const CounterValueArray &OtherMark =
        Idx <= OtherSize ? OtherMarks[OtherSize - Idx] : ZeroMark;
    for (auto T : inst_counter_types(Context->MaxCounter))
      StrictDom |=
          mergeScore(MergeInfos[T], StageMarks[OurSize - Idx][T], OtherMark[T]);
  }

  LLVM_DEBUG({
    dbgs() << "After merge:\n";
    for (const auto &Mark : StageMarks) {
      llvm::interleaveComma(Mark, dbgs());
      dbgs() << '\n';
    }
  });

  return StrictDom;
}

/// Merge the pending events and associater score brackets of \p Other into
/// this brackets status.
///
/// Returns whether the merge resulted in a change that requires tighter waits
/// (i.e. the merged brackets strictly dominate the original brackets).
bool WaitcntBrackets::merge(const WaitcntBrackets &Other) {
  bool StrictDom = false;

  // Check if "other" has keys we don't have, and create default entries for
  // those. If they remain empty after merging, we will clean it up after.
  for (auto K : Other.VMem.keys())
    VMem.try_emplace(K);
  for (auto K : Other.SGPRs.keys())
    SGPRs.try_emplace(K);

  // Array to store MergeInfo for each counter type
  MergeInfo MergeInfos[AMDGPU::NUM_INST_CNTS];

  for (auto T : inst_counter_types(Context->MaxCounter)) {
    // Merge event flags for this counter
    const HWEvents &EventsForT = Context->getWaitEvents(T);
    const HWEvents OldEvents = PendingEvents & EventsForT;
    const HWEvents OtherEvents = Other.PendingEvents & EventsForT;
    if (!OldEvents.contains(OtherEvents))
      StrictDom = true;
    PendingEvents |= OtherEvents;

    // Merge scores for this counter
    const unsigned MyPending = ScoreUBs[T] - ScoreLBs[T];
    const unsigned OtherPending = Other.ScoreUBs[T] - Other.ScoreLBs[T];
    const unsigned NewUB = ScoreLBs[T] + std::max(MyPending, OtherPending);
    if (NewUB < ScoreLBs[T])
      report_fatal_error("waitcnt score overflow");

    MergeInfo &M = MergeInfos[T];
    M.OldLB = ScoreLBs[T];
    M.OtherLB = Other.ScoreLBs[T];
    M.MyShift = NewUB - ScoreUBs[T];
    M.OtherShift = NewUB - Other.ScoreUBs[T];

    ScoreUBs[T] = NewUB;

    if (T == AMDGPU::LOAD_CNT)
      StrictDom |= mergeScore(M, LastFlatLoadCnt, Other.LastFlatLoadCnt);

    if (T == AMDGPU::X_CNT)
      StrictDom |= mergeScore(M, LastXcntOnlyVmem, Other.LastXcntOnlyVmem);

    if (T == AMDGPU::DS_CNT) {
      StrictDom |= mergeScore(M, LastFlatDsCnt, Other.LastFlatDsCnt);
      StrictDom |= mergeScore(M, LastGDS, Other.LastGDS);
    }

    if (T == AMDGPU::KM_CNT) {
      StrictDom |= mergeScore(M, SCCScore, Other.SCCScore);
      if (Other.hasPendingEvent(HWEvents::SCC_WRITE)) {
        if (!(OldEvents & HWEvents::SCC_WRITE)) {
          PendingSCCWrite = Other.PendingSCCWrite;
        } else if (PendingSCCWrite != Other.PendingSCCWrite) {
          PendingSCCWrite = nullptr;
        }
      }
    }

    for (auto &[RegID, Info] : VMem) {
      unsigned OtherScore = Other.getVMemScore(RegID, T);
      if (T == AMDGPU::VA_VDST_WR) {
        // A fence count is usable only when every path carrying the dependency
        // has at least that many later ordered XDL writes. Keep this path's
        // OrderedXDLCount and rebase each write onto it.
        bool MyPending = Info.Scores[T] > M.OldLB;
        bool OtherPending = OtherScore > M.OtherLB;
        unsigned MyCount = MyPending ? getNumOrderedXDLsAfterWrite(RegID) : 0;
        unsigned OtherCount =
            OtherPending ? Other.getNumOrderedXDLsAfterWrite(RegID) : 0;
        unsigned NewCount = MyPending && OtherPending
                                ? std::min(MyCount, OtherCount)
                                : (MyPending ? MyCount : OtherCount);
        StrictDom |= MyPending && NewCount < MyCount;
        Info.OrderedXDLCountAtWrite = OrderedXDLCount - NewCount;
      }
      StrictDom |= mergeScore(M, Info.Scores[T], OtherScore);
    }

    if (isSmemCounter(T)) {
      for (auto &[RegID, Info] : SGPRs) {
        auto It = Other.SGPRs.find(RegID);
        unsigned OtherScore = (It != Other.SGPRs.end()) ? It->second.get(T) : 0;
        StrictDom |= mergeScore(M, Info.get(T), OtherScore);
      }
    }
  }

  for (auto &[TID, Info] : VMem) {
    if (auto It = Other.VMem.find(TID); It != Other.VMem.end()) {
      HWEvents NewVGPRContext =
          Info.VGPRPendingEvents | It->second.VGPRPendingEvents;
      StrictDom |= NewVGPRContext != Info.VGPRPendingEvents;
      Info.VGPRPendingEvents = NewVGPRContext;
    }
  }

  for (AMDGPU::AsyncStages S : AMDGPU::asyncStages(AMDGPU::AsyncStages::ALL)) {
    unsigned SI = AMDGPU::getAsyncStageIndex(S);
    StrictDom |= mergeAsyncMarks(S, MergeInfos, Other.AsyncMarks[SI]);
    for (auto T : inst_counter_types(Context->MaxCounter))
      StrictDom |=
          mergeScore(MergeInfos[T], AsyncScore[SI][T], Other.AsyncScore[SI][T]);
  }

  purgeEmptyTrackingData();
  return StrictDom;
}

static bool isWaitInstr(MachineInstr &Inst) {
  unsigned Opcode = SIInstrInfo::getNonSoftWaitcntOpcode(Inst.getOpcode());
  return Opcode == AMDGPU::S_WAITCNT ||
         (Opcode == AMDGPU::S_WAITCNT_VSCNT && Inst.getOperand(0).isReg() &&
          Inst.getOperand(0).getReg() == AMDGPU::SGPR_NULL) ||
         Opcode == AMDGPU::S_WAIT_LOADCNT_DSCNT ||
         Opcode == AMDGPU::S_WAIT_STORECNT_DSCNT ||
         Opcode == AMDGPU::S_WAITCNT_lds_direct ||
         Opcode == AMDGPU::WAIT_ASYNCMARK ||
         AMDGPU::counterTypeForInstr(Opcode).has_value();
}

void SIInsertWaitcnts::setSchedulingMode(MachineBasicBlock &MBB,
                                         MachineBasicBlock::iterator I,
                                         bool ExpertMode) const {
  const uint64_t EncodedReg = AMDGPU::Hwreg::HwregEncoding::encode(
      AMDGPU::Hwreg::ID_SCHED_MODE, AMDGPU::Hwreg::HwregOffset::Default, 2);
  BuildMI(MBB, I, DebugLoc(), TII.get(AMDGPU::S_SETREG_IMM32_B32))
      .addImm(ExpertMode ? 2 : 0)
      .addImm(EncodedReg);
}

namespace {
// TODO: Remove this work-around after fixing the scheduler.
// There are two reasons why vccz might be incorrect; see ST.hasReadVCCZBug()
// and ST.partialVCCWritesUpdateVCCZ().
// i. VCCZBug: There is a hardware bug on CI/SI where SMRD instruction may
//    corrupt vccz bit, so when we detect that an instruction may read from
//    a corrupt vccz bit, we need to:
//   1. Insert s_waitcnt lgkm(0) to wait for all outstanding SMRD
//      operations to complete.
//   2. Recompute the correct value of vccz by writing the current value
//      of vcc back to vcc.
// ii. Partial writes to vcc don't update vccz, so we need to recompute the
//     correct value of vccz by reading vcc and writing it back to vcc.
//     No waitcnt is needed in this case.
class VCCZWorkaround {
  const WaitcntBrackets &ScoreBrackets;
  const GCNSubtarget &ST;
  const SIInstrInfo &TII;
  const SIRegisterInfo &TRI;
  bool VCCZCorruptionBug = false;
  bool VCCZNotUpdatedByPartialWrites = false;
  /// vccz could be incorrect at a basic block boundary if a predecessor wrote
  /// to vcc and then issued an smem load, so initialize to true.
  bool MustRecomputeVCCZ = true;

public:
  VCCZWorkaround(const WaitcntBrackets &ScoreBrackets, const GCNSubtarget &ST,
                 const SIInstrInfo &TII, const SIRegisterInfo &TRI)
      : ScoreBrackets(ScoreBrackets), ST(ST), TII(TII), TRI(TRI) {
    VCCZCorruptionBug = ST.hasReadVCCZBug();
    VCCZNotUpdatedByPartialWrites = !ST.partialVCCWritesUpdateVCCZ();
  }
  /// If \p MI reads vccz and we must recompute it based on MustRecomputeVCCZ,
  /// then emit a vccz recompute instruction before \p MI. This needs to be
  /// called on every instruction in the basic block because it also tracks the
  /// state and updates MustRecomputeVCCZ accordingly. Returns true if it
  /// modified the IR.
  bool tryRecomputeVCCZ(MachineInstr &MI) {
    // No need to run this if neither bug is present.
    if (!VCCZCorruptionBug && !VCCZNotUpdatedByPartialWrites)
      return false;

    // If MI is an SMEM and it can corrupt vccz on this target, then we need
    // both to emit a waitcnt and to recompute vccz.
    // But we don't actually emit a waitcnt here. This is done in
    // generateWaitcntInstBefore() because it tracks all the necessary waitcnt
    // state, and can either skip emitting a waitcnt if there is already one in
    // the IR, or emit an "optimized" combined waitcnt.
    // If this is an smem read, it could complete and clobber vccz at any time.
    MustRecomputeVCCZ |= VCCZCorruptionBug && TII.isSMRD(MI);

    // If the target partial vcc writes don't update vccz, and MI is such an
    // instruction then we must recompute vccz.
    // Note: We are using PartiallyWritesToVCCOpt optional to avoid calling
    // `definesRegister()` more than needed, because it's not very cheap.
    std::optional<bool> PartiallyWritesToVCCOpt;
    auto PartiallyWritesToVCC = [](MachineInstr &MI) {
      return MI.definesRegister(AMDGPU::VCC_LO, /*TRI=*/nullptr) ||
             MI.definesRegister(AMDGPU::VCC_HI, /*TRI=*/nullptr);
    };
    if (VCCZNotUpdatedByPartialWrites) {
      PartiallyWritesToVCCOpt = PartiallyWritesToVCC(MI);
      // If this is a partial VCC write but won't update vccz, then we must
      // recompute vccz.
      MustRecomputeVCCZ |= *PartiallyWritesToVCCOpt;
    }

    // If MI is a vcc write with no pending smem, or there is a pending smem
    // but the target does not suffer from the vccz corruption bug, then we
    // don't need to recompute vccz as this write will recompute it anyway.
    if (!ScoreBrackets.hasPendingEvent(HWEvents::SMEM_ACCESS) ||
        !VCCZCorruptionBug) {
      // Compute PartiallyWritesToVCCOpt if we haven't done so already.
      if (!PartiallyWritesToVCCOpt)
        PartiallyWritesToVCCOpt = PartiallyWritesToVCC(MI);
      bool FullyWritesToVCC = !*PartiallyWritesToVCCOpt &&
                              MI.definesRegister(AMDGPU::VCC, /*TRI=*/nullptr);
      // If we write to the full vcc or we write partially and the target
      // updates vccz on partial writes, then vccz will be updated correctly.
      bool UpdatesVCCZ = FullyWritesToVCC || (!VCCZNotUpdatedByPartialWrites &&
                                              *PartiallyWritesToVCCOpt);
      if (UpdatesVCCZ)
        MustRecomputeVCCZ = false;
    }

    // If MI is a branch that reads VCCZ then emit a waitcnt and a vccz
    // restore instruction if either is needed.
    if (SIInstrInfo::isCBranchVCCZRead(MI) && MustRecomputeVCCZ) {
      // Recompute the vccz bit. Any time a value is written to vcc, the vccz
      // bit is updated, so we can restore the bit by reading the value of vcc
      // and then writing it back to the register.
      BuildMI(*MI.getParent(), MI, MI.getDebugLoc(),
              TII.get(ST.isWave32() ? AMDGPU::S_MOV_B32 : AMDGPU::S_MOV_B64),
              TRI.getVCC())
          .addReg(TRI.getVCC());
      MustRecomputeVCCZ = false;
      return true;
    }
    return false;
  }
};

} // namespace

// Generate s_waitcnt instructions where needed.
bool SIInsertWaitcnts::insertWaitcntInBlock(MachineFunction &MF,
                                            MachineBasicBlock &Block,
                                            WaitcntBrackets &ScoreBrackets) {
  bool Modified = false;

  LLVM_DEBUG({
    dbgs() << "*** Begin Block: ";
    Block.printName(dbgs());
    ScoreBrackets.dump();
  });
  VCCZWorkaround VCCZW(ScoreBrackets, ST, TII, TRI);

  // Walk over the instructions.
  MachineInstr *OldWaitcntInstr = nullptr;

  // NOTE: We may append instrs after Inst while iterating.
  ScoreBrackets.verify();
  for (MachineBasicBlock::instr_iterator Iter = Block.instr_begin(),
                                         E = Block.instr_end();
       Iter != E; ++Iter) {
    MachineInstr &Inst = *Iter;
    if (isNonWaitcntMetaInst(Inst))
      continue;
    // Track pre-existing waitcnts that were added in earlier iterations or by
    // the memory legalizer.
    if (isWaitInstr(Inst) ||
        (IsExpertMode && Inst.getOpcode() == AMDGPU::S_WAITCNT_DEPCTR)) {
      if (!OldWaitcntInstr)
        OldWaitcntInstr = &Inst;
      continue;
    }

    std::optional<PreheaderInfo> PH;
    if (Block.getFirstTerminator() == Inst)
      PH = isPreheaderToFlush(Block, ScoreBrackets, OldWaitcntInstr);

    // Generate an s_waitcnt instruction to be placed before Inst, if needed.
    Modified |= generateWaitcntInstBefore(Inst, ScoreBrackets, OldWaitcntInstr,
                                          PH ? &*PH : nullptr);
    OldWaitcntInstr = nullptr;

    if (Inst.getOpcode() == AMDGPU::ASYNCMARK) {
      // Asyncmarks record the current wait state and so should not allow
      // waitcnts that occur after them to be merged into waitcnts that occur
      // before.
      ScoreBrackets.recordAsyncMark(Inst, AMDGPU::asyncStagesFromMaskOperand(
                                              Inst.getOperand(0).getImm()));
      continue;
    }

    recordSLoadAddresses(Inst);
    updateEventWaitcntAfter(Inst, &ScoreBrackets);

    // Note: insertForcedWaitAfter() may add instrs after Iter that need to be
    // visited by the loop.
    Modified |= insertForcedWaitAfter(Inst, Block, ScoreBrackets);

    LLVM_DEBUG({
      Inst.print(dbgs());
      ScoreBrackets.dump();
    });

    // If the target suffers from the vccz bugs, this may emit the necessary
    // vccz recompute instruction before \p Inst if needed.
    Modified |= VCCZW.tryRecomputeVCCZ(Inst);

    ScoreBrackets.verify();
  }

  // Flush counters at the end of the block if needed (for preheaders with no
  // terminator).
  AMDGPU::Waitcnt Wait;
  if (Block.getFirstTerminator() == Block.end())
    Wait = determinePreheaderWaitAtEnd(
        isPreheaderToFlush(Block, ScoreBrackets, OldWaitcntInstr),
        ScoreBrackets);

  // Combine or remove any redundant waitcnts at the end of the block.
  Modified |= generateWaitcnt(Wait, Block.instr_end(), Block, ScoreBrackets,
                              OldWaitcntInstr);

  LLVM_DEBUG({
    dbgs() << "*** End Block: ";
    Block.printName(dbgs());
    ScoreBrackets.dump();
  });

  return Modified;
}

bool SIInsertWaitcnts::removeRedundantSoftXcnts(MachineBasicBlock &Block) {
  if (Block.size() <= 1)
    return false;
  // The Memory Legalizer conservatively inserts a soft xcnt before each
  // atomic RMW operation. However, for sequences of back-to-back atomic
  // RMWs, only the first s_wait_xcnt insertion is necessary. Optimize away
  // the redundant soft xcnts.
  bool Modified = false;
  // Remember the last atomic with a soft xcnt right before it.
  MachineInstr *LastAtomicWithSoftXcnt = nullptr;

  for (MachineInstr &MI : drop_begin(Block)) {
    // Ignore last atomic if non-LDS VMEM and SMEM.
    bool IsLDS = TII.isDS(MI) ||
                 (TII.isFLAT(MI) && TII.mayAccessLDSThroughFlat(MI, TgSplit));
    if (!IsLDS && (MI.mayLoad() ^ MI.mayStore()))
      LastAtomicWithSoftXcnt = nullptr;

    bool IsAtomicRMW =
        SIInstrFlags::isMaybeAtomic(MI) && MI.mayLoad() && MI.mayStore();
    MachineInstr &PrevMI = *MI.getPrevNode();
    // This is an atomic with a soft xcnt.
    if (PrevMI.getOpcode() == AMDGPU::S_WAIT_XCNT_soft && IsAtomicRMW) {
      // If we have already found an atomic with a soft xcnt, remove this soft
      // xcnt as it's redundant.
      if (LastAtomicWithSoftXcnt) {
        PrevMI.eraseFromParent();
        Modified = true;
      }
      LastAtomicWithSoftXcnt = &MI;
    }
  }
  return Modified;
}

// Return the waits to insert at the end of \p MBB if it is a loop preheader.
// The result is computed at the first visit of \p MBB and cached.
PreheaderInfo
SIInsertWaitcnts::isPreheaderToFlush(MachineBasicBlock &MBB,
                                     const WaitcntBrackets &ScoreBrackets,
                                     const MachineInstr *OldWaitcntInstr) {
  auto [Iterator, IsInserted] = PreheadersToFlush.try_emplace(&MBB);
  if (!IsInserted)
    return Iterator->second;

  MachineBasicBlock *Succ = MBB.getSingleSuccessor();
  if (!Succ)
    return PreheaderInfo();

  MachineLoop *Loop = MLI.getLoopFor(Succ);
  if (!Loop)
    return PreheaderInfo();

  if (Loop->getLoopPreheader() != &MBB)
    return PreheaderInfo();

  PreheaderInfo Info;
  if (ST.getCLOpts().waitcnt_preheader_flush_rules)
    Info.Flags = getPreheaderFlushFlags(Loop, ScoreBrackets);
  Info.HoistIDs = analyzePreheaderHoist(Loop, MBB, ScoreBrackets, Info.Flags,
                                        OldWaitcntInstr);
  if (!Info.HoistIDs.empty())
    ++NumHoistPreheaders;
  Iterator->second = Info;
  return Info;
}

// Add the wait for the hoisted registers of a preheader, computed like the
// wait for a use of these registers.
void SIInsertWaitcnts::addPreheaderHoistWait(
    const PreheaderInfo &Info, const WaitcntBrackets &ScoreBrackets,
    AMDGPU::Waitcnt &Wait) const {
  for (VMEMID ID : Info.HoistIDs) {
    for (AMDGPU::InstCounterType T : HoistCounters)
      ScoreBrackets.determineWaitForVMEMID(T, ID, Wait);
  }
}

// Return the wait for the end of a preheader that has no terminator.
AMDGPU::Waitcnt SIInsertWaitcnts::determinePreheaderWaitAtEnd(
    const PreheaderInfo &Info, const WaitcntBrackets &ScoreBrackets) const {
  AMDGPU::Waitcnt Wait;
  addPreheaderHoistWait(Info, ScoreBrackets, Wait);
  if (Info.Flags.FlushVmCnt) {
    if (ScoreBrackets.hasPendingEvent(AMDGPU::LOAD_CNT))
      Wait.set(AMDGPU::LOAD_CNT, 0);
    if (ScoreBrackets.hasPendingEvent(AMDGPU::SAMPLE_CNT))
      Wait.set(AMDGPU::SAMPLE_CNT, 0);
    if (ScoreBrackets.hasPendingEvent(AMDGPU::BVH_CNT))
      Wait.set(AMDGPU::BVH_CNT, 0);
  }
  if (Info.Flags.FlushDsCnt && ScoreBrackets.hasPendingEvent(AMDGPU::DS_CNT))
    Wait.set(AMDGPU::DS_CNT, 0);
  return Wait;
}

bool SIInsertWaitcnts::isVMEMOrFlatVMEM(const MachineInstr &MI) const {
  if (SIInstrInfo::isFLAT(MI))
    return TII.mayAccessVMEMThroughFlat(MI);
  return SIInstrInfo::isVMEM(MI);
}

bool SIInsertWaitcnts::isDSRead(const MachineInstr &MI) const {
  return SIInstrInfo::isDS(MI) && MI.mayLoad() && !MI.mayStore();
}

// Check if instruction is a store to LDS that is counted via DSCNT
// (where that counter exists).
bool SIInsertWaitcnts::mayStoreIncrementingDSCNT(const MachineInstr &MI) const {
  return MI.mayStore() && SIInstrInfo::isDS(MI);
}

// Return flags indicating which counters should be flushed in the preheader of
// the given loop. We currently decide to flush in the following situations:
// For VMEM (FlushVmCnt):
// 1. The loop contains vmem store(s), no vmem load and at least one use of a
//    vgpr containing a value that is loaded outside of the loop. (Only on
//    targets with no vscnt counter).
// 2. The loop contains vmem load(s), but the loaded values are not used in the
//    loop, and at least one use of a vgpr containing a value that is loaded
//    outside of the loop.
// For DS (FlushDsCnt, GFX12+ only):
// 3. The loop contains no DS reads, and at least one use of a vgpr containing
//    a value that is DS read outside of the loop.
// 4. The loop contains DS read(s), loaded values are not used in the same
//    iteration but in the next iteration (prefetch pattern), and at least one
//    use of a vgpr containing a value that is DS read outside of the loop.
//    Flushing in preheader reduces wait overhead if the wait requirement in
//    iteration 1 would otherwise be more strict (but unfortunately preheader
//    flush decision is taken before knowing that).
// 5. (Single-block loops only) The loop has DS prefetch reads with flush point
//    tracking. Some DS reads may be used in the same iteration (creating
//    "flush points"), but others remain unflushed at the backedge. When a DS
//    read is consumed in the same iteration, it and all prior reads are
//    "flushed" (FIFO order). No DS writes are allowed in the loop.
//    TODO: Find a way to extend to multi-block loops.
PreheaderFlushFlags
SIInsertWaitcnts::getPreheaderFlushFlags(MachineLoop *ML,
                                         const WaitcntBrackets &Brackets) {
  PreheaderFlushFlags Flags;
  bool HasVMemLoad = false;
  bool HasVMemStore = false;
  bool UsesVgprVMEMLoadedOutside = false;
  bool UsesVgprDSReadOutside = false;
  bool VMemInvalidated = false;
  // DS optimization only applies to GFX12+ where DS_CNT is separate.
  // Tracking status for "no DS read in loop" or "pure DS prefetch
  // (use only in next iteration)".
  bool TrackSimpleDSOpt = ST.hasExtendedWaitCounts();
  DenseSet<MCRegUnit> VgprUse;
  DenseSet<MCRegUnit> VgprDefVMEM;
  DenseSet<MCRegUnit> VgprDefDS;

  // Track DS reads for prefetch pattern with flush points (single-block only).
  // Keeps track of the last DS read (position counted from the top of the loop)
  // to each VGPR. Read is considered consumed (and thus needs flushing) if
  // the dest register has a use or is overwritten (by any later opertions).
  DenseMap<MCRegUnit, unsigned> LastDSReadPositionMap;
  unsigned DSReadPosition = 0;
  bool IsSingleBlock = ML->getNumBlocks() == 1;
  bool TrackDSFlushPoint = ST.hasExtendedWaitCounts() && IsSingleBlock;
  unsigned LastDSFlushPosition = 0;

  for (MachineBasicBlock *MBB : ML->blocks()) {
    for (MachineInstr &MI : *MBB) {
      if (isVMEMOrFlatVMEM(MI)) {
        HasVMemLoad |= MI.mayLoad();
        HasVMemStore |= MI.mayStore();
      }
      // TODO: Can we relax DSStore check? There may be cases where
      // these DS stores are drained prior to the end of MBB (or loop).
      if (mayStoreIncrementingDSCNT(MI)) {
        // Early exit if none of the optimizations are feasible.
        // Otherwise, set tracking status appropriately and continue.
        if (VMemInvalidated)
          return Flags;
        TrackSimpleDSOpt = false;
        TrackDSFlushPoint = false;
      }
      bool IsDSRead = isDSRead(MI);
      if (IsDSRead)
        ++DSReadPosition;

      // Helper: if RU has a pending DS read, update LastDSFlushPosition
      auto updateDSReadFlushTracking = [&](MCRegUnit RU) {
        if (!TrackDSFlushPoint)
          return;
        if (auto It = LastDSReadPositionMap.find(RU);
            It != LastDSReadPositionMap.end()) {
          // RU defined by DSRead is used or overwritten. Need to complete
          // the read, if not already implied by a later DSRead (to any RU)
          // needing to complete in FIFO order.
          LastDSFlushPosition = std::max(LastDSFlushPosition, It->second);
        }
      };

      for (const MachineOperand &Op : MI.all_uses()) {
        if (Op.isDebug() || !TRI.isVectorRegister(MRI, Op.getReg()))
          continue;
        // Vgpr use
        for (MCRegUnit RU : TRI.regunits(Op.getReg().asMCReg())) {
          // If we find a register that is loaded inside the loop, 1. and 2.
          // are invalidated.
          if (VgprDefVMEM.contains(RU))
            VMemInvalidated = true;

          // Check for DS reads used inside the loop
          if (VgprDefDS.contains(RU))
            TrackSimpleDSOpt = false;

          // Early exit if all optimizations are invalidated
          if (VMemInvalidated && !TrackSimpleDSOpt && !TrackDSFlushPoint)
            return Flags;

          // Check for flush points (DS read used in same iteration)
          updateDSReadFlushTracking(RU);

          VgprUse.insert(RU);
          // Check if this register has a pending VMEM load from outside the
          // loop (value loaded outside and used inside).
          VMEMID ID = toVMEMID(RU);
          if (Brackets.hasPendingVMEM(ID, AMDGPU::LOAD_CNT) ||
              Brackets.hasPendingVMEM(ID, AMDGPU::SAMPLE_CNT) ||
              Brackets.hasPendingVMEM(ID, AMDGPU::BVH_CNT))
            UsesVgprVMEMLoadedOutside = true;
          // Check if loaded outside the loop via DS (not VMEM/FLAT).
          // Only consider it a DS read if there's no pending VMEM load for
          // this register, since FLAT can set both counters.
          else if (Brackets.hasPendingVMEM(ID, AMDGPU::DS_CNT))
            UsesVgprDSReadOutside = true;
        }
      }

      // VMem load vgpr def
      if (isVMEMOrFlatVMEM(MI) && MI.mayLoad()) {
        for (const MachineOperand &Op : MI.all_defs()) {
          for (MCRegUnit RU : TRI.regunits(Op.getReg().asMCReg())) {
            // If we find a register that is loaded inside the loop, 1. and 2.
            // are invalidated.
            if (VgprUse.contains(RU))
              VMemInvalidated = true;
            VgprDefVMEM.insert(RU);
          }
        }
        // Early exit if all optimizations are invalidated
        if (VMemInvalidated && !TrackSimpleDSOpt && !TrackDSFlushPoint)
          return Flags;
      }

      // DS read vgpr def
      // Note: Unlike VMEM, we DON'T invalidate when VgprUse.contains(RegNo).
      // If USE comes before DEF, it's the prefetch pattern (use value from
      // previous iteration, read for next iteration). We should still flush
      // in preheader so iteration 1 doesn't need to wait inside the loop.
      // Only invalidate when DEF comes before USE (same-iteration consumption,
      // checked above when processing uses).
      if (IsDSRead || TrackDSFlushPoint) {
        for (const MachineOperand &Op : MI.all_defs()) {
          if (!TRI.isVectorRegister(MRI, Op.getReg()))
            continue;
          for (MCRegUnit RU : TRI.regunits(Op.getReg().asMCReg())) {
            // Check for overwrite of pending DS read (flush point) by any
            // instruction
            updateDSReadFlushTracking(RU);
            if (IsDSRead) {
              VgprDefDS.insert(RU);
              if (TrackDSFlushPoint)
                LastDSReadPositionMap[RU] = DSReadPosition;
            }
          }
        }
      }
    }
  }

  // VMEM flush decision
  if (!VMemInvalidated && UsesVgprVMEMLoadedOutside &&
      ((!ST.hasVscnt() && HasVMemStore && !HasVMemLoad) ||
       (HasVMemLoad && ST.hasVmemWriteVgprInOrder())))
    Flags.FlushVmCnt = true;

  // DS flush decision:
  // Simple DS Opt: flush if loop uses DS read values from outside
  // and either has no DS reads in the loop, or DS reads whose results
  // are not used in the loop.
  bool SimpleDSOpt = TrackSimpleDSOpt && UsesVgprDSReadOutside;
  // Prefetch with flush points: some DS reads used in same iteration,
  // but unflushed reads remain at backedge
  bool HasUnflushedDSReads = DSReadPosition > LastDSFlushPosition;
  bool DSFlushPointPrefetch =
      TrackDSFlushPoint && UsesVgprDSReadOutside && HasUnflushedDSReads;

  if (SimpleDSOpt || DSFlushPointPrefetch)
    Flags.FlushDsCnt = true;

  return Flags;
}

// Return the VGPR units pending at the end of \p Preheader whose wait moves
// from loop \p ML to the preheader. The pass waits for such a register at its
// first use in the loop, and the wait stays there for all iterations. A unit
// is hoisted when that wait is stricter than the loop alone needs at that
// point and stalls on memory operations of the loop on later iterations. Both
// are found by simulating the pass on the loop: once from the state at the
// end of the preheader, as the pass will see it, and once from an empty state,
// which gives the steady state of the loop after the hoist. A last run from the
// state with the hoisted waits checks that they relax the waits in the loop.
SmallVector<VMEMID, 4> SIInsertWaitcnts::analyzePreheaderHoist(
    MachineLoop *ML, MachineBasicBlock &Preheader,
    const WaitcntBrackets &ScoreBrackets, const PreheaderFlushFlags &Flags,
    const MachineInstr *OldWaitcntInstr) {
  const AMDGPUOptions &Opts = ST.getCLOpts();
  const AMDGPU::WaitcntLoopHoist Mode = Opts.waitcnt_loop_hoist;
  if (Mode == AMDGPU::WaitcntLoopHoist::Off || WCG->isOptNone() ||
      Opts.waitcnt_forcezero || Opts.waitcnt_load_forcezero || IsExpertMode)
    return {};
  const bool Stress = Mode == AMDGPU::WaitcntLoopHoist::Stress;
  if (!Stress && HoistSimBudget == 0)
    return {};

  // Wait instructions that are already at the end of the preheader are not
  // applied to ScoreBrackets yet, so the state at the header is not known.
  MachineBasicBlock::iterator FirstTerm = Preheader.getFirstTerminator();
  if (!Stress &&
      (OldWaitcntInstr ||
       any_of(make_range(FirstTerm.getInstrIterator(), Preheader.instr_end()),
              isWaitInstr)))
    return {};

  // On these targets a dependency on a 16-bit VGPR can come from the other half
  // of its 32-bit register.
  auto TrackedReg = [&](MCRegister Reg) {
    if (ST.hasD16Writes32BitVgpr() &&
        TRI.getRegSizeInBits(*TRI.getPhysRegBaseClass(Reg)) == 16)
      return TRI.get32BitRegister(Reg);
    return Reg;
  };

  // Collect the VGPR units that the loop accesses. The simulation does not
  // model wait instructions that are already in the loop. Stress mode does not
  // simulate.
  DenseSet<VMEMID> LoopIDs;
  unsigned NumInsts = 0;
  for (MachineBasicBlock *MBB : ML->blocks()) {
    if (!Stress) {
      if (HoistSimBudget == 0)
        return {};
      --HoistSimBudget;
    }
    for (MachineInstr &MI : MBB->instrs()) {
      if (isNonWaitcntMetaInst(MI))
        continue;
      if (!Stress &&
          (isWaitInstr(MI) || MI.getOpcode() == AMDGPU::S_WAITCNT_DEPCTR)) {
        ++NumHoistLoopsWithWaits;
        return {};
      }
      if (!Stress) {
        if (++NumInsts > Opts.waitcnt_loop_hoist_max_insts) {
          ++NumHoistLoopsTooLarge;
          return {};
        }
        if (HoistSimBudget == 0)
          return {};
        --HoistSimBudget;
      }
      for (const MachineOperand &Op : MI.operands()) {
        if (!Op.isReg() || !Op.getReg() ||
            !TRI.isVectorRegister(MRI, Op.getReg()))
          continue;
        for (MCRegUnit RU : TRI.regunits(TrackedReg(Op.getReg().asMCReg())))
          LoopIDs.insert(toVMEMID(RU));
      }
    }
  }

  // The state at the loop header from the preheader with the waits of \p PH:
  // step over the terminators of the preheader, as the pass does.
  auto ProjectEntry = [&](const PreheaderInfo &PH) {
    auto Entry = std::make_unique<WaitcntBrackets>(ScoreBrackets);
    if (FirstTerm == Preheader.end()) {
      Entry->applyWaitcnt(determinePreheaderWaitAtEnd(PH, *Entry));
      return Entry;
    }
    for (MachineInstr &MI :
         make_range(FirstTerm.getInstrIterator(), Preheader.instr_end())) {
      if (isNonWaitcntMetaInst(MI) || isWaitInstr(MI))
        continue;
      Entry->applyWaitcnt(
          determineWaitBefore(MI, *Entry, &MI == &*FirstTerm ? &PH : nullptr));
      updateEventWaitcntAfter(MI, Entry.get());
      Entry->applyWaitcnt(determineForcedWaitAfter(MI, *Entry));
    }
    return Entry;
  };
  std::unique_ptr<WaitcntBrackets> Entry = ProjectEntry({Flags, {}});

  SmallVector<VMEMID, 4> Candidates;
  for (VMEMID ID : LoopIDs) {
    if (any_of(HoistCounters, [&](AMDGPU::InstCounterType T) {
          return Entry->hasPendingVMEM(ID, T);
        }))
      Candidates.push_back(ID);
  }
  if (Candidates.empty())
    return {};
  llvm::sort(Candidates);
  if (Stress)
    return Candidates;

  SmallVector<MachineBasicBlock *, 8> Blocks(ML->blocks());
  llvm::sort(Blocks, [&](MachineBasicBlock *A, MachineBasicBlock *B) {
    return BlockInfos.find(A) < BlockInfos.find(B);
  });
  assert(Blocks.front() == ML->getHeader() && "Header must be first in RPO");

  // Run 1: the waits for the candidates that the pass will insert in the loop,
  // per instruction, counter and register unit. Keep the smallest count over
  // the rounds, as the pass keeps the strictest wait.
  using Dependency = SmallMapVector<VMEMID, unsigned, 2>;
  MapVector<std::pair<const MachineInstr *, unsigned>, Dependency> Deps;
  DenseMap<const MachineInstr *, AMDGPU::Waitcnt> EntryWaits;
  ++NumHoistLoopsSimulated;
  bool Converged =
      LoopWaitSimulator(*this, Blocks)
          .run(
              Entry.get(), HoistSimBudget,
              [&](const MachineInstr &MI, MCRegister Reg,
                  AMDGPU::InstCounterType T, unsigned Count) {
                for (MCRegUnit RU : TRI.regunits(TrackedReg(Reg))) {
                  VMEMID ID = toVMEMID(RU);
                  if (!Entry->hasPendingVMEM(ID, T))
                    continue;
                  unsigned &C =
                      Deps[{&MI, T}].try_emplace(ID, Count).first->second;
                  C = std::min(C, Count);
                }
              },
              [&](const MachineInstr &MI, const WaitcntBrackets &,
                  const AMDGPU::Waitcnt &Wait) { EntryWaits[&MI] = Wait; });
  if (!Converged) {
    ++NumHoistLoopsNotConverged;
    return {};
  }
  if (Deps.empty())
    return {};

  // Run 2: the loop alone. Record the wait that the loop needs for itself at
  // each dependency and the operations outstanding there.
  LoopUseRecorder LoopUses(/*MinDistance=*/0);
  for (const auto &[Key, D] : Deps)
    LoopUses.addUse(Key.first);
  std::array<bool, AMDGPU::NUM_INST_CNTS> Growing{};
  {
    LoopWaitSimulator LoopSim(*this, Blocks);
    if (!LoopSim.run(nullptr, HoistSimBudget, nullptr, LoopUses) ||
        !LoopSim.computeGrowing(HoistSimBudget)) {
      ++NumHoistLoopsNotConverged;
      return {};
    }
    for (AMDGPU::InstCounterType T : HoistCounters)
      Growing[T] = LoopSim.hasGrowingTraffic(T);
  }

  // A preheader inside another loop runs once per iteration of that loop.
  // Only hoist for uses that every iteration of the loop executes, that is,
  // whose block dominates all latches and exiting blocks. Every path from the
  // preheader to such a block passes the header, and the path from the last
  // header visit stays in the loop.
  const bool InOuterLoop = MLI.getLoopFor(&Preheader) != nullptr;
  DenseMap<const MachineBasicBlock *, bool> ExecutedCache;
  auto ExecutedOnEveryIteration = [&](const MachineBasicBlock *MBB) {
    if (MBB == ML->getHeader())
      return true;
    auto [It, Inserted] = ExecutedCache.try_emplace(MBB, true);
    if (!Inserted)
      return It->second;
    SmallPtrSet<const MachineBasicBlock *, 16> Visited{MBB};
    SmallVector<const MachineBasicBlock *, 16> Worklist{ML->getHeader()};
    while (!Worklist.empty()) {
      const MachineBasicBlock *B = Worklist.pop_back_val();
      if (!Visited.insert(B).second)
        continue;
      if (HoistSimBudget == 0 || ML->isLoopLatch(B) || ML->isLoopExiting(B)) {
        It->second = false;
        break;
      }
      --HoistSimBudget;
      for (const MachineBasicBlock *Succ : B->successors())
        if (ML->contains(Succ))
          Worklist.push_back(Succ);
    }
    return It->second;
  };
  struct HoistedUse {
    VMEMID ID;
    const MachineInstr *MI;
    AMDGPU::InstCounterType T;
    unsigned Count;
  };
  SmallVector<HoistedUse, 4> Uses;
  for (const auto &[Key, D] : Deps) {
    const MachineInstr *MI = Key.first;
    auto T = static_cast<AMDGPU::InstCounterType>(Key.second);
    const LoopUseRecorder::UseState &S = LoopUses.getUse(MI);
    bool Executed = !InOuterLoop || ExecutedOnEveryIteration(MI->getParent());
    for (auto [ID, Count] : D) {
      bool Stricter = Count < S.Wait.get(T);
      bool Stalls = S.Outstanding[T] > Count || Growing[T];
      bool Hoist = Stricter && Stalls && Executed;
      LLVM_DEBUG(dbgs() << "Preheader hoist candidate on "
                        << AMDGPU::getInstCounterName(T) << ": count " << Count
                        << ", loop needs " << S.Wait.get(T) << ", outstanding "
                        << S.Outstanding[T] << ", hoist " << Hoist << ": "
                        << *MI);
      if (Hoist)
        Uses.push_back({ID, MI, T, Count});
    }
  }

  // Run 3: the loop after the hoist. Drop the units that do not pay off, and
  // check again without them.
  while (!Uses.empty()) {
    SmallVector<VMEMID, 4> HoistIDs(
        map_range(Uses, [](const HoistedUse &U) { return U.ID; }));
    llvm::sort(HoistIDs);
    HoistIDs.erase(llvm::unique(HoistIDs), HoistIDs.end());

    std::unique_ptr<WaitcntBrackets> HoistEntry =
        ProjectEntry({Flags, HoistIDs});
    LoopUseRecorder HoistUses(Opts.waitcnt_loop_hoist_min_distance);
    for (const HoistedUse &U : Uses)
      HoistUses.addUse(U.MI);
    if (!LoopWaitSimulator(*this, Blocks)
             .run(HoistEntry.get(), HoistSimBudget, nullptr, HoistUses)) {
      ++NumHoistLoopsNotConverged;
      return {};
    }

    auto PaysOff = [&](const HoistedUse &U) {
      // Other operations of the preheader can still be outstanding and keep the
      // wait as strict as before, for example when they make the counter out of
      // order.
      const LoopUseRecorder::UseState &S = HoistUses.getUse(U.MI);
      if (S.Wait.get(U.T) <= EntryWaits.lookup(U.MI).get(U.T))
        return false;
      // If the loop waits for the same operations soon after the use, and that
      // wait is weaker or absent without the hoist, the hoist only moves the
      // wait in the loop down a few instructions and adds one to the preheader.
      return none_of(S.Later, [&](const LoopUseRecorder::LaterWait &W) {
        return W.T == U.T && W.Count <= U.Count &&
               W.Wait < EntryWaits.lookup(W.MI).get(U.T);
      });
    };
    DenseSet<VMEMID> Kept;
    for (const HoistedUse &U : Uses) {
      if (PaysOff(U))
        Kept.insert(U.ID);
    }
    if (Kept.size() == HoistIDs.size())
      return HoistIDs;
    llvm::erase_if(Uses,
                   [&](const HoistedUse &U) { return !Kept.contains(U.ID); });
  }
  return {};
}

bool SIInsertWaitcntsLegacy::runOnMachineFunction(MachineFunction &MF) {
  auto &MLI = getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  auto &PDT =
      getAnalysis<MachinePostDominatorTreeWrapperPass>().getPostDomTree();
  AliasAnalysis *AA = nullptr;
  if (auto *AAR = getAnalysisIfAvailable<AAResultsWrapperPass>())
    AA = &AAR->getAAResults();

  return SIInsertWaitcnts(MLI, PDT, AA, MF).run();
}

PreservedAnalyses
SIInsertWaitcntsPass::run(MachineFunction &MF,
                          MachineFunctionAnalysisManager &MFAM) {
  auto &MLI = MFAM.getResult<MachineLoopAnalysis>(MF);
  auto &PDT = MFAM.getResult<MachinePostDominatorTreeAnalysis>(MF);
  auto *AA = MFAM.getResult<FunctionAnalysisManagerMachineFunctionProxy>(MF)
                 .getManager()
                 .getCachedResult<AAManager>(MF.getFunction());

  if (!SIInsertWaitcnts(MLI, PDT, AA, MF).run())
    return PreservedAnalyses::all();

  return getMachineFunctionPassPreservedAnalyses()
      .preserveSet<CFGAnalyses>()
      .preserve<AAManager>();
}

bool SIInsertWaitcnts::run() {
  const SIMachineFunctionInfo *MFI = MF.getInfo<SIMachineFunctionInfo>();

  AMDGPU::IsaVersion IV = AMDGPU::getIsaVersion(ST.getCPU());

  // Initialize hardware limits first, as they're needed by the generators.
  Limits = AMDGPU::HardwareLimits(IV);

  if (ST.hasExtendedWaitCounts()) {
    IsExpertMode = AMDGPU::isExpertSchedulingMode(ST, MF.getFunction());
    MaxCounter = IsExpertMode ? AMDGPU::NUM_EXPERT_INST_CNTS
                              : AMDGPU::NUM_EXTENDED_INST_CNTS;
    // Initialize WCG per MF. It contains state that depends on MF attributes.
    WCG = std::make_unique<WaitcntGeneratorGFX12Plus>(MF, MaxCounter, Limits,
                                                      IsExpertMode);
  } else {
    MaxCounter = AMDGPU::NUM_NORMAL_INST_CNTS;
    // Initialize WCG per MF. It contains state that depends on MF attributes.
    WCG = std::make_unique<WaitcntGeneratorPreGFX12>(
        MF, AMDGPU::NUM_NORMAL_INST_CNTS, Limits);
  }

  SmemAccessCounter = getCounterFromEvent(HWEvents::SMEM_ACCESS);
  HoistSimBudget = ST.getCLOpts().waitcnt_loop_hoist_budget;

  bool Modified = false;

  MachineBasicBlock &EntryBB = MF.front();

  if (!MFI->isEntryFunction() &&
      !MF.getFunction().hasFnAttribute(Attribute::Naked)) {
    // Wait for any outstanding memory operations that the input registers may
    // depend on. We can't track them and it's better to do the wait after the
    // costly call sequence.

    // TODO: Could insert earlier and schedule more liberally with operations
    // that only use caller preserved registers.
    MachineBasicBlock::iterator I =
        skipMetaInstructionsForward(EntryBB.begin(), EntryBB.end());

    if (ST.hasExtendedWaitCounts()) {
      BuildMI(EntryBB, I, DebugLoc(), TII.get(AMDGPU::S_WAIT_LOADCNT_DSCNT))
          .addImm(0);
      for (auto CT : inst_counter_types(AMDGPU::NUM_EXTENDED_INST_CNTS)) {
        if (CT == AMDGPU::LOAD_CNT || CT == AMDGPU::DS_CNT ||
            CT == AMDGPU::STORE_CNT || CT == AMDGPU::X_CNT ||
            CT == AMDGPU::ASYNC_CNT || CT == AMDGPU::TENSOR_CNT)
          continue;

        if (!ST.hasImageInsts() &&
            (CT == AMDGPU::EXP_CNT || CT == AMDGPU::SAMPLE_CNT ||
             CT == AMDGPU::BVH_CNT))
          continue;

        if (!ST.hasAnyBVHInsts() && CT == AMDGPU::BVH_CNT)
          continue;

        BuildMI(EntryBB, I, DebugLoc(),
                TII.get(instrsForExtendedCounterTypes[CT]))
            .addImm(0);
      }
      if (IsExpertMode) {
        unsigned Enc = AMDGPU::DepCtr::encodeFieldVaVdst(0, ST);
        Enc = AMDGPU::DepCtr::encodeFieldVmVsrc(Enc, 0);
        BuildMI(EntryBB, I, DebugLoc(), TII.get(AMDGPU::S_WAITCNT_DEPCTR))
            .addImm(Enc);
      }
    } else {
      BuildMI(EntryBB, I, DebugLoc(), TII.get(AMDGPU::S_WAITCNT)).addImm(0);
    }

    auto NonKernelInitialState = std::make_unique<WaitcntBrackets>(this);
    NonKernelInitialState->setStateOnFunctionEntryOrReturn();
    BlockInfos[&EntryBB].Incoming = std::move(NonKernelInitialState);

    Modified = true;
  }

  // Keep iterating over the blocks in reverse post order, inserting and
  // updating s_waitcnt where needed, until a fix point is reached.
  for (auto *MBB : ReversePostOrderTraversal<MachineFunction *>(&MF))
    BlockInfos.try_emplace(MBB);

  std::unique_ptr<WaitcntBrackets> Brackets;
  bool Repeat;
  do {
    Repeat = false;

    for (auto BII = BlockInfos.begin(), BIE = BlockInfos.end(); BII != BIE;
         ++BII) {
      MachineBasicBlock *MBB = BII->first;
      BlockInfo &BI = BII->second;
      if (!BI.Dirty)
        continue;

      if (BI.Incoming) {
        if (!Brackets)
          Brackets = std::make_unique<WaitcntBrackets>(*BI.Incoming);
        else
          *Brackets = *BI.Incoming;
      } else {
        if (!Brackets) {
          Brackets = std::make_unique<WaitcntBrackets>(this);
        } else {
          // Reinitialize in-place. N.B. do not do this by assigning from a
          // temporary because the WaitcntBrackets class is large and it could
          // cause this function to use an unreasonable amount of stack space.
          Brackets->~WaitcntBrackets();
          new (Brackets.get()) WaitcntBrackets(this);
        }
      }

      if (ST.hasWaitXcnt() && ST.isXNACKEnabled())
        Modified |= removeRedundantSoftXcnts(*MBB);
      Modified |= insertWaitcntInBlock(MF, *MBB, *Brackets);
      BI.Dirty = false;

      if (Brackets->hasPendingEvent()) {
        BlockInfo *MoveBracketsToSucc = nullptr;
        for (MachineBasicBlock *Succ : MBB->successors()) {
          auto *SuccBII = BlockInfos.find(Succ);
          BlockInfo &SuccBI = SuccBII->second;
          if (!SuccBI.Incoming) {
            SuccBI.Dirty = true;
            if (SuccBII <= BII) {
              LLVM_DEBUG(dbgs() << "Repeat on backedge without merge\n");
              Repeat = true;
            }
            if (!MoveBracketsToSucc) {
              MoveBracketsToSucc = &SuccBI;
            } else {
              SuccBI.Incoming = std::make_unique<WaitcntBrackets>(*Brackets);
            }
          } else {
            LLVM_DEBUG({
              dbgs() << "Try to merge ";
              MBB->printName(dbgs());
              dbgs() << " into ";
              Succ->printName(dbgs());
              dbgs() << '\n';
            });
            if (SuccBI.Incoming->merge(*Brackets)) {
              SuccBI.Dirty = true;
              if (SuccBII <= BII) {
                LLVM_DEBUG(dbgs() << "Repeat on backedge with merge\n");
                Repeat = true;
              }
            }
          }
        }
        if (MoveBracketsToSucc)
          MoveBracketsToSucc->Incoming = std::move(Brackets);
      }
    }
  } while (Repeat);

  Modified |= WCG->applyDeferredWaitcnts();

  if (ST.hasScalarStores()) {
    SmallVector<MachineBasicBlock *, 4> EndPgmBlocks;
    bool HaveScalarStores = false;

    for (MachineBasicBlock &MBB : MF) {
      for (MachineInstr &MI : MBB) {
        if (!HaveScalarStores && TII.isScalarStore(MI))
          HaveScalarStores = true;

        if (MI.getOpcode() == AMDGPU::S_ENDPGM ||
            MI.getOpcode() == AMDGPU::SI_RETURN_TO_EPILOG)
          EndPgmBlocks.push_back(&MBB);
      }
    }

    if (HaveScalarStores) {
      // If scalar writes are used, the cache must be flushed or else the next
      // wave to reuse the same scratch memory can be clobbered.
      //
      // Insert s_dcache_wb at wave termination points if there were any scalar
      // stores, and only if the cache hasn't already been flushed. This could
      // be improved by looking across blocks for flushes in postdominating
      // blocks from the stores but an explicitly requested flush is probably
      // very rare.
      for (MachineBasicBlock *MBB : EndPgmBlocks) {
        bool SeenDCacheWB = false;

        for (MachineBasicBlock::iterator I = MBB->begin(), E = MBB->end();
             I != E; ++I) {
          if (I->getOpcode() == AMDGPU::S_DCACHE_WB)
            SeenDCacheWB = true;
          else if (TII.isScalarStore(*I))
            SeenDCacheWB = false;

          // FIXME: It would be better to insert this before a waitcnt if any.
          if ((I->getOpcode() == AMDGPU::S_ENDPGM ||
               I->getOpcode() == AMDGPU::SI_RETURN_TO_EPILOG) &&
              !SeenDCacheWB) {
            Modified = true;
            BuildMI(*MBB, I, I->getDebugLoc(), TII.get(AMDGPU::S_DCACHE_WB));
          }
        }
      }
    }
  }

  if (IsExpertMode) {
    // Enable expert scheduling on function entry. To satisfy ABI requirements
    // and to allow calls between function with different expert scheduling
    // settings, disable it around calls and before returns.

    MachineBasicBlock::iterator I =
        skipMetaInstructionsForward(EntryBB.begin(), EntryBB.end());
    setSchedulingMode(EntryBB, I, true);

    for (MachineInstr *MI : CallInsts) {
      MachineBasicBlock &MBB = *MI->getParent();
      setSchedulingMode(MBB, MI, false);
      setSchedulingMode(MBB, std::next(MI->getIterator()), true);
    }

    for (MachineInstr *MI : ReturnInsts)
      setSchedulingMode(*MI->getParent(), MI, false);

    Modified = true;
  }

  // Deallocate the VGPRs before previously identified S_ENDPGM instructions.
  // This is done in different ways depending on how the VGPRs were allocated
  // (i.e. whether we're in dynamic VGPR mode or not).
  // Skip deallocation if kernel is waveslot limited vs VGPR limited. A short
  // waveslot limited kernel runs slower with the deallocation.
  if (!WCG->isOptNone() && MFI->isDynamicVGPREnabled()) {
    for (auto [MI, _] : EndPgmInsts) {
      BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
              TII.get(AMDGPU::S_ALLOC_VGPR))
          .addImm(0);
      Modified = true;
    }
  } else if (!WCG->isOptNone() &&
             ST.getGeneration() >= AMDGPUSubtarget::GFX11 &&
             (MF.getFrameInfo().hasCalls() ||
              ST.getOccupancyWithNumVGPRs(
                  TRI.getNumUsedPhysRegs(MRI, AMDGPU::VGPR_32RegClass),
                  /*IsDynamicVGPR=*/false) < ST.getMaxWavesPerEU())) {
    for (auto [MI, Flag] : EndPgmInsts) {
      if (Flag) {
        if (ST.requiresNopBeforeDeallocVGPRs()) {
          BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                  TII.get(AMDGPU::S_NOP))
              .addImm(0);
        }
        BuildMI(*MI->getParent(), MI, MI->getDebugLoc(),
                TII.get(AMDGPU::S_SENDMSG))
            .addImm(AMDGPU::SendMsg::ID_DEALLOC_VGPRS_GFX11Plus);
        Modified = true;
      }
    }
  }

  if (MFI->isEntryFunction()) {
    MachineBasicBlock::iterator InsertPt = EntryBB.begin();

    if (ST.hasWaitXcnt() && ST.isXNACKEnabled()) {
      // Set REPLAY_MODE (bit 25) in MODE register to enable multi-group XNACK
      // replay. This aligns hardware behavior with the compiler's s_wait_xcnt
      // insertion logic, which assumes multi-group mode by default.
      uint64_t RegEncoding =
          AMDGPU::Hwreg::HwregEncoding::encode(AMDGPU::Hwreg::ID_MODE, 25, 1);
      BuildMI(EntryBB, InsertPt, DebugLoc(),
              TII.get(AMDGPU::S_SETREG_IMM32_B32))
          .addImm(1)
          .addImm(RegEncoding);
      Modified = true;
    }

    if (ST.hasRequiresInitialUnclausedVmem()) {
      // Hardware entrypoints must begin with a specific sequence:
      //   S_MOV_B64 S[64:65], 0
      //   V_NOP
      //   GLOBAL_PREFETCH_B8 V0, S[64:65] SCOPE:SCOPE_SE TH:TH_LOAD_RT
      BuildMI(EntryBB, InsertPt, DebugLoc(), TII.get(AMDGPU::S_MOV_B64),
              AMDGPU::SGPR64_SGPR65)
          .addImm(0);
      BuildMI(EntryBB, InsertPt, DebugLoc(), TII.get(AMDGPU::V_NOP_e32));
      BuildMI(EntryBB, InsertPt, DebugLoc(),
              TII.get(AMDGPU::GLOBAL_PREFETCH_B8_SADDR))
          .addReg(AMDGPU::SGPR64_SGPR65)
          .addReg(AMDGPU::VGPR0, RegState::Undef)
          .addImm(0)
          .addImm(AMDGPU::CPol::SCOPE_SE | AMDGPU::CPol::TH_RT);
      Modified = true;
    }
  }

  return Modified;
}
