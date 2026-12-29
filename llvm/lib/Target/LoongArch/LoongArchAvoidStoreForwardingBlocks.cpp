//===- LoongArchAvoidStoreForwardingBlocks.cpp - Avoid HW Store Forward Block //
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass breaks small memcpy-like load/store pairs (LD_D/ST_D, FLD_D/FST_D,
// VLD/VST and XVLD/XVST) into smaller copies when the load is likely to read
// data from in-flight stores that cannot be forwarded to it. Store-to-load
// forwarding only succeeds when a single store writes all the loaded bytes;
// otherwise the load is delayed by several cycles.
//
// A store blocks a copy if it is executed shortly before the copy's load and
// either:
// - is at a known distance from the load, in the same or in a previous loop
//   iteration, and writes some but not all of the loaded bytes. The copy is
//   broken around the written bytes.
// - belongs to the previous loop iteration, is at an unknown distance, is at
//   least 8 bytes wide and may write the same underlying object, as in LZ77
//   back-reference copies:
//     do { memcpy(dst, dst - offset, 16); dst += 16; } while (dst < end);
//   The copy is broken into pieces of at most 8 bytes.
//
// All partial loads are emitted before all partial stores, so overlapping
// copies (memmove) remain correct.
//
//===----------------------------------------------------------------------===//

#include "LoongArch.h"
#include "LoongArchInstrInfo.h"
#include "LoongArchSubtarget.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Analysis/AliasAnalysis.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineLoopInfo.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/InitializePasses.h"
#include <map>
#include <optional>

using namespace llvm;

#define DEBUG_TYPE "loongarch-avoid-sfb"
#define LOONGARCH_AVOID_SFB_NAME "LoongArch Avoid Store Forwarding Blocks"

STATISTIC(NumBrokenCopies, "Number of copies broken into smaller copies");
STATISTIC(NumBrokenScalarCopies,
          "Number of 8-byte scalar copies broken into smaller copies");
STATISTIC(NumLoopCarriedBlocks,
          "Number of copies broken because of loop-carried blocking stores");

namespace {

using DisplacementSizeMap = std::map<int64_t, unsigned>;

class LoongArchAvoidSFBImpl {
public:
  LoongArchAvoidSFBImpl(AliasAnalysis *AA, MachineLoopInfo *MLI)
      : AA(AA), MLI(MLI) {}

  bool run(MachineFunction &MF);

private:
  MachineRegisterInfo *MRI = nullptr;
  const LoongArchInstrInfo *TII = nullptr;
  const LoongArchOptions *CLOpts = nullptr;
  AliasAnalysis *AA = nullptr;
  MachineLoopInfo *MLI = nullptr;
  SmallVector<std::pair<MachineInstr *, MachineInstr *>, 2>
      BlockedLoadsStoresPairs;
  SmallVector<MachineInstr *, 2> ForRemoval;
  /// Pieces of broken copies. They are not counted when measuring distances,
  /// as the original copies are only removed at the end.
  SmallPtrSet<const MachineInstr *, 16> NewInsts;

  /// An instruction executed before a load, whether it was reached through a
  /// loop back edge (i.e. it belongs to a previous iteration), and the number
  /// of instructions between them.
  struct PotentialBlocker {
    MachineInstr *MI;
    bool ViaBackEdge;
    unsigned Distance;
  };

  /// An address as a root register or frame index plus a constant offset.
  struct DecomposedAddr {
    Register Reg;
    int FI = 0;
    int64_t Offset = 0;

    bool hasSameRoot(const DecomposedAddr &Other) const {
      return Reg == Other.Reg && FI == Other.FI;
    }
  };

  /// Returns couples of Load then Store to memory which look like a memcpy.
  void findPotentiallyBlockedCopies(MachineFunction &MF);
  SmallVector<PotentialBlocker, 4>
  findPotentialBlockers(MachineInstr *LoadInst);
  DecomposedAddr decomposeReg(Register Reg) const;
  DecomposedAddr decomposeAddr(MachineInstr *MI) const;
  std::optional<int64_t> getStepPerIteration(const DecomposedAddr &Addr,
                                             const MachineLoop *L) const;
  unsigned getSingleBlockLoopSize(const MachineLoop *L) const;
  /// Record the bytes of the load that the store writes in the same or in
  /// previous iterations, if they block the load. Return false if the distance
  /// between them is unknown.
  bool addKnownBlockingStore(DisplacementSizeMap &BlockingStoresDispSizeMap,
                             MachineInstr *LoadInst,
                             const PotentialBlocker &Blocker) const;
  bool mayAliasAcrossIterations(const MachineMemOperand &LdMMO,
                                const MachineMemOperand &StMMO) const;
  bool isReadBeforeWritten(const MachineInstr &StoreInst) const;
  /// Break the memcpy's load and store into smaller copies such that each
  /// memory load that was blocked by a smaller store would now be copied
  /// separately.
  void breakBlockedCopies(MachineInstr *LoadInst, MachineInstr *StoreInst,
                          const DisplacementSizeMap &BlockingStoresDispSizeMap);
  /// Break a copy of size Size to smaller copies.
  void buildCopies(int Size, MachineInstr *LoadInst, int64_t LdDispImm,
                   MachineInstr *StoreInst, int64_t StDispImm, int64_t Offset);
  void buildCopy(MachineInstr *LoadInst, unsigned NLoadOpcode, int64_t LoadDisp,
                 MachineInstr *StoreInst, unsigned NStoreOpcode,
                 int64_t StoreDisp, unsigned Size, int64_t Offset);
};

class LoongArchAvoidSFBLegacy : public MachineFunctionPass {
public:
  static char ID;
  LoongArchAvoidSFBLegacy() : MachineFunctionPass(ID) {}

  StringRef getPassName() const override { return LOONGARCH_AVOID_SFB_NAME; }

  bool runOnMachineFunction(MachineFunction &MF) override;

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setIsSSA();
  }

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesCFG();
    AU.addRequired<AAResultsWrapperPass>();
    AU.addRequired<MachineLoopInfoWrapperPass>();
    AU.addPreserved<MachineLoopInfoWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }
};

} // end anonymous namespace

char LoongArchAvoidSFBLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(LoongArchAvoidSFBLegacy, DEBUG_TYPE,
                      LOONGARCH_AVOID_SFB_NAME, false, false)
INITIALIZE_PASS_DEPENDENCY(AAResultsWrapperPass)
INITIALIZE_PASS_DEPENDENCY(MachineLoopInfoWrapperPass)
INITIALIZE_PASS_END(LoongArchAvoidSFBLegacy, DEBUG_TYPE,
                    LOONGARCH_AVOID_SFB_NAME, false, false)

FunctionPass *llvm::createLoongArchAvoidStoreForwardingBlocksLegacyPass() {
  return new LoongArchAvoidSFBLegacy();
}

static bool isPotentialBlockedMemCpyLd(unsigned Opcode) {
  return Opcode == LoongArch::VLD || Opcode == LoongArch::XVLD ||
         Opcode == LoongArch::LD_D || Opcode == LoongArch::FLD_D;
}

static bool isPotentialBlockedMemCpyPair(unsigned LdOpcode, unsigned StOpcode) {
  switch (LdOpcode) {
  case LoongArch::VLD:
    return StOpcode == LoongArch::VST;
  case LoongArch::XVLD:
    return StOpcode == LoongArch::XVST;
  case LoongArch::LD_D:
    return StOpcode == LoongArch::ST_D;
  case LoongArch::FLD_D:
    return StOpcode == LoongArch::FST_D;
  default:
    return false;
  }
}

// Stores using the (reg, base, imm) operand layout.
static bool isBaseDispStore(unsigned Opcode) {
  switch (Opcode) {
  case LoongArch::ST_B:
  case LoongArch::ST_H:
  case LoongArch::ST_W:
  case LoongArch::ST_D:
  case LoongArch::STPTR_W:
  case LoongArch::STPTR_D:
  case LoongArch::FST_S:
  case LoongArch::FST_D:
  case LoongArch::VST:
  case LoongArch::XVST:
    return true;
  default:
    return false;
  }
}

static const int MOV256SZ = 32;
static const int MOV128SZ = 16;
static const int MOV64SZ = 8;
static const int MOV32SZ = 4;
static const int MOV16SZ = 2;
static const int MOV8SZ = 1;

static unsigned getRegSizeInBytes(const MachineInstr *LoadInst) {
  switch (LoadInst->getOpcode()) {
  case LoongArch::XVLD:
    return MOV256SZ;
  case LoongArch::VLD:
    return MOV128SZ;
  default:
    return MOV64SZ;
  }
}

// All instructions handled here use the (reg, base, imm) operand layout.
static MachineOperand &getBaseOperand(MachineInstr *MI) {
  return MI->getOperand(1);
}

static MachineOperand &getDispOperand(MachineInstr *MI) {
  return MI->getOperand(2);
}

// Relevant addressing modes contain only base register and immediate
// displacement or frameindex and immediate displacement.
static bool isRelevantAddressingMode(MachineInstr *MI) {
  const MachineOperand &Base = getBaseOperand(MI);
  const MachineOperand &Disp = getDispOperand(MI);
  return (Base.isReg() || Base.isFI()) && Disp.isImm();
}

// Every piece of the broken copy must still be encodable as reg+simm12.
static bool hasEncodableDisps(MachineInstr *MI, unsigned Size) {
  int64_t Disp = getDispOperand(MI).getImm();
  return isInt<12>(Disp) && isInt<12>(Disp + Size - 1);
}

// Collect instructions executed shortly before LoadInst: those before it in
// its block and in its predecessors and, if it is in a loop, those after it in
// its block (previous iteration). Stop at calls and after
// -loongarch-sfb-inspection-limit instructions, beyond which a blocked store
// has likely completed.
SmallVector<LoongArchAvoidSFBImpl::PotentialBlocker, 4>
LoongArchAvoidSFBImpl::findPotentialBlockers(MachineInstr *LoadInst) {
  SmallVector<PotentialBlocker, 4> PotentialBlockers;
  MachineBasicBlock *MBB = LoadInst->getParent();
  MachineLoop *L = MLI->getLoopFor(MBB);
  unsigned InspectionLimit = CLOpts->sfb_inspection_limit;

  // Number of instructions between the scanned range and LoadInst.
  unsigned BaseDistance = 0;
  // Scan a range of instructions backwards; return false on a call.
  auto ScanBackwards = [&](auto Begin, auto End, unsigned Limit,
                           bool ViaBackEdge, unsigned &Count) {
    for (auto I = Begin; I != End; ++I) {
      if (I->isMetaInstruction())
        continue;
      if (!NewInsts.contains(&*I) && ++Count >= Limit)
        break;
      if (I->isCall())
        return false;
      PotentialBlockers.push_back({&*I, ViaBackEdge, BaseDistance + Count});
    }
    return true;
  };

  unsigned BlockCount = 0;
  if (!ScanBackwards(std::next(MachineBasicBlock::reverse_iterator(LoadInst)),
                     MBB->rend(), InspectionLimit, false, BlockCount))
    return PotentialBlockers;
  // If we didn't get to the instructions limit try predecessing blocks.
  if (BlockCount >= InspectionLimit)
    return PotentialBlockers;
  unsigned LimitLeft = InspectionLimit - BlockCount;
  BaseDistance = BlockCount;

  if (L) {
    unsigned Count = 0;
    ScanBackwards(MBB->rbegin(), MachineBasicBlock::reverse_iterator(LoadInst),
                  LimitLeft, true, Count);
  }
  for (MachineBasicBlock *PMBB : MBB->predecessors()) {
    // The tail of MBB itself was handled above.
    if (PMBB == MBB)
      continue;
    bool ViaBackEdge = L && L->getHeader() == MBB && L->contains(PMBB);
    unsigned Count = 0;
    ScanBackwards(PMBB->rbegin(), PMBB->rend(), LimitLeft, ViaBackEdge, Count);
  }
  return PotentialBlockers;
}

// Look through copies and additions of constants.
LoongArchAvoidSFBImpl::DecomposedAddr
LoongArchAvoidSFBImpl::decomposeReg(Register Reg) const {
  DecomposedAddr Addr;
  while (Reg.isVirtual()) {
    const MachineInstr *Def = MRI->getVRegDef(Reg);
    if (!Def)
      break;
    if (Def->getOpcode() == LoongArch::ADDI_D && Def->getOperand(1).isReg() &&
        Def->getOperand(2).isImm() && Def->getOperand(1).getReg().isVirtual()) {
      Addr.Offset += Def->getOperand(2).getImm();
      Reg = Def->getOperand(1).getReg();
      continue;
    }
    if (Def->isFullCopy() && Def->getOperand(1).getReg().isVirtual()) {
      Reg = Def->getOperand(1).getReg();
      continue;
    }
    break;
  }
  Addr.Reg = Reg;
  return Addr;
}

LoongArchAvoidSFBImpl::DecomposedAddr
LoongArchAvoidSFBImpl::decomposeAddr(MachineInstr *MI) const {
  const MachineOperand &Base = getBaseOperand(MI);
  DecomposedAddr Addr;
  if (Base.isReg())
    Addr = decomposeReg(Base.getReg());
  else
    Addr.FI = Base.getIndex();
  Addr.Offset += getDispOperand(MI).getImm();
  return Addr;
}

// Return how much the address advances in each iteration of L, if constant.
std::optional<int64_t>
LoongArchAvoidSFBImpl::getStepPerIteration(const DecomposedAddr &Addr,
                                           const MachineLoop *L) const {
  // Frame indices and registers defined outside the loop are invariant.
  if (!Addr.Reg)
    return 0;
  if (!Addr.Reg.isVirtual())
    return std::nullopt;
  const MachineInstr *Def = MRI->getVRegDef(Addr.Reg);
  if (!Def)
    return std::nullopt;
  if (!L->contains(Def->getParent()))
    return 0;
  if (!Def->isPHI() || Def->getParent() != L->getHeader())
    return std::nullopt;

  std::optional<int64_t> Step;
  for (unsigned I = 1, E = Def->getNumOperands(); I != E; I += 2) {
    if (!L->contains(Def->getOperand(I + 1).getMBB()))
      continue;
    DecomposedAddr Next = decomposeReg(Def->getOperand(I).getReg());
    if (Next.Reg != Addr.Reg || (Step && *Step != Next.Offset))
      return std::nullopt;
    Step = Next.Offset;
  }
  return Step;
}

// Return the number of instructions in an iteration of L if it is less than the
// inspection limit and L is a single block without calls, otherwise the limit.
unsigned
LoongArchAvoidSFBImpl::getSingleBlockLoopSize(const MachineLoop *L) const {
  unsigned Limit = CLOpts->sfb_inspection_limit;
  if (L->getNumBlocks() != 1)
    return Limit;
  unsigned Size = 0;
  for (const MachineInstr &MI : *L->getHeader()) {
    if (MI.isMetaInstruction())
      continue;
    if (NewInsts.contains(&MI))
      continue;
    if (MI.isCall() || ++Size >= Limit)
      return Limit;
  }
  return Size;
}

// Whether the bytes written by the store are read shortly before it in the same
// iteration, as in swaps and in-place updates.
bool LoongArchAvoidSFBImpl::isReadBeforeWritten(
    const MachineInstr &StoreInst) const {
  if (StoreInst.getNumExplicitOperands() != 3)
    return false;
  LocationSize StSize = (*StoreInst.memoperands_begin())->getSize();
  unsigned Count = 0;
  for (const MachineInstr &MI : make_range(
           std::next(MachineBasicBlock::const_reverse_iterator(StoreInst)),
           StoreInst.getParent()->rend())) {
    if (MI.isMetaInstruction())
      continue;
    if (!NewInsts.contains(&MI) && ++Count >= CLOpts->sfb_inspection_limit)
      break;
    if (MI.mayLoad() && !MI.mayStore() && MI.getNumExplicitOperands() == 3 &&
        MI.hasOneMemOperand() &&
        (*MI.memoperands_begin())->getSize() == StSize &&
        MI.getOperand(1).isIdenticalTo(StoreInst.getOperand(1)) &&
        MI.getOperand(2).isIdenticalTo(StoreInst.getOperand(2)))
      return true;
  }
  return false;
}

// Whether the store may write bytes that the load reads in a later iteration.
// Also require a common underlying object, so that copies between different
// buffers keep using vector accesses.
bool LoongArchAvoidSFBImpl::mayAliasAcrossIterations(
    const MachineMemOperand &LdMMO, const MachineMemOperand &StMMO) const {
  const Value *LdVal = LdMMO.getValue();
  const Value *StVal = StMMO.getValue();
  if (!LdVal || !StVal)
    return false;
  if (AA->isNoAlias(MemoryLocation::getBeforeOrAfter(LdVal, LdMMO.getAAInfo()),
                    MemoryLocation::getBeforeOrAfter(StVal, StMMO.getAAInfo())))
    return false;
  // Look through loop header phis.
  SmallVector<const Value *, 4> LdObjs, StObjs;
  getUnderlyingObjects(LdVal, LdObjs);
  getUnderlyingObjects(StVal, StObjs);
  SmallPtrSet<const Value *, 4> LdSet(llvm::from_range, LdObjs);
  return any_of(StObjs, [&](const Value *V) { return LdSet.contains(V); });
}

void LoongArchAvoidSFBImpl::buildCopy(MachineInstr *LoadInst,
                                      unsigned NLoadOpcode, int64_t LoadDisp,
                                      MachineInstr *StoreInst,
                                      unsigned NStoreOpcode, int64_t StoreDisp,
                                      unsigned Size, int64_t Offset) {
  MachineOperand &LoadBase = getBaseOperand(LoadInst);
  MachineOperand &StoreBase = getBaseOperand(StoreInst);
  MachineBasicBlock *MBB = LoadInst->getParent();
  MachineFunction *MF = MBB->getParent();
  MachineMemOperand *LMMO = *LoadInst->memoperands_begin();
  MachineMemOperand *SMMO = *StoreInst->memoperands_begin();

  const TargetRegisterClass *RC = NLoadOpcode == LoongArch::VLD
                                      ? &LoongArch::LSX128RegClass
                                      : &LoongArch::GPRRegClass;
  Register Reg = MRI->createVirtualRegister(RC);
  // Loads go to the original load and stores to the original store, which
  // keeps overlapping copies correct.
  MachineInstr *NewLoad =
      BuildMI(*MBB, LoadInst, LoadInst->getDebugLoc(), TII->get(NLoadOpcode),
              Reg)
          .add(LoadBase)
          .addImm(LoadDisp)
          .addMemOperand(MF->getMachineMemOperand(LMMO, Offset, Size));
  LLVM_DEBUG(NewLoad->dump());
  MachineInstr *NewStore =
      BuildMI(*MBB, StoreInst, StoreInst->getDebugLoc(), TII->get(NStoreOpcode))
          .addReg(Reg)
          .add(StoreBase)
          .addImm(StoreDisp)
          .addMemOperand(MF->getMachineMemOperand(SMMO, Offset, Size));
  LLVM_DEBUG(NewStore->dump());
  NewInsts.insert(NewLoad);
  NewInsts.insert(NewStore);
}

void LoongArchAvoidSFBImpl::buildCopies(int Size, MachineInstr *LoadInst,
                                        int64_t LdDispImm,
                                        MachineInstr *StoreInst,
                                        int64_t StDispImm, int64_t Offset) {
  static const struct {
    int Size;
    unsigned LoadOpc, StoreOpc;
  } Pieces[] = {{MOV128SZ, LoongArch::VLD, LoongArch::VST},
                {MOV64SZ, LoongArch::LD_D, LoongArch::ST_D},
                {MOV32SZ, LoongArch::LD_W, LoongArch::ST_W},
                {MOV16SZ, LoongArch::LD_H, LoongArch::ST_H},
                {MOV8SZ, LoongArch::LD_B, LoongArch::ST_B}};
  int64_t LdDisp = LdDispImm;
  int64_t StDisp = StDispImm;
  while (Size > 0) {
    for (const auto &P : Pieces) {
      // 128-bit pieces are only used to break 256-bit copies.
      if (P.Size == MOV128SZ && LoadInst->getOpcode() != LoongArch::XVLD)
        continue;
      if (Size < P.Size)
        continue;
      buildCopy(LoadInst, P.LoadOpc, LdDisp, StoreInst, P.StoreOpc, StDisp,
                P.Size, Offset);
      Size -= P.Size;
      LdDisp += P.Size;
      StDisp += P.Size;
      Offset += P.Size;
      break;
    }
  }
  assert(Size == 0 && "Wrong size division");
}

void LoongArchAvoidSFBImpl::findPotentiallyBlockedCopies(MachineFunction &MF) {
  for (auto &MBB : MF)
    for (auto &MI : MBB) {
      if (!isPotentialBlockedMemCpyLd(MI.getOpcode()))
        continue;
      Register DefVR = MI.getOperand(0).getReg();
      if (!MRI->hasOneNonDBGUse(DefVR))
        continue;
      MachineInstr &StoreMI = *MRI->use_instr_nodbg_begin(DefVR);
      if (StoreMI.getParent() != MI.getParent() ||
          !isPotentialBlockedMemCpyPair(MI.getOpcode(), StoreMI.getOpcode()) ||
          StoreMI.getOperand(0).getReg() != DefVR ||
          !isRelevantAddressingMode(&MI) ||
          !isRelevantAddressingMode(&StoreMI) ||
          !hasEncodableDisps(&MI, getRegSizeInBytes(&MI)) ||
          !hasEncodableDisps(&StoreMI, getRegSizeInBytes(&MI)) ||
          !MI.hasOneMemOperand() || !StoreMI.hasOneMemOperand())
        continue;
      // Don't split volatile or atomic accesses.
      const MachineMemOperand *LMMO = *MI.memoperands_begin();
      const MachineMemOperand *SMMO = *StoreMI.memoperands_begin();
      if (LMMO->isVolatile() || LMMO->isAtomic() || SMMO->isVolatile() ||
          SMMO->isAtomic())
        continue;
      BlockedLoadsStoresPairs.push_back(std::make_pair(&MI, &StoreMI));
    }
}

void LoongArchAvoidSFBImpl::breakBlockedCopies(
    MachineInstr *LoadInst, MachineInstr *StoreInst,
    const DisplacementSizeMap &BlockingStoresDispSizeMap) {
  int64_t LdDispImm = getDispOperand(LoadInst).getImm();
  int64_t StDispImm = getDispOperand(StoreInst).getImm();
  int64_t Offset = 0;

  int64_t LdDisp1 = LdDispImm;
  int64_t LdDisp2 = 0;
  int64_t StDisp1 = StDispImm;
  int64_t StDisp2 = 0;
  unsigned Size1 = 0;
  unsigned Size2 = 0;
  int64_t LdStDelta = StDispImm - LdDispImm;

  for (const auto &[Disp, Size] : BlockingStoresDispSizeMap) {
    LdDisp2 = Disp;
    StDisp2 = Disp + LdStDelta;
    Size2 = Size;
    // Avoid copying overlapping areas.
    if (LdDisp2 < LdDisp1) {
      int OverlapDelta = LdDisp1 - LdDisp2;
      LdDisp2 += OverlapDelta;
      StDisp2 += OverlapDelta;
      Size2 -= OverlapDelta;
    }
    Size1 = LdDisp2 - LdDisp1;

    // Build a copy for the point until the current blocking store's
    // displacement.
    buildCopies(Size1, LoadInst, LdDisp1, StoreInst, StDisp1, Offset);
    // Build a copy for the current blocking store.
    buildCopies(Size2, LoadInst, LdDisp2, StoreInst, StDisp2, Offset + Size1);
    LdDisp1 = LdDisp2 + Size2;
    StDisp1 = StDisp2 + Size2;
    Offset += Size1 + Size2;
  }
  unsigned Size3 = (LdDispImm + getRegSizeInBytes(LoadInst)) - LdDisp1;
  buildCopies(Size3, LoadInst, LdDisp1, StoreInst, StDisp1, Offset);
}

// Keep track of all stores blocking a load
static void
updateBlockingStoresDispSizeMap(DisplacementSizeMap &BlockingStoresDispSizeMap,
                                int64_t DispImm, unsigned Size) {
  auto [It, Inserted] = BlockingStoresDispSizeMap.try_emplace(DispImm, Size);
  // Choose the smallest blocking store starting at this displacement.
  if (!Inserted && It->second > Size)
    It->second = Size;
}

// Remove blocking stores contained in each other.
static void
removeRedundantBlockingStores(DisplacementSizeMap &BlockingStoresDispSizeMap) {
  if (BlockingStoresDispSizeMap.size() <= 1)
    return;

  SmallVector<std::pair<int64_t, unsigned>, 0> DispSizeStack;
  for (auto DispSizePair : BlockingStoresDispSizeMap) {
    int64_t CurrDisp = DispSizePair.first;
    unsigned CurrSize = DispSizePair.second;
    while (DispSizeStack.size()) {
      int64_t PrevDisp = DispSizeStack.back().first;
      unsigned PrevSize = DispSizeStack.back().second;
      if (CurrDisp + CurrSize > PrevDisp + PrevSize)
        break;
      DispSizeStack.pop_back();
    }
    DispSizeStack.push_back(DispSizePair);
  }
  BlockingStoresDispSizeMap.clear();
  for (auto Disp : DispSizeStack)
    BlockingStoresDispSizeMap.insert(Disp);
}

bool LoongArchAvoidSFBImpl::addKnownBlockingStore(
    DisplacementSizeMap &BlockingStoresDispSizeMap, MachineInstr *LoadInst,
    const PotentialBlocker &Blocker) const {
  MachineInstr *StoreInst = Blocker.MI;
  if (!isBaseDispStore(StoreInst->getOpcode()) ||
      !isRelevantAddressingMode(StoreInst))
    return false;
  DecomposedAddr LdAddr = decomposeAddr(LoadInst);
  DecomposedAddr StAddr = decomposeAddr(StoreInst);
  if (!LdAddr.hasSameRoot(StAddr))
    return false;

  const MachineLoop *L = MLI->getLoopFor(LoadInst->getParent());
  std::optional<int64_t> Step;
  if (L)
    Step = getStepPerIteration(StAddr, L);
  if (Blocker.ViaBackEdge && !Step)
    return false;

  int64_t LdDispImm = getDispOperand(LoadInst).getImm();
  int64_t LdSize = getRegSizeInBytes(LoadInst);
  int64_t StSize = (*StoreInst->memoperands_begin())->getSize().getValue();
  // Displacement of the store relative to the base of the load.
  int64_t StDisp = LdDispImm + StAddr.Offset - LdAddr.Offset;
  if (Blocker.ViaBackEdge)
    StDisp -= *Step;

  // The store of a vector copy may be broken too, usually into 8-byte pieces,
  // in particular when a copy reads its own output. Use the same pieces for the
  // load. This also pays off if the store would be forwarded, as forwarding
  // takes 7 cycles between GPR accesses and 10 cycles between vector ones.
  Register StoredReg = StoreInst->getOperand(0).getReg();
  const MachineInstr *StoredDef =
      StoredReg.isVirtual() ? MRI->getVRegDef(StoredReg) : nullptr;
  bool IsVectorCopy = LdSize > MOV64SZ && StSize > MOV64SZ && StoredDef &&
                      isPotentialBlockedMemCpyPair(StoredDef->getOpcode(),
                                                   StoreInst->getOpcode());
  bool IsCarried = Blocker.ViaBackEdge;

  // In a small loop, also look at the stores of earlier iterations.
  unsigned Limit = CLOpts->sfb_inspection_limit;
  bool VisitEarlierIterations =
      Step && *Step != 0 &&
      (Blocker.ViaBackEdge || StoreInst->getParent() == LoadInst->getParent());
  unsigned LoopSize =
      VisitEarlierIterations ? getSingleBlockLoopSize(L) : Limit;
  for (unsigned Distance = Blocker.Distance; Distance < Limit;
       Distance += LoopSize) {
    int64_t Begin = std::max(LdDispImm, StDisp);
    int64_t End = std::min(LdDispImm + LdSize, StDisp + StSize);
    if (Begin < End) {
      if (IsCarried && IsVectorCopy) {
        for (; Begin < End; Begin += MOV64SZ)
          updateBlockingStoresDispSizeMap(
              BlockingStoresDispSizeMap, Begin,
              std::min<int64_t>(End - Begin, MOV64SZ));
      } else if (End - Begin < LdSize) {
        // A store that writes all the loaded bytes is forwarded.
        updateBlockingStoresDispSizeMap(BlockingStoresDispSizeMap, Begin,
                                        End - Begin);
      }
    }
    IsCarried = true;
    if (VisitEarlierIterations)
      StDisp -= *Step;
  }
  return true;
}

// Break the parts of the load without a known blocking store into 8-byte
// pieces.
static void
addUnknownBlockingStore(DisplacementSizeMap &BlockingStoresDispSizeMap,
                        int64_t LdDispImm, unsigned LdSize) {
  DisplacementSizeMap Pieces;
  for (int64_t Disp = LdDispImm, E = LdDispImm + LdSize; Disp < E;
       Disp += MOV64SZ)
    if (none_of(BlockingStoresDispSizeMap, [Disp](const auto &Known) {
          return Disp < Known.first + Known.second &&
                 Known.first < Disp + MOV64SZ;
        }))
      Pieces[Disp] = MOV64SZ;
  for (const auto &[Disp, Size] : Pieces)
    updateBlockingStoresDispSizeMap(BlockingStoresDispSizeMap, Disp, Size);
}

bool LoongArchAvoidSFBImpl::run(MachineFunction &MF) {
  if (MF.getFunction().hasOptSize())
    return false;

  const auto &ST = MF.getSubtarget<LoongArchSubtarget>();
  CLOpts = &ST.getCLOpts();
  // The smaller copies may be less aligned than the original one.
  if (!CLOpts->avoid_sfb || !ST.is64Bit() || !ST.hasUAL())
    return false;

  MRI = &MF.getRegInfo();
  assert(MRI->isSSA() && "Expected MIR to be in SSA form");
  TII = ST.getInstrInfo();
  LLVM_DEBUG(dbgs() << "Start LoongArchAvoidStoreForwardBlocks\n";);
  // Look for a load then a store which look like a memcpy.
  findPotentiallyBlockedCopies(MF);

  bool Changed = false;
  for (auto [LoadInst, StoreInst] : BlockedLoadsStoresPairs) {
    unsigned LdSize = getRegSizeInBytes(LoadInst);
    const MachineMemOperand &LMMO = **LoadInst->memoperands_begin();
    DisplacementSizeMap BlockingStoresDispSizeMap;
    bool LoopCarriedBlock = false;

    for (const PotentialBlocker &Blocker : findPotentialBlockers(LoadInst)) {
      const MachineInstr *PBInst = Blocker.MI;
      if (!PBInst->mayStore() || !PBInst->hasOneMemOperand())
        continue;
      const MachineMemOperand &PBMMO = **PBInst->memoperands_begin();
      if (!PBMMO.getSize().hasValue() ||
          addKnownBlockingStore(BlockingStoresDispSizeMap, LoadInst, Blocker))
        continue;
      // Unknown distance: a store of the previous iteration to the same object,
      // wide enough to forward to 8-byte pieces. If the loop also reads the
      // bytes it overwrites (e.g. it swaps two ranges of an array), the ranges
      // are unlikely to overlap.
      if (Blocker.ViaBackEdge && LdSize > MOV64SZ &&
          PBMMO.getSize().getValue() >= MOV64SZ &&
          mayAliasAcrossIterations(LMMO, PBMMO) &&
          !isReadBeforeWritten(*PBInst))
        LoopCarriedBlock = true;
    }

    // The store may hit any part of the load: copy at most 8 bytes at a time.
    if (LoopCarriedBlock)
      addUnknownBlockingStore(BlockingStoresDispSizeMap,
                              getDispOperand(LoadInst).getImm(), LdSize);

    if (BlockingStoresDispSizeMap.empty())
      continue;

    // Break the copy around the blocking stores.
    LLVM_DEBUG(dbgs() << "Blocked load and store instructions: \n");
    LLVM_DEBUG(LoadInst->dump());
    LLVM_DEBUG(StoreInst->dump());
    LLVM_DEBUG(dbgs() << "Replaced with:\n");
    removeRedundantBlockingStores(BlockingStoresDispSizeMap);
    breakBlockedCopies(LoadInst, StoreInst, BlockingStoresDispSizeMap);
    ForRemoval.push_back(LoadInst);
    ForRemoval.push_back(StoreInst);
    ++NumBrokenCopies;
    if (LdSize == MOV64SZ)
      ++NumBrokenScalarCopies;
    if (LoopCarriedBlock)
      ++NumLoopCarriedBlocks;
    Changed = true;
  }
  for (auto *RemovedInst : ForRemoval)
    RemovedInst->eraseFromParent();
  ForRemoval.clear();
  NewInsts.clear();
  BlockedLoadsStoresPairs.clear();
  LLVM_DEBUG(dbgs() << "End LoongArchAvoidStoreForwardBlocks\n";);

  return Changed;
}

bool LoongArchAvoidSFBLegacy::runOnMachineFunction(MachineFunction &MF) {
  if (skipFunction(MF.getFunction()))
    return false;

  AliasAnalysis *AA = &getAnalysis<AAResultsWrapperPass>().getAAResults();
  MachineLoopInfo *MLI = &getAnalysis<MachineLoopInfoWrapperPass>().getLI();
  return LoongArchAvoidSFBImpl(AA, MLI).run(MF);
}

PreservedAnalyses LoongArchAvoidStoreForwardingBlocksPass::run(
    MachineFunction &MF, MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  AliasAnalysis *AA =
      &MFAM.getResult<FunctionAnalysisManagerMachineFunctionProxy>(MF)
           .getManager()
           .getResult<AAManager>(MF.getFunction());
  MachineLoopInfo *MLI = &MFAM.getResult<MachineLoopAnalysis>(MF);
  if (!LoongArchAvoidSFBImpl(AA, MLI).run(MF))
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<MachineLoopAnalysis>();
  return PA;
}
