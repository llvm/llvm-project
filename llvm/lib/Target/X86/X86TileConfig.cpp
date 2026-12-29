//===-- X86TileConfig.cpp - Tile Register Configure----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file Pass to config the shape of AMX physical registers
/// AMX register need to be configured before use. In X86PreTileConfig pass
/// the pldtilecfg instruction is inserted, however at that time we don't
/// know the shape of each physical tile registers, because the register
/// allocation is not done yet. This pass runs after egister allocation
/// pass. It collects the shape information of each physical tile register
/// and store the shape in the stack slot that is allocated for load config
/// to tile config register.
//
//===----------------------------------------------------------------------===//

#include "X86.h"
#include "X86InstrBuilder.h"
#include "X86MachineFunctionInfo.h"
#include "X86Subtarget.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/CodeGen/LiveIntervals.h"
#include "llvm/CodeGen/LiveRangeEdit.h"
#include "llvm/CodeGen/LiveRegMatrix.h"
#include "llvm/CodeGen/MFPropsModifier.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstr.h"
#include "llvm/CodeGen/MachinePassManager.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/Passes.h"
#include "llvm/CodeGen/SlotIndexes.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/CodeGen/TileShapeInfo.h"
#include "llvm/CodeGen/VirtRegMap.h"
#include "llvm/InitializePasses.h"

using namespace llvm;

#define DEBUG_TYPE "x86-tile-config"

namespace {

struct X86TileConfigLegacy : public MachineFunctionPass {

  X86TileConfigLegacy() : MachineFunctionPass(ID) {}

  /// Return the pass name.
  StringRef getPassName() const override { return "Tile Register Configure"; }

  /// X86TileConfig analysis usage.
  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    AU.addRequired<VirtRegMapWrapperLegacy>();
    AU.addRequired<LiveIntervalsWrapperPass>();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  /// Perform register allocation.
  bool runOnMachineFunction(MachineFunction &MF) override;

  MachineFunctionProperties getRequiredProperties() const override {
    return MachineFunctionProperties().setNoPHIs();
  }

  static char ID;
};

} // end anonymous namespace

char X86TileConfigLegacy::ID = 0;

INITIALIZE_PASS_BEGIN(X86TileConfigLegacy, DEBUG_TYPE,
                      "Tile Register Configure", false, false)
INITIALIZE_PASS_DEPENDENCY(VirtRegMapWrapperLegacy)
INITIALIZE_PASS_END(X86TileConfigLegacy, DEBUG_TYPE, "Tile Register Configure",
                    false, false)

/// Return true if operand \p OpIdx of \p MI is the shape (row, column or K)
/// operand of an AMX pseudo. Shape operands are the only GR16 operands of the
/// tile pseudos; X86ExpandPseudo drops them because the real instructions read
/// the shape from the tile configuration.
static bool isShapeOperand(const MachineInstr &MI, unsigned OpIdx) {
  // Not all AMX pseudos set isPseudo, but they all use the Pseudo form.
  const MCInstrDesc &Desc = MI.getDesc();
  if ((Desc.TSFlags & X86II::FormMask) != X86II::Pseudo ||
      OpIdx >= Desc.getNumOperands() ||
      Desc.operands()[OpIdx].RegClass != X86::GR16RegClassID)
    return false;
  const MachineRegisterInfo &MRI = MI.getMF()->getRegInfo();
  return any_of(MI.explicit_operands(), [&](const MachineOperand &MO) {
    return MO.isReg() && MO.getReg().isVirtual() &&
           MRI.getRegClass(MO.getReg())->getID() == X86::TILERegClassID;
  });
}

/// Once the tile configuration has been written, nothing reads the shape
/// operands of the tile pseudos any more: constant shapes were stored as
/// immediates and the others are stored from their register by a separate
/// instruction. Mark them undef so GPR allocation does not keep the shape
/// registers live for them, and erase the defs that become dead.
static void dropShapeOperands(MachineFunction &MF, LiveIntervals &LIS,
                              VirtRegMap &VRM) {
  // Keep the uses of a shape register with PHI values: dropping them could
  // leave its live interval as disconnected components.
  auto HasPHIValue = [&](Register Reg) {
    return any_of(LIS.getInterval(Reg).valnos,
                  [](const VNInfo *VNI) { return VNI->isPHIDef(); });
  };
  SetVector<Register> ShapeRegs;
  for (MachineBasicBlock &MBB : MF)
    for (MachineInstr &MI : MBB)
      for (MachineOperand &MO : MI.explicit_uses()) {
        if (!MO.isReg() || !MO.getReg().isVirtual() || MO.isUndef() ||
            !isShapeOperand(MI, MO.getOperandNo()) || HasPHIValue(MO.getReg()))
          continue;
        MO.setIsUndef();
        MO.setIsKill(false);
        ShapeRegs.insert(MO.getReg());
      }

  SmallVector<MachineInstr *, 4> Dead;
  for (Register Reg : ShapeRegs)
    LIS.shrinkToUses(&LIS.getInterval(Reg), &Dead);
  SmallVector<Register, 4> NewRegs;
  LiveRangeEdit(nullptr, NewRegs, MF, LIS, &VRM).eliminateDeadDefs(Dead);
}

static bool tileConfig(MachineFunction &MF,
                       llvm::function_ref<LiveIntervals *()> GetLIs,
                       llvm::function_ref<VirtRegMap *()> GetVRM) {
  X86MachineFunctionInfo *X86FI = MF.getInfo<X86MachineFunctionInfo>();
  // Early exit in the common case of non-AMX/ACE code.
  if (X86FI->getAMXProgModel() != AMXProgModelEnum::ManagedRA &&
      X86FI->getACEProgModel() != ACEProgModelEnum::ACE_ManagedRA)
    return false;

  const X86Subtarget &ST = MF.getSubtarget<X86Subtarget>();
  const X86RegisterInfo *TRI = ST.getRegisterInfo();
  const TargetInstrInfo *TII = ST.getInstrInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  LiveIntervals &LIS = *GetLIs();
  VirtRegMap &VRM = *GetVRM();

  if (VRM.isShapeMapEmpty())
    return false;

  int SS = INT_MAX;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (MI.getOpcode() == X86::PLDTILECFGV) {
        SS = MI.getOperand(0).getIndex();
        break;
      }
    }
    if (SS != INT_MAX)
      break;
  }
  // Didn't find PLDTILECFGV, just return false;
  if (SS == INT_MAX)
    return false;

  // Try to find a point to insert MIs for constant shapes.
  // Here we are leveraging the palette id inserted in PreRA pass.
  unsigned ConstPos = 0;
  MachineInstr *ConstMI = nullptr;
  for (MachineInstr &MI : MF.front()) {
    if (MI.getOpcode() == X86::MOV8mi && SS == MI.getOperand(0).getIndex()) {
      ConstMI = &MI;
      break;
    }
    ++ConstPos;
  }
  assert(ConstMI && "Cannot find an insertion point");

  unsigned AMXRegNum = TRI->getRegClass(X86::TILERegClassID)->getNumRegs();
  SmallVector<Register, 8> Phys2Virt(AMXRegNum, 0);
  for (unsigned I = 0, E = MRI.getNumVirtRegs(); I != E; ++I) {
    Register VirtReg = Register::index2VirtReg(I);
    if (MRI.reg_nodbg_empty(VirtReg))
      continue;
    if (!TRI->isTileRegisterClass(MRI.getRegClass(VirtReg)))
      continue;
    MCRegister PhysReg = VRM.getPhys(VirtReg);
    if (!PhysReg)
      continue;
    unsigned Index = PhysReg - X86::TMM0;
    if (!Phys2Virt[Index])
      Phys2Virt[Index] = VirtReg;
  }

  // Fill in the shape of each tile physical register.
  // ACE Palette 2 uses fixed tile dimensions (16x64), so skip writing
  // shapes - bytes 1-63 must remain zero for ACE.
  if (X86FI->getACEProgModel() == ACEProgModelEnum::ACE_ManagedRA) {
    dropShapeOperands(MF, LIS, VRM);
    return true;
  }

  for (unsigned I = 0; I < AMXRegNum; ++I) {
    if (!Phys2Virt[I])
      continue;
    DebugLoc DL;
    bool IsRow = true;
    MachineInstr *NewMI = nullptr;
    ShapeT Shape = VRM.getShape(Phys2Virt[I]);
    for (auto &R : {Shape.getRow()->getReg(), Shape.getCol()->getReg()}) {
      // Here is the data format for the tile config.
      // 0      palette
      // 1      start_row
      // 2-15   reserved, must be zero
      // 16-17  tile0.colsb Tile 0 bytes per row.
      // 18-19  tile1.colsb Tile 1 bytes per row.
      // 20-21  tile2.colsb Tile 2 bytes per row.
      // ... (sequence continues)
      // 30-31  tile7.colsb Tile 7 bytes per row.
      // 32-47  reserved, must be zero
      // 48     tile0.rows Tile 0 rows.
      // 49     tile1.rows Tile 1 rows.
      // 50     tile2.rows Tile 2 rows.
      // ... (sequence continues)
      // 55     tile7.rows Tile 7 rows.
      // 56-63  reserved, must be zero
      int64_t Imm = INT64_MAX;
      int Offset = IsRow ? 48 + I : 16 + I * 2;
      for (auto &DefMI : MRI.def_instructions(R)) {
        MachineBasicBlock &MBB = *DefMI.getParent();
        if (DefMI.isMoveImmediate()) {
          if (Imm != INT64_MAX) {
            // FIXME: We should handle this case in future.
            assert(Imm == DefMI.getOperand(1).getImm() &&
                   "Cannot initialize with different shapes");
            continue;
          }
          if (DefMI.getOperand(1).isImm()) {
            Imm = DefMI.getOperand(1).getImm();
          } else {
            assert(DefMI.getOpcode() == X86::MOV32r0 &&
                   "The opcode is assumed to be MOV32r0 if the operand is not "
                   "immediate.");
            Imm = 0;
          }

          NewMI = addFrameReference(
                      BuildMI(MF.front(), ++ConstMI->getIterator(), DL,
                              TII->get(IsRow ? X86::MOV8mi : X86::MOV16mi)),
                      SS, Offset)
                      .addImm(Imm);
          ConstMI = NewMI;
          LIS.InsertMachineInstrInMaps(*NewMI);
        } else {
          unsigned SubIdx = IsRow ? X86::sub_8bit : X86::sub_16bit;
          unsigned RegSize = TRI->getRegSizeInBits(*MRI.getRegClass(R));
          if ((IsRow && RegSize == 8) || (!IsRow && RegSize == 16))
            SubIdx = 0;
          auto Iter = DefMI.getIterator();
          if (&MBB == &MF.front() &&
              (unsigned)std::distance(MBB.instr_begin(), Iter) < ConstPos)
            Iter = ConstMI->getIterator();
          NewMI = addFrameReference(
                      BuildMI(MBB, ++Iter, DL,
                              TII->get(IsRow ? X86::MOV8mr : X86::MOV16mr)),
                      SS, Offset)
                      .addReg(R, {}, SubIdx);
          SlotIndex SIdx = LIS.InsertMachineInstrInMaps(*NewMI);
          LIS.extendToIndices(LIS.getInterval(R), {SIdx.getRegSlot()});
        }
      }
      IsRow = false;
    }
  }

  // Do this after all tiles are configured: the loop above reads the defs of
  // the shape registers, which tiles commonly share.
  dropShapeOperands(MF, LIS, VRM);
  return true;
}

FunctionPass *llvm::createX86TileConfigLegacyPass() {
  return new X86TileConfigLegacy();
}

bool X86TileConfigLegacy::runOnMachineFunction(MachineFunction &MF) {
  return tileConfig(
      MF,
      [this]() { return &getAnalysis<LiveIntervalsWrapperPass>().getLIS(); },
      [this]() { return &getAnalysis<VirtRegMapWrapperLegacy>().getVRM(); });
}

PreservedAnalyses X86TileConfigPass::run(MachineFunction &MF,
                                         MachineFunctionAnalysisManager &MFAM) {
  MFPropsModifier _(*this, MF);
  bool Changed = tileConfig(
      MF, [&MFAM, &MF]() { return &MFAM.getResult<LiveIntervalsAnalysis>(MF); },
      [&MFAM, &MF]() { return &MFAM.getResult<VirtRegMapAnalysis>(MF); });
  if (!Changed)
    return PreservedAnalyses::all();
  auto PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  PA.preserve<LiveIntervalsAnalysis>();
  PA.preserve<LiveRegMatrixAnalysis>();
  PA.preserve<SlotIndexesAnalysis>();
  PA.preserve<VirtRegMapAnalysis>();
  return PA;
}
