//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements selection of PISA atomic scope operands.
///
//===----------------------------------------------------------------------===//

// syncscope("<target-scope>") support for atomics
// - atomic operations take a 'scope' argument (part of MachineMemOperand)
// - PISA instructions define $scope input used in instruction printing
// - this pass extract 'scope' from MI and encodes associated value into $scope
#include "MCTargetDesc/PISAInstPrinter.h"
#include "PISA.h"

#define GET_INSTRINFO_OPERAND_ENUM
#include "PISAGenInstrInfo.inc"
#define GET_AtomicScopeControl_DECL
#include "PISAGenSearchableTables.inc"

#include "llvm/CodeGen/MachineMemOperand.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"

#define DEBUG_TYPE "pisa-scope-selector"
#define DEBUG_NAME "PISA Scope Selector"

using namespace llvm;
using namespace llvm::PISA;

namespace {
class PISAScopeSelectorLegacy : public llvm::MachineFunctionPass {
public:
  static char ID;

  PISAScopeSelectorLegacy() : MachineFunctionPass(ID) {}
  StringRef getPassName() const override { return DEBUG_NAME; }
  void getAnalysisUsage(AnalysisUsage &AU) const override;
  bool runOnMachineFunction(MachineFunction &MF) override;
};
} // namespace

char PISAScopeSelectorLegacy::ID = 0;
INITIALIZE_PASS(PISAScopeSelectorLegacy, DEBUG_TYPE, DEBUG_NAME, false, false)

MachineFunctionPass *llvm::createPISAScopeSelectorLegacyPass() {
  return new PISAScopeSelectorLegacy();
}

void PISAScopeSelectorLegacy::getAnalysisUsage(AnalysisUsage &AU) const {
  AU.setPreservesCFG();
  MachineFunctionPass::getAnalysisUsage(AU);
}

namespace {
constexpr std::pair<StringLiteral, unsigned> ScopeName2Encoding[] = {
    {"workgroup", AtomicScopeControl_WORKGROUP},
    {"gpu", AtomicScopeControl_GPU},
    {"system", AtomicScopeControl_SYSTEM},
    // using workgroup scope
    {"subgroup", AtomicScopeControl_WORKGROUP},
    {"workitem", AtomicScopeControl_WORKGROUP},
};
} // namespace

static bool selectScopes(MachineFunction &MF) {
  // SyncScopeID are dynamically assigned during parsing, so
  // we need to map them back to AtomicScopeControl definitions
  LLVMContext &Ctx = MF.getFunction().getContext();
  DenseMap<SyncScope::ID, unsigned> ScopeID2Encoding;
  for (const auto &[Name, Encoding] : ScopeName2Encoding) {
    SyncScope::ID ID = Ctx.getOrInsertSyncScopeID(Name);
    ScopeID2Encoding.emplace_or_assign(ID, Encoding);
  }
  ScopeID2Encoding.emplace_or_assign(SyncScope::System,
                                     AtomicScopeControl_SYSTEM);

  bool Changed = false;
  for (MachineBasicBlock &MBB : MF) {
    for (MachineInstr &MI : MBB) {
      if (MI.memoperands_empty())
        continue;

      MachineMemOperand *MMO = *MI.memoperands_begin();
      if (!(MMO->isLoad() || MMO->isStore()))
        continue;

      AtomicOrdering Ordering = MMO->getSuccessOrdering();
      // Catch inconsistent atomic ordering
      if (!isValidAtomicOrdering(static_cast<unsigned>(Ordering))) {
        MI.emitGenericError("invalid atomic ordering in MachineMemOperand");
        continue;
      }

      if (!isStrongerThanMonotonic(Ordering))
        continue;

      PISA::OpName OpName = PISA::OpName::scope;
      int OpIdx = PISA::getNamedOperandIdx(MI.getOpcode(), OpName);
      if (OpIdx == -1)
        continue;

      if (MI.getOperand(OpIdx).getImm() != AtomicScopeControl_NONE)
        continue; // skip if already set (pisa2pisa)

      SyncScope::ID ScopeID = MMO->getSyncScopeID();
      DenseMap<SyncScope::ID, unsigned>::iterator Entry =
          ScopeID2Encoding.find(ScopeID);
      if (Entry == ScopeID2Encoding.end()) {
        MI.emitGenericError("atomic syncscope is not supported on PISA");
        continue;
      }
      MI.getOperand(OpIdx).setImm(Entry->second);
      Changed = true;
    }
  }
  return Changed;
}

bool PISAScopeSelectorLegacy::runOnMachineFunction(MachineFunction &MF) {
  return selectScopes(MF);
}

PreservedAnalyses PISAScopeSelectorPass::run(MachineFunction &MF,
                                             MachineFunctionAnalysisManager &) {
  if (!selectScopes(MF))
    return PreservedAnalyses::all();

  PreservedAnalyses PA = getMachineFunctionPassPreservedAnalyses();
  PA.preserveSet<CFGAnalyses>();
  return PA;
}
