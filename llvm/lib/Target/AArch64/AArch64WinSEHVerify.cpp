//===- AArch64WinSEHVerify.cpp - Verify Windows unwind scopes -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass verifies Windows AArch64 unwind information in final machine code
// before assembly emission. It checks that SEH pseudos form well-formed
// prologue and epilogue scopes and that the unwind codes describe the same
// number of bytes as the machine instructions in each scope.
//
// This is a structural and size check: it does not verify that individual
// unwind codes describe the correct registers or stack adjustments.
//
//===----------------------------------------------------------------------===//

#include "AArch64.h"
#include "AArch64InstrInfo.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64Subtarget.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

#define DEBUG_TYPE "aarch64-win-seh-verify"

namespace {
class AArch64WinSEHVerify : public MachineFunctionPass {
public:
  static char ID;

  AArch64WinSEHVerify() : MachineFunctionPass(ID) {}

  void getAnalysisUsage(AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    MachineFunctionPass::getAnalysisUsage(AU);
  }

  bool runOnMachineFunction(MachineFunction &MF) override;
};

[[noreturn]] static void reportSEHError(const Twine &Message,
                                        const MachineInstr &MI) {
  std::string Buffer;
  raw_string_ostream OS(Buffer);
  const MachineBasicBlock &MBB = *MI.getParent();
  OS << Message << "\n- function: " << MBB.getParent()->getName()
     << "\n- basic block: %bb." << MBB.getNumber() << "\n- instruction: " << MI;
  reportFatalInternalError(StringRef(Buffer));
}

enum class Scope { Prologue, Body, Epilogue };

struct ScopeState {
  Scope Current = Scope::Prologue;
  const MachineInstr *ScopeStart = nullptr;
  uint64_t InstructionBytes = 0;
  uint64_t LocalSlots = 0;
  bool SawEndC = false;

  void startScope(Scope NewScope, const MachineInstr *Start = nullptr) {
    Current = NewScope;
    ScopeStart = Start;
    InstructionBytes = LocalSlots = 0;
    SawEndC = false;
  }

  void checkScopeSize(const MachineInstr &End) const {
    // Compare lengths rather than pairing pseudos with instructions: several
    // slots may describe a single expanded pseudo.
    if (InstructionBytes != 4 * LocalSlots)
      reportSEHError(
          Twine("Windows ARM64 SEH ") +
              (Current == Scope::Prologue ? "prologue" : "epilogue") +
              " size mismatch: " + Twine(InstructionBytes) +
              " instruction bytes, but unwind codes describe " +
              Twine(4 * LocalSlots) + " bytes",
          End);
  }

  void checkScopeClosed() const {
    if (ScopeStart)
      reportSEHError(Current == Scope::Epilogue
                         ? "Missing SEH_EpilogEnd before end of unwind record"
                         : "Missing SEH_PrologEnd before end of unwind record",
                     *ScopeStart);
  }

  void noteUnwindInstruction(const MachineInstr &MI) {
    if (Current == Scope::Body)
      reportSEHError("SEH unwind instruction outside a prologue or epilogue",
                     MI);
    if (!ScopeStart)
      ScopeStart = &MI;
  }
};
} // namespace

char AArch64WinSEHVerify::ID = 0;
INITIALIZE_PASS(AArch64WinSEHVerify, DEBUG_TYPE,
                "AArch64 Windows SEH verification", false, false)

FunctionPass *llvm::createAArch64WinSEHVerifyPass() {
  return new AArch64WinSEHVerify();
}

bool AArch64WinSEHVerify::runOnMachineFunction(MachineFunction &MF) {
  // Match the assembly printer: verify only unwind directives it will emit.
  if (!MF.hasWinCFI() || !MF.needsWinCFI())
    return false;

  // Skip known verification failures and failed ISel.
  if (MF.getProperties().hasFailsVerification() ||
      MF.getProperties().hasFailedISel())
    return false;

  const auto &TII = *MF.getSubtarget<AArch64Subtarget>().getInstrInfo();
  const bool HasExplicitRanges =
      MF.getInfo<AArch64FunctionInfo>()->hasExplicitWinCFIRanges();
  const MachineInstr *RangeStart = nullptr;
  ScopeState State;
  // Explicit ranges may leave a frameless prefix before the first prologue.
  if (HasExplicitRanges)
    State.startScope(Scope::Body);

  for (const MachineBasicBlock &MBB : MF) {
    // The function entry and each funclet start separate implicit records.
    if (!HasExplicitRanges && MBB.isEHFuncletEntry()) {
      State.checkScopeClosed();
      State.startScope(Scope::Prologue);
    }

    for (const MachineInstr &MI : MBB.instrs()) {
      // Skip bundle headers: instrs() visits the members individually.
      if (MI.isBundle())
        continue;

      switch (MI.getOpcode()) {
      case AArch64::SEH_StartProc:
        if (!HasExplicitRanges || RangeStart)
          reportSEHError("Unexpected SEH_StartProc", MI);
        RangeStart = &MI;
        State.startScope(Scope::Prologue);
        break;

      case AArch64::SEH_EndProc:
        if (!RangeStart)
          reportSEHError("SEH_EndProc without SEH_StartProc", MI);
        State.checkScopeClosed();
        State.startScope(Scope::Body);
        RangeStart = nullptr;
        break;

      case AArch64::SEH_PrologEnd:
        if (State.Current != Scope::Prologue)
          reportSEHError("Unexpected SEH_PrologEnd", MI);
        State.checkScopeSize(MI);
        State.startScope(Scope::Body);
        break;

      case AArch64::SEH_EpilogStart:
        if (HasExplicitRanges && !RangeStart)
          reportSEHError("SEH_EpilogStart outside an unwind record", MI);
        if (State.ScopeStart)
          reportSEHError("SEH_EpilogStart inside another SEH scope", MI);
        State.startScope(Scope::Epilogue, &MI);
        break;

      case AArch64::SEH_EpilogEnd:
        if (State.Current != Scope::Epilogue)
          reportSEHError("SEH_EpilogEnd without SEH_EpilogStart", MI);
        // The unwinder expects one more instruction after SEH_EpilogEnd,
        // usually the terminator. Do not count it toward the epilogue size.
        State.checkScopeSize(MI);
        State.startScope(Scope::Body);
        break;

      case AArch64::SEH_EndC:
        State.noteUnwindInstruction(MI);
        if (State.SawEndC)
          reportSEHError("Duplicate SEH_EndC in an SEH scope", MI);
        State.SawEndC = true;
        // Like MC, count only the local recipe: after end_c in a prologue
        // (before reversal), or before end_c in an epilogue.
        if (State.Current == Scope::Prologue)
          State.LocalSlots = 0;
        break;

      default:
        if (AArch64InstrInfo::isSEHInstruction(MI)) {
          State.noteUnwindInstruction(MI);
          if (State.Current == Scope::Prologue || !State.SawEndC)
            ++State.LocalSlots;
        } else if (State.Current != Scope::Body) {
          State.InstructionBytes += TII.getInstSizeInBytes(MI);
        }
        break;
      }
    }
  }
  State.checkScopeClosed();
  if (RangeStart)
    reportSEHError("Missing SEH_EndProc before end of function", *RangeStart);
  return false;
}
