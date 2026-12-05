//===- AArch64WinSEHVerify.cpp - Verify Windows unwind scopes -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the AArch64 MachineVerifier hook for Windows unwind
// information. It checks that SEH pseudos form well-formed prologue and
// epilogue scopes and that local unwind codes account for their instructions.
//
// This is a structural and size check: it does not verify that individual
// unwind codes describe the correct registers or stack adjustments.
//
//===----------------------------------------------------------------------===//

#include "AArch64InstrInfo.h"
#include "AArch64MachineFunctionInfo.h"
#include "AArch64Subtarget.h"
#include "llvm/ADT/Twine.h"

using namespace llvm;

namespace {
using VerificationError = TargetInstrInfo::FunctionVerificationError;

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

  std::optional<VerificationError>
  checkScopeSize(const MachineInstr &End) const {
    // Compare lengths rather than pairing pseudos with instructions: several
    // slots may describe a single expanded pseudo.
    if (InstructionBytes == 4 * LocalSlots)
      return std::nullopt;
    return VerificationError{
        (Twine("Windows ARM64 SEH ") +
         (Current == Scope::Prologue ? "prologue" : "epilogue") +
         " size mismatch: " + Twine(InstructionBytes) +
         " instruction bytes, but unwind codes describe " +
         Twine(4 * LocalSlots) + " bytes")
            .str(),
        &End};
  }

  std::optional<VerificationError> checkScopeClosed() const {
    if (!ScopeStart)
      return std::nullopt;
    return VerificationError{
        Current == Scope::Epilogue
            ? "Missing SEH_EpilogEnd before end of unwind record"
            : "Missing SEH_PrologEnd before end of unwind record",
        ScopeStart};
  }

  std::optional<VerificationError>
  noteUnwindInstruction(const MachineInstr &MI) {
    if (Current == Scope::Body)
      return VerificationError{
          "SEH unwind instruction outside a prologue or epilogue", &MI};
    if (!ScopeStart)
      ScopeStart = &MI;
    return std::nullopt;
  }
};
} // namespace

static const MachineInstr *findPendingPrologueStart(const MachineFunction &MF) {
  // Before WinCFI range insertion, infer a shrink-wrapped prologue's start the
  // same way that pass does: find the first frame-setup instruction in the
  // block containing SEH_PrologEnd. Handler functions and funclets always use
  // their implicit entry boundaries.
  if (!MF.getSubtarget<AArch64Subtarget>().isTargetWindows() ||
      MF.getFunction().hasPersonalityFn() || MF.hasEHFunclets())
    return nullptr;
  for (const MachineBasicBlock &MBB : MF) {
    const MachineInstr *FrameSetup = nullptr;
    for (const MachineInstr &MI : MBB.instrs()) {
      if (MI.getOpcode() == AArch64::SEH_PrologEnd)
        return FrameSetup;
      if (!FrameSetup && !MI.isBundle() && MI.getFlag(MachineInstr::FrameSetup))
        FrameSetup = &MI;
    }
  }
  return nullptr;
}

std::optional<VerificationError>
AArch64InstrInfo::verifyFunction(const MachineFunction &MF) const {
  // Match the assembly printer: verify only unwind directives it will emit.
  if (!MF.hasWinCFI() || !MF.needsWinCFI())
    return std::nullopt;

  if (MF.getProperties().hasFailsVerification())
    return std::nullopt;

  const bool HasExplicitRanges =
      MF.getInfo<AArch64FunctionInfo>()->hasExplicitWinCFIRanges();
  const MachineInstr *PendingPrologueStart =
      HasExplicitRanges ? nullptr : findPendingPrologueStart(MF);
  const MachineInstr *RangeStart = nullptr;
  ScopeState State;
  if (HasExplicitRanges || PendingPrologueStart)
    State.startScope(Scope::Body);

  for (const MachineBasicBlock &MBB : MF) {
    // The function entry and each funclet start separate implicit records.
    if (!HasExplicitRanges && MBB.isEHFuncletEntry()) {
      if (auto Error = State.checkScopeClosed())
        return Error;
      State.startScope(Scope::Prologue);
    }

    for (const MachineInstr &MI : MBB.instrs()) {
      // Skip bundle headers: instrs() visits the members individually.
      if (MI.isBundle())
        continue;

      if (&MI == PendingPrologueStart) {
        if (auto Error = State.checkScopeClosed())
          return Error;
        State.startScope(Scope::Prologue);
      }

      switch (MI.getOpcode()) {
      case AArch64::SEH_StartProc:
        if (!HasExplicitRanges || RangeStart)
          return VerificationError{"Unexpected SEH_StartProc", &MI};
        RangeStart = &MI;
        State.startScope(Scope::Prologue);
        break;

      case AArch64::SEH_EndProc:
        if (!RangeStart)
          return VerificationError{"SEH_EndProc without SEH_StartProc", &MI};
        if (auto Error = State.checkScopeClosed())
          return Error;
        State.startScope(Scope::Body);
        RangeStart = nullptr;
        break;

      case AArch64::SEH_PrologEnd:
        if (State.Current != Scope::Prologue)
          return VerificationError{"Unexpected SEH_PrologEnd", &MI};
        if (auto Error = State.checkScopeSize(MI))
          return Error;
        State.startScope(Scope::Body);
        break;

      case AArch64::SEH_EpilogStart:
        if (HasExplicitRanges && !RangeStart)
          return VerificationError{"SEH_EpilogStart outside an unwind record",
                                   &MI};
        if (State.ScopeStart)
          return VerificationError{"SEH_EpilogStart inside another SEH scope",
                                   &MI};
        State.startScope(Scope::Epilogue, &MI);
        break;

      case AArch64::SEH_EpilogEnd:
        if (State.Current != Scope::Epilogue)
          return VerificationError{"SEH_EpilogEnd without SEH_EpilogStart",
                                   &MI};
        // The unwinder expects one more instruction after SEH_EpilogEnd,
        // usually the terminator. Do not count it toward the epilogue size.
        if (auto Error = State.checkScopeSize(MI))
          return Error;
        State.startScope(Scope::Body);
        break;

      case AArch64::SEH_EndC:
        if (auto Error = State.noteUnwindInstruction(MI))
          return Error;
        if (State.SawEndC)
          return VerificationError{"Duplicate SEH_EndC in an SEH scope", &MI};
        State.SawEndC = true;
        // Like MC, count only the local recipe: after end_c in a prologue
        // (before reversal), or before end_c in an epilogue.
        if (State.Current == Scope::Prologue)
          State.LocalSlots = 0;
        break;

      case AArch64::PAUTH_PROLOGUE:
      case AArch64::PAUTH_EPILOGUE:
      case AArch64::PAUTH_EPILOGUE_ENTRY_SP:
        // The pointer-auth pass expands these and inserts any corresponding
        // SEH directives together. Count neither until then.
        break;

      default:
        if (isSEHInstruction(MI)) {
          if (auto Error = State.noteUnwindInstruction(MI))
            return Error;
          if (State.Current == Scope::Prologue || !State.SawEndC)
            ++State.LocalSlots;
        } else if (State.Current != Scope::Body) {
          State.InstructionBytes += getInstSizeInBytes(MI);
        }
        break;
      }
    }
  }
  if (auto Error = State.checkScopeClosed())
    return Error;
  if (RangeStart)
    return VerificationError{"Missing SEH_EndProc before end of function",
                             RangeStart};
  return std::nullopt;
}
