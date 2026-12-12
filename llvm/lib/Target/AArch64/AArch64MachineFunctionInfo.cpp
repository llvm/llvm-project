//=- AArch64MachineFunctionInfo.cpp - AArch64 Machine Function Info ---------=//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements AArch64-specific per-machine-function
/// information.
///
//===----------------------------------------------------------------------===//

#include "AArch64MachineFunctionInfo.h"
#include "AArch64InstrInfo.h"
#include "AArch64Subtarget.h"
#include "AArch64TargetMachine.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Metadata.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCAsmInfo.h"

using namespace llvm;

static std::optional<uint64_t>
getSVEStackSize(const AArch64FunctionInfo &MFI,
                uint64_t (AArch64FunctionInfo::*GetStackSize)() const) {
  if (!MFI.hasCalculatedStackSizeSVE())
    return std::nullopt;
  return (MFI.*GetStackSize)();
}

yaml::AArch64FunctionInfo::AArch64FunctionInfo(
    const llvm::AArch64FunctionInfo &MFI)
    : HasRedZone(MFI.hasRedZone()),
      StackSizeZPR(
          getSVEStackSize(MFI, &llvm::AArch64FunctionInfo::getStackSizeZPR)),
      StackSizePPR(
          getSVEStackSize(MFI, &llvm::AArch64FunctionInfo::getStackSizePPR)),
      HasStackFrame(MFI.hasStackFrame()
                        ? std::optional<bool>(MFI.hasStackFrame())
                        : std::nullopt),
      HasStreamingModeChanges(
          MFI.hasStreamingModeChanges()
              ? std::optional<bool>(MFI.hasStreamingModeChanges())
              : std::nullopt),
      HasExplicitWinCFIRanges(MFI.hasExplicitWinCFIRanges()) {}

void yaml::AArch64FunctionInfo::mappingImpl(yaml::IO &YamlIO) {
  MappingTraits<AArch64FunctionInfo>::mapping(YamlIO, *this);
}

void AArch64FunctionInfo::initializeBaseYamlFields(
    const yaml::AArch64FunctionInfo &YamlMFI) {
  if (YamlMFI.HasRedZone)
    HasRedZone = YamlMFI.HasRedZone;
  if (YamlMFI.StackSizeZPR || YamlMFI.StackSizePPR)
    setStackSizeSVE(YamlMFI.StackSizeZPR.value_or(0),
                    YamlMFI.StackSizePPR.value_or(0));
  if (YamlMFI.HasStackFrame)
    setHasStackFrame(*YamlMFI.HasStackFrame);
  if (YamlMFI.HasStreamingModeChanges)
    setHasStreamingModeChanges(*YamlMFI.HasStreamingModeChanges);
  setHasExplicitWinCFIRanges(YamlMFI.HasExplicitWinCFIRanges);
}

static SignReturnAddress GetSignReturnAddress(const Function &F) {
  if (F.hasFnAttribute("ptrauth-returns"))
    return SignReturnAddress::NonLeaf;

  // The function should be signed in the following situations:
  // - sign-return-address=all
  // - sign-return-address=non-leaf and the functions spills the LR
  if (!F.hasFnAttribute("sign-return-address"))
    return SignReturnAddress::None;

  StringRef Scope = F.getFnAttribute("sign-return-address").getValueAsString();
  return StringSwitch<SignReturnAddress>(Scope)
      .Case("none", SignReturnAddress::None)
      .Case("non-leaf", SignReturnAddress::NonLeaf)
      .Case("all", SignReturnAddress::All);
}

static bool ShouldSignWithBKey(const Function &F, const AArch64Subtarget &STI) {
  if (F.hasFnAttribute("ptrauth-returns"))
    return AArch64PAuth::getLocalCodeKey(
               *F.getParent(), STI.getTargetTriple()) == AArch64PACKey::IB;
  if (!F.hasFnAttribute("sign-return-address-key")) {
    if (STI.getTargetTriple().isOSWindowsOrUEFI())
      return true;
    return false;
  }

  const StringRef Key =
      F.getFnAttribute("sign-return-address-key").getValueAsString();
  assert(Key == "a_key" || Key == "b_key");
  if (STI.getTargetTriple().isOSWindowsOrUEFI() && Key == "a_key" &&
      GetSignReturnAddress(F) != SignReturnAddress::None) {
    F.getContext().diagnose(DiagnosticInfoUnsupported{
        F, "A-key return address signing is unsupported on AArch64 Windows"});
    return true;
  }
  return Key == "b_key";
}

static bool hasELFSignedGOTHelper(const Function &F,
                                  const AArch64Subtarget *STI) {
  if (!STI->getTargetTriple().isOSBinFormatELF())
    return false;
  const Module *M = F.getParent();
  const auto *Flag = mdconst::extract_or_null<ConstantInt>(
      M->getModuleFlag("ptrauth-elf-got"));
  if (Flag && Flag->getZExtValue() == 1)
    return true;
  return false;
}

AArch64FunctionInfo::AArch64FunctionInfo(const Function &F,
                                         const AArch64Subtarget *STI) {
  // If we already know that the function doesn't have a redzone, set
  // HasRedZone here.
  if (F.hasFnAttribute(Attribute::NoRedZone))
    HasRedZone = false;
  SignCondition = GetSignReturnAddress(F);
  SignWithBKey = ShouldSignWithBKey(F, *STI);
  HasELFSignedGOT = hasELFSignedGOTHelper(F, STI);
  GlobalCodeKey =
      AArch64PAuth::getGlobalCodeKey(*F.getParent(), STI->getTargetTriple());
  GlobalDataKey =
      AArch64PAuth::getGlobalDataKey(*F.getParent(), STI->getTargetTriple());
  // TODO: skip functions that have no instrumented allocas for optimization
  IsMTETagged = F.hasFnAttribute(Attribute::SanitizeMemTag);

  Attribute SignReturnAddrHardenFnAttr =
      F.getFnAttribute("sign-return-address-harden");
  if (SignReturnAddrHardenFnAttr.isValid()) {
    SignReturnAddressHardening =
        StringSwitch<SignReturnAddressHardeningKind>(
            SignReturnAddrHardenFnAttr.getValueAsString())
            .Case("none", SignReturnAddressHardeningKind::None)
            .Case("load-return-address",
                  SignReturnAddressHardeningKind::LoadReturnAddress)
            .DefaultUnreachable();
  }

  // BTI/PAuthLR are set on the function attribute.
  BranchTargetEnforcement = F.hasFnAttribute("branch-target-enforcement");
  BranchProtectionPAuthLR = F.hasFnAttribute("branch-protection-pauth-lr");

  // Parse the SME function attributes.
  SMEFnAttrs = SMEAttrs(F);

  // The default stack probe size is 4096 if the function has no
  // stack-probe-size attribute. This is a safe default because it is the
  // smallest possible guard page size.
  uint64_t ProbeSize = 4096;
  if (F.hasFnAttribute("stack-probe-size"))
    ProbeSize = F.getFnAttributeAsParsedInteger("stack-probe-size");
  else if (const auto *PS = mdconst::extract_or_null<ConstantInt>(
               F.getParent()->getModuleFlag("stack-probe-size")))
    if (PS->getZExtValue())
      ProbeSize = PS->getZExtValue();
  assert(int64_t(ProbeSize) > 0 && "Invalid stack probe size");

  if (STI->isTargetWindowsOrUEFI()) {
    if (!F.hasFnAttribute("no-stack-arg-probe"))
      StackProbeSize = ProbeSize;
  } else {
    // Round down to the stack alignment.
    uint64_t StackAlign =
        STI->getFrameLowering()->getTransientStackAlign().value();
    ProbeSize = std::max(StackAlign, ProbeSize & ~(StackAlign - 1U));
    StringRef ProbeKind;
    if (F.hasFnAttribute("probe-stack"))
      ProbeKind = F.getFnAttribute("probe-stack").getValueAsString();
    else if (const auto *PS = dyn_cast_or_null<MDString>(
                 F.getParent()->getModuleFlag("probe-stack")))
      ProbeKind = PS->getString();
    if (ProbeKind.size()) {
      if (ProbeKind != "inline-asm")
        report_fatal_error("Unsupported stack probing method");
      StackProbeSize = ProbeSize;
    }
  }
}

MachineFunctionInfo *AArch64FunctionInfo::clone(
    BumpPtrAllocator &Allocator, MachineFunction &DestMF,
    const DenseMap<MachineBasicBlock *, MachineBasicBlock *> &Src2DstMBB)
    const {
  return DestMF.cloneInfo<AArch64FunctionInfo>(*this);
}

static bool isLRSpilled(const MachineFunction &MF) {
  return llvm::any_of(
      MF.getFrameInfo().getCalleeSavedInfo(),
      [](const auto &Info) { return Info.getReg() == AArch64::LR; });
}

bool AArch64FunctionInfo::shouldSignReturnAddress(SignReturnAddress Condition,
                                                  bool IsLRSpilled) {
  switch (Condition) {
  case SignReturnAddress::None:
    return false;
  case SignReturnAddress::NonLeaf:
    return IsLRSpilled;
  case SignReturnAddress::All:
    return true;
  }
  llvm_unreachable("Unknown SignReturnAddress enum");
}

bool AArch64FunctionInfo::shouldSignReturnAddress(
    const MachineFunction &MF) const {
  return shouldSignReturnAddress(SignCondition, isLRSpilled(MF));
}

bool AArch64FunctionInfo::needsShadowCallStackPrologueEpilogue(
    MachineFunction &MF) const {
  if (!(isLRSpilled(MF) &&
        MF.getFunction().hasFnAttribute(Attribute::ShadowCallStack)))
    return false;

  if (!MF.getSubtarget<AArch64Subtarget>().isXRegisterReserved(18))
    report_fatal_error("Must reserve x18 to use shadow call stack");

  return true;
}

bool AArch64FunctionInfo::needsDwarfUnwindInfo(
    const MachineFunction &MF) const {
  if (!NeedsDwarfUnwindInfo)
    NeedsDwarfUnwindInfo = !MF.usesWindowsUnwindInfo() && MF.needsFrameMoves();

  return *NeedsDwarfUnwindInfo;
}

bool AArch64FunctionInfo::needsAsyncDwarfUnwindInfo(
    const MachineFunction &MF) const {
  if (!NeedsAsyncDwarfUnwindInfo) {
    const Function &F = MF.getFunction();
    const AArch64FunctionInfo *AFI = MF.getInfo<AArch64FunctionInfo>();
    const AArch64Options &CLOpts =
        MF.getSubtarget<AArch64Subtarget>().getCLOpts();
    //  The check got "minsize" is because epilogue unwind info is not emitted
    //  (yet) for homogeneous epilogues, outlined functions, and functions
    //  outlined from.
    NeedsAsyncDwarfUnwindInfo =
        needsDwarfUnwindInfo(MF) &&
        ((F.getUWTableKind() == UWTableKind::Async &&
          (!F.hasMinSize() || CLOpts.enable_async_unwind_for_minsize)) ||
         AFI->hasStreamingModeChanges());
  }
  return *NeedsAsyncDwarfUnwindInfo;
}
