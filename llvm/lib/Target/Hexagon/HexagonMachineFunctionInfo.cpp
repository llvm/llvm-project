//= HexagonMachineFunctionInfo.cpp - Hexagon machine function info *- C++ -*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "HexagonMachineFunctionInfo.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

// pin vtable to this file
void HexagonMachineFunctionInfo::anchor() {}

HexagonMachineFunctionInfo::HexagonMachineFunctionInfo(
    const HexagonMachineFunctionInfo &Other)
    : SRetReturnReg(Other.SRetReturnReg),
      StackAlignBaseReg(Other.StackAlignBaseReg),
      VarArgsFrameIndex(Other.VarArgsFrameIndex),
      RegSavedAreaStartFrameIndex(Other.RegSavedAreaStartFrameIndex),
      FirstNamedArgFrameIndex(Other.FirstNamedArgFrameIndex),
      LastNamedArgFrameIndex(Other.LastNamedArgFrameIndex),
      HasClobberLR(Other.HasClobberLR), HasEHReturn(Other.HasEHReturn),
      MaxVTCMCallFrameSize(Other.MaxVTCMCallFrameSize),
      OutgoingArgAlign(Other.OutgoingArgAlign), PacketInfo(Other.PacketInfo) {
  DenseMap<int, int> ClonedIndices;
  const MachineFrameInfo &OtherMFI = Other.VTCMFrameInfo;
  for (int I = OtherMFI.getObjectIndexBegin(), E = OtherMFI.getObjectIndexEnd();
       I != E; ++I) {
    if (OtherMFI.isDeadObjectIndex(I))
      continue;
    int NewI = OtherMFI.isFixedObjectIndex(I)
                   ? VTCMFrameInfo.CreateFixedObject(
                         OtherMFI.getObjectSize(I), OtherMFI.getObjectOffset(I),
                         /*IsImmutable=*/true)
                   : VTCMFrameInfo.CreateStackObject(
                         OtherMFI.getObjectSize(I), OtherMFI.getObjectAlign(I),
                         OtherMFI.isSpillSlotObjectIndex(I),
                         OtherMFI.getObjectAllocation(I));
    VTCMFrameInfo.setObjectOffset(NewI, OtherMFI.getObjectOffset(I));
    ClonedIndices[I] = NewI;
  }
  VTCMFrameInfo.setStackSize(OtherMFI.getStackSize());
  for (const auto &[From, To] : Other.VTCMMap)
    VTCMMap[From] = ClonedIndices.lookup(To);
}

MachineFunctionInfo *HexagonMachineFunctionInfo::clone(
    BumpPtrAllocator &Allocator, MachineFunction &DestMF,
    const DenseMap<MachineBasicBlock *, MachineBasicBlock *> &Src2DstMBB)
    const {
  return DestMF.cloneInfo<HexagonMachineFunctionInfo>(*this);
}

static yaml::StringValue regToString(Register Reg,
                                     const TargetRegisterInfo &TRI) {
  yaml::StringValue Dest;
  if (Reg.isValid()) {
    raw_string_ostream OS(Dest.Value);
    OS << printReg(Reg, &TRI);
  }
  return Dest;
}

yaml::HexagonFunctionInfo::HexagonFunctionInfo(
    const llvm::HexagonMachineFunctionInfo &MFI, const TargetRegisterInfo &TRI)
    : StackAlignBaseReg(regToString(MFI.getStackAlignBaseReg(), TRI)),
      MaxVTCMCallFrameSize(MFI.getMaxVTCMCallFrameSize()),
      OutgoingArgAlign(MFI.getOutgoingArgAlign()) {}

void yaml::HexagonFunctionInfo::mappingImpl(yaml::IO &YamlIO) {
  MappingTraits<HexagonFunctionInfo>::mapping(YamlIO, *this);
}

void HexagonMachineFunctionInfo::initializeBaseYamlFields(
    const yaml::HexagonFunctionInfo &YamlMFI) {
  MaxVTCMCallFrameSize = YamlMFI.MaxVTCMCallFrameSize;
  OutgoingArgAlign = YamlMFI.OutgoingArgAlign;
}
