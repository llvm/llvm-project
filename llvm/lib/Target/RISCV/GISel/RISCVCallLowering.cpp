//===-- RISCVCallLowering.cpp - Call lowering -------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
/// This file implements the lowering of LLVM calls to machine code calls for
/// GlobalISel.
//
//===----------------------------------------------------------------------===//

#include "RISCVCallLowering.h"
#include "RISCVCallingConv.h"
#include "RISCVISelLowering.h"
#include "RISCVMachineFunctionInfo.h"
#include "RISCVSubtarget.h"
#include "llvm/CodeGen/Analysis.h"
#include "llvm/CodeGen/FunctionLoweringInfo.h"
#include "llvm/CodeGen/GlobalISel/MachineIRBuilder.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/Support/Debug.h"
#include <functional>

#define DEBUG_TYPE "riscv-call-lowering"

using namespace llvm;

namespace {

struct RISCVOutgoingValueHandler : public CallLowering::OutgoingValueHandler {
  RISCVOutgoingValueHandler(MachineIRBuilder &B, MachineRegisterInfo &MRI,
                            MachineInstrBuilder MIB, bool IsTailCall = false)
      : OutgoingValueHandler(B, MRI), MIB(MIB), IsTailCall(IsTailCall),
        Subtarget(MIRBuilder.getMF().getSubtarget<RISCVSubtarget>()) {}
  Register getStackAddress(uint64_t MemSize, int64_t Offset,
                           MachinePointerInfo &MPO,
                           ISD::ArgFlagsTy Flags) override {
    MachineFunction &MF = MIRBuilder.getMF();
    LLT p0 = LLT::pointer(0, Subtarget.getXLen());

    if (IsTailCall) {
      assert(!Flags.isByVal() && "byval unhandled with tail calls");

      int FI = MF.getFrameInfo().CreateFixedObject(MemSize, Offset,
                                                   /*IsImmutable=*/false);
      MPO = MachinePointerInfo::getFixedStack(MF, FI);
      return MIRBuilder.buildFrameIndex(p0, FI).getReg(0);
    }

    LLT iXLen = LLT::integer(Subtarget.getXLen());

    if (!SPReg)
      SPReg = MIRBuilder.buildCopy(p0, Register(RISCV::X2)).getReg(0);

    auto OffsetReg = MIRBuilder.buildConstant(iXLen, Offset);

    auto AddrReg = MIRBuilder.buildPtrAdd(p0, SPReg, OffsetReg);

    MPO = MachinePointerInfo::getStack(MF, Offset);
    return AddrReg.getReg(0);
  }

  void assignValueToAddress(Register ValVReg, Register Addr, LLT MemTy,
                            const MachinePointerInfo &MPO,
                            const CCValAssign &VA) override {
    MachineFunction &MF = MIRBuilder.getMF();
    uint64_t LocMemOffset = VA.getLocMemOffset();

    // TODO: Move StackAlignment to subtarget and share with FrameLowering.
    Align Alignment = IsTailCall ? inferAlignFromPtrInfo(MF, MPO)
                                 : commonAlignment(Align(16), LocMemOffset);
    auto MMO = MF.getMachineMemOperand(MPO, MachineMemOperand::MOStore, MemTy,
                                       Alignment);

    Register ExtReg = extendRegister(ValVReg, VA);
    MIRBuilder.buildStore(ExtReg, Addr, *MMO);
  }

  void assignValueToReg(Register ValVReg, Register PhysReg,
                        const CCValAssign &VA,
                        ISD::ArgFlagsTy Flags = {}) override {
    Register ExtReg = extendRegister(ValVReg, VA);
    MIRBuilder.buildCopy(PhysReg, ExtReg);
    MIB.addUse(PhysReg, RegState::Implicit);
  }

  unsigned assignCustomValue(CallLowering::ArgInfo &Arg,
                             ArrayRef<CCValAssign> VAs,
                             std::function<void()> *Thunk) override {
    const CCValAssign &VA = VAs[0];
    bool NarrowValWideLoc =
        (VA.getLocVT() == MVT::i64 && VA.getValVT() == MVT::f32) ||
        (VA.getLocVT().isInteger() && VA.getValVT() == MVT::f16);
    bool FixedLenVecInScalableVec =
        VA.getValVT().isFixedLengthVector() && VA.getLocVT().isScalableVector();
    if (NarrowValWideLoc || FixedLenVecInScalableVec) {
      Register PhysReg = VA.getLocReg();

      std::function<void()> AssignFunc;
      if (NarrowValWideLoc) {
        AssignFunc = [=]() {
          Register Src = Arg.Regs[0];
          LLT SrcTy = MRI.getType(Src);
          if (SrcTy.isFloat())
            Src =
                MIRBuilder.buildBitcast(SrcTy.changeToInteger(), Src).getReg(0);
          auto Ext = MIRBuilder.buildAnyExt(LLT(VA.getLocVT()), Src);
          MIRBuilder.buildCopy(PhysReg, Ext);
          MIB.addUse(PhysReg, RegState::Implicit);
        };
      } else if (FixedLenVecInScalableVec) {
        AssignFunc = [=]() {
          auto SubVec = MIRBuilder.buildInsertSubvector(
              LLT(VA.getLocVT()), MIRBuilder.buildUndef(LLT(VA.getLocVT())),
              Arg.Regs[0], 0);
          MIRBuilder.buildCopy(PhysReg, SubVec);
          MIB.addUse(PhysReg, RegState::Implicit);
        };
      } else
        llvm_unreachable(
            "A narrower value must be passed in a wider register or a fixed "
            "length vector in a scalable vector register.");

      if (Thunk) {
        *Thunk = std::move(AssignFunc);
        return 1;
      }

      AssignFunc();
      return 1;
    }

    assert(VAs.size() >= 2 && "Expected at least 2 VAs.");
    const CCValAssign &VAHi = VAs[1];

    assert(VAHi.needsCustom() && "Value doesn't need custom handling");
    assert(VA.getValNo() == VAHi.getValNo() &&
           "Values belong to different arguments");

    assert(VA.getLocVT() == MVT::i32 && VAHi.getLocVT() == MVT::i32 &&
           VA.getValVT() == MVT::f64 && VAHi.getValVT() == MVT::f64 &&
           "unexpected custom value");

    Register NewRegs[] = {MRI.createGenericVirtualRegister(LLT::integer(32)),
                          MRI.createGenericVirtualRegister(LLT::integer(32))};
    MIRBuilder.buildUnmerge(NewRegs, Arg.Regs[0]);

    if (VAHi.isMemLoc()) {
      LLT MemTy(VAHi.getLocVT());

      MachinePointerInfo MPO;
      Register StackAddr = getStackAddress(
          MemTy.getSizeInBytes(), VAHi.getLocMemOffset(), MPO, Arg.Flags[0]);

      assignValueToAddress(NewRegs[1], StackAddr, MemTy, MPO,
                           const_cast<CCValAssign &>(VAHi));
    }

    auto assignFunc = [=]() {
      assignValueToReg(NewRegs[0], VA.getLocReg(), VA);
      if (VAHi.isRegLoc())
        assignValueToReg(NewRegs[1], VAHi.getLocReg(), VAHi);
    };

    if (Thunk) {
      *Thunk = std::move(assignFunc);
      return 2;
    }

    assignFunc();
    return 2;
  }

private:
  MachineInstrBuilder MIB;

  bool IsTailCall;

  // Cache the SP register vreg if we need it more than once in this call site.
  Register SPReg;

  const RISCVSubtarget &Subtarget;
};

struct RISCVIncomingValueHandler : public CallLowering::IncomingValueHandler {
  RISCVIncomingValueHandler(MachineIRBuilder &B, MachineRegisterInfo &MRI,
                            bool IsImmutableStack = true)
      : IncomingValueHandler(B, MRI), IsImmutableStack(IsImmutableStack),
        Subtarget(MIRBuilder.getMF().getSubtarget<RISCVSubtarget>()) {}

  Register getStackAddress(uint64_t MemSize, int64_t Offset,
                           MachinePointerInfo &MPO,
                           ISD::ArgFlagsTy Flags) override {
    MachineFrameInfo &MFI = MIRBuilder.getMF().getFrameInfo();

    int FI = MFI.CreateFixedObject(MemSize, Offset, IsImmutableStack);
    MPO = MachinePointerInfo::getFixedStack(MIRBuilder.getMF(), FI);
    return MIRBuilder.buildFrameIndex(LLT::pointer(0, Subtarget.getXLen()), FI)
        .getReg(0);
  }

  void assignValueToAddress(Register ValVReg, Register Addr, LLT MemTy,
                            const MachinePointerInfo &MPO,
                            const CCValAssign &VA) override {
    MachineFunction &MF = MIRBuilder.getMF();
    auto MMO = MF.getMachineMemOperand(MPO, MachineMemOperand::MOLoad, MemTy,
                                       inferAlignFromPtrInfo(MF, MPO));
    MIRBuilder.buildLoad(ValVReg, Addr, *MMO);
  }

  void assignValueToReg(Register ValVReg, Register PhysReg,
                        const CCValAssign &VA,
                        ISD::ArgFlagsTy Flags = {}) override {
    markPhysRegUsed(PhysReg);
    IncomingValueHandler::assignValueToReg(ValVReg, PhysReg, VA);
  }

  unsigned assignCustomValue(CallLowering::ArgInfo &Arg,
                             ArrayRef<CCValAssign> VAs,
                             std::function<void()> *Thunk) override {
    const CCValAssign &VA = VAs[0];
    bool NarrowValWideLoc =
        (VA.getLocVT() == MVT::i64 && VA.getValVT() == MVT::f32) ||
        (VA.getLocVT().isInteger() && VA.getValVT() == MVT::f16);
    bool FixedLenVecInScalableVec =
        VA.getValVT().isFixedLengthVector() && VA.getLocVT().isScalableVector();
    if (NarrowValWideLoc || FixedLenVecInScalableVec) {
      Register PhysReg = VA.getLocReg();

      markPhysRegUsed(PhysReg);

      LLT LocTy(VA.getLocVT());
      auto Copy = MIRBuilder.buildCopy(LocTy, PhysReg);

      if (NarrowValWideLoc) {
        LLT ValTy = MRI.getType(Arg.Regs[0]);
        if (ValTy.isFloat()) {
          auto Trunc =
              MIRBuilder.buildTrunc(ValTy.changeToInteger(), Copy.getReg(0));
          MIRBuilder.buildBitcast(Arg.Regs[0], Trunc);
        } else {
          MIRBuilder.buildTrunc(Arg.Regs[0], Copy.getReg(0));
        }
      } else if (FixedLenVecInScalableVec)
        MIRBuilder.buildExtractSubvector(Arg.Regs[0], Copy.getReg(0), 0);
      else
        llvm_unreachable(
            "A narrower value must be passed in a wider register or a fixed "
            "length vector in a scalable vector register.");
      return 1;
    }

    assert(VAs.size() >= 2 && "Expected at least 2 VAs.");
    const CCValAssign &VAHi = VAs[1];

    assert(VAHi.needsCustom() && "Value doesn't need custom handling");
    assert(VA.getValNo() == VAHi.getValNo() &&
           "Values belong to different arguments");

    assert(VA.getLocVT() == MVT::i32 && VAHi.getLocVT() == MVT::i32 &&
           VA.getValVT() == MVT::f64 && VAHi.getValVT() == MVT::f64 &&
           "unexpected custom value");

    Register NewRegs[] = {MRI.createGenericVirtualRegister(LLT::integer(32)),
                          MRI.createGenericVirtualRegister(LLT::integer(32))};

    if (VAHi.isMemLoc()) {
      LLT MemTy(VAHi.getLocVT());

      MachinePointerInfo MPO;
      Register StackAddr = getStackAddress(
          MemTy.getSizeInBytes(), VAHi.getLocMemOffset(), MPO, Arg.Flags[0]);

      assignValueToAddress(NewRegs[1], StackAddr, MemTy, MPO,
                           const_cast<CCValAssign &>(VAHi));
    }

    assignValueToReg(NewRegs[0], VA.getLocReg(), VA);
    if (VAHi.isRegLoc())
      assignValueToReg(NewRegs[1], VAHi.getLocReg(), VAHi);

    MIRBuilder.buildMergeLikeInstr(Arg.Regs[0], NewRegs);

    return 2;
  }

  /// How the physical register gets marked varies between formal
  /// parameters (it's a basic-block live-in), and a call instruction
  /// (it's an implicit-def of the BL).
  virtual void markPhysRegUsed(MCRegister PhysReg) = 0;

private:
  bool IsImmutableStack;
  const RISCVSubtarget &Subtarget;
};

struct RISCVFormalArgHandler : public RISCVIncomingValueHandler {
  RISCVFormalArgHandler(MachineIRBuilder &B, MachineRegisterInfo &MRI,
                        bool IsImmutableStack = true)
      : RISCVIncomingValueHandler(B, MRI, IsImmutableStack) {}

  void markPhysRegUsed(MCRegister PhysReg) override {
    MIRBuilder.getMRI()->addLiveIn(PhysReg);
    MIRBuilder.getMBB().addLiveIn(PhysReg);
  }
};

struct RISCVCallReturnHandler : public RISCVIncomingValueHandler {
  RISCVCallReturnHandler(MachineIRBuilder &B, MachineRegisterInfo &MRI,
                         MachineInstrBuilder &MIB)
      : RISCVIncomingValueHandler(B, MRI), MIB(MIB) {}

  void markPhysRegUsed(MCRegister PhysReg) override {
    MIB.addDef(PhysReg, RegState::Implicit);
  }

  MachineInstrBuilder MIB;
};

} // namespace

RISCVCallLowering::RISCVCallLowering(const RISCVTargetLowering &TLI)
    : CallLowering(&TLI) {}

/// Return true if scalable vector with ScalarTy is legal for lowering.
static bool isLegalElementTypeForRVV(Type *EltTy,
                                     const RISCVSubtarget &Subtarget) {
  if (EltTy->isPointerTy())
    return Subtarget.is64Bit() ? Subtarget.hasVInstructionsI64() : true;
  if (EltTy->isIntegerTy(1) || EltTy->isIntegerTy(8) ||
      EltTy->isIntegerTy(16) || EltTy->isIntegerTy(32))
    return true;
  if (EltTy->isIntegerTy(64))
    return Subtarget.hasVInstructionsI64();
  if (EltTy->isHalfTy())
    return Subtarget.hasVInstructionsF16Minimal();
  if (EltTy->isBFloatTy())
    return Subtarget.hasVInstructionsBF16Minimal();
  if (EltTy->isFloatTy())
    return Subtarget.hasVInstructionsF32();
  if (EltTy->isDoubleTy())
    return Subtarget.hasVInstructionsF64();
  return false;
}

// TODO: Support all argument types.
// TODO: Remove IsLowerArgs argument by adding support for vectors in lowerCall.
static bool isSupportedArgumentType(Type *T, const RISCVSubtarget &Subtarget,
                                    bool IsLowerArgs = false) {
  if (T->isIntegerTy())
    return true;
  if (T->isHalfTy() || T->isFloatTy() || T->isDoubleTy() || T->isFP128Ty())
    return true;
  if (T->isPointerTy())
    return true;
  if (T->isArrayTy())
    return isSupportedArgumentType(T->getArrayElementType(), Subtarget,
                                   IsLowerArgs);
  // TODO: Support fixed vector types.
  if (IsLowerArgs && T->isVectorTy() && Subtarget.hasVInstructions() &&
      T->isScalableTy() &&
      isLegalElementTypeForRVV(T->getScalarType(), Subtarget))
    return true;
  if (T->isVectorTy() && !T->isScalableTy())
    return true;

  return false;
}

// TODO: Only integer, pointer and aggregate types are supported now.
// TODO: Remove IsLowerRetVal argument by adding support for vectors in
// lowerCall.
static bool isSupportedReturnType(Type *T, const RISCVSubtarget &Subtarget,
                                  bool IsLowerRetVal = false) {
  if (T->isIntegerTy() || T->isFloatingPointTy() || T->isPointerTy())
    return true;

  if (T->isArrayTy())
    return isSupportedReturnType(T->getArrayElementType(), Subtarget);

  if (T->isStructTy()) {
    auto StructT = cast<StructType>(T);
    for (unsigned i = 0, e = StructT->getNumElements(); i != e; ++i)
      if (!isSupportedReturnType(StructT->getElementType(i), Subtarget))
        return false;
    return true;
  }

  if (IsLowerRetVal && T->isVectorTy() && Subtarget.hasVInstructions() &&
      T->isScalableTy() &&
      isLegalElementTypeForRVV(T->getScalarType(), Subtarget))
    return true;
  if (T->isVectorTy() && !T->isScalableTy())
    return true;

  return false;
}

bool RISCVCallLowering::lowerReturn(MachineIRBuilder &MIRBuilder,
                                    const Value *Val, ArrayRef<Register> VRegs,
                                    FunctionLoweringInfo &FLI) const {
  assert(!Val == VRegs.empty() && "Return value without a vreg");
  MachineInstrBuilder Ret = MIRBuilder.buildInstrNoInsert(RISCV::PseudoRET);

  if (!FLI.CanLowerReturn) {
    insertSRetStores(MIRBuilder, Val->getType(), VRegs, FLI.DemoteRegister);
  } else if (!VRegs.empty()) {
    const RISCVSubtarget &Subtarget =
        MIRBuilder.getMF().getSubtarget<RISCVSubtarget>();
    if (!isSupportedReturnType(Val->getType(), Subtarget,
                               /*IsLowerRetVal=*/true))
      return false;

    MachineFunction &MF = MIRBuilder.getMF();
    const DataLayout &DL = MF.getDataLayout();
    const Function &F = MF.getFunction();
    CallingConv::ID CC = F.getCallingConv();

    ArgInfo OrigRetInfo(VRegs, Val->getType(), 0);
    setArgFlags(OrigRetInfo, AttributeList::ReturnIndex, DL, F);

    SmallVector<ArgInfo, 4> SplitRetInfos;
    splitToValueTypes(OrigRetInfo, SplitRetInfos, DL, CC);

    OutgoingValueAssigner Assigner(RetCC_RISCV);
    RISCVOutgoingValueHandler Handler(MIRBuilder, MF.getRegInfo(), Ret);

    SmallVector<CCValAssign, 16> RetLocs;
    CCState CCInfo(CC, F.isVarArg(), MF, RetLocs, F.getContext());
    if (!determineAssignments(Assigner, SplitRetInfos, CCInfo) ||
        !handleAssignments(Handler, SplitRetInfos, CCInfo, RetLocs, MIRBuilder))
      return false;

    // A preserve_mostcc function does not preserve its return registers, as
    // restoring them in the epilogue would clobber the return value.
    if (CC == CallingConv::PreserveMost)
      for (CCValAssign &VA : RetLocs)
        MF.getRegInfo().disableCalleeSavedRegister(VA.getLocReg());

    if (any_of(RetLocs, [](CCValAssign &VA) {
          return VA.getLocVT().isScalableVector();
        }))
      MF.getInfo<RISCVMachineFunctionInfo>()->setIsVectorCall();
  }

  MIRBuilder.insertInstr(Ret);
  return true;
}

bool RISCVCallLowering::canLowerReturn(MachineFunction &MF,
                                       CallingConv::ID CallConv,
                                       SmallVectorImpl<BaseArgInfo> &Outs,
                                       bool IsVarArg) const {
  SmallVector<CCValAssign, 16> RetLocs;
  CCState CCInfo(CallConv, IsVarArg, MF, RetLocs,
                 MF.getFunction().getContext());

  return checkReturn(CCInfo, Outs, RetCC_RISCV);
}

/// If there are varargs that were passed in a0-a7, the data in those registers
/// must be copied to the varargs save area on the stack.
void RISCVCallLowering::saveVarArgRegisters(
    MachineIRBuilder &MIRBuilder, CallLowering::IncomingValueHandler &Handler,
    IncomingValueAssigner &Assigner, CCState &CCInfo) const {
  MachineFunction &MF = MIRBuilder.getMF();
  const RISCVSubtarget &Subtarget = MF.getSubtarget<RISCVSubtarget>();
  unsigned XLenInBytes = Subtarget.getXLen() / 8;
  ArrayRef<MCPhysReg> ArgRegs = RISCV::getArgGPRs(Subtarget);
  MachineRegisterInfo &MRI = MF.getRegInfo();
  unsigned Idx = CCInfo.getFirstUnallocated(ArgRegs);
  MachineFrameInfo &MFI = MF.getFrameInfo();
  RISCVMachineFunctionInfo *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();

  // Size of the vararg save area. For now, the varargs save area is either
  // zero or large enough to hold a0-a7.
  int VarArgsSaveSize = XLenInBytes * (ArgRegs.size() - Idx);
  int FI;

  // If all registers are allocated, then all varargs must be passed on the
  // stack and we don't need to save any argregs.
  if (VarArgsSaveSize == 0) {
    int VaArgOffset = Assigner.StackSize;
    FI = MFI.CreateFixedObject(XLenInBytes, VaArgOffset, true);
  } else {
    int VaArgOffset = -VarArgsSaveSize;
    FI = MFI.CreateFixedObject(VarArgsSaveSize, VaArgOffset, true);

    // If saving an odd number of registers then create an extra stack slot to
    // ensure that the frame pointer is 2*XLEN-aligned, which in turn ensures
    // offsets to even-numbered registered remain 2*XLEN-aligned.
    if (Idx % 2) {
      MFI.CreateFixedObject(XLenInBytes,
                            VaArgOffset - static_cast<int>(XLenInBytes), true);
      VarArgsSaveSize += XLenInBytes;
    }

    const LLT p0 = LLT::pointer(MF.getDataLayout().getAllocaAddrSpace(),
                                Subtarget.getXLen());
    const LLT iXLen = LLT::integer(Subtarget.getXLen());

    auto FIN = MIRBuilder.buildFrameIndex(p0, FI);
    auto Offset = MIRBuilder.buildConstant(
        MRI.createGenericVirtualRegister(iXLen), XLenInBytes);

    // Copy the integer registers that may have been used for passing varargs
    // to the vararg save area.
    const MVT XLenVT = Subtarget.getXLenVT();
    for (unsigned I = Idx; I < ArgRegs.size(); ++I) {
      const Register VReg = MRI.createGenericVirtualRegister(iXLen);
      Handler.assignValueToReg(
          VReg, ArgRegs[I],
          CCValAssign::getReg(I + MF.getFunction().getNumOperands(), XLenVT,
                              ArgRegs[I], XLenVT, CCValAssign::Full));
      auto MPO =
          MachinePointerInfo::getFixedStack(MF, FI, (I - Idx) * XLenInBytes);
      MIRBuilder.buildStore(VReg, FIN, MPO, inferAlignFromPtrInfo(MF, MPO));
      FIN = MIRBuilder.buildPtrAdd(MRI.createGenericVirtualRegister(p0),
                                   FIN.getReg(0), Offset);
    }
  }

  // Record the frame index of the first variable argument which is a value
  // necessary to G_VASTART.
  RVFI->setVarArgsFrameIndex(FI);
  RVFI->setVarArgsSaveSize(VarArgsSaveSize);
}

/// Note the registers holding incoming arguments that the ABI guarantees are
/// sign extended from 32 bits for the RISCVOptWInstrs pass.
static void markSExt32Registers(MachineFunction &MF,
                                ArrayRef<CallLowering::ArgInfo> Args,
                                ArrayRef<CCValAssign> ArgLocs) {
  if (!MF.getSubtarget<RISCVSubtarget>().is64Bit())
    return;

  RISCVMachineFunctionInfo *RVFI = MF.getInfo<RISCVMachineFunctionInfo>();
  for (const CCValAssign &VA : ArgLocs) {
    if (!VA.isRegLoc() || VA.getLocVT() != MVT::i64)
      continue;

    // handleAssignments leaves Regs holding the registers the incoming values
    // were copied into from the physical registers.
    const CallLowering::ArgInfo &Arg = Args[VA.getValNo()];
    if (Arg.Regs.size() != 1)
      continue;

    auto *IntTy = dyn_cast<IntegerType>(Arg.Ty);
    if (!IntTy)
      continue;

    unsigned BitWidth = IntTy->getBitWidth();
    // An input zero extended from i31 can also be considered sign extended.
    if ((BitWidth <= 32 && Arg.Flags[0].isSExt()) ||
        (BitWidth < 32 && Arg.Flags[0].isZExt()))
      RVFI->addSExt32Register(Arg.Regs[0]);
  }
}

bool RISCVCallLowering::lowerFormalArguments(MachineIRBuilder &MIRBuilder,
                                             const Function &F,
                                             ArrayRef<ArrayRef<Register>> VRegs,
                                             FunctionLoweringInfo &FLI) const {
  MachineFunction &MF = MIRBuilder.getMF();

  const RISCVSubtarget &Subtarget = MF.getSubtarget<RISCVSubtarget>();
  for (auto &Arg : F.args()) {
    if (!isSupportedArgumentType(Arg.getType(), Subtarget,
                                 /*IsLowerArgs=*/true))
      return false;
  }

  MachineRegisterInfo &MRI = MF.getRegInfo();
  const DataLayout &DL = MF.getDataLayout();
  CallingConv::ID CC = F.getCallingConv();

  SmallVector<ArgInfo, 32> SplitArgInfos;

  // Insert the hidden sret parameter if the return value won't fit in the
  // return registers.
  if (!FLI.CanLowerReturn)
    insertSRetIncomingArgument(F, SplitArgInfos, FLI.DemoteRegister, MRI, DL);

  unsigned Index = 0;
  for (auto &Arg : F.args()) {
    // Construct the ArgInfo object from destination register and argument type.
    ArgInfo AInfo(VRegs[Index], Arg.getType(), Index);
    setArgFlags(AInfo, Index + AttributeList::FirstArgIndex, DL, F);

    // Handle any required merging from split value types from physical
    // registers into the desired VReg. ArgInfo objects are constructed
    // correspondingly and appended to SplitArgInfos.
    splitToValueTypes(AInfo, SplitArgInfos, DL, CC);

    ++Index;
  }

  // If the function contains a musttail call, outgoing stack arguments may
  // overwrite incoming stack argument slots, so mark incoming fixed stack
  // objects as mutable to preserve load/store ordering.
  bool HasMustTailCall = any_of(F, [](const BasicBlock &BB) {
    return any_of(BB, [](const Instruction &I) {
      const auto *CB = dyn_cast<CallBase>(&I);
      return CB && CB->isMustTailCall();
    });
  });

  IncomingValueAssigner Assigner(CC_RISCV);
  RISCVFormalArgHandler Handler(MIRBuilder, MF.getRegInfo(),
                                /*IsImmutableStack=*/!HasMustTailCall);

  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CC, F.isVarArg(), MIRBuilder.getMF(), ArgLocs, F.getContext());
  if (!determineAssignments(Assigner, SplitArgInfos, CCInfo) ||
      !handleAssignments(Handler, SplitArgInfos, CCInfo, ArgLocs, MIRBuilder))
    return false;

  if (any_of(ArgLocs,
             [](CCValAssign &VA) { return VA.getLocVT().isScalableVector(); }))
    MF.getInfo<RISCVMachineFunctionInfo>()->setIsVectorCall();

  markSExt32Registers(MF, SplitArgInfos, ArgLocs);

  if (F.isVarArg())
    saveVarArgRegisters(MIRBuilder, Handler, Assigner, CCInfo);

  return true;
}

bool RISCVCallLowering::isEligibleForTailCallOptimization(
    MachineIRBuilder &MIRBuilder, CallLoweringInfo &Info,
    const SmallVectorImpl<ArgInfo> &SplitArgInfos,
    const SmallVectorImpl<CCValAssign> &ArgLocs,
    const CCState &ArgCCInfo) const {
  if (!Info.IsTailCall)
    return false;

  // Cannot tail-call if the return value was demoted to a local sret slot.
  if (!Info.CanLowerReturn)
    return false;

  // Tail calls with swifterror require moving into the swifterror register
  // after the call.
  if (Info.SwiftErrorVReg)
    return false;

  MachineFunction &MF = MIRBuilder.getMF();
  const Function &CallerF = MF.getFunction();
  const RISCVSubtarget &Subtarget = MF.getSubtarget<RISCVSubtarget>();

  // Exception-handling functions need a special set of instructions to
  // indicate a return to the hardware. Tail-calling another function would
  // probably break this.
  if (CallerF.hasFnAttribute("interrupt"))
    return false;

  // Direct PseudoTAIL emits a +/-2 GiB PC-relative relocation, which is out
  // of range for the large code model.
  if (!Info.Callee.isReg() && MF.getTarget().getCodeModel() == CodeModel::Large)
    return false;

  // Byval, inalloca, preallocated, and swifterror parameters either reference
  // caller stack memory or require special register handling incompatible with
  // tail calls.
  if (any_of(Info.OrigArgs,
             [](const ArgInfo &Arg) {
               return !Arg.Flags.empty() &&
                      (Arg.Flags[0].isByVal() || Arg.Flags[0].isInAlloca() ||
                       Arg.Flags[0].isPreallocated() ||
                       Arg.Flags[0].isSwiftError());
             }) ||
      any_of(CallerF.args(), [](const Argument &A) {
        return A.hasByValAttr() || A.hasInAllocaAttr() ||
               A.hasPreallocatedAttr() || A.hasSwiftErrorAttr();
      }))
    return false;

  // Indirect arguments pass a pointer to a caller stack temporary, which
  // becomes dangling after a tail call deallocates the caller's frame.
  // Forwarding incoming indirect pointers for musttail is not yet supported
  // in GlobalISel.
  if (any_of(ArgLocs, [](const CCValAssign &VA) {
        return VA.getLocInfo() == CCValAssign::Indirect;
      }))
    return false;

  // Forwarding vararg registers for musttail calls is not yet supported in
  // GlobalISel.
  if (Info.IsMustTailCall && Info.IsVarArg)
    return false;

  CallingConv::ID CallerCC = CallerF.getCallingConv();
  CallingConv::ID CalleeCC = Info.CallConv;
  const RISCVRegisterInfo *TRI = Subtarget.getRegisterInfo();
  const uint32_t *CallerPreserved = TRI->getCallPreservedMask(MF, CallerCC);

  // The callee has to preserve all registers the caller needs to preserve.
  if (CalleeCC != CallerCC) {
    const uint32_t *CalleePreserved = TRI->getCallPreservedMask(MF, CalleeCC);
    if (!TRI->regmaskSubsetEqual(CallerPreserved, CalleePreserved))
      return false;
  }

  // Verify that no outgoing argument clobbers a register that is callee-saved
  // in the caller.
  if (ArgLocs.size() == SplitArgInfos.size()) {
    if (!parametersInCSRMatch(MF.getRegInfo(), CallerPreserved, ArgLocs,
                              SplitArgInfos))
      return false;
  } else if (any_of(ArgLocs, [&](const CCValAssign &VA) {
               return VA.isRegLoc() && !MachineOperand::clobbersPhysReg(
                                           CallerPreserved, VA.getLocReg());
             })) {
    return false;
  }

  // A musttail call guarantees matching prototypes, so stack-passed arguments
  // reuse the caller's incoming stack argument area and calling conventions
  // match.
  if (Info.IsMustTailCall)
    return true;

  // Do not tail call opt if the stack is used to pass parameters.
  if (ArgCCInfo.getStackSize() != 0)
    return false;

  // If the callee has an sret parameter, conservatively require it to receive
  // the caller's sret pointer at the same argument index.
  bool IsCalleeStructRet = any_of(Info.OrigArgs, [](const ArgInfo &Arg) {
    return !Arg.Flags.empty() && Arg.Flags[0].isSRet();
  });
  if (IsCalleeStructRet) {
    if (!CallerF.hasStructRetAttr() || !Info.CB)
      return false;
    std::optional<unsigned> CalleeSRetIdx;
    for (unsigned I = 0, E = Info.CB->arg_size(); I != E; ++I) {
      if (Info.CB->paramHasAttr(I, Attribute::StructRet)) {
        CalleeSRetIdx = I;
        break;
      }
    }
    std::optional<unsigned> CallerSRetIdx;
    for (const Argument &Arg : CallerF.args()) {
      if (Arg.hasStructRetAttr()) {
        CallerSRetIdx = Arg.getArgNo();
        break;
      }
    }
    if (!CalleeSRetIdx || !CallerSRetIdx || *CalleeSRetIdx != *CallerSRetIdx ||
        Info.CB->getArgOperand(*CalleeSRetIdx) !=
            CallerF.getArg(*CallerSRetIdx))
      return false;
  }

  // Return values must be passed in the same locations when calling
  // conventions differ.
  if (CalleeCC != CallerCC && !Info.OrigRet.Ty->isVoidTy()) {
    SmallVector<ArgInfo, 4> SplitRetInfos;
    splitToValueTypes(Info.OrigRet, SplitRetInfos, MF.getDataLayout(),
                      CalleeCC);
    IncomingValueAssigner CalleeRetAssigner(RetCC_RISCV);
    IncomingValueAssigner CallerRetAssigner(RetCC_RISCV);
    if (!resultsCompatible(Info, MF, SplitRetInfos, CalleeRetAssigner,
                           CallerRetAssigner))
      return false;
  }

  return true;
}

bool RISCVCallLowering::lowerTailCall(MachineIRBuilder &MIRBuilder,
                                      CallLoweringInfo &Info,
                                      SmallVectorImpl<ArgInfo> &SplitArgInfos,
                                      SmallVectorImpl<CCValAssign> &ArgLocs,
                                      CCState &ArgCCInfo) const {
  MachineFunction &MF = MIRBuilder.getMF();
  const RISCVSubtarget &Subtarget = MF.getSubtarget<RISCVSubtarget>();
  const TargetRegisterInfo *TRI = Subtarget.getRegisterInfo();

  // Select the recommended relocation type R_RISCV_CALL_PLT.
  if (!Info.Callee.isReg())
    Info.Callee.setTargetFlags(RISCVII::MO_CALL);

  unsigned CallOpc;
  if (Info.Callee.isReg()) {
    CallOpc = RISCV::PseudoTAILIndirect;
  } else if (MF.getInfo<RISCVMachineFunctionInfo>()->hasCFProtectionBranch()) {
    CallOpc = RISCV::PseudoTAILX7;
  } else {
    CallOpc = RISCV::PseudoTAIL;
  }

  MachineInstrBuilder Call =
      MIRBuilder.buildInstrNoInsert(CallOpc).add(Info.Callee);
  if (Info.NoMerge)
    Call.setMIFlag(MachineInstr::MIFlag::NoMerge);
  if (Info.CFIType)
    Call->setCFIType(MF, Info.CFIType->getZExtValue());
  Call.addRegMask(TRI->getCallPreservedMask(MF, Info.CallConv));

  RISCVOutgoingValueHandler ArgHandler(MIRBuilder, MF.getRegInfo(), Call,
                                       /*IsTailCall=*/true);
  if (!handleAssignments(ArgHandler, SplitArgInfos, ArgCCInfo, ArgLocs,
                         MIRBuilder))
    return false;

  MIRBuilder.insertInstr(Call);

  // If Callee is a reg, since it is used by a target specific
  // instruction, it must have a register class matching the
  // constraint of that instruction.
  if (Call->getOperand(0).isReg())
    constrainOperandRegClass(MF, *TRI, MF.getRegInfo(),
                             *Subtarget.getInstrInfo(),
                             *Subtarget.getRegBankInfo(), *Call,
                             Call->getDesc(), Call->getOperand(0), 0);

  if (Info.OrigRet.Ty->isScalableTy())
    MF.getInfo<RISCVMachineFunctionInfo>()->setIsVectorCall();

  MF.getFrameInfo().setHasTailCall();
  Info.LoweredTailCall = true;
  return true;
}

bool RISCVCallLowering::lowerCall(MachineIRBuilder &MIRBuilder,
                                  CallLoweringInfo &Info) const {
  MachineFunction &MF = MIRBuilder.getMF();
  const DataLayout &DL = MF.getDataLayout();
  CallingConv::ID CC = Info.CallConv;

  const RISCVSubtarget &Subtarget =
      MIRBuilder.getMF().getSubtarget<RISCVSubtarget>();
  for (auto &AInfo : Info.OrigArgs) {
    if (!isSupportedArgumentType(AInfo.Ty, Subtarget))
      return false;
    if (!AInfo.Flags.empty() && AInfo.Flags[0].isByVal())
      return false;
  }

  if (!Info.OrigRet.Ty->isVoidTy() &&
      !isSupportedReturnType(Info.OrigRet.Ty, Subtarget))
    return false;

  SmallVector<ArgInfo, 32> SplitArgInfos;
  for (auto &AInfo : Info.OrigArgs) {
    // Handle any required unmerging of split value types from a given VReg into
    // physical registers. ArgInfo objects are constructed correspondingly and
    // appended to SplitArgInfos.
    splitToValueTypes(AInfo, SplitArgInfos, DL, CC);
  }

  OutgoingValueAssigner ArgAssigner(CC_RISCV);
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState ArgCCInfo(CC, Info.IsVarArg, MF, ArgLocs,
                    MF.getFunction().getContext());
  if (!determineAssignments(ArgAssigner, SplitArgInfos, ArgCCInfo))
    return false;

  bool CanTailCallOpt = isEligibleForTailCallOptimization(
      MIRBuilder, Info, SplitArgInfos, ArgLocs, ArgCCInfo);

  // We must emit a tail call if we have musttail.
  if (Info.IsMustTailCall && !CanTailCallOpt) {
    LLVM_DEBUG(dbgs() << "Failed to lower musttail call as tail call\n");
    return false;
  }

  Info.IsTailCall = CanTailCallOpt;
  if (CanTailCallOpt)
    return lowerTailCall(MIRBuilder, Info, SplitArgInfos, ArgLocs, ArgCCInfo);

  MachineInstrBuilder CallSeqStart =
      MIRBuilder.buildInstr(RISCV::ADJCALLSTACKDOWN);

  // Select the recommended relocation type R_RISCV_CALL_PLT.
  if (!Info.Callee.isReg())
    Info.Callee.setTargetFlags(RISCVII::MO_CALL);

  MachineInstrBuilder Call =
      MIRBuilder
          .buildInstrNoInsert(Info.Callee.isReg() ? RISCV::PseudoCALLIndirect
                                                  : RISCV::PseudoCALL)
          .add(Info.Callee);
  if (Info.NoMerge)
    Call.setMIFlag(MachineInstr::MIFlag::NoMerge);
  if (Info.CFIType)
    Call->setCFIType(MF, Info.CFIType->getZExtValue());
  const TargetRegisterInfo *TRI = Subtarget.getRegisterInfo();
  const uint32_t *Mask = TRI->getCallPreservedMask(MF, Info.CallConv);
  // A preserve_mostcc callee does not preserve its return registers.
  if (CC == CallingConv::PreserveMost && Info.CanLowerReturn &&
      !Info.OrigRet.Ty->isVoidTy()) {
    SmallVector<ArgInfo, 4> SplitRetInfos;
    SmallVector<CCValAssign, 16> RetLocs;
    CCState RetCCInfo(CC, Info.IsVarArg, MF, RetLocs,
                      MF.getFunction().getContext());
    IncomingValueAssigner RetAssigner(RetCC_RISCV);
    splitToValueTypes(Info.OrigRet, SplitRetInfos, DL, CC);
    if (!determineAssignments(RetAssigner, SplitRetInfos, RetCCInfo))
      return false;

    if (!RetLocs.empty())
      Mask = getPreserveMostCallPreservedMask(MF, RetLocs);
  }
  Call.addRegMask(Mask).setOperandDead(2); // $x1 (ra)

  RISCVOutgoingValueHandler ArgHandler(MIRBuilder, MF.getRegInfo(), Call);
  if (!handleAssignments(ArgHandler, SplitArgInfos, ArgCCInfo, ArgLocs,
                         MIRBuilder))
    return false;

  MIRBuilder.insertInstr(Call);

  CallSeqStart.addImm(ArgAssigner.StackSize).addImm(0);
  MIRBuilder.buildInstr(RISCV::ADJCALLSTACKUP)
      .addImm(ArgAssigner.StackSize)
      .addImm(0);

  // If Callee is a reg, since it is used by a target specific
  // instruction, it must have a register class matching the
  // constraint of that instruction.
  if (Call->getOperand(0).isReg())
    constrainOperandRegClass(MF, *TRI, MF.getRegInfo(),
                             *Subtarget.getInstrInfo(),
                             *Subtarget.getRegBankInfo(), *Call,
                             Call->getDesc(), Call->getOperand(0), 0);

  if (Info.CanLowerReturn && !Info.OrigRet.Ty->isVoidTy()) {
    SmallVector<ArgInfo, 4> SplitRetInfos;
    splitToValueTypes(Info.OrigRet, SplitRetInfos, DL, CC);

    IncomingValueAssigner RetAssigner(RetCC_RISCV);
    RISCVCallReturnHandler RetHandler(MIRBuilder, MF.getRegInfo(), Call);
    if (!determineAndHandleAssignments(RetHandler, RetAssigner, SplitRetInfos,
                                       MIRBuilder, CC, Info.IsVarArg))
      return false;
  }

  if (!Info.CanLowerReturn)
    insertSRetLoads(MIRBuilder, Info.OrigRet.Ty, Info.OrigRet.Regs,
                    Info.DemoteRegister, Info.DemoteStackIndex);

  return true;
}
